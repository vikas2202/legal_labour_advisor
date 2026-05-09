import math
from collections import Counter
from dataclasses import asdict

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .config import BM25_INDEX_PATH, RAW_INDEX_PATH, TFIDF_MATRIX_PATH, TFIDF_VECTORIZER_PATH
from .data_models import DocumentChunk, RetrievalResult
from .utils import load_json, load_pickle, save_json, save_pickle, simple_tokenize


class HybridRetriever:
    """
    Lightweight hybrid retrieval.

    We avoid external vector DB dependencies here so the project stays easy to
    run and review. The semantic channel uses TF-IDF cosine similarity as a
    robust local fallback. The lexical channel is a small BM25 implementation.
    """

    def __init__(self, chunks: list[DocumentChunk]):
        self.chunks = chunks
        self.texts = [c.text for c in chunks]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        self.matrix = self.vectorizer.fit_transform(self.texts)
        self.bm25_stats = self._build_bm25(chunks)

    @classmethod
    def load_from_disk(cls):
        chunk_dicts = load_json(RAW_INDEX_PATH)
        chunks = [DocumentChunk(**d) for d in chunk_dicts]
        obj = cls.__new__(cls)
        obj.chunks = chunks
        obj.texts = [c.text for c in chunks]
        obj.vectorizer = load_pickle(TFIDF_VECTORIZER_PATH)
        obj.matrix = sparse.load_npz(TFIDF_MATRIX_PATH)
        obj.bm25_stats = load_json(BM25_INDEX_PATH)
        return obj

    def save_to_disk(self):
        save_json(RAW_INDEX_PATH, [c.to_dict() for c in self.chunks])
        save_pickle(TFIDF_VECTORIZER_PATH, self.vectorizer)
        sparse.save_npz(TFIDF_MATRIX_PATH, self.matrix)
        save_json(BM25_INDEX_PATH, self.bm25_stats)

    def _build_bm25(self, chunks: list[DocumentChunk]) -> dict:
        tokenized = [simple_tokenize(c.text) for c in chunks]
        avgdl = sum(len(toks) for toks in tokenized) / max(1, len(tokenized))
        doc_freq = Counter()
        for toks in tokenized:
            doc_freq.update(set(toks))
        return {
            "tokenized": tokenized,
            "avgdl": avgdl,
            "doc_freq": dict(doc_freq),
            "num_docs": len(tokenized),
        }

    def bm25_scores(self, query: str) -> np.ndarray:
        q_tokens = simple_tokenize(query)
        tokenized = self.bm25_stats["tokenized"]
        avgdl = self.bm25_stats["avgdl"]
        doc_freq = self.bm25_stats["doc_freq"]
        n_docs = self.bm25_stats["num_docs"]
        k1 = 1.5
        b = 0.75
        scores = np.zeros(n_docs, dtype=float)

        for i, doc in enumerate(tokenized):
            counts = Counter(doc)
            dl = len(doc)
            score = 0.0
            for token in q_tokens:
                if token not in counts:
                    continue
                df = doc_freq.get(token, 0)
                idf = math.log(1 + ((n_docs - df + 0.5) / (df + 0.5)))
                tf = counts[token]
                denom = tf + k1 * (1 - b + b * dl / max(1, avgdl))
                score += idf * ((tf * (k1 + 1)) / denom)
            scores[i] = score
        return scores

    def semantic_scores(self, query: str) -> np.ndarray:
        query_vec = self.vectorizer.transform([query])
        sims = linear_kernel(query_vec, self.matrix)[0]
        return np.asarray(sims)

    def search(self, query: str, top_k: int = 12) -> list[RetrievalResult]:
        lexical = self.bm25_scores(query)
        semantic = self.semantic_scores(query)

        # Normalization keeps either channel from dominating purely by scale.
        lexical_norm = lexical / max(1e-9, lexical.max()) if lexical.max() > 0 else lexical
        semantic_norm = semantic / max(1e-9, semantic.max()) if semantic.max() > 0 else semantic
        combined = 0.55 * lexical_norm + 0.45 * semantic_norm
        ranked_idx = np.argsort(combined)[::-1]

        # Diversify by document so a single long case does not flood the top results.
        results = []
        seen_docs = set()
        for idx in ranked_idx:
            chunk = self.chunks[idx]
            if chunk.doc_id in seen_docs and len(results) < top_k // 2:
                continue
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    lexical_score=float(lexical_norm[idx]),
                    semantic_score=float(semantic_norm[idx]),
                    combined_score=float(combined[idx]),
                    reranked_score=float(combined[idx]),
                )
            )
            seen_docs.add(chunk.doc_id)
            if len(results) >= top_k:
                break
        return results
