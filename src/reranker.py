from .config import TOPIC_KEYWORDS
from .data_models import RetrievalResult


class LegalReranker:
    """Adds legal-domain heuristics on top of base retrieval."""

    def infer_query_topic(self, query: str) -> str:
        q = query.lower()
        scores = {
            topic: sum(q.count(keyword) for keyword in keywords)
            for topic, keywords in TOPIC_KEYWORDS.items()
        }
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else "termination"

    def rerank(self, query: str, results: list[RetrievalResult], time_mode: str = "auto") -> list[RetrievalResult]:
        topic = self.infer_query_topic(query)
        reranked = []
        for result in results:
            bonus = 0.0
            if result.chunk.topic == topic:
                bonus += 0.15
            if result.chunk.source_type == "statute":
                bonus += 0.10
            if result.chunk.court_level == "supreme_court":
                bonus += 0.08
            if time_mode == "current" and result.chunk.era == "current":
                bonus += 0.08
            elif time_mode == "historical" and result.chunk.era == "historical":
                bonus += 0.08
            elif time_mode == "auto":
                bonus += 0.03

            result.reranked_score = result.combined_score + bonus + (0.10 * result.chunk.authority_score)
            reranked.append(result)
        reranked.sort(key=lambda x: x.reranked_score, reverse=True)
        return reranked
