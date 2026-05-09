import re
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader

from .config import AUTHORITY_SCORES, CORPUS_DIR, TOPIC_KEYWORDS
from .data_models import DocumentChunk
from .utils import normalize_whitespace, simple_tokenize


class CorpusBuilder:
    """
    Builds a structured labour-law corpus from raw PDFs.

    The heuristics are intentionally transparent and heavily commented because
    this project is meant to be reviewed as academic/portfolio code.
    """

    def __init__(self, corpus_dir: Path | None = None):
        self.corpus_dir = corpus_dir or CORPUS_DIR

    def discover_pdfs(self) -> list[Path]:
        return sorted(self.corpus_dir.rglob("*.pdf")) + sorted(self.corpus_dir.rglob("*.PDF"))

    def build(self) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        for path in self.discover_pdfs():
            text = self.extract_pdf_text(path)
            if not text:
                continue
            metadata = self.infer_metadata(path, text)
            doc_chunks = self.chunk_document(path, text, metadata)
            chunks.extend(doc_chunks)
        return chunks

    def extract_pdf_text(self, path: Path) -> str:
        try:
            reader = PdfReader(str(path))
            parts = []
            for page in reader.pages:
                parts.append(page.extract_text() or "")
            return normalize_whitespace("\n".join(parts))
        except Exception:
            return ""

    def infer_metadata(self, path: Path, text: str) -> dict:
        folder = "/".join(path.parts[-3:-1]).lower()
        filename = path.stem.replace("_", " ")
        raw = f"{folder} {filename} {text[:4000]}".lower()

        # Topic is inferred from keywords and folder names.
        topic_scores = {
            topic: sum(raw.count(k) for k in keywords)
            for topic, keywords in TOPIC_KEYWORDS.items()
        }
        topic = max(topic_scores, key=topic_scores.get)
        if topic_scores[topic] == 0:
            # Conservative fallback: folder name usually carries topic signal.
            if "gratu" in folder:
                topic = "gratuity"
            elif "wage" in folder:
                topic = "wages"
            else:
                topic = "termination"

        era = "current" if "current law" in folder else "historical" if "historical" in folder else "general"
        source_type = self.infer_source_type(folder, filename, text)
        court_level = self.infer_court_level(text, source_type)
        year = self.extract_year(text, filename)
        title = self.extract_title(text, filename)
        authority_key = source_type if source_type in AUTHORITY_SCORES else court_level if court_level in AUTHORITY_SCORES else "unknown"
        authority_score = AUTHORITY_SCORES.get(authority_key, AUTHORITY_SCORES["unknown"])

        return {
            "title": title,
            "topic": topic,
            "era": era,
            "source_type": source_type,
            "court_level": court_level,
            "year": year,
            "authority_score": authority_score,
        }

    def infer_source_type(self, folder: str, filename: str, text: str) -> str:
        lower_name = f"{folder} {filename} {text[:1200]}".lower()
        # Important: many case PDFs mention Acts heavily, so case signals must win first.
        if " vs " in lower_name or "v." in lower_name or "indiankanoon" in lower_name or "petitioner:" in lower_name:
            return "case"
        if any(word in lower_name for word in ["act", "code on", "rules"]):
            return "statute"
        if "handbook" in lower_name:
            return "handbook"
        if "faq" in lower_name:
            return "faq"
        return "case"

    def infer_court_level(self, text: str, source_type: str) -> str:
        if source_type == "statute":
            return "statute"
        top = text[:3000].lower()
        if "supreme court" in top or "scc" in top or "scr" in top:
            return "supreme_court"
        if "high court" in top:
            return "high_court"
        return "unknown"

    def extract_year(self, text: str, filename: str) -> int | None:
        # We prefer the first plausible modern legal year.
        candidates = re.findall(r"\b(19\d{2}|20\d{2})\b", f"{filename} {text[:2000]}")
        return int(candidates[0]) if candidates else None

    def extract_title(self, text: str, filename: str) -> str:
        lines = [line.strip() for line in text.split("\n") if line.strip()][:5]
        if lines:
            # Many Indian Kanoon PDFs start with the case title on the first line.
            return re.sub(r"\s+", " ", lines[0])[:180]
        return filename.strip()

    def chunk_document(self, path: Path, text: str, metadata: dict) -> list[DocumentChunk]:
        if metadata["source_type"] == "statute":
            return list(self.chunk_statute(path, text, metadata))
        return list(self.chunk_case_or_commentary(path, text, metadata))

    def chunk_statute(self, path: Path, text: str, metadata: dict) -> Iterable[DocumentChunk]:
        # Section-aware splitting gives better citations than blind fixed windows.
        pieces = re.split(r"(?=\bSection\s+\d+[A-Za-z-]*)", text, flags=re.IGNORECASE)
        if len(pieces) <= 1:
            pieces = self.fallback_chunks(text, target_tokens=220, overlap=40)

        for i, piece in enumerate(pieces, start=1):
            piece = normalize_whitespace(piece)
            if len(simple_tokenize(piece)) < 40:
                continue
            section_match = re.search(r"\bSection\s+\d+[A-Za-z-]*", piece, flags=re.IGNORECASE)
            section_hint = section_match.group(0) if section_match else None
            yield DocumentChunk(
                chunk_id=f"{path.stem.lower()}::s{i}",
                doc_id=path.stem.lower(),
                title=metadata["title"],
                text=piece,
                source_path=str(path),
                source_type=metadata["source_type"],
                topic=metadata["topic"],
                era=metadata["era"],
                year=metadata["year"],
                court_level=metadata["court_level"],
                authority_score=metadata["authority_score"],
                section_hint=section_hint,
            )

    def chunk_case_or_commentary(self, path: Path, text: str, metadata: dict) -> Iterable[DocumentChunk]:
        # Cases do not always have reliable headings, so we use token windows.
        for i, piece in enumerate(self.fallback_chunks(text, target_tokens=260, overlap=60), start=1):
            piece = normalize_whitespace(piece)
            if len(simple_tokenize(piece)) < 60:
                continue
            yield DocumentChunk(
                chunk_id=f"{path.stem.lower()}::c{i}",
                doc_id=path.stem.lower(),
                title=metadata["title"],
                text=piece,
                source_path=str(path),
                source_type=metadata["source_type"],
                topic=metadata["topic"],
                era=metadata["era"],
                year=metadata["year"],
                court_level=metadata["court_level"],
                authority_score=metadata["authority_score"],
            )

    def fallback_chunks(self, text: str, target_tokens: int, overlap: int) -> list[str]:
        tokens = text.split()
        chunks = []
        start = 0
        step = max(1, target_tokens - overlap)
        while start < len(tokens):
            chunk = " ".join(tokens[start:start + target_tokens])
            chunks.append(chunk)
            start += step
        return chunks
