from dataclasses import dataclass, asdict
from typing import List, Dict, Any


@dataclass
class DocumentChunk:
    # A chunk is the atomic retrieval unit. Keeping metadata close to text makes
    # citation rendering and validation much easier.
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source_path: str
    source_type: str
    topic: str
    era: str
    year: int | None
    court_level: str
    authority_score: float
    section_hint: str | None = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalResult:
    chunk: DocumentChunk
    lexical_score: float
    semantic_score: float
    combined_score: float
    reranked_score: float


@dataclass
class AnswerBundle:
    answer: str
    confidence_label: str
    confidence_score: float
    refusal: bool
    issue: str
    applicable_law: List[str]
    time_applicability: str
    limitations: List[str]
    sources: List[Dict[str, Any]]
    evidence_summary: List[str]
