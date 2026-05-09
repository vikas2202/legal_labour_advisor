import os
from textwrap import shorten

from openai import OpenAI

from .config import MAX_CONTEXT_CHUNKS
from .data_models import AnswerBundle, RetrievalResult
from .validator import CitationValidator


class AnswerGenerator:
    def __init__(self):
        self.validator = CitationValidator()
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if os.getenv("OPENAI_API_KEY") else None

    def build(self, query: str, evidence: list[RetrievalResult], time_mode: str) -> AnswerBundle:
        top_evidence = evidence[:MAX_CONTEXT_CHUNKS]
        if not top_evidence:
            return self._refusal_bundle(query, "No relevant evidence was retrieved from the corpus.")

        confidence = self._confidence_score(top_evidence)
        answer = self._llm_answer(query, top_evidence, time_mode) if self.client else self._extractive_answer(query, top_evidence, time_mode)
        validation = self.validator.validate(answer, top_evidence)

        refusal = confidence < 0.42 or not validation["valid"]
        if refusal:
            limitations = [
                "Evidence is weak or internally incomplete for a confident legal answer.",
                *([f"Unsupported section mentions: {', '.join(validation['unsupported_sections'])}"] if validation["unsupported_sections"] else []),
                *([f"Missing citations: {', '.join(validation['missing_citations'])}"] if validation["missing_citations"] else []),
            ]
            answer = self._qualified_answer(query, top_evidence, time_mode, limitations)
        else:
            limitations = [
                "This is an educational system output and not legal advice.",
                "The answer is limited to the uploaded labour-law corpus.",
            ]

        return AnswerBundle(
            answer=answer,
            confidence_label=self._confidence_label(confidence, refusal),
            confidence_score=confidence,
            refusal=refusal,
            issue=query,
            applicable_law=self._applicable_law(top_evidence),
            time_applicability=self._time_applicability(top_evidence, time_mode),
            limitations=limitations,
            sources=self._source_cards(top_evidence),
            evidence_summary=self._evidence_summary(top_evidence),
        )

    def _llm_answer(self, query: str, evidence: list[RetrievalResult], time_mode: str) -> str:
        context = "\n\n".join(
            f"[{f'S{i+1}'}] {item.chunk.title} | {item.chunk.source_type} | {item.chunk.court_level} | {item.chunk.year}\n{item.chunk.text[:1800]}"
            for i, item in enumerate(evidence)
        )
        system = (
            "You are a cautious Indian labour-law research assistant. Use only the provided evidence. "
            "Cite every legal claim with [S1], [S2], etc. Do not invent sections, cases, or holdings. "
            "If the evidence is weak or conflicting, say so explicitly."
        )
        user = f"Question: {query}\nTime mode: {time_mode}\n\nEvidence:\n{context}\n\nReturn a concise answer with sections: Applicable Law, Answer, Limitations."
        resp = self.client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.1,
        )
        return resp.choices[0].message.content.strip()

    def _extractive_answer(self, query: str, evidence: list[RetrievalResult], time_mode: str) -> str:
        # Local fallback: keep it grounded and conservative.
        law_lines = []
        answer_lines = []
        for i, item in enumerate(evidence[:4]):
            sid = f"S{i+1}"
            prefix = f"[{sid}]"
            snippet = shorten(item.chunk.text, width=380, placeholder="...")
            law_lines.append(f"- {item.chunk.title} ({item.chunk.source_type}, {item.chunk.year or 'year unknown'}) {prefix}")
            answer_lines.append(f"- Evidence from {item.chunk.title} suggests: {snippet} {prefix}")

        return (
            "Applicable Law:\n" + "\n".join(law_lines) +
            "\n\nAnswer:\n" + "\n".join(answer_lines) +
            f"\n\nLimitations:\n- Generated in {time_mode} mode using only the uploaded corpus."
        )

    def _qualified_answer(self, query: str, evidence: list[RetrievalResult], time_mode: str, limitations: list[str]) -> str:
        top = evidence[0]
        return (
            "I cannot give a confident final answer from the current evidence bundle.\n\n"
            f"Closest relevant source: {top.chunk.title} [{ 'S1' }].\n"
            "You should review the cited materials directly before relying on any conclusion.\n\n"
            "Limitations:\n- " + "\n- ".join(limitations)
        )

    def _confidence_score(self, evidence: list[RetrievalResult]) -> float:
        best = evidence[0].reranked_score
        avg_top = sum(x.reranked_score for x in evidence[:3]) / min(3, len(evidence))
        statute_present = any(x.chunk.source_type == "statute" for x in evidence[:3])
        score = min(0.98, 0.50 * best + 0.35 * avg_top + (0.10 if statute_present else 0.0))
        return round(score, 2)

    def _confidence_label(self, score: float, refusal: bool) -> str:
        if refusal:
            return "Low / Refused"
        if score >= 0.78:
            return "High"
        if score >= 0.58:
            return "Medium"
        return "Low"

    def _applicable_law(self, evidence: list[RetrievalResult]) -> list[str]:
        seen = []
        for item in evidence:
            label = f"{item.chunk.title} ({item.chunk.source_type}, {item.chunk.year or 'year unknown'})"
            if label not in seen:
                seen.append(label)
        return seen[:5]

    def _time_applicability(self, evidence: list[RetrievalResult], time_mode: str) -> str:
        eras = {item.chunk.era for item in evidence}
        if time_mode != "auto":
            return time_mode.title()
        if len(eras) == 1:
            return next(iter(eras)).title()
        return "Mixed / corpus-dependent"

    def _source_cards(self, evidence: list[RetrievalResult]) -> list[dict]:
        cards = []
        for i, item in enumerate(evidence):
            cards.append({
                "source_id": f"S{i+1}",
                "title": item.chunk.title,
                "type": item.chunk.source_type,
                "court_level": item.chunk.court_level,
                "year": item.chunk.year,
                "topic": item.chunk.topic,
                "era": item.chunk.era,
                "section_hint": item.chunk.section_hint,
                "score": round(item.reranked_score, 3),
                "path": item.chunk.source_path,
                "snippet": shorten(item.chunk.text, width=500, placeholder="..."),
            })
        return cards

    def _evidence_summary(self, evidence: list[RetrievalResult]) -> list[str]:
        return [shorten(item.chunk.text, width=220, placeholder="...") for item in evidence[:5]]

    def _refusal_bundle(self, query: str, reason: str) -> AnswerBundle:
        return AnswerBundle(
            answer=reason,
            confidence_label="Low / Refused",
            confidence_score=0.0,
            refusal=True,
            issue=query,
            applicable_law=[],
            time_applicability="Unknown",
            limitations=[reason],
            sources=[],
            evidence_summary=[],
        )
