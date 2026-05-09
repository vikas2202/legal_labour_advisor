import re

from .data_models import RetrievalResult


class CitationValidator:
    """
    MVP citation validator.

    It does not claim to validate the entire Indian legal universe. Instead, it
    checks whether the answer's cited source IDs come from the retrieved evidence
    and whether section mentions appear in the evidence bundle.
    """

    citation_pattern = re.compile(r"\[(S\d+)\]")
    section_pattern = re.compile(r"\bSection\s+\d+[A-Za-z-]*\b", re.IGNORECASE)

    def validate(self, answer: str, evidence: list[RetrievalResult]) -> dict:
        cited_ids = set(self.citation_pattern.findall(answer))
        valid_ids = {f"S{i+1}" for i in range(len(evidence))}
        missing = sorted(cited_ids - valid_ids)
        answer_sections = set(m.group(0) for m in self.section_pattern.finditer(answer))
        evidence_sections = set()
        for item in evidence:
            if item.chunk.section_hint:
                evidence_sections.add(item.chunk.section_hint)
            for match in self.section_pattern.finditer(item.chunk.text[:1200]):
                evidence_sections.add(match.group(0))
        unsupported_sections = sorted(sec for sec in answer_sections if sec not in evidence_sections)
        return {
            "valid": not missing and not unsupported_sections,
            "missing_citations": missing,
            "unsupported_sections": unsupported_sections,
            "supported_sections": sorted(evidence_sections)[:12],
        }
