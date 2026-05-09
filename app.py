import json
from pathlib import Path

import streamlit as st

from src.config import PROCESSED_DIR, SAMPLE_QUESTIONS_PATH, TIME_OPTIONS
from src.qa import AnswerGenerator
from src.reranker import LegalReranker
from src.retrieval import HybridRetriever

st.set_page_config(page_title="Labour Law Advisor", layout="wide")


@st.cache_resource(show_spinner=False)
def load_engine():
    retriever = HybridRetriever.load_from_disk()
    reranker = LegalReranker()
    generator = AnswerGenerator()
    return retriever, reranker, generator


def load_samples() -> list[str]:
    if SAMPLE_QUESTIONS_PATH.exists():
        return json.loads(SAMPLE_QUESTIONS_PATH.read_text(encoding="utf-8"))
    return []


def badge(label: str, color: str):
    st.markdown(
        f"<span style='display:inline-block;padding:0.3rem 0.6rem;border-radius:999px;background:{color};color:white;font-size:0.85rem'>{label}</span>",
        unsafe_allow_html=True,
    )


def main():
    st.title("Hallucination-Resistant Labour Law Advisor")
    st.caption("Educational MVP for Indian labour law. Grounded in uploaded statutes and case law.")

    if not PROCESSED_DIR.exists() or not (PROCESSED_DIR / "chunks.json").exists():
        st.error("Processed corpus not found. Run: python scripts/build_corpus.py")
        st.stop()

    retriever, reranker, generator = load_engine()
    samples = load_samples()

    with st.sidebar:
        st.header("Controls")
        time_mode = st.selectbox("Time applicability", TIME_OPTIONS, index=0)
        top_k = st.slider("Evidence depth", min_value=4, max_value=12, value=8)
        st.markdown("---")
        st.subheader("Sample questions")
        for q in samples:
            if st.button(q, use_container_width=True):
                st.session_state["query"] = q

    query = st.text_area(
        "Ask a labour-law question",
        value=st.session_state.get("query", "Can an employee be retrenched without complying with Section 25F?"),
        height=100,
        placeholder="Example: Is gratuity payable after resignation if the employee completed five years of service?",
    )

    if st.button("Analyze", type="primary", use_container_width=True):
        with st.spinner("Retrieving and validating evidence..."):
            initial = retriever.search(query, top_k=top_k)
            reranked = reranker.rerank(query, initial, time_mode=time_mode)
            bundle = generator.build(query, reranked, time_mode)

        left, right = st.columns([1.6, 1], gap="large")

        with left:
            st.subheader("Structured Answer")
            if bundle.refusal:
                badge(bundle.confidence_label, "#b91c1c")
            elif bundle.confidence_label == "High":
                badge(bundle.confidence_label, "#15803d")
            else:
                badge(bundle.confidence_label, "#b45309")
            st.markdown(f"### Issue\n{bundle.issue}")
            st.markdown("### Applicable Law")
            for item in bundle.applicable_law:
                st.markdown(f"- {item}")
            st.markdown(f"### Time Applicability\n{bundle.time_applicability}")
            st.markdown("### Answer")
            st.markdown(bundle.answer)
            st.markdown("### Limitations")
            for item in bundle.limitations:
                st.markdown(f"- {item}")

        with right:
            st.subheader("System Signals")
            st.metric("Confidence score", bundle.confidence_score)
            st.markdown("### Evidence summary")
            for item in bundle.evidence_summary:
                st.markdown(f"- {item}")

        st.markdown("---")
        st.subheader("Sources and Evidence")
        for source in bundle.sources:
            with st.expander(f"{source['source_id']} • {source['title']} • {source['type']} • score {source['score']}"):
                meta_cols = st.columns(4)
                meta_cols[0].markdown(f"**Court/Type**\n{source['court_level']}")
                meta_cols[1].markdown(f"**Year**\n{source['year']}")
                meta_cols[2].markdown(f"**Topic**\n{source['topic']}")
                meta_cols[3].markdown(f"**Era**\n{source['era']}")
                if source.get("section_hint"):
                    st.markdown(f"**Section hint:** {source['section_hint']}")
                st.code(source["path"], language="text")
                st.write(source["snippet"])


if __name__ == "__main__":
    main()
