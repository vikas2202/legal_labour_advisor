from pathlib import Path

# Centralized paths keep the app easy to move and review.
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
CORPUS_DIR = DATA_DIR / "corpus"
PROCESSED_DIR = DATA_DIR / "processed"
RAW_INDEX_PATH = PROCESSED_DIR / "chunks.json"
TFIDF_MATRIX_PATH = PROCESSED_DIR / "tfidf_matrix.npz"
TFIDF_VECTORIZER_PATH = PROCESSED_DIR / "tfidf_vectorizer.pkl"
BM25_INDEX_PATH = PROCESSED_DIR / "bm25_stats.json"
SAMPLE_QUESTIONS_PATH = DATA_DIR / "sample_questions.json"

# Labour-law MVP topic map.
TOPIC_KEYWORDS = {
    "termination": [
        "termination", "dismissal", "retrenchment", "discharge", "reinstatement",
        "notice", "section 25f", "workman", "industrial disputes"
    ],
    "wages": [
        "wage", "wages", "salary", "minimum wage", "payment of wages",
        "deduction", "overtime", "equal remuneration"
    ],
    "gratuity": [
        "gratuity", "continuous service", "retirement", "superannuation",
        "nominee", "forfeiture"
    ],
}

AUTHORITY_SCORES = {
    "statute": 1.0,
    "supreme_court": 0.95,
    "high_court": 0.82,
    "handbook": 0.55,
    "faq": 0.45,
    "unknown": 0.40,
}

TIME_OPTIONS = ["auto", "current", "historical"]
MAX_CONTEXT_CHUNKS = 6
