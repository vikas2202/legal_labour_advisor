import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import CORPUS_DIR, PROCESSED_DIR
from src.ingest import CorpusBuilder
from src.retrieval import HybridRetriever
from src.utils import ensure_dir


def main() -> None:
    ensure_dir(PROCESSED_DIR)
    if not CORPUS_DIR.exists():
        raise SystemExit(f"Corpus directory not found: {CORPUS_DIR}")

    builder = CorpusBuilder(CORPUS_DIR)
    chunks = builder.build()
    if not chunks:
        raise SystemExit("No chunks were built. Check whether the PDFs are readable.")

    retriever = HybridRetriever(chunks)
    retriever.save_to_disk()
    print(f"Built corpus with {len(chunks)} chunks from {len(set(c.doc_id for c in chunks))} documents.")


if __name__ == "__main__":
    main()
