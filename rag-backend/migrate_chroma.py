import json
import math
import os
import chromadb
import psycopg
from dotenv import load_dotenv

load_dotenv()

# --- 1. Configure these paths & IDs ---
CHROMA_DIR = "./chroma_db"                      # Your downloaded Chroma folder
COLLECTION_NAME = "langchain"                   # Confirmed from your check
TARGET_SUBJECT_ID = "e0c273ec-5638-47bd-8127-dfba5c0b98c9"    # See step 2 below
DEFAULT_DOC_TITLE = "Cloud Computing Textbook"  # Used because your metadata has 'Header 2' instead of 'source'/'title'
EXPECTED_DIM = 768                            # Must match rag_service.py (nomic-embed-text)


def format_vector(embedding) -> str:
    values = [float(x) for x in embedding]
    if len(values) != EXPECTED_DIM:
        raise ValueError(
            f"Dimension mismatch: got {len(values)}, expected {EXPECTED_DIM}. "
            "If Chroma used a different embedding model, re-embed in Colab with nomic-embed-text."
        )
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Embedding contains NaN or Inf values.")
    return "[" + ",".join(str(v) for v in values) + "]"


def normalize_metadata(meta: dict | None, chunk_index: int) -> dict:
    """Ensure metadata has the keys rag_service.retrieve_top_chunks() reads."""
    meta = dict(meta or {})
    title = (
        meta.get("document_title")
        or meta.get("title")
        or meta.get("source")
        or DEFAULT_DOC_TITLE
    )
    # Strip directory path if 'source' was a file path like '/content/drive/.../book.pdf'
    meta["document_title"] = os.path.basename(str(title))

    if "page_number" not in meta:
        # PyPDF / LangChain often store 0-indexed 'page'
        if "page" in meta and isinstance(meta["page"], int):
            meta["page_number"] = meta["page"] + 1
        else:
            meta["page_number"] = None

    meta.setdefault("chunk_index", chunk_index)
    return meta


def main():
    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL is not set in .env")

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(name=COLLECTION_NAME)

    data = collection.get(include=["documents", "metadatas", "embeddings"])
    docs = data.get("documents") or []
    metas = data.get("metadatas") or [{}] * len(docs)
    embeddings = data.get("embeddings")

    if embeddings is None or len(embeddings) == 0:
        raise RuntimeError("No embeddings found in the ChromaDB collection.")

    print(f"Loaded {len(docs)} chunks from ChromaDB collection '{COLLECTION_NAME}'.")

    inserted = 0
    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            for idx, (doc, meta, emb) in enumerate(zip(docs, metas, embeddings)):
                if not doc or not doc.strip():
                    continue
                vec_literal = format_vector(emb)
                clean_meta = normalize_metadata(meta, idx)

                cur.execute(
                    """
                    INSERT INTO subject_document_chunks (subject_id, content, metadata, embedding)
                    VALUES (%s, %s, %s::jsonb, %s::vector)
                    """,
                    (TARGET_SUBJECT_ID, doc, json.dumps(clean_meta), vec_literal),
                )
                inserted += 1
        conn.commit()

    print(f"Successfully migrated {inserted} chunks into subject_document_chunks!")


if __name__ == "__main__":
    main()