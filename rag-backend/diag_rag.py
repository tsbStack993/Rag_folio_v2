"""Run local RAG queries and save retrieved context with generated answers."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(BACKEND_DIR / ".env")

import psycopg
from psycopg.rows import dict_row

import rag_service
import translator_service


async def run_diagnostics(
    queries: list[str],
    subject_slug: str,
    output_path: Path,
) -> None:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL must be set in rag-backend/.env")

    with psycopg.connect(
        database_url,
        options="-c default_transaction_read_only=on -c statement_timeout=10000",
        row_factory=dict_row,
    ) as connection:
        subject = connection.execute(
            "SELECT id FROM subjects WHERE slug = %s",
            (subject_slug,),
        ).fetchone()
        if subject is None:
            raise ValueError(f"No subject found with slug {subject_slug!r}.")

        with output_path.open("w", encoding="utf-8", newline="\n") as result_file:
            for query in queries:
                search_query, is_burmese = await rag_service.prepare_search_query(
                    query, []
                )
                query_embedding = await rag_service.embed_query(search_query)
                chunks = rag_service.retrieve_top_chunks(
                    connection,
                    subject["id"],
                    query_embedding,
                    query_text=search_query,
                    top_k=6,
                )
                messages = rag_service.build_messages(search_query, chunks)

                answer_parts: list[str] = []
                async for token in rag_service.stream_completion(messages):
                    answer_parts.append(token)
                raw_english_answer = "".join(answer_parts)
                if not raw_english_answer.strip():
                    raise RuntimeError("Ollama returned an empty diagnostic answer.")

                final_answer = (
                    await asyncio.to_thread(
                        translator_service.translate_en_to_my,
                        raw_english_answer,
                    )
                    if is_burmese
                    else raw_english_answer
                )
                record: dict[str, Any] = {
                    "query": query,
                    "lang": "bur" if is_burmese else "en",
                    "retrieved_chunks": [
                        {
                            "id": chunk["id"],
                            "title": chunk["title"],
                            "score": chunk["score"],
                            "text": chunk["content"],
                        }
                        for chunk in chunks
                    ],
                    "raw_english_answer": raw_english_answer,
                    "final_answer": final_answer,
                }
                result_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                result_file.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subject",
        default="cloud-technology",
        help="Subject slug to query (default: cloud-technology).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BACKEND_DIR / "diag_results.jsonl",
        help="Local JSONL output path.",
    )
    parser.add_argument(
        "queries",
        nargs="+",
        help="One or more English and/or Burmese questions.",
    )
    args = parser.parse_args()
    asyncio.run(run_diagnostics(args.queries, args.subject, args.output))
    print(f"Wrote diagnostic results to {args.output}")


if __name__ == "__main__":
    main()
