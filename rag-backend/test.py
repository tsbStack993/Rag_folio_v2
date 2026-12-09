import asyncio
import os
from dotenv import load_dotenv
import psycopg
from psycopg.rows import dict_row  # Crucial: enables dictionary-style row access
from rag_service import embed_query, retrieve_top_chunks


async def main():
  # 1. Load environment variables from your .env file
  load_dotenv()

  # 2. Define your test question and generate its embedding
  test_question = "explain hybrid cloud"
  print(f"Generating embedding for: '{test_question}'...")
  emb = await embed_query(test_question)

  # 3. Connect to the database with row_factory=dict_row
  database_url = os.environ.get("DATABASE_URL")
  if not database_url:
    raise ValueError("DATABASE_URL is missing from your environment variables.")

  print("Connecting to PostgreSQL...")
  with psycopg.connect(database_url, row_factory=dict_row) as conn:
    # Replace with your actual subject, category, or document group UUID
    subject_uuid = "e0c273ec-5638-47bd-8127-dfba5c0b98c9"

    print(f"Retrieving top chunks for UUID: {subject_uuid}...")
    chunks = retrieve_top_chunks(conn, subject_uuid, emb)

    print("\n--- Results ---")
    print(chunks)


if __name__ == "__main__":
  asyncio.run(main())