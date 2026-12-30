"""Load health notes and books into Postgres with pgvector.

Run this once after creating the database, and again whenever you add
a book to data/books:

    python ingest.py

Every document is split into overlapping chunks. Each chunk is embedded
and stored with its title, source and page number.
"""

import os
import sys

from dotenv import load_dotenv

from rag.documents import load_chunks
from rag.embeddings import VECTOR_SIZE, Embedder

load_dotenv()

BATCH_SIZE = 64


def main():
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        print("DATABASE_URL is not set. Add it to your .env file first.")
        sys.exit(1)

    import psycopg
    from pgvector.psycopg import register_vector

    chunks = load_chunks()
    print(f"Found {len(chunks)} chunks to index.")

    embedder = Embedder()
    vectors = []
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        texts = [c["title"] + ". " + c["content"] for c in batch]
        vectors.extend(embedder.encode(texts))
        print(f"Embedded {min(start + BATCH_SIZE, len(chunks))} of {len(chunks)}")

    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS health_documents (
                id SERIAL PRIMARY KEY,
                title TEXT NOT NULL,
                source TEXT NOT NULL,
                content TEXT NOT NULL,
                page INT,
                chunk_index INT NOT NULL DEFAULT 0,
                embedding vector({VECTOR_SIZE})
            )
            """
        )
        conn.execute("TRUNCATE health_documents RESTART IDENTITY")
        for chunk, vec in zip(chunks, vectors):
            conn.execute(
                "INSERT INTO health_documents"
                " (title, source, content, page, chunk_index, embedding)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                (chunk["title"], chunk["source"], chunk["content"],
                 chunk["page"], chunk["chunk_index"], vec),
            )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS health_documents_embedding_idx"
            " ON health_documents USING hnsw (embedding vector_cosine_ops)"
        )

    print(f"Indexed {len(chunks)} chunks.")


if __name__ == "__main__":
    main()
