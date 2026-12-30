"""Chunk storage and semantic search.

The main store is Postgres with the pgvector extension. When no database
url is configured, chunks are kept in memory so the chatbot can be tried
without setting up Postgres first.
"""

import math
import os

from rag.documents import load_chunks


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    size_a = math.sqrt(sum(x * x for x in a)) or 1.0
    size_b = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (size_a * size_b)


class LocalStore:
    """In memory search over the bundled notes and any local books."""

    def __init__(self, embedder, include_books=False):
        # Books hold thousands of chunks, so they belong in pgvector.
        # The in memory store keeps the bundled notes for a quick local try.
        self.embedder = embedder
        self.chunks = load_chunks(include_books=include_books)
        texts = [c["title"] + ". " + c["content"] for c in self.chunks]
        self.vectors = embedder.encode(texts)

    def search(self, query, top_k=3):
        query_vec = self.embedder.encode_one(query)
        scored = []
        for chunk, vec in zip(self.chunks, self.vectors):
            scored.append((cosine(query_vec, vec), chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        results = []
        for score, chunk in scored[:top_k]:
            result = dict(chunk)
            result["score"] = round(score, 4)
            results.append(result)
        return results

    def count(self):
        return len(self.chunks)


class PgVectorStore:
    """Postgres plus pgvector store. Chunks are added by ingest.py."""

    def __init__(self, embedder, database_url):
        self.embedder = embedder
        self.database_url = database_url

    def _connect(self):
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self.database_url)
        register_vector(conn)
        return conn

    def search(self, query, top_k=3):
        query_vec = self.embedder.encode_one(query)
        sql = """
            SELECT title, source, content, page, chunk_index,
                   1 - (embedding <=> %s::vector) AS score
            FROM health_documents
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        with self._connect() as conn:
            rows = conn.execute(sql, (query_vec, query_vec, top_k)).fetchall()
        return [
            {"title": title, "source": source, "content": content,
             "page": page, "chunk_index": chunk_index,
             "score": round(float(score), 4)}
            for title, source, content, page, chunk_index, score in rows
        ]

    def count(self):
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM health_documents").fetchone()
        return row[0]


def get_store(embedder):
    database_url = os.getenv("DATABASE_URL", "").strip()
    if database_url:
        return PgVectorStore(embedder, database_url)
    return LocalStore(embedder)
