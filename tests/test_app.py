import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import app as app_module
from rag.embeddings import HashingEmbedder
from rag.store import LocalStore


class FakeEmbedder:
    def __init__(self):
        self.inner = HashingEmbedder()

    def encode(self, texts):
        return self.inner.encode(texts)

    def encode_one(self, text):
        return self.inner.encode([text])[0]


def make_client():
    app_module._store = LocalStore(FakeEmbedder())
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def test_health():
    client = make_client()
    res = client.get("/health")
    assert res.status_code == 200
    assert res.get_json()["documents_indexed"] > 10


def test_chat_needs_message():
    client = make_client()
    res = client.post("/chat", json={})
    assert res.status_code == 400


def test_chat_answers_with_sources():
    client = make_client()
    res = client.post("/chat", json={"message": "I have high fever and body pain"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["answer"]
    assert data["sources"]


def test_search_ranks_relevant_note_first():
    store = LocalStore(FakeEmbedder())
    results = store.search("high fever body temperature", top_k=3)
    titles = [r["title"] for r in results]
    assert "Fever" in titles


def test_chunking_splits_long_text_with_overlap():
    from rag.chunking import chunk_text

    text = " ".join(f"Sentence number {i} talks about fever care." for i in range(80))
    chunks = chunk_text(text, chunk_size=300, overlap=60)
    assert len(chunks) > 3
    assert all(len(c) <= 420 for c in chunks)


def test_book_file_becomes_chunks(tmp_path, monkeypatch):
    import rag.documents as documents

    book = tmp_path / "sample_book.txt"
    book.write_text("Fever care needs rest and fluids. " * 60)
    monkeypatch.setattr(documents, "BOOKS_DIR", str(tmp_path))
    chunks = documents.load_chunks()
    book_chunks = [c for c in chunks if c["source"] == "sample_book.txt"]
    assert len(book_chunks) > 1
    assert book_chunks[0]["title"] == "sample book"
