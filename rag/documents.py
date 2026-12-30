"""Load source documents and turn them into searchable chunks.

Sources are the bundled health notes plus any books placed in
data/books. Book files can be PDF, TXT or MD. Only add books you have
the right to use.
"""

import json
import os

from rag.chunking import chunk_text

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
ARTICLES_FILE = os.path.join(BASE_DIR, "data", "health_articles.json")
BOOKS_DIR = os.path.join(BASE_DIR, "data", "books")


def load_articles():
    with open(ARTICLES_FILE, encoding="utf-8") as f:
        return json.load(f)


def read_book(path):
    """Return a list of (page_number, text) for one book file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(path)
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((number, text))
        return pages
    with open(path, encoding="utf-8", errors="ignore") as f:
        return [(None, f.read())]


def load_chunks(include_books=True):
    """Every source broken into chunks ready for embedding."""
    chunks = []

    for article in load_articles():
        pieces = chunk_text(article["content"])
        for index, piece in enumerate(pieces):
            chunks.append({
                "title": article["title"],
                "source": article["source"],
                "content": piece,
                "page": None,
                "chunk_index": index,
            })

    if include_books and os.path.isdir(BOOKS_DIR):
        for name in sorted(os.listdir(BOOKS_DIR)):
            if not name.lower().endswith((".pdf", ".txt", ".md")):
                continue
            if name.lower() in ("readme.txt", "sources.txt"):
                continue
            path = os.path.join(BOOKS_DIR, name)
            title = os.path.splitext(name)[0].replace("_", " ").replace("-", " ")
            for page_number, text in read_book(path):
                for index, piece in enumerate(chunk_text(text)):
                    chunks.append({
                        "title": title,
                        "source": name,
                        "content": piece,
                        "page": page_number,
                        "chunk_index": index,
                    })

    return chunks
