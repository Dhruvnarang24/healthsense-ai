"""Split long documents into smaller chunks for embedding.

A full medical book is too large to embed as one vector, and search
works better when each chunk covers one idea. Chunks overlap a little
so a sentence cut at a boundary still appears in full somewhere.
"""

import re

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150


def split_sentences(text):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks = []
    current = ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > chunk_size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            # Start the next chunk from a word boundary in the tail.
            if " " in tail:
                tail = tail.split(" ", 1)[1]
            current = (tail + " " + sentence).strip() if tail else sentence
        else:
            current = (current + " " + sentence).strip()

    if current:
        chunks.append(current)
    return chunks
