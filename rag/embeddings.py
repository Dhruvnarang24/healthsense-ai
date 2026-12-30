"""Text embeddings.

Uses a Hugging Face sentence transformer model. If the model package is
not installed, a small hashing based embedder is used instead so the app
can still run locally for a quick try.
"""

import hashlib
import math
import re

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_SIZE = 384


class HashingEmbedder:
    """Fallback embedder. Counts words into fixed size buckets."""

    def encode(self, texts):
        vectors = []
        for text in texts:
            vec = [0.0] * VECTOR_SIZE
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                slot = int(hashlib.md5(word.encode()).hexdigest(), 16) % VECTOR_SIZE
                vec[slot] += 1.0
            length = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / length for v in vec])
        return vectors


class Embedder:
    def __init__(self, model_name=MODEL_NAME):
        self.model_name = model_name
        self._model = None
        self._fallback = None

    def _load(self):
        if self._model is not None or self._fallback is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        except Exception:
            self._fallback = HashingEmbedder()

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        self._load()
        if self._model is not None:
            vectors = self._model.encode(texts, normalize_embeddings=True)
            return [list(map(float, v)) for v in vectors]
        return self._fallback.encode(texts)

    def encode_one(self, text):
        return self.encode([text])[0]
