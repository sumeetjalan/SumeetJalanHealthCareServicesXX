"""Step 4: multi-granularity dense embeddings (BAAI/bge-base-en-v1.5, 768-d).

Falls back to a deterministic hashing embedder when the model cannot be loaded
(offline CI / no network). The active backend is exposed as `Embedder.backend`
so it is logged and never silently misreported.
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import numpy as np

from src.config import settings

DIM = 768


class Embedder:
    def __init__(self):
        self.backend = "hashing"
        self._model = None
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(settings.embedding_model)
            self.backend = settings.embedding_model
        except Exception as e:  # network/model unavailable
            print(f"[embed] WARNING: falling back to hashing embedder ({type(e).__name__})")

    def _hash(self, text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        toks = re.findall(r"[a-z0-9]+", text.lower())
        for t in toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]:
            h = int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "big")
            v[h % DIM] += 1.0 if (h >> 63) else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        if self._model is not None:
            pre = "Represent this sentence for searching relevant passages: " if query else ""
            return np.asarray(self._model.encode([pre + t for t in texts], normalize_embeddings=True),
                              dtype=np.float32)
        return np.stack([self._hash(t) for t in texts])

    def embed_one(self, text: str, query: bool = False) -> np.ndarray:
        if query:
            return self._embed_query_cached(text)
        return self.embed([text], query=False)[0]

    @lru_cache(maxsize=4096)
    def _embed_query_cached(self, text: str) -> np.ndarray:
        """Frequent clinical queries are embedded once (spec: cache frequent query embeddings). The returned
        vector is shared, so it is marked read-only."""
        v = self.embed([text], query=True)[0]
        v.setflags(write=False)
        return v


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()
