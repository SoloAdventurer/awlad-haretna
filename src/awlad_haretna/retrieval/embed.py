"""Embedding backends.

- E5Embedder:   sentence-transformers (multilingual-e5 / bge-m3). Best quality.
- TfidfEmbedder: char n-gram TF-IDF. No GPU / no download; used in tests and as a baseline.
"""
from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..data.normalize import for_index


def _l2(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)
        self.fitted = False

    def fit(self, passages: list[str]) -> None:
        self.vec.fit([for_index(p) for p in passages])
        self.fitted = True

    def encode_passages(self, passages: list[str]) -> np.ndarray:
        if not self.fitted:
            self.fit(passages)
        return _l2(self.vec.transform([for_index(p) for p in passages]).toarray().astype(np.float32))

    def encode_query(self, query: str) -> np.ndarray:
        return _l2(self.vec.transform([for_index(query)]).toarray().astype(np.float32))[0]

    def save(self, path: Path) -> None:
        path.write_bytes(pickle.dumps(self.vec))

    def load(self, path: Path) -> None:
        self.vec = pickle.loads(path.read_bytes())
        self.fitted = True


@lru_cache(maxsize=2)
def _load_sentence_transformer(model: str):
    """One copy per process: every author's index uses the same model (matters on small GPUs)."""
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model)
    st.max_seq_length = 512  # e5 limit; longer chunks are silently truncated
    return st


class E5Embedder:
    name = "e5"

    def __init__(self, model: str = "intfloat/multilingual-e5-base"):
        self.model_name = model
        self.model = _load_sentence_transformer(model)
        # e5 models expect these prefixes; bge-m3 ignores them harmlessly
        self.q, self.p = ("query: ", "passage: ") if "e5" in model else ("", "")

    # Hindawi text is fully diacritized (tashkeel). Strip it before embedding: it adds many
    # tokens per word and makes the same word look different to the model. The original
    # text is kept in the chunk for display and for the LLM prompt.
    def encode_passages(self, passages: list[str]) -> np.ndarray:
        return self.model.encode(
            [self.p + for_index(p) for p in passages], batch_size=32, normalize_embeddings=True,
            show_progress_bar=True, convert_to_numpy=True,
        ).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return self.model.encode(self.q + for_index(query), normalize_embeddings=True).astype(np.float32)

    def save(self, path: Path) -> None:
        path.write_text(self.model_name, encoding="utf-8")

    def load(self, path: Path) -> None:
        pass


def make_embedder(cfg: dict):
    if cfg["backend"] == "tfidf":
        return TfidfEmbedder()
    if cfg["backend"] == "e5":
        return E5Embedder(cfg["model"])
    raise ValueError(f"unknown retrieval backend {cfg['backend']!r}")
