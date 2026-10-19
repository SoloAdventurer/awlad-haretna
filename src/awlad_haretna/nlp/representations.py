"""Text representations (requirement 5): 3 traditional + 3 embedding-based.

Traditional (sparse, count-based)      bow · tfidf_word · tfidf_char
Embedding-based (dense, learned)       w2v_avg · fasttext_avg · sbert:<model>

w2v/fasttext are trained from scratch on the TRAINING passages only (they sit inside the sklearn
Pipeline, so cross-validation/held-out data never leaks into them). sbert uses a frozen pretrained
sentence encoder (e.g. multilingual-e5, bge-m3) and is cached on disk because it is slow.
"""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TOKEN_PATTERN = r"(?u)\b\w+\b"  # keep one-letter Arabic words (و، ب، ل …)

# Each representation is paired with the preprocessing it was designed for (E2 varies this).
DEFAULT_PREPROCESS = {
    "bow": "tokens",
    "tfidf_word": "tokens",
    "tfidf_char": "norm",
    "w2v_avg": "tokens",
    "fasttext_avg": "tokens",
    "sbert": "norm",
}
SPARSE = {"bow", "tfidf_word", "tfidf_char"}


def base_name(name: str) -> str:
    return name.split(":", 1)[0]


class EmbeddingAverager(BaseEstimator, TransformerMixin):
    """Train word2vec / fastText on the training texts, represent a passage as the mean word vector."""

    def __init__(self, kind="word2vec", vector_size=100, window=5, min_count=2, epochs=10, seed=13):
        self.kind = kind
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.seed = seed

    def fit(self, X, y=None):
        from gensim.models import FastText, Word2Vec

        sentences = [s.split() for s in X]
        common = dict(
            sentences=sentences, vector_size=self.vector_size, window=self.window,
            min_count=self.min_count, epochs=self.epochs, workers=1, seed=self.seed,
        )
        if self.kind == "fasttext":
            model = FastText(min_n=2, max_n=5, **common)  # char n-grams → handles rich morphology
        else:
            model = Word2Vec(sg=1, **common)
        self.wv_ = model.wv
        return self

    def _vector(self, token):
        try:
            if self.kind == "word2vec" and token not in self.wv_.key_to_index:
                return None
            return self.wv_[token]
        except KeyError:  # fastText with no known n-grams
            return None

    def transform(self, X):
        out = np.zeros((len(X), self.vector_size), dtype=np.float32)
        for i, text in enumerate(X):
            vecs = [v for v in (self._vector(t) for t in text.split()) if v is not None]
            if vecs:
                out[i] = np.mean(vecs, axis=0)
        return out


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    """Frozen pretrained sentence encoder (stateless; embeddings cached on disk)."""

    def __init__(self, model="intfloat/multilingual-e5-base", batch_size=32, cache_dir=None):
        self.model = model
        self.batch_size = batch_size
        self.cache_dir = cache_dir

    def fit(self, X, y=None):
        return self

    def _cache_path(self) -> Path | None:
        if not self.cache_dir:
            return None
        safe = self.model.replace("/", "__")
        return Path(self.cache_dir) / f"emb_{safe}.pkl"

    def transform(self, X):
        prefix = "passage: " if "e5" in self.model else ""
        keys = [hashlib.sha1((prefix + t).encode()).hexdigest() for t in X]
        path = self._cache_path()
        cache = pickle.loads(path.read_bytes()) if path and path.exists() else {}
        missing = [i for i, k in enumerate(keys) if k not in cache]
        if missing:
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(self.model)
            encoder.max_seq_length = 512
            vecs = encoder.encode(
                [prefix + X[i] for i in missing], batch_size=self.batch_size,
                normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True,
            )
            for i, v in zip(missing, vecs, strict=True):
                cache[keys[i]] = v.astype(np.float32)
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(pickle.dumps(cache))
        return np.vstack([cache[k] for k in keys])


def make_representation(name: str, cache_dir=None, **p):
    """name: bow | tfidf_word | tfidf_char | w2v_avg | fasttext_avg | sbert:<hf-model-id>"""
    base = base_name(name)
    if base == "bow":
        return CountVectorizer(
            token_pattern=TOKEN_PATTERN, min_df=p.get("min_df", 2), max_features=p.get("max_features", 50_000)
        )
    if base == "tfidf_word":
        return TfidfVectorizer(
            token_pattern=TOKEN_PATTERN, ngram_range=tuple(p.get("ngram_range", (1, 2))),
            min_df=p.get("min_df", 2), max_features=p.get("max_features", 100_000), sublinear_tf=True,
        )
    if base == "tfidf_char":
        return TfidfVectorizer(
            analyzer="char_wb", ngram_range=tuple(p.get("ngram_range", (2, 5))),
            min_df=p.get("min_df", 2), max_features=p.get("max_features", 200_000), sublinear_tf=True,
        )
    if base in {"w2v_avg", "fasttext_avg"}:
        kind = "word2vec" if base == "w2v_avg" else "fasttext"
        return Pipeline([
            ("embed", EmbeddingAverager(kind=kind, vector_size=p.get("vector_size", 100),
                                        epochs=p.get("epochs", 10), min_count=p.get("min_count", 2))),
            ("scale", StandardScaler()),
        ])
    if base == "sbert":
        model = name.split(":", 1)[1] if ":" in name else "intfloat/multilingual-e5-base"
        return Pipeline([
            ("embed", SentenceEmbedder(model=model, cache_dir=cache_dir)),
            ("scale", StandardScaler()),
        ])
    raise ValueError(f"unknown representation {name!r}")
