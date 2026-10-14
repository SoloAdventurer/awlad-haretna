"""Per-author dense index (numpy inner product; swap for FAISS when >100k chunks)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data.chunk import Chunk
from ..data.corpus import load_chunks, save_chunks
from .embed import make_embedder


@dataclass
class Hit:
    chunk: Chunk
    score: float


class AuthorIndex:
    def __init__(self, embedder, chunks: list[Chunk], vectors: np.ndarray):
        self.embedder = embedder
        self.chunks = chunks
        self.vectors = vectors

    @classmethod
    def build(cls, chunks: list[Chunk], retrieval_cfg: dict) -> AuthorIndex:
        emb = make_embedder(retrieval_cfg)
        vectors = emb.encode_passages([c.text for c in chunks])
        return cls(emb, chunks, vectors)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if not self.chunks:
            return []
        q = self.embedder.encode_query(query)
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in top]

    # ---------- persistence ----------
    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        save_chunks(self.chunks, folder / "chunks.jsonl")
        self.embedder.save(folder / "embedder.bin")
        (folder / "info.json").write_text(
            json.dumps({"backend": self.embedder.name, "n": len(self.chunks)}), encoding="utf-8"
        )

    @classmethod
    def load(cls, folder: Path, retrieval_cfg: dict) -> AuthorIndex:
        info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
        cfg = {**retrieval_cfg, "backend": info["backend"]}
        emb = make_embedder(cfg)
        emb.load(folder / "embedder.bin")
        return cls(emb, load_chunks(folder / "chunks.jsonl"), np.load(folder / "vectors.npy"))
