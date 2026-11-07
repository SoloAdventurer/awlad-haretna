"""Convenience: build a ready-to-use ChatEngine for an author id."""
from __future__ import annotations

from functools import lru_cache

from .chat import ChatEngine
from .config import load_config, path_for
from .llm import LLM, EchoLLM
from .persona import Persona
from .retrieval.index import AuthorIndex


@lru_cache(maxsize=8)
def load_index(author: str) -> AuthorIndex | None:
    """Indexes are read-only, so every engine (chat tab, game rounds) can share one copy."""
    idx_dir = path_for("indexes", author)
    return AuthorIndex.load(idx_dir, load_config()["retrieval"]) if (idx_dir / "info.json").exists() else None


def make_engine(author: str, *, offline: bool = False, use_retrieval: bool = True, **engine_kw) -> ChatEngine:
    cfg = load_config()
    persona = Persona.load(path_for("personas", f"{author}.yaml"))
    index = load_index(author)
    llm = EchoLLM() if offline else LLM(cfg["llm"])
    r = cfg["retrieval"]
    min_score = r["min_score"]
    if isinstance(min_score, dict):  # per-backend thresholds (scores aren't comparable)
        backend = index.embedder.name if index else r["backend"]
        min_score = min_score.get(backend, 0.0)
    return ChatEngine(
        persona, index, llm,
        top_k=r["top_k"], min_score=min_score,
        history_turns=cfg["llm"]["history_turns"], use_retrieval=use_retrieval, **engine_kw,
    )
