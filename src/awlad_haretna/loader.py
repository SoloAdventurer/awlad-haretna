"""Convenience: build a ready-to-use ChatEngine for an author id."""
from __future__ import annotations

from .chat import ChatEngine
from .config import load_config, path_for
from .llm import LLM, EchoLLM
from .persona import Persona
from .retrieval.index import AuthorIndex


def make_engine(author: str, *, offline: bool = False, use_retrieval: bool = True) -> ChatEngine:
    cfg = load_config()
    persona = Persona.load(path_for("personas", f"{author}.yaml"))
    idx_dir = path_for("indexes", author)
    index = AuthorIndex.load(idx_dir, cfg["retrieval"]) if (idx_dir / "info.json").exists() else None
    llm = EchoLLM() if offline else LLM(cfg["llm"])
    r = cfg["retrieval"]
    return ChatEngine(
        persona, index, llm,
        top_k=r["top_k"], min_score=r["min_score"],
        history_turns=cfg["llm"]["history_turns"], use_retrieval=use_retrieval,
    )
