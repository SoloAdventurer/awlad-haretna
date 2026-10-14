from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@lru_cache
def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path_for(key: str, *parts: str) -> Path:
    """Resolve a configured path (relative to repo root)."""
    p = ROOT / load_config()["paths"][key]
    return p.joinpath(*parts)
