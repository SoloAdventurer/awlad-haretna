"""Recall@k and MRR for retrieval.

gold file (jsonl): {"author": "mahfouz", "question": "...", "must_contain": "short phrase from the passage"}
A hit counts if a retrieved chunk contains the phrase (after normalization) — no chunk ids needed,
so the gold set survives re-chunking.

    python eval/retrieval_eval.py --gold eval/retrieval_gold.jsonl --k 5
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from awlad_haretna.config import load_config, path_for
from awlad_haretna.data.normalize import for_index
from awlad_haretna.retrieval.index import AuthorIndex


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    cfg = load_config()
    rows = [json.loads(x) for x in a.gold.read_text(encoding="utf-8").splitlines() if x.strip()]
    indexes: dict[str, AuthorIndex] = {}
    res = defaultdict(lambda: {"recall": 0, "rr": 0.0, "n": 0})
    for r in rows:
        idx = indexes.setdefault(r["author"], AuthorIndex.load(path_for("indexes", r["author"]), cfg["retrieval"]))
        target = for_index(r["must_contain"])
        hits = idx.search(r["question"], a.k)
        rank = next((i for i, h in enumerate(hits, 1) if target in for_index(h.chunk.text)), None)
        s = res[r["author"]]
        s["n"] += 1
        if rank:
            s["recall"] += 1
            s["rr"] += 1 / rank
    for author, s in res.items():
        print(f"{author:15s} Recall@{a.k}={s['recall']/s['n']:.2%}  MRR={s['rr']/s['n']:.3f}  (n={s['n']})")


if __name__ == "__main__":
    main()
