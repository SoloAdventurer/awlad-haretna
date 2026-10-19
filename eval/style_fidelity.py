"""RQ3 — do persona answers sound like the intended author?  (uses the trained author classifier)

    awlad-haretna train-style                              # once, after building the dataset
    python eval/run_ablation.py --authors mahfouz          # writes runs/answers.jsonl
    python eval/style_fidelity.py --answers runs/answers.jsonl

For every generated answer the classifier gives a probability for each author. We report, per system
(prompt_only vs rag, …) and author: the mean probability of the INTENDED author and the share of answers
whose top-1 author is the intended one. Real held-out passages of that author score ≈ the classifier's
test recall, which is the ceiling to compare against.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from awlad_haretna.config import path_for
from awlad_haretna.nlp.style import StyleDetector


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=None)
    args = ap.parse_args()

    det = StyleDetector.load(args.model or path_for("models", "style_detector.joblib"))
    rows = [json.loads(line) for line in args.answers.read_text(encoding="utf-8").splitlines() if line.strip()]
    stats = defaultdict(lambda: {"p": [], "top1": []})
    for r in rows:
        if r["author"] not in det.classes:
            continue
        proba = det.proba(r["answer"])
        s = stats[(r.get("system", "?"), r["author"])]
        s["p"].append(proba[r["author"]])
        s["top1"].append(max(proba, key=proba.get) == r["author"])
    print(f"{'system':14s} {'author':14s} {'n':>4s} {'mean P(intended)':>17s} {'top-1 match':>12s}")
    for (system, author), s in sorted(stats.items()):
        n = len(s["p"])
        print(f"{system:14s} {author:14s} {n:4d} {sum(s['p']) / n:17.3f} {sum(s['top1']) / n:12.1%}")


if __name__ == "__main__":
    main()
