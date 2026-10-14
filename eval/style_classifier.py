"""Style fidelity via authorship attribution.

1. Train a char n-gram linear SVM on held-out chunks of each author's real prose.
2. Score generated answers: what fraction is attributed to the intended author?

    python eval/style_classifier.py train --authors mahfouz taha_hussein hakim
    python eval/style_classifier.py score --answers runs/answers.jsonl
answers.jsonl lines: {"author": "mahfouz", "system": "rag", "answer": "..."}
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from awlad_haretna.config import load_config, path_for
from awlad_haretna.data.corpus import build_chunks
from awlad_haretna.data.normalize import for_index

MODEL = Path("eval/style_clf.pkl")


def train(authors: list[str], seed: int = 13) -> None:
    cfg = load_config()
    X, y = [], []
    for a in authors:
        for c in build_chunks(a, path_for("raw"), {**cfg["chunking"], "target_words": 120}):
            X.append(for_index(c.text))
            y.append(a)
    idx = list(range(len(X)))
    random.Random(seed).shuffle(idx)
    cut = int(0.8 * len(idx))
    tr, te = idx[:cut], idx[cut:]
    clf = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
        LinearSVC(C=0.5),
    )
    clf.fit([X[i] for i in tr], [y[i] for i in tr])
    print(classification_report([y[i] for i in te], clf.predict([X[i] for i in te])))
    MODEL.write_bytes(pickle.dumps(clf))


def score(answers: Path) -> None:
    clf = pickle.loads(MODEL.read_bytes())
    rows = [json.loads(line) for line in answers.read_text(encoding="utf-8").splitlines() if line]
    preds = clf.predict([for_index(r["answer"]) for r in rows])
    hit = defaultdict(list)
    for r, p in zip(rows, preds, strict=True):
        hit[(r.get("system", "?"), r["author"])].append(p == r["author"])
    for (system, author), v in sorted(hit.items()):
        print(f"{system:12s} {author:15s} attribution={sum(v)/len(v):.2%} (n={len(v)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--authors", nargs="+", required=True)
    s = sub.add_parser("score")
    s.add_argument("--answers", type=Path, required=True)
    a = ap.parse_args()
    train(a.authors) if a.cmd == "train" else score(a.answers)
