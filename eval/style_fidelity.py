"""RQ3 — do persona answers sound like the intended author?  (uses the trained author classifier)

    awlad-haretna train-style                              # once, after building the dataset
    python eval/run_ablation.py --authors mahfouz          # writes runs/answers.jsonl
    python eval/style_fidelity.py --answers runs/answers.jsonl --report reports/results/style_fidelity.md

For every generated answer the classifier gives a probability for each author. We report, per system
(prompt_only vs rag, …) and author: the mean probability of the INTENDED author and the share of answers
whose top-1 author is the intended one. Real held-out passages of that author score ≈ the classifier's
test recall, which is the ceiling to compare against.

Copying confound: a RAG persona can quote retrieved passages verbatim, and the classifier was trained on
those very passages, so quoted text scores as "perfect style". We therefore also measure the copy rate
(share of answer words inside a word 6-gram that occurs in the author's corpus) and re-score each answer
with the copied spans cut out ("own words"). The own-words score is the honest style-imitation number.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from awlad_haretna.config import path_for
from awlad_haretna.data.corpus import load_chunks
from awlad_haretna.data.normalize import for_index
from awlad_haretna.nlp.style import StyleDetector

N = 6  # word n-gram length that counts as copying
WORD = re.compile(r"[\wؐ-ًؚ-ٰٟـ]+")  # \w alone splits words at diacritics
CITATION = re.compile(r"\[[\d٠-٩,،\s]+\]")


def corpus_ngrams(author: str) -> set[tuple[str, ...]]:
    grams: set[tuple[str, ...]] = set()
    for c in load_chunks(path_for("indexes", author, "chunks.jsonl")):
        toks = WORD.findall(for_index(c.text))
        grams.update(zip(*(toks[i:] for i in range(N)), strict=False))
    return grams


def split_copied(text: str, grams: set) -> tuple[float, str]:
    """→ (copy rate, text with copied spans removed)."""
    matches = list(WORD.finditer(text))
    if not matches:
        return 0.0, text
    toks = [for_index(m.group()) for m in matches]
    covered = [False] * len(toks)
    for i in range(len(toks) - N + 1):
        if tuple(toks[i:i + N]) in grams:
            covered[i:i + N] = [True] * N
    out, pos = [], 0
    for m, cov in zip(matches, covered, strict=True):
        if cov:
            out.append(text[pos:m.start()])
            pos = m.end()
    out.append(text[pos:])
    return sum(covered) / len(toks), "".join(out)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return centre - half, centre + half


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=None, help="also write a markdown report here")
    args = ap.parse_args()

    det = StyleDetector.load(args.model or path_for("models", "style_detector.joblib"))
    rows = [json.loads(line) for line in args.answers.read_text(encoding="utf-8").splitlines() if line.strip()]
    control = [r for r in rows if r["author"] == "_control"]
    rows = [r for r in rows if r["author"] in det.classes]
    grams = {a: corpus_ngrams(a) for a in {r["author"] for r in rows}}

    stats = defaultdict(lambda: defaultdict(list))
    confusion = defaultdict(Counter)
    for r in rows:
        text = CITATION.sub("", r["answer"])
        copy, own = split_copied(text, grams[r["author"]])
        p_full, p_own = det.proba(text), det.proba(own)
        top_own = max(p_own, key=p_own.get)
        group = "anachronism" if r.get("qtype") == "anachronism" else "main"
        key = (group, r.get("model", "?"), r.get("system", "?"), r["author"])
        s = stats[key]
        s["words"].append(len(WORD.findall(text)))
        s["copy"].append(copy)
        s["p_full"].append(p_full[r["author"]])
        s["top_full"].append(max(p_full, key=p_full.get) == r["author"])
        s["p_own"].append(p_own[r["author"]])
        s["top_own"].append(top_own == r["author"])
        if group == "main":
            confusion[(r.get("model", "?"), r.get("system", "?"), r["author"])][top_own] += 1

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    by_model = defaultdict(lambda: (Counter(), defaultdict(list)))  # control: model → (top-1 counts, probs)
    for r in control:
        p = det.proba(CITATION.sub("", r["answer"]))
        top, probs = by_model[r.get("model", "?")]
        top[max(p, key=p.get)] += 1
        for k, v in p.items():
            probs[k].append(v)

    # Headline: own-words top-1 with a 95% Wilson interval, and the gain over the no-persona control
    # (the share of generic answers the classifier already gives to that author).
    lines = ["Own-words top-1 match (main questions), 95% Wilson interval, gain over no-persona control:", "",
             "| model | system | author | n | top-1 own words (95% CI) | control | gain |", "|---|---|---|---|---|---|---|"]
    for key in sorted(k for k in stats if k[0] == "main"):
        _, model, system, author = key
        hits, n = sum(stats[key]["top_own"]), len(stats[key]["top_own"])
        lo, hi = wilson(hits, n)
        top = by_model[model][0] if model in by_model else None
        base = top[author] / sum(top.values()) if top else float("nan")
        lines.append(f"| {model} | {system} | {author} | {n} | {hits / n:.0%} ({lo:.0%}–{hi:.0%}) | "
                     f"{base:.0%} | {hits / n - base:+.0%} |")
    lines += ["", "Detail:", ""]
    head = ("| group | model | system | author | n | words | copied | P(intended) | top-1 | "
            "P(intended) own words | top-1 own words |")
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    for key in sorted(stats):
        s = stats[key]
        lines.append("| " + " | ".join(key) + f" | {len(s['copy'])} | {mean(s['words']):.0f} | "
                     f"{mean(s['copy']):.0%} | {mean(s['p_full']):.2f} | {mean(s['top_full']):.0%} | "
                     f"{mean(s['p_own']):.2f} | {mean(s['top_own']):.0%} |")
    lines += ["", "Own-words top-1 prediction counts (main questions):", "",
              "| model | system | intended | " + " | ".join(det.classes) + " |",
              "|---|---|---|" + "---|" * len(det.classes)]
    for (model, system, author), c in sorted(confusion.items()):
        lines.append(f"| {model} | {system} | {author} | " + " | ".join(str(c[k]) for k in det.classes) + " |")
    if control:
        lines +=["", "Control — no persona (generic Egyptian-writer prompt): top-1 counts and mean P per author:", "",
                  "| model | n | " + " | ".join(det.classes) + " |", "|---|---|" + "---|" * len(det.classes)]
        for model, (top, probs) in sorted(by_model.items()):
            lines.append(f"| {model} | {sum(top.values())} | "
                         + " | ".join(f"{top[k]} ({mean(probs[k]):.2f})" for k in det.classes) + " |")
    table = "\n".join(lines)
    print(table)
    if args.report:
        args.report.write_text(table + "\n", encoding="utf-8")
        print(f"\n→ {args.report}")


if __name__ == "__main__":
    main()
