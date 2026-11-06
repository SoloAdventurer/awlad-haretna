"""Generate answers for each system variant over a question set → answers.jsonl

    python eval/run_ablation.py --authors mahfouz --questions eval/questions.yaml --out runs/answers.jsonl

Systems: prompt_only (no retrieval) · rag (retrieval + persona card).
Add 'rag_lora' by pointing AWLAD_HARETNA_LLM_MODEL at your fine-tuned model and using --tag.

Resumable: rows already in --out (same author/system/question/model) are skipped, so a run that
hits a free-tier daily limit can simply be restarted later.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml
from openai import RateLimitError

from awlad_haretna.loader import make_engine

# Control: a generic 20th-century Egyptian literary voice with no specific persona. Where the style
# classifier puts these answers shows its bias toward "LLM Arabic"; persona scores are read against it.
CONTROL_PROMPT = "أنت أديب مصري من القرن العشرين. أجب عن السؤال بالعربية الفصحى في فقرة أو فقرتين."


class _ControlEngine:
    def __init__(self, llm):
        self.llm = llm

    def reset(self) -> None:
        pass

    def ask(self, q: str):
        from awlad_haretna.chat import Turn

        msgs = [{"role": "system", "content": CONTROL_PROMPT}, {"role": "user", "content": q}]
        return Turn(q, self.llm.chat(msgs))


def ask_with_retry(eng, q: str, max_wait: float = 300.0, tries: int = 8):
    for attempt in range(tries):
        try:
            eng.reset()
            return eng.ask(q)
        except RateLimitError as e:
            wait = float(e.response.headers.get("retry-after", 0) or 0) or min(max_wait, 10 * 2**attempt)
            if wait > max_wait:  # daily quota, not a per-minute limit — stop and resume later
                raise SystemExit(f"rate limit wants {wait:.0f}s; stopping (re-run to resume)") from e
            print(f"  rate-limited, waiting {wait:.0f}s")
            time.sleep(wait)
    raise SystemExit("still rate-limited after retries; re-run to resume")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--authors", nargs="+", required=True)
    ap.add_argument("--questions", type=Path, default=Path("eval/questions.yaml"))
    ap.add_argument("--out", type=Path, default=Path("runs/answers.jsonl"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--sleep", type=float, default=2.0, help="seconds between calls (free-tier limits)")
    ap.add_argument("--control", action="store_true", help="also answer the general questions with no persona")
    a = ap.parse_args()

    qs = yaml.safe_load(a.questions.read_text(encoding="utf-8"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        for line in a.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["author"], r["system"], r["question"], r.get("model")))

    with open(a.out, "a", encoding="utf-8") as f:
        def write(author, system, model, qtype, q, t):
            f.write(json.dumps({
                "author": author, "system": system, "model": model, "qtype": qtype,
                "question": q, "answer": t.assistant,
                "sources": [h.chunk.id for h in t.hits],
            }, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{author}/{system}] {q[:40]}…")
            time.sleep(a.sleep)

        engines = {(au, s): make_engine(au, use_retrieval=s == "rag") for au in a.authors for s in ("prompt_only", "rag")}
        model = next(iter(engines.values())).llm.model

        # Interleaved order (question-major, then author, then system) so a run cut short by a daily
        # quota still leaves a balanced sample. The cheap no-persona control goes first.
        jobs = []
        if a.control:
            ctl = _ControlEngine(next(iter(engines.values())).llm)
            jobs += [("_control", "no_persona", ctl, "general", q) for q in qs.get("general", [])]
        per_author = {
            au: [(q, "general") for q in qs.get("general", [])] + [(q, "author") for q in qs.get(au, [])]
            + [(q, "anachronism") for q in qs.get("anachronism", [])]
            for au in a.authors
        }
        for i in range(max(map(len, per_author.values()))):
            for au in a.authors:
                if i < len(per_author[au]):
                    q, qtype = per_author[au][i]
                    jobs += [(au, s, engines[(au, s)], qtype, q) for s in ("prompt_only", "rag")]

        for author, system, eng, qtype, q in jobs:
            if (author, system + a.tag, q, model) not in done:
                write(author, system + a.tag, model, qtype, q, ask_with_retry(eng, q))


if __name__ == "__main__":
    main()
