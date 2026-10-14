"""Generate answers for each system variant over a question set → answers.jsonl

    python eval/run_ablation.py --authors mahfouz --questions eval/questions.yaml --out runs/answers.jsonl

Systems: prompt_only (no retrieval) · rag (retrieval + persona card).
Add 'rag_lora' by pointing AWLAD_HARETNA_LLM_MODEL at your fine-tuned model and using --tag.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from awlad_haretna.loader import make_engine


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--authors", nargs="+", required=True)
    ap.add_argument("--questions", type=Path, default=Path("eval/questions.yaml"))
    ap.add_argument("--out", type=Path, default=Path("runs/answers.jsonl"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    qs = yaml.safe_load(a.questions.read_text(encoding="utf-8"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a", encoding="utf-8") as f:
        for author in a.authors:
            questions = qs.get("general", []) + qs.get(author, []) + qs.get("anachronism", [])
            for system, use_rag in [("prompt_only", False), ("rag", True)]:
                eng = make_engine(author, use_retrieval=use_rag)
                for q in questions:
                    eng.reset()
                    t = eng.ask(q)
                    f.write(json.dumps({
                        "author": author, "system": system + a.tag, "question": q, "answer": t.assistant,
                        "sources": [h.chunk.id for h in t.hits],
                    }, ensure_ascii=False) + "\n")
                    print(f"[{author}/{system}] {q[:40]}…")


if __name__ == "__main__":
    main()
