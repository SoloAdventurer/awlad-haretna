# Style fidelity of the personas (RQ3)

*Do persona answers sound like the intended author?* We let each persona answer the same questions,
then ask the author-attribution classifier (the best model from [RESULTS.md](RESULTS.md),
`tfidf_char / lr`, retrained on all passages) who wrote each answer.

Full tables: [`results/style_fidelity.md`](results/style_fidelity.md) · reproduce with the commands at the end.

## Setup

- **Questions** ([`eval/questions.yaml`](../eval/questions.yaml)): 15 shared + 5 author-specific per persona
  (scored), plus 4 anachronism questions (behaviour check only).
- **Systems**: `prompt_only` (persona card, no retrieval) and `rag` (persona card + top-5 passages).
- **LLMs** (Groq free tier): `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`, one sample per question,
  temperature 0.7. 20 scored answers per cell, 318 answers in total.
- **Copy control**: a RAG persona can quote retrieved passages, and the classifier was trained on those
  passages, so quotes would score as perfect style. Every answer word inside a word 6-gram that occurs in
  the author's corpus counts as copied; we re-score each answer with the copied spans cut out
  (**own words**). All numbers below are own-words numbers.
- **No-persona control**: the 15 shared questions answered under a generic prompt ("you are a
  20th-century Egyptian writer"). The share of these that the classifier gives to an author is that
  author's *baseline*: what plain LLM Arabic already scores. A persona's **gain** is its top-1 rate minus the
  baseline.
- **Ceiling**: real held-out passages are attributed correctly ≈ 98% of the time, and still 97% when cut to
  100 words (E4), so the shorter length of answers (75–125 words) does not explain the gaps below.

## Results

Top-1 = share of answers whose most likely author is the intended one (own words, 95% Wilson interval in
brackets; n = 20 per cell).

| LLM | system | Hakim | Mahfouz | Taha Hussein |
|---|---|---|---|---|
| gpt-oss-120b | no persona (baseline) | 20% | 80% | 0% |
| gpt-oss-120b | prompt only | 85% (64–95) | 65% (43–82) | 40% (22–61) |
| gpt-oss-120b | **RAG** | **90%** (70–97) | 50% (30–70) | 65% (43–82) |
| qwen3.8-27b | no persona (baseline) | 40% | 60% | 0% |
| qwen3.8-27b | prompt only | 60% (39–78) | 70% (48–85) | 30% (15–52) |
| qwen3.8-27b | **RAG** | 80% (58–92) | 65% (43–82) | **90%** (70–97) |
| real passages | — | ≈ 98% | ≈ 98% | ≈ 98% |

Verbatim copying is low: 2–12% of answer words (highest for Qwen + RAG on Taha Hussein), and removing it
changes top-1 by at most 5 points.

## Findings

1. **Retrieval improves style, not just facts.** With RAG, Taha Hussein goes from 40% → 65% (gpt-oss) and
   30% → 90% (Qwen); Hakim gains 5–20 points. This is not quotation: the own-words scores are almost
   identical to the full-answer scores. Reading the author's passages pulls the LLM toward his vocabulary
   and rhythm. Taha Hussein, whose style is the most distinctive and whose baseline is 0%, benefits most.
2. **Generic LLM Arabic already looks like Mahfouz to the classifier.** With no persona at all, 80%
   (gpt-oss) and 60% (Qwen) of answers are attributed to Mahfouz, and none to Taha Hussein. Against that
   baseline the Mahfouz persona shows **no measurable gain**: −30 to +10 points. Either the persona
   adds no Mahfouz-specific style, or the classifier's "Mahfouz" region is where plain modern narrative
   prose falls. This method cannot tell those two explanations apart. Either way, Mahfouz is the persona
   we can least show to be in character, and raw top-1 rates overstate it.
3. **Errors flow toward Hakim.** When a Mahfouz or Taha Hussein persona is misattributed, it is
   most often to Hakim (e.g. gpt-oss Mahfouz + RAG: 9 of 20 answers → Hakim). The personas' first-person,
   reflective register is closer to Hakim's essays than to Mahfouz's narration.
4. **Best configuration: Qwen + RAG** (Hakim 80%, Mahfouz 65%, Taha Hussein 90%). gpt-oss + RAG is
   strongest on Hakim (90%) but weaker on Taha Hussein (65%). With n = 20 the intervals overlap, so the
   model difference is suggestive, not significant.
5. **Anachronism behaviour is correct.** 48/48 anachronism answers decline (e.g. the 2022 World Cup:
   "I left this world in 1987 …"); none claims post-death knowledge.

## Limitations

- 20 answers per cell, one sample per question: differences under ~20 points are within noise.
- One classifier (char n-grams) is the judge. It measures surface style (orthography, function words,
  morphology), not voice or ideas, and it can only choose among these three authors.
- The baseline depends on the control prompt. A different generic prompt would shift it.
- The persona card's anachronism sentence is reused almost verbatim and states the death year. That is fine
  for the chatbot, but it gives the author away in a guessing game.

## Reproduce

```bash
awlad-haretna train-style
AWLAD_HARETNA_LLM_MODEL=openai/gpt-oss-120b python eval/run_ablation.py --authors hakim mahfouz taha_hussein --control
AWLAD_HARETNA_LLM_MODEL=qwen/qwen3.8-27b    python eval/run_ablation.py --authors hakim mahfouz taha_hussein --control
python eval/style_fidelity.py --answers runs/answers.jsonl --report reports/results/style_fidelity.md
```

`run_ablation.py` is resumable; on Groq's free tier (200k tokens/day per model) each model needs about
1.5 days of quota for the full set.
