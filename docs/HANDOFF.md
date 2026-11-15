# Awlad Haretna (أولاد حارتنا) — Project Handoff

*State of the project as of 15 November 2026 (commit `c1ed301`, branch `main`).*

## 1. What this project is

Awlad Haretna is a university NLP project with two parts:

1. **The graded NLP task: author attribution.** Given an Arabic literary passage, predict which writer
   wrote it. Evaluation uses whole held-out books, so the model is never tested on a book it saw in
   training. The authors are **Tawfiq al-Hakim, Naguib Mahfouz and Taha Hussein**.
2. **The application: a chatbot of AI personas of these writers.** It uses retrieval-augmented
   generation (RAG). Each persona answers in its author's style, grounded in passages retrieved from
   that author's own books, and cites them. On top of this there is **«من أنا؟» (Guess who)**, a game
   where you chat with a hidden author behind a blurred portrait and then guess who it was.

Every persona is labelled as an AI simulation. Personas know nothing after the author's death year.

## 2. Current status at a glance

| Area | Status |
|---|---|
| Corpus | 36 books (Hakim 13, Mahfouz 10, Taha Hussein 13), imported from Hindawi EPUBs |
| Attribution model | Done. Best: character TF-IDF + logistic regression, **test macro-F1 0.977** on held-out books |
| Retrieval (RAG) | Done. multilingual-e5-base embeddings, per-author index |
| Persona chat | Done. Works with any OpenAI-compatible LLM (we use Groq's free tier) |
| Style-fidelity evaluation | Done. 318 generated answers, 2 LLMs, with copy and no-persona controls |
| Guess-who game («من أنا؟») | Done. Easy/hard modes, name redaction, AI-detective comparison |
| Web UI | Done. Gradio, RTL, light/dark, phone-friendly. **Runs locally only; not hosted** |
| Tests | 43 tests, all passing (`pytest -q`, no GPU, model or corpus needed) |

## 3. Setup

### 3.1 Requirements

- **Python 3.10+** (developed on 3.13, Windows 11).
- **Git.**
- **Optional: an NVIDIA GPU.** Embedding the corpus takes a few minutes per author on a 4 GB GTX 1650.
  CPU also works, just slower.
- **A free LLM API key.** We use Groq (console.groq.com). Any OpenAI-compatible endpoint works:
  OpenRouter, Gemini or a local Ollama.

### 3.2 Install

```bash
git clone <repo-url> awlad-haretna
cd awlad-haretna
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate

# GPU (optional; CUDA build of PyTorch, adjust cu124 to your driver):
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install -e ".[dev,embed,ui]"
pytest -q          # should print: 43 passed
```

### 3.3 Get the books (not in git)

The corpus is **copyrighted** and git-ignored (see `docs/DATA_POLICY.md`). **Never commit it, upload it,
or put it on a public host.** Each person downloads the EPUBs themselves from hindawi.org in a browser,
or receives them privately from the team. The list of books is in the appendix.

Put them here, one folder per author (the file names don't matter):

```
data/epub/hakim/*.epub
data/epub/mahfouz/*.epub
data/epub/taha_hussein/*.epub
```

### 3.4 Build everything

Run these from the repo root. Each step writes files that the next one reads.

```bash
# 1. EPUB → cleaned text (data/raw/)
awlad-haretna import-epub --author hakim
awlad-haretna import-epub --author mahfouz
awlad-haretna import-epub --author taha_hussein

# 2. Retrieval indexes for the chatbot (indexes/; ~5 min/author on a small GPU)
awlad-haretna build --author hakim          # add --backend tfidf for a quick CPU-only test
awlad-haretna build --author mahfouz
awlad-haretna build --author taha_hussein
awlad-haretna stats

# 3. The attribution task (graded part)
awlad-haretna dataset          # labelled passages, book-level train/val/test split
awlad-haretna eda              # 6 figures → reports/figures/
awlad-haretna experiments      # E1–E6 → reports/RESULTS.md, ERROR_ANALYSIS.md
awlad-haretna train-style      # final classifier → models/style_detector.joblib
```

### 3.5 Configure the LLM

Copy `.env.example` to `.env` (git-ignored) and fill in your own key:

```
AWLAD_HARETNA_LLM_BASE_URL=https://api.groq.com/openai/v1
AWLAD_HARETNA_LLM_API_KEY=<your key>
AWLAD_HARETNA_LLM_MODEL=qwen/qwen3.8-27b
```

> **Use `qwen/qwen3.8-27b`.** It scored best in our style evaluation. `openai/gpt-oss-120b` also
> works. Groq retires models without notice, so check the current list in the Groq console.
> `llama-3.3-70b-versatile` is already gone.

**Free-tier limits:** 200k tokens per day per model, about 100 persona answers.

### 3.6 Run

```bash
python app/app.py              # web UI at http://127.0.0.1:7860 (Chat tab + «من أنا؟» tab)
python app/app.py --offline    # UI without an LLM (echo answers) — for UI work
awlad-haretna chat --author mahfouz      # terminal chat; --offline, --no-rag also available
```

## 4. Repository map

| Path | What it is |
|---|---|
| `src/awlad_haretna/data/` | EPUB import, Hindawi scraper, Arabic normalisation, chunking |
| `src/awlad_haretna/retrieval/` | e5 / TF-IDF embedders, per-author index (cached, shared) |
| `src/awlad_haretna/nlp/` | Attribution pipeline: dataset, representations, models, experiments E1–E6, error analysis, `StyleDetector` |
| `src/awlad_haretna/persona.py` | Persona card → system prompt (`cutoff=`, `style_only=` options) |
| `src/awlad_haretna/chat.py` | RAG chat engine (`extra_system`, `prompt_options` hooks) |
| `src/awlad_haretna/game.py` | Game logic: rules prompt, redactor, scoring, rounds, detective |
| `src/awlad_haretna/llm.py` | OpenAI-compatible client, reads `.env`; `EchoLLM` for offline mode |
| `app/app.py`, `app/game_tab.py`, `app/ui.py` | Gradio UI: chat tab, game tab, shared theme/CSS/HTML |
| `configs/config.yaml` | Paths, chunking, retrieval, LLM settings |
| `configs/personas/*.yaml` | Persona cards: bio, themes, style markers, sourced opinions, death-year reply, `game:` giveaway lists |
| `eval/` | `run_ablation.py` (generate persona answers), `style_fidelity.py` (score them), question set |
| `reports/` | `RESULTS.md`, `ERROR_ANALYSIS.md`, `STYLE_FIDELITY.md`, figures, result tables |
| `docs/` | Problem definition, dataset, data policy, requirements, milestone 1 |
| `tests/` | 43 unit/smoke tests |

**Git-ignored, never commit:** `data/`, `indexes/`, `models/`, `runs/`, `.env`, and the CSVs in `reports/`
that contain passage text.

## 5. Results so far

### 5.1 Author attribution (the graded task) — `reports/RESULTS.md`

Dataset: 5,552 passages of ~150 words. Train, validation and test are split by **whole book**
(3,033 / 1,331 / 1,188 passages).

| Finding | Number |
|---|---|
| Best model (chosen on validation): `tfidf_char / raw / lr` | test macro-F1 **0.977** (95% CI 0.968–0.985) |
| Weakest representation: averaged fastText vectors | F1 0.836 |
| Function words only (pure style, no content) | F1 0.807 |
| Leakage check: random split vs held-out books | 0.986 vs 0.980 (+0.005 inflation) |
| Passage length: first 25 words only | F1 0.882 (vs 0.980 full) |
| Most common confusion | Taha Hussein → Mahfouz (11 of 26 test errors) |

### 5.2 Persona style fidelity — `reports/STYLE_FIDELITY.md`

Do the personas sound like their author? The attribution classifier judges 20 answers per cell.
Text copied verbatim from the books is removed before scoring.

| Top-1 attribution | Hakim | Mahfouz | Taha Hussein |
|---|---|---|---|
| Qwen, no persona (baseline) | 40% | 60% | 0% |
| Qwen, persona, no RAG | 60% | 70% | 30% |
| **Qwen, persona + RAG** | **80%** | **65%** | **90%** |
| Real passages (ceiling) | ≈98% | ≈98% | ≈98% |

Key takeaways:

- **RAG improves style, not just facts.** Taha Hussein goes from 30% to 90%, and it isn't copying:
  only 2–12% of words are verbatim.
- **Generic LLM Arabic already looks like "Mahfouz" to the classifier.** The Mahfouz persona shows no
  measurable gain over the baseline.
- **Every anachronism question was declined correctly (48/48).**

## 6. The «من أنا؟» game — how it works

- Each round picks a random author (never the same twice in a row). You get **10 questions and one
  guess**. A correct guess scores 10 points after one question, down to 1 after ten.
- The persona keeps RAG on but is told not to reveal its name, books, characters or dates. A
  **redactor** masks any that slip through, using the `game:` lists in each persona card. It handles
  diacritics, prefixes such as «و» and «لل», and only masks titles when they are quoted. The lists of
  all three authors are pooled, so a mask gives no clue about who is speaking.
- **Easy:** the persona may talk about its life in general terms. **Hard:** style only. Biography,
  themes and opinions are removed from the prompt, and places and years are masked.
- **The AI detective:** the attribution classifier guesses after every answer. The reveal shows when it
  worked out the author.
- **Portraits:** optional. Add `app/assets/portraits/<author_id>.jpg` (only images you have rights to);
  otherwise a silhouette is shown.

## 7. Known issues and decisions

| Issue | Details / suggestion |
|---|---|
| Retrieval "weak evidence" threshold doesn't work | e5 scores for off-topic questions (0.78–0.83) overlap on-topic ones (0.81–0.86), so the 0.78 cutoff in `config.yaml` never fires. Needs a relative score or a reranker, not a different number. |
| `tfidf_word / raw` row in RESULTS.md | Python's `\w` splits Arabic words at diacritics, and the `raw` preset keeps diacritics. Only this word-level row is affected; the best (character) model is not. Fixing it changes reported numbers. |
| Mahfouz is hard to identify by style | See 5.2. It makes the game harder for him; consider weighting points by author. |
| Taha Hussein is easy in hard mode | His style is distinctive and RAG passages sometimes come through almost verbatim. |
| Not hosted | Hosting the app would mean uploading the indexes, which contain the full book text. That's ruled out by the data policy. A Gradio share tunnel was tried; Windows Defender blocks its `frpc` binary on this machine. Run locally. |
| Groq quotas | 200k tokens/day per model. `run_ablation.py` is resumable: re-run the same command the next day. |
| Gradio quirk | `autofocus=True` on a Textbox froze the page in Gradio 6.31, so don't add it back. |
| Corpus imbalance | Taha Hussein has ~897k words vs ~230k for each of the others. This matters for retrieval, not for the balanced classification passages. |

## 8. Suggested next steps

1. **Fix the retrieval threshold.** Score relative to each author's score distribution, or add a
   cross-encoder reranker, then re-check with off-topic questions.
2. **Add more authors.** Public-domain options on Hindawi include al-Manfaluti, al-Aqqad, Yahya Haqqi
   and May Ziadeh. This makes both the attribution task and the game more interesting (3 authors =
   33% chance). Steps: copy `configs/personas/_template.yaml`, fill it in with sources, then run
   import → build → dataset → experiments.
3. **Run more style-fidelity samples.** 20 per cell gives wide confidence intervals.
4. **Game polish.** Weight points by author difficulty, add a per-session leaderboard, add voice
   (Groq lists an Arabic TTS model and Whisper for speech-to-text). Use a generic voice, not a clone of
   the real author.
5. **Ask Hindawi for permission** (`docs/DATA_POLICY.md`) before any public demo.

## 9. Rules to keep

- Never commit or upload `data/`, `indexes/`, `models/`, `runs/` or `.env`.
- The UI only shows **short** excerpts with title and source link, never whole chapters.
- Every response surface shows that the persona is an AI simulation.
- Personas say they don't know anything after the author's death.
- No personas of living people.
- Every opinion in a persona card needs a source.

## Appendix — Books in the corpus (from hindawi.org)

**Tawfiq al-Hakim (13)**

قلت ذات يوم · يقظة الفكر · مصير صرصار · الصفقة · حديث مع الكوكب · شمس النهار ·
تحت المصباح الأخضر · عودة الوعي · حماري ومؤتمر الصلح · الدنيا رواية هزلية · الحمير · الحب العذري ·
الأيدي الناعمة

**Naguib Mahfouz (10)**

قلب الليل · رحلة ابن فطومة · أحلام فترة النقاهة · أحلام فترة النقاهة: الأحلام
الأخيرة · شهر العسل · الحب فوق هضبة الهرم · صدى النسيان · أمام العرش · مصر القديمة · التنظيم السري

**Taha Hussein (13)**

مع أبي العلاء في سجنه · تجديد ذكرى أبي العلاء · صوت أبي العلاء · صحف مختارة من
الشعر التمثيلي عند اليونان · مستقبل الثقافة في مصر · لحظات · تقليد وتجديد · صوت باريس · حديث الأربعاء ·
بين بين · على هامش السيرة · من هناك · أوديب وثيسيوس
