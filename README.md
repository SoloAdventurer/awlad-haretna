# Awlad Haretna · أولاد حارتنا

## 🎬 Demo

https://github.com/user-attachments/assets/53420786-881b-4a7c-93e1-47899c80c0fa

*Full-quality 1080p version: [download from the demo release](https://github.com/SoloAdventurer/awlad-haretna/releases/download/demo/awlad_haretna_demo_video.mp4).*

> **Course project framing:** the graded NLP task is **author attribution** of Arabic literary passages (held-out-books evaluation); the chatbot is the application. See [`docs/PROBLEM_DEFINITION.md`](docs/PROBLEM_DEFINITION.md), [`docs/DATASET.md`](docs/DATASET.md) and the requirement matrix [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md).
>
> Quickstart: `import-epub` → `dataset` → `eda` → `experiments` → `open-set` → `train-style` → `python app/app.py`. Unknown-author rejection: see [`docs/OPEN_SET.md`](docs/OPEN_SET.md). No real results exist until you add books.

> *Sit with the masters of the alley.* A retrieval-grounded chatbot that lets you talk with
> AI personas of great Arabic writers (Naguib Mahfouz, Taha Hussein, Tawfiq al-Hakim, …), answering in
> their style and citing passages from their own books.

The name comes from Naguib Mahfouz's novel *Awlad Haretna* (*Children of the Alley*), a book about a
single alley and the generations who lived in it. The project is about the same thing: a conversation
across generations, kept grounded in the texts.

> ⚠️ **Every persona is an AI simulation, not the real author.** Answers are grounded in retrieved
> passages and always show their sources.

## How it works

```
 Hindawi EPUBs / pages ──► clean & normalize Arabic ──► chunk (~300 words) ──► embed ──► per-author index
                                                                                              │
 user question ──► embed ──► top-k passages from THAT author ◄────────────────────────────────┘
                                   │
         persona card (bio, themes, style markers, sourced opinions, death-year cutoff)
                                   │
                    Arabic-capable LLM ──► answer in the author's voice + [١][٢] citations
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,embed,ui]"

# 1. Get text — EASIEST: download EPUBs from hindawi.org in your browser
#    and put them in data/epub/mahfouz/   (data/ is git-ignored)
awlad-haretna import-epub --author mahfouz
#    …or scrape the book URLs listed in configs/personas/mahfouz.yaml (verify selectors first)
awlad-haretna scrape --author mahfouz --max-books 3

# 2. Chunk + index  (use --backend tfidf if you have no GPU / for a quick test)
awlad-haretna build --author mahfouz
awlad-haretna stats

# 3. Point at any OpenAI-compatible LLM (Ollama shown) and chat
export AWLAD_HARETNA_LLM_BASE_URL=http://localhost:11434/v1
export AWLAD_HARETNA_LLM_MODEL=qwen2.5:7b-instruct
awlad-haretna chat --author mahfouz            # --offline to test retrieval without an LLM, --no-rag for ablation

# 4. Web UI
python app/app.py
```

Run the tests: `pytest -q` (no GPU, no model downloads, no corpus needed).

## «من أنا؟» — the guessing game

The second tab of the web UI hides a random author behind a blurred portrait. You have 10 questions and one
guess, and fewer questions score more points (10 down to 1). The persona answers in its style with retrieval
on, but it is told not to name itself, its books or its characters. A redactor (`src/awlad_haretna/game.py`)
masks any giveaways that slip through, using the `game:` lists in each persona card. The lists of all authors
are pooled, so a mask tells you nothing about who is speaking.

- **Easy** — the persona may talk about its life in general terms.
- **Hard** — style only: biography, themes and sourced opinions are removed from the prompt, and places,
  years and biographical giveaways are masked.

While you play, the author classifier (`train-style`) guesses after every answer. The reveal shows when it
worked out the author. Portraits are optional: add `app/assets/portraits/<author_id>.jpg` (only images you
have the right to use). Otherwise a silhouette is shown. The portrait is only sent to the browser at the reveal.

## Repo layout

| Path | What it is |
|---|---|
| `PLAN.md` | 12-week plan: scope, data, architecture, evaluation, timeline, task split, risks |
| `docs/DATA_POLICY.md` | Copyright, scraping and persona rules — **read before collecting data** |
| `configs/config.yaml` | Paths, scraper selectors, chunking, retrieval and LLM settings |
| `configs/personas/` | One YAML persona card per author (+ `_template.yaml`) |
| `src/awlad_haretna/data/` | `epub_import.py`, `hindawi.py` (scraper), `normalize.py`, `chunk.py`, `corpus.py` |
| `src/awlad_haretna/retrieval/` | `embed.py` (multilingual-e5 or TF-IDF), `index.py` (per-author index) |
| `src/awlad_haretna/persona.py` | Persona card → Arabic system prompt + context block |
| `src/awlad_haretna/llm.py` | OpenAI-compatible client (Ollama / vLLM / hosted) + offline `EchoLLM` |
| `src/awlad_haretna/chat.py` | RAG chat engine with history and prompt-only ablation switch |
| `src/awlad_haretna/cli.py` | `awlad-haretna import-epub | scrape | build | stats | chat` |
| `app/app.py` | Gradio UI: author picker, RTL chat, sources panel, simulation banner |
| `eval/` | Style classifier (authorship attribution), retrieval Recall@k/MRR, ablation runner, question sets |
| `tests/` | Unit tests (run in CI) |

## Adding an author
1. `cp configs/personas/_template.yaml configs/personas/<id>.yaml` and fill it in (sourced!).
2. Put EPUBs in `data/epub/<id>/` → `awlad-haretna import-epub --author <id>` → `awlad-haretna build --author <id>`.
