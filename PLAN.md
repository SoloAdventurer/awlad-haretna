> **Superseded framing:** the primary deliverable is the author-attribution study in `docs/REQUIREMENTS.md`; the chatbot below is the demo application.

# Project Plan — Awlad Haretna (أولاد حارتنا)

## 1. Goal
Build an interactive chatbot where a user picks an Arabic writer and converses with a persona that
(a) answers in that writer's **style** and (b) stays **grounded** in their actual works, citing the
passages it drew on. Evaluate both qualities quantitatively.

**Research question:** Does retrieval-augmented generation plus a structured persona card produce
more stylistically faithful *and* more factually grounded author personas than prompting alone,
and does light LoRA fine-tuning on the author's prose add anything on top?

## 2. Scope
| In scope (MVP) | Stretch |
|---|---|
| 3 authors: Naguib Mahfouz, Taha Hussein, Tawfiq al-Hakim | 5–8 authors incl. a satirist (Mahmoud El-Saadany) |
| Modern Standard Arabic answers | Egyptian-dialect mode for dialogue-heavy authors |
| RAG + persona prompting | QLoRA fine-tune on one author's prose |
| CLI + Gradio web UI with sources panel | "Salon mode": two authors debate a question |
| Automatic + small human evaluation | Arabic TTS voice |

### About Adel Emam
Adel Emam is an actor rather than a writer. His famous lines were written by screenwriters (Wahid
Hamed, Lenin El-Ramly, Youssef Maaty and others), and there is no body of his own writing on Hindawi
to ground a persona in. A persona of a real, living public figure also needs more care (consent,
impersonation). Options, decide in Week 1:
- **Mahmoud El-Saadany** — satirical Egyptian writer with a large written corpus; the best way to get
  a comic voice that is still grounded in real texts.
- **A screenwriter persona** (e.g. Wahid Hamed) if you can legally get screenplay texts.
- **A fictional "classic Egyptian comedy" character** that doesn't claim to be any real person.

## 3. Data
| Source | Use | Notes |
|---|---|---|
| **Hindawi (hindawi.org)** | Main corpus: novels, stories, essays | Holds e-rights to all of Mahfouz's works (since 2022) and hosts Taha Hussein, al-Hakim, Youssef Idris, al-Aqqad, al-Mazini… Free to read, but **all rights reserved** → local research use only |
| Wikipedia (ar/en) | Biography and dates for persona cards | CC BY-SA |
| Published interviews (e.g. Ragaa El-Naqqash's book of conversations with Mahfouz) | Opinions in persona cards | Summarize by hand with citations; don't ingest full text |
| OpenITI / Shamela | Optional classical authors (al-Jahiz, al-Mutanabbi) | Check per-text license |

**Collection route:** (1) download EPUBs manually from Hindawi and run `awlad-haretna import-epub` — most
reliable; (2) the scraper (`awlad-haretna scrape`) as a fallback, with selectors in config, robots.txt
check, 2.5 s delay and an HTML cache. Email Hindawi in Week 1 explaining the academic project.

Target per author: 5–10 books (~0.5–2M words). Layout: `data/raw/{author}/{book_id}/book.txt + meta.json`.

## 4. Architecture
1. **Ingestion** — EPUB import or polite scraper; drop non-Arabic boilerplate pages (Arabic-letter ratio).
2. **Preprocessing** — NFKC, remove tatweel, whitespace cleanup. For the *search index only*: strip
   diacritics, unify alef forms, ى→ي. Original text kept for display and prompting.
3. **Chunking** — paragraph-aware, ~300 words, 50-word overlap, chapter metadata kept.
4. **Embeddings** — `intfloat/multilingual-e5-base` (query/passage prefixes). Compare with `BAAI/bge-m3`
   and an Arabic sentence-embedding model; TF-IDF char n-grams as the baseline.
5. **Retrieval** — per-author index, top-k=5, a min-score threshold that tells the persona when
   evidence is weak. Stretch: BM25 + dense hybrid, reranker.
6. **Persona card (YAML)** — bio, themes, concrete style markers, sourced opinions, death-year knowledge
   cutoff with an in-character refusal line.
7. **Generation** — any OpenAI-compatible endpoint. Candidates: Qwen2.5-7B/14B-Instruct, ALLaM-7B,
   Jais, AceGPT, Command R7B Arabic (local via Ollama/vLLM), plus one hosted frontier model as upper bound.
8. **UI** — Gradio: author picker, RTL chat, sources panel with links back to Hindawi, simulation banner.

## 5. Evaluation
| Dimension | Metric | How (script) |
|---|---|---|
| **Style fidelity** | Authorship-attribution rate | Char n-gram SVM trained on real prose; % of generated answers classified as the intended author (`eval/style_classifier.py`). Report classifier accuracy on held-out real text first |
| **Groundedness** | Supported-claim rate, citation precision | LLM-as-judge on (answer, retrieved passages) + manual check of 50 answers |
| **Retrieval** | Recall@5, MRR | ~50 gold question→phrase pairs per author (`eval/retrieval_eval.py`) |
| **Anachronism** | % answers claiming knowledge of post-death events | Adversarial set in `eval/questions.yaml` |
| **Human preference** | 1–5 Likert: style, fluency, faithfulness, "feels like the author" | 10–20 Arabic-speaking raters, blind, randomized order |

**Ablations** (`eval/run_ablation.py`): prompt-only · RAG · RAG + persona card · RAG + persona + LoRA;
also embedding model and chunk size.

## 6. Timeline (12 weeks)
| Week | Milestone |
|---|---|
| 1 | Final author list (incl. Adel Emam decision), read DATA_POLICY, email Hindawi, repo + CI, benchmark 2–3 LLMs on Arabic |
| 2–3 | Collect corpus for 3 authors (EPUB import / scraper), cleaning, corpus stats notebook |
| 4 | Chunking + embeddings + index; build retrieval gold set; Recall@k |
| 5 | Persona cards with sourced opinions; prompt iterations |
| 6 | **MVP: end-to-end CLI chat** |
| 7 | Gradio UI with sources panel |
| 8 | Style classifier, groundedness judge, anachronism set |
| 9 | (Stretch) QLoRA fine-tune on one author; compare |
| 10 | Human evaluation study |
| 11 | Ablations, error analysis, polish |
| 12 | Report, demo video, presentation |

## 7. Task split (adjust to team size)
- **Data lead** — EPUB import/scraper, cleaning, corpus stats, policy compliance
- **Retrieval lead** — embeddings, index, hybrid search, retrieval gold set and eval
- **Generation lead** — persona cards, prompts, LLM integration, LoRA
- **Eval/UI lead** — style classifier, human study, Gradio app

## 8. Risks & mitigations
| Risk | Mitigation |
|---|---|
| Copyright / Hindawi terms | Corpus and fine-tuned weights stay local and git-ignored (CI check); UI shows short excerpts + link; ask Hindawi for permission |
| Persona invents quotes/opinions | Grounding rules + citations + weak-evidence warning + simulation banner; groundedness eval |
| Weak Arabic from small LLMs | Benchmark in Week 1; fall back to a larger/hosted model |
| Scraper breaks | EPUB route is primary; selectors in config; HTML cache |
| GPU limits | 7B quantized via Ollama; QLoRA on Colab / a 16–24 GB GPU; TF-IDF backend for dev |
