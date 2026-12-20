# Milestone 2: Work Plan for Mazen & Karim

*Awlad Haretna (أولاد حارتنا), Arabic author attribution. Written 23 Nov 2026 against `main` @ `d440615`.*

**Deadline: Saturday 5 December 2026, 12:00 noon.** Mohamed submits. Our internal target is
**Friday 4 December, 20:00**, which leaves a night of buffer.

**What we submit:**

| File | Contents |
|---|---|
| `Milestone2_Report.pdf` | Model development, experiments, comparative analysis, error analysis, contributions, references |
| `Milestone2_Notebook.ipynb` | Full implementation of the models and experiments with evaluation and results. It must run top to bottom. |

---

## 1. Where the project stands (read this first)

Most of the modelling code for this milestone already exists in the repo. **Your job is mainly to
finish the missing pieces, run the experiments and present them properly. You are not starting from scratch.**

| Milestone 2 requirement | Already done | Still missing |
|---|---|---|
| ≥3 models, including a baseline and an advanced one | Majority baseline, Naive Bayes, Logistic Regression, linear SVM, MLP, averaged word2vec/fastText (`src/awlad_haretna/nlp/models.py`, `representations.py`) | **Fine-tuned Arabic BERT** (`nlp/finetune.py`) has only been smoke-tested on 200 passages; **the full run is missing**. The **multilingual-e5** sentence-embedding run was skipped (`--no-sbert`). |
| ≥4 experiments, each with objective, setup, results and discussion | E1–E6 run, numbers in `reports/RESULTS.md` | The written objective, setup and discussion for each experiment |
| Metrics, with a justification | Accuracy, macro P/R/F1, weighted F1, 95% bootstrap CI (`nlp/evaluate.py`) | A paragraph explaining why these metrics fit the task |
| Comparison table, best model, visualisations | Table and ★ best model in `RESULTS.md` | **Charts of the results** (only the EDA figures exist), and a discussion |
| Error analysis of ≥20 failures | 26 test errors, auto-categorised (`reports/ERROR_ANALYSIS.md`) | **Manual** categories, likely cause and suggested fix for at least 20 of them, plus a summary of the patterns |
| Notebook | None | **`Milestone2_Notebook.ipynb`** |
| Report | None | **`Milestone2_Report.pdf`** |

**The task:** given a ~150-word Arabic literary passage, predict its author: Tawfiq al-Hakim, Naguib
Mahfouz or Taha Hussein. Train, validation and test are split by **whole book**, so a model is never
tested on a book it saw in training. Current best: `tfidf_char / raw / lr`, test macro-F1 **0.977**.

The chatbot, the persona chat and the «من أنا؟» game are **not** part of this milestone. You don't need
an LLM or an API key.

---

## 2. Who does what

| | **Mazen**: classical models, experiments, notebook | **Karim**: advanced models, error analysis |
|---|---|---|
| Models | Describe and justify the baseline/classical models: majority, NB, LR, SVM, MLP, word2vec/fastText | Run the **fine-tuned CAMeLBERT** and the **multilingual-e5** embeddings, and describe and justify them |
| Experiments | Write-ups for E1, E2, E5 and E6 | Write-ups for E3 and E4; runs the final results **freeze** run |
| Evaluation | Comparison table and **all result charts** | Metric justification section |
| Error analysis | n/a | Manual analysis of ≥20 failures, patterns, improvements |
| Deliverable | Owns **`Milestone2_Notebook.ipynb`** | Owns the report's **error-analysis** section |
| Report | **Assembles the final PDF** | Reviews the whole PDF before handing it to Mohamed |

Mohamed (project lead) sets up access (§3), answers questions, reviews on 3 December, **submits**,
and is the tie-breaker on any decision.

---

## 3. Before you start (Mohamed does this; done by Tue 24 Nov)

### 3.1 Access to the code

The GitHub repo `SoloAdventurer/awlad-haretna` is **private**. Mohamed adds both of you as
collaborators (Settings → Collaborators). Accept the email invite.

### 3.2 Access to the books: a private Google Drive folder

The books are copyrighted (`docs/DATA_POLICY.md`), so they are **not** in git. Mohamed shares them in a
**private** Drive folder:

```
awlad-haretna-PRIVATE/
  epub.zip        the 36 EPUBs (data/epub/, ~97 MB)
  dataset.csv     the labelled passages with the official train/val/test split (5,552 rows, ~8 MB)
  SHA256.txt      checksums to verify your copy
  README.txt      the usage rules below
```

- Sharing is **Restricted**: only Mazen's and Karim's email addresses, as **Viewer**. Never "anyone with
  the link".
- **Rules:** don't re-share, don't commit, and don't upload anywhere public. That includes public
  Kaggle/HF datasets and public Colab notebooks with outputs that show whole passages. Copying it into
  your **own** Drive for Colab is fine.

**Why `dataset.csv` too?** The milestone requires that *every model is compared on the same test set*.
Rebuilding from the EPUBs should give the same file, but a different library version could change it
slightly. The checksum tells you whether yours matches. If it doesn't, **use the Drive copy**.

### 3.3 Kickoff call (30 min, Tue 24 Nov)

Go through this document, confirm the dates in §6, and agree on a chat channel for questions.

---

## 4. Setup (both of you, Tue 24 – Wed 25 Nov)

**Checkpoint 0 is done when** `pytest -q` prints `43 passed` and your `dataset.csv` checksum matches.

```bash
git clone https://github.com/SoloAdventurer/awlad-haretna.git
cd awlad-haretna
python -m venv .venv
# Windows: .venv\Scripts\activate        macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,embed]"
pytest -q                                   # → 43 passed
```

Put the data in place. **Never** put any of it anywhere outside `data/`, which is git-ignored.

```
unzip epub.zip      → data/epub/hakim/*.epub, data/epub/mahfouz/*.epub, data/epub/taha_hussein/*.epub
```

Then rebuild the pipeline and check it:

```bash
for a in hakim mahfouz taha_hussein manfaluti gibran aqqad rafii mazini haykal ahmad_amin; do
  awlad-haretna import-epub --author $a
done
awlad-haretna dataset --authors hakim,mahfouz,taha_hussein,manfaluti,gibran,aqqad,rafii,mazini,haykal,ahmad_amin --max-per-book 200

# verify (Windows PowerShell: Get-FileHash data\processed\dataset.csv)
sha256sum data/processed/dataset.csv
# expected: fe8070c1f6171ce51f2cc897a3261089300bec68be548607ae98aabf94440a44
```

If the hash differs, copy the Drive `dataset.csv` over `data/processed/dataset.csv` and tell Mohamed.

**Mazen also:** run `awlad-haretna experiments --no-sbert` once (about 20–30 min on CPU), then
`git diff reports/RESULTS.md`. The numbers should be identical to the committed ones. This proves the
pipeline is reproducible. **Don't commit this run** (see the warning in §7).

**Git workflow:** work on your own branch (`m2-mazen`, `m2-karim`) and open a pull request into `main`.
Mohamed merges. Only the freeze run (§5, K4) commits files under `reports/`.

---

## 5. Step-by-step tasks

### Karim: advanced models, then error analysis

**K1. Smoke-test the transformer on Google Colab (Wed 25 Nov).** Use the ready-made notebook
**`notebooks/finetune_colab.ipynb`** in the repo. It needs no GitHub token. You upload two files and it
does the rest.

Mohamed already ran `nlp/finetune.py` once on 23 Nov (200 passages per split, 1 epoch, GTX 1650,
torch 2.6, transformers 5.22). It works end to end: val macro-F1 0.846, test 0.836 on that tiny
sample. The `LOAD REPORT` table of UNEXPECTED/MISSING keys at the start is normal, because the
classification head is new. You still do the quick run to check your Colab setup before the full one.

1. On your computer, in the repo folder, make `src.zip`:
   `python -c "import shutil; shutil.make_archive('src', 'zip', '.', 'src')"`
2. Open `notebooks/finetune_colab.ipynb` in Colab (File → Upload notebook), and set
   Runtime → Change runtime type → **T4 GPU**.
3. Run the cells in order. When asked, upload `src.zip` and `data/processed/dataset.csv`.
4. Section 2 of the notebook is the smoke test (`--limit 200 --epochs 1`, about a minute).

If it crashes on Colab, it's most likely a library-version difference. Fix it on your branch, keep
the fix small, and write down what you changed.

**K2. Full fine-tune (Wed 25 – Thu 26 Nov).** Run sections 3 and 4 of the same notebook:

```python
!python -m awlad_haretna.nlp.finetune --epochs 3 --max-len 320 --out reports/results
```

- This is the official setting: 3 epochs, batch size 16, **max length 320 tokens** (a 150-word Arabic
  passage is roughly 200–300 tokens, so 320 avoids cutting passages short), learning rate 2e-5. About
  10–20 minutes on a T4.
- Section 4 downloads `transformer_results.csv`, `transformer_predictions.csv` and
  `transformer_val_predictions.csv`. **Download them right away**, because the Colab disk is wiped.
  Put them in `reports/results/` on your computer.
- Record for the report: model `CAMeL-Lab/bert-base-arabic-camelbert-msa`, epochs, batch size, max
  length, learning rate, warm-up 10%, class-weighted loss, best epoch chosen on **validation** F1,
  training time, and the GPU used.
- *Optional, only if time allows:* a second run with `--model aubmindlab/bert-base-arabertv02 --out
  reports/results_arabert`. That gives a two-transformer comparison table in the report. The automatic
  merge only picks up `reports/results/`, so keep the second run in its own folder.

**K3. multilingual-e5 sentence embeddings (Thu 26 Nov).** This is already wired into E1 and E6, and it
runs as part of K4. In the meantime, read `nlp/representations.py` (the `sbert` class) so you can
describe it: it embeds each passage with `intfloat/multilingual-e5-base` and puts logistic regression,
an SVM or an MLP on top. Optional: run `awlad-haretna experiments --only e1` once beforehand so the
model download and embedding cache are ready. Don't commit that run.

**K4. The freeze run (Sat 28 Nov). This one run produces the final numbers.** Run it on your own
computer, in the repo, with the three transformer CSVs from K2 in `reports/results/`:

```bash
awlad-haretna experiments          # full E1–E6, WITH e5 (no --no-sbert), merges the transformer
```

On a CPU, e5 adds roughly 20–40 minutes to the usual 20–30, so start it early. If your machine is too
slow, ask Mohamed to run it on his GPU.

This rewrites `reports/RESULTS.md`, `reports/ERROR_ANALYSIS.md`, `reports/results/all_results.csv` and
`best_config.json`. Commit **only those files plus `transformer_results.csv`** to your branch and open
the pull request. The `*predictions*.csv` files and `error_analysis.csv` are git-ignored on purpose
because they contain book text. Put those in the private Drive folder for Mazen. **After this, the
numbers are frozen.** Nobody reruns experiments unless Mohamed agrees.

> The best model is the one with the highest **validation** F1. If the transformer beats 0.970 on
> validation it becomes the new ★ best, and the error analysis switches to its errors automatically.
> That's fine. Never choose a model by its test score.

**K5. Error analysis, ≥20 failures (Sun 29 Nov – Tue 1 Dec).** Open `reports/error_analysis.csv`
(written by K4) and, for **at least 20 rows (aim for all of them)**, fill in:

| column | what to write |
|---|---|
| `manual_category` | One category per row. Start from the list in `ERROR_ANALYSIS.md`: topic/genre confusion, dialogue/colloquial, short or low-information, shared register, narrative description, book-specific, label/text noise. The milestone also lists ambiguous language, unseen vocabulary, contextual misunderstanding and domain terminology. |
| `likely_cause` | One sentence. *Example: "Mostly dialogue between characters; Taha Hussein's long periodic sentences are absent."* |
| `suggested_fix` | One sentence. *Example: "Add dialogue-aware features or train on more of his plays."* |

Then write the report section:

1. A table of 20+ cases: id, true author → predicted, confidence, a ≤100-character excerpt, category,
   cause.
2. Counts per category, with a bar chart (ask Mazen to add it to the notebook).
3. The most frequent patterns. Today Taha Hussein → Mahfouz is the largest group (11 of 26), and
   almost half the errors are near-ties between two authors.
4. Two or three concrete improvements, and what they would cost.
5. How these errors affect the system overall. *Example: the classifier is also the "AI detective" in
   the game and the judge in the style-fidelity evaluation, so a bias toward "Mahfouz" matters there
   too.*
6. Bonus: compare which test passages the transformer gets wrong with those the TF-IDF model gets wrong.

Commit only a text-free copy (`id, y_true, y_pred, manual_category, likely_cause, suggested_fix`) as
`reports/error_analysis_manual.csv`.

**K6. Report sections (by Tue 1 Dec):** the advanced-model descriptions (transformer and e5), E3 and E4
write-ups, the metric justification, the error-analysis section, and references for CAMeLBERT, e5 and
Hindawi.

---

### Mazen: classical models, experiments, notebook, charts, report assembly

**M1. Reproduce (Tue 24 – Wed 25 Nov).** See §4.

**M2. Model descriptions (Wed 25 – Thu 26 Nov).** Read `nlp/models.py`, `nlp/representations.py` and
`nlp/preprocess.py`. For each model, write *what it is, why we chose it, and its hyperparameters*:

| Model | Role | Key settings (check them in the code) |
|---|---|---|
| Majority class | Trivial baseline: the floor | n/a |
| Multinomial Naive Bayes | Classical baseline | α = 0.1 |
| Logistic Regression | Classical, strong linear | C = 10, class_weight = balanced, max_iter = 2000 |
| Linear SVM | Classical, margin-based | C = 1, class_weight = balanced |
| MLP | Neural network | one hidden layer of 256, early stopping |
| word2vec / fastText averaged | Embedding-based | trained on our training passages |
| *(Karim)* multilingual-e5 + LR | Pretrained sentence embeddings | |
| *(Karim)* CAMeLBERT fine-tuned | Transformer | |

Also describe the representations (BoW, TF-IDF word, TF-IDF character n-grams) and the preprocessing
presets (`raw`, `norm`, `tokens`, `no_stopwords`, `stem`, `function_words`).

**M3. Notebook skeleton (Thu 26 – Fri 27 Nov).** Create `notebooks/Milestone2_Notebook.ipynb`. Keep it
**thin**: it imports and calls the package code, so the notebook and the report always show the same
numbers.

```
0. Title, team, contributions, how to run (pip install -e ., where dataset.csv goes)
1. Load data + split summary (passages and books per author per split): no full passages printed
2. Preprocessing presets: one short example sentence before/after
3. Models: one markdown cell per model (from M2) + the build_pipeline/make_classifier calls
4. Experiments E1–E6: for each one a markdown cell (objective, setup), the code, the results table, a discussion cell
   → use nlp.experiments.Suite(df, ...) and call suite.e1_representations() etc.
5. Transformer: the fine-tune code with RUN_FINETUNE = False by default (needs a GPU);
   when False it loads reports/results/transformer_results.csv and shows it
6. Overall comparison table + charts (M4) + best model, chosen on VALIDATION
7. Error analysis: Karim's table and category chart
8. References
```

Add a `FAST = False` switch at the top. `Suite(..., fast=True)` gives a quick smoke run while you
develop. The submitted notebook must be run with `FAST = False`.

**M4. Result charts (Fri 27 – Mon 30 Nov).** Write the plotting code now against the current
`all_results.csv`, then just rerun it after the freeze. Save the figures to `reports/figures/m2_*.png`:

1. **Model comparison:** a horizontal bar chart of test macro-F1 with 95% CI error bars for all E6
   models, including the transformer and e5.
2. **Confusion matrix** of the best model (from `best_predictions.csv`).
3. **E4 length curve:** macro-F1 against passage length (25 / 50 / 100 / full words).
4. **E4 data curve:** macro-F1 against training-set size (10 / 25 / 50 / 100%).
5. **E5:** macro-F1 against C (log scale), and against the character n-gram range.
6. **E2:** a bar chart per preprocessing preset.
7. **Error categories:** a bar chart (from Karim's file).

Author labels are in English, so you don't need Arabic text in the plots. If you add Arabic later,
reuse the reshaping helper in `nlp/eda.py`.

**M5. Experiment write-ups (Sun 29 Nov – Tue 1 Dec), for E1, E2, E5 and E6.** Use the same four
headings for each: **Objective / Setup / Results / Discussion.** Examples of points to make:

- **E1:** character n-grams beat word features, and averaged embeddings come last. Why? Style lives in
  morphology, function words and punctuation, and averaging washes it out.
- **E2:** heavy preprocessing (removing stop-words, stemming) *hurts*, because stop-words carry style.
  Function words alone still reach 0.807.
- **E5:** sensitivity to C and to the n-gram range is small, so the result is robust.
- **E6:** the majority baseline scores 0.218, so every model learns something real. Discuss the
  classical models against the neural ones and the transformer, including training cost.

Note one known limitation in the report: in the `tfidf_word / raw` row, Python's `\w` splits Arabic
words at diacritics. This affects only that word-level row, not the best (character) model.

**M6. Comparative analysis (Tue 1 Dec).** Include one table covering **all** models with all metrics,
name the best model and justify it (validation F1, CI overlap, speed, and simplicity, since it also
runs in the app), and explain the differences between models.

**M7. Final assembly (Wed 2 Dec).**

- In a fresh environment, run **Kernel → Restart & Run All** on the notebook with `FAST = False`. It
  must finish without errors. Save it with outputs.
- Merge all sections into the report (structure in §8) and export `Milestone2_Report.pdf`.
- Karim reruns the notebook on his machine independently. That's the "executable" check.

---

## 6. Timeline

| Date | Mazen | Karim | Checkpoint |
|---|---|---|---|
| Mon 23 Nov | | | Mohamed: Drive folder, GitHub invites, this document sent |
| Tue 24 Nov | Kickoff; setup | Kickoff; setup | **C0:** 43 tests pass, checksum OK |
| Wed 25 Nov | Reproduce RESULTS.md; M2 | K1 smoke test on Colab | |
| Thu 26 Nov | M2 → M3 | K2 full fine-tune | **C1:** transformer test F1 known |
| Fri 27 Nov | M3 notebook skeleton, M4 charts | K3 read e5; prepare freeze | |
| **Sat 28 Nov** | Pull frozen results | **K4 freeze run** | **C2: numbers frozen** |
| Sun 29 – Mon 30 | M4 charts final, M5 write-ups | K5 error analysis | |
| Tue 1 Dec | M6 comparison | K5/K6 write-ups | **C3:** all sections drafted |
| Wed 2 Dec | M7 notebook Run-All, assemble PDF | Independent notebook run | **C4:** full draft |
| Thu 3 Dec | | | **Mohamed reviews** |
| Fri 4 Dec | Fixes, final PDF → Mohamed | Final check | **C5: Mohamed submits by 20:00** |
| Sat 5 Dec 12:00 | | | Hard deadline |

If you'll miss a checkpoint, say so in the chat **the same day**. Don't wait.

---

## 7. Rules and traps

- **`awlad-haretna experiments --only …` overwrites `all_results.csv` with just that subset.** Use it
  only to try things out locally, and never commit its output. The freeze run (K4) is the only full run
  whose results we commit.
- **Pick the model on validation, report it on test.** Never tune or choose anything by looking at test
  scores. That is data leakage, and the milestone explicitly checks for it.
- **Same test set for every model.** Everything reads the `split` column of the same `dataset.csv`.
  Don't re-split.
- **Copyright:** never commit or upload `data/`, `indexes/`, `models/`, `runs/`, `.env`,
  `error_analysis.csv` or `*predictions*.csv`. In the notebook and report, show at most ~100-character
  excerpts, never whole passages.
- **Colab** forgets everything when the session ends. Download the outputs right away.
- Copy the exact config strings (`tfidf_char / raw / lr`) from `RESULTS.md`. Don't retype numbers by
  hand; take them from `all_results.csv`.

---

## 8. Report structure (`Milestone2_Report.pdf`)

| § | Section | Owner | Length |
|---|---|---|---|
| 0 | Title, team, **contributions table** | Mazen | ½ page |
| 1 | Recap: task, dataset, book-level split (from Milestone 1) | Mazen | ½ page |
| 2 | Model development: every model, what it is, rationale, hyperparameters | Mazen (classical), Karim (e5, transformer) | 2–3 pages |
| 3 | Evaluation metrics and why they fit (macro-F1 as primary because of class imbalance in test; bootstrap CI; selection on validation) | Karim | ½ page |
| 4 | Experiments E1–E6: objective, setup, results, discussion for each | Mazen (E1, E2, E5, E6), Karim (E3, E4) | 4–5 pages |
| 5 | Comparative analysis: full table, charts, best model and justification | Mazen | 1–2 pages |
| 6 | Error analysis: ≥20 cases, categories, patterns, improvements, impact | Karim | 2–3 pages |
| 7 | Limitations and next steps (feeding into Milestone 3) | both | ½ page |
| 8 | References: Hindawi, scikit-learn, gensim, CAMeLBERT, multilingual-e5, Hugging Face Transformers | Karim | ½ page |

**Contributions table:** fill it in honestly at the end. The template:

| Member | Contributions |
|---|---|
| Mazen | Pipeline reproduction, classical model descriptions, notebook, result charts, E1/E2/E5/E6 analysis, comparative analysis, report assembly |
| Karim | Transformer fine-tuning, e5 embeddings, freeze run, E3/E4 analysis, metric justification, error analysis |
| Mohamed | Milestone 1 pipeline and experiment code, project lead, review, submission |

---

## 9. Final checklist before submitting

- [ ] Notebook runs with Restart & Run All in a fresh environment and is saved with outputs
- [ ] ≥3 models, with a baseline and at least one advanced model (transformer + e5)
- [ ] ≥4 experiments, each with objective, setup, results and discussion
- [ ] Metrics explained and justified
- [ ] One comparison table covering **all** models, plus charts
- [ ] Best model named and justified, chosen on **validation**
- [ ] ≥20 failure cases with expected vs. predicted output, cause, category, patterns and fixes
- [ ] Contributions table filled in
- [ ] References included
- [ ] No full book passages anywhere in the notebook or the report
- [ ] Files named exactly `Milestone2_Report.pdf` and `Milestone2_Notebook.ipynb`
- [ ] Submitted by **Mohamed**, before Sat 5 Dec 12:00
