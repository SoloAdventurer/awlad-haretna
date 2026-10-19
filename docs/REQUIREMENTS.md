# Requirements compliance matrix

| # | Requirement | Where | Command / status |
|---|---|---|---|
| – | Problem definition, ≥3 objectives, ≥1 RQ | `docs/PROBLEM_DEFINITION.md` | done (5 objectives, 3 RQs) |
| 2 | Dataset ≥5,000 instances; source, attributes, labels, methodology | `docs/DATASET.md`, `nlp/dataset.py` | **needs your books**; CLI warns if <5,000 |
| 3 | EDA ≥4 visualisations | `nlp/eda.py` → `reports/figures/` | `awlad-haretna eda` (6 figures + stats) |
| 4 | ≥4 preprocessing operations | `nlp/preprocess.py` | diacritics, alef/ya/ta-marbuta normalisation, tatweel, punctuation/digits, stop-words, ISRI stemming; ablation E2 |
| 5 | ≥4 representations (≥2 traditional, ≥2 embedding) | `nlp/representations.py` | BoW, TF-IDF word, TF-IDF char; word2vec, fastText, multilingual-e5; E1 |
| 6 | ≥3 models incl. baseline + advanced | `nlp/models.py`, `nlp/finetune.py` | majority, NB, LR, SVM, MLP; fine-tuned CAMeLBERT (needs GPU, untested here) |
| 7 | ≥4 experiments | `nlp/experiments.py` | E1–E6 |
| 8 | ≥4 metrics | `nlp/evaluate.py` | accuracy, macro P/R/F1, weighted F1, bootstrap CI |
| 9 | Comparison table, best model identified | `reports/RESULTS.md` | `awlad-haretna experiments` (★ marks best, chosen on validation) |
| 10 | Error analysis ≥20 failures, categorised | `nlp/error_analysis.py` → `reports/ERROR_ANALYSIS.md` | auto + manual categories |
| D | Running demo | `app/app.py` | `python app/app.py` |
| D | GitHub repo | this repo | |
| D | Final presentation | not yet | build after real results exist |

## Run order
```
awlad-haretna import-epub --author mahfouz      # repeat per author
awlad-haretna dataset --authors mahfouz,taha_hussein,hakim
awlad-haretna eda
awlad-haretna experiments            # add --no-sbert to skip the e5 download
awlad-haretna train-style
python app/app.py
```
Transformer: `python -m awlad_haretna.nlp.finetune ...` then rerun `experiments` to merge.
