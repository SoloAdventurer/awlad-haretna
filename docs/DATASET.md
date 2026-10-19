# Dataset card

| | |
|---|---|
| Source | Hindawi Foundation e-books (EPUB), downloaded manually by the project owner from hindawi.org |
| Unit | passage of ≈150 words (non-overlapping, paragraph-aligned), ≥ 60 words |
| Label | author id (e.g. `mahfouz`) |
| Size target | ≥ 5,000 passages (`awlad-haretna dataset` warns if smaller) |
| Language | Modern Standard Arabic (literary) |

## Attributes (`data/processed/dataset.csv`)
`id`, `author` (label), `book_id`, `title`, `chapter`, `text`, `n_words`, `split` (train/val/test).

## Collection methodology
1. Download EPUBs into `data/epub/<author>/`.
2. `awlad-haretna import-epub --author X` extracts text (leaf-block paragraphs, chapter headings) into `data/raw/`.
3. `awlad-haretna dataset --authors a,b,c` cuts passages, drops non-Arabic/short/duplicate ones (Arabic-letter ratio ≥ 0.7), and assigns **whole books** to splits per author (≈60/20/20 by book count; ≥ 3 books per author recommended, 2 → train/test only).
4. Seed fixed in `configs/config.yaml`.

## Why split by book
Passages of one book share character names and plot. A random split lets a model recognise the *book*, inflating scores. Experiment E3 quantifies this.

## Known limitations / biases
- Genre confound: novels vs. essays vs. plays can be mistaken for authorship; prefer comparable genres.
- Few books per author → test set depends on 1–2 books; report CIs.
- Hindawi texts are editorial editions; some modern spelling normalisation by the publisher.
- Class imbalance is possible; metrics are macro-averaged.

## Copyright and distribution
Hindawi books are all-rights-reserved (see `docs/DATA_POLICY.md`). The corpus is for local research only and is **not** committed (`data/` is git-ignored). Reports contain only short (≤ 100-character) excerpts for error analysis.

## Synthetic data
`tests/synth.py` generates a fake corpus for tests only. Its results are never real results.
