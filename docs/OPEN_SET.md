# "Unknown author" (open-set attribution)

The closed-set experiments (E1–E6) only show the classifier passages by one of the known authors, so it
always has a right answer to pick. A passage by anyone else would still be assigned to one of them.
This adds a reject option and tests it on writers the model has never seen.

**Rule.** Confidence = probability of the top author. If it is below a threshold, answer *unknown*.
The threshold keeps 95% of known-author **validation** passages; it is never tuned on the unknown
passages used for testing.

## Run it
```
awlad-haretna open-set                      # leave-one-author-out, no extra data  → reports/OPEN_SET.md
```
Realistic test with authors the model has never seen:
```
awlad-haretna import-epub --author yusuf_idris        # or: import-text --author me  (your own writing)
awlad-haretna dataset --authors mahfouz,taha_hussein,hakim --max-per-book 200 --unknown yusuf_idris
awlad-haretna open-set
awlad-haretna train-style                   # detector with the threshold → the demo says "unknown"
```
- **Leave-one-author-out:** train on two authors, the third is the unknown writer. Only two authors are
  known, so this is a lower bound on how hard the real task is.
- **Your own writing:** put `.txt` files in `data/text/me/` and run `awlad-haretna import-text --author me`.
  Each file counts as one "book", so use at least 2 files (about 15,000+ words in total gives roughly 100 passages).
  Use it as an *unknown* author (`--unknown me`) to test rejection, or as a 4th known author (add `me` to
  `--authors`; needs 3+ files).

Metrics: known accepted, accuracy if accepted, unknown rejected, open-set macro-F1 (known authors plus an
*unknown* class) and AUROC of the confidence score. Output: `reports/OPEN_SET.md`, `reports/results/open_set*.csv`.
