# data/ (git-ignored)

```
data/
  epub/{author}/*.epub          # books you downloaded manually from hindawi.org
  raw/{author}/{book_id}/       # book.txt + meta.json (from import-epub or scrape)
  cache/                        # cached HTML pages from the scraper
  processed/{author}/chunks.jsonl
```

Nothing in this folder may be committed or shared. See `docs/DATA_POLICY.md`.
