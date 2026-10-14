# Data & Persona Policy

## Copyright
- Most works on Hindawi are free to **read**, but Hindawi marks them "all rights reserved".
  Naguib Mahfouz's works are there under a digital-rights agreement with his heirs.
- Therefore:
  1. The scraped corpus lives in `data/` only, which is **git-ignored**. Never push it, share it, or
     upload it to a public Hugging Face dataset.
  2. Fine-tuned weights trained on this corpus stay private too.
  3. The UI may show **short** retrieved excerpts with title + link to the Hindawi page — never whole
     chapters.
  4. Email Hindawi (contact form on hindawi.org) describing the academic, non-commercial project and
     ask for permission. Keep the reply in `docs/permissions/`.
- Prefer authors whose works are in the public domain in Egypt (death + 50 years), e.g.
  Mustafa Lutfi al-Manfaluti, Ahmed Shawqi, Hafez Ibrahim, Gibran Khalil Gibran, Mayy Ziyadah,
  Abbas al-Aqqad, Ibrahim al-Mazini, Taha Hussein (d. 1973). Verify each one.

## Scraping etiquette
- Respect `robots.txt` (checked automatically by the scraper).
- ≥ 2 seconds between requests, one connection at a time, identifiable User-Agent with a contact email.
- Cache every page; never re-download what you already have.

## Personas
- Every response surface shows: "This is an AI simulation of {author}, not the author."
- Personas know nothing after the author's death and say so in character.
- No personas of **living** people without their consent.
- Personas must not be used to put political/religious statements in a real author's mouth that
  aren't supported by retrieved text; the system prompt enforces "say you're unsure" when retrieval
  is weak.
