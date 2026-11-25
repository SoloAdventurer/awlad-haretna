"""awlad-haretna CLI

Data       import-epub · scrape · stats
NLP task   dataset · eda · experiments · error-analysis · open-set · train-style   (author attribution)
Chatbot    build · chat                                                    (RAG personas)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import load_config, path_for

# Windows consoles default to cp1252, which can't encode ✓ or Arabic titles
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

app = typer.Typer(add_completion=False, help="Awlad Haretna — chat with Arabic writers.")
console = Console()


@app.command("import-epub")
def import_epub_cmd(author: str = typer.Option(..., help="persona id, e.g. mahfouz")):
    """Import EPUBs from data/epub/{author}/ (downloaded manually from hindawi.org)."""
    from .data.epub_import import import_epub

    files = sorted(path_for("epub", author).glob("*.epub"))
    if not files:
        console.print(f"[red]No EPUBs in {path_for('epub', author)}[/red]")
        raise typer.Exit(1)
    for f in files:
        out = import_epub(f, author, path_for("raw"))
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        console.print(f"✓ {meta['title']} — {meta['n_words']:,} words")


@app.command("import-text")
def import_text_cmd(
    author: str = typer.Option(..., help="author id, e.g. me"),
    folder: Annotated[Path | None, typer.Option(help="folder of .txt files (default: data/text/AUTHOR/)")] = None,
):
    """Import plain-text files (your own writing, notes, articles) as 'books' for an author id."""
    from .data.text_import import import_text

    src = folder or path_for("text", author)
    files = sorted(Path(src).glob("*.txt"))
    if not files:
        console.print(f"[red]No .txt files in {src}[/red]")
        raise typer.Exit(1)
    for f in files:
        out = import_text(f, author, path_for("raw"))
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        console.print(f"✓ {meta['title']} — {meta['n_words']:,} words")
    if len(files) < 2:
        console.print("[yellow]Only one file: split your text into at least 2 files (3+ to be used as a known author).[/yellow]")


@app.command()
def scrape(author: str = typer.Option(...), max_books: int = typer.Option(3)):
    """Scrape books listed in the persona card (hindawi.book_urls / contributor_url)."""
    import yaml

    from .data.hindawi import HindawiScraper

    cfg = load_config()
    card = yaml.safe_load(path_for("personas", f"{author}.yaml").read_text(encoding="utf-8"))
    s = HindawiScraper(cfg["scraper"], path_for("cache"))
    urls = list(card.get("hindawi", {}).get("book_urls") or [])
    if not urls and card.get("hindawi", {}).get("contributor_url"):
        urls = s.book_links(card["hindawi"]["contributor_url"])
    if not urls:
        console.print("[red]Add hindawi.book_urls or contributor_url to the persona card first.[/red]")
        raise typer.Exit(1)
    for url in urls[:max_books]:
        out = s.scrape_book(url, author, path_for("raw"))
        console.print(f"{'✓' if out else '✗'} {url}")


@app.command()
def build(author: str = typer.Option(...), backend: str = typer.Option(None, help="e5 | tfidf")):
    """Chunk raw books and build the retrieval index."""
    from .data.corpus import build_chunks
    from .retrieval.index import AuthorIndex

    cfg = load_config()
    chunks = build_chunks(author, path_for("raw"), cfg["chunking"])
    if not chunks:
        console.print("[red]No raw books found. Run import-epub or scrape first.[/red]")
        raise typer.Exit(1)
    rcfg = {**cfg["retrieval"], **({"backend": backend} if backend else {})}
    AuthorIndex.build(chunks, rcfg).save(path_for("indexes", author))
    console.print(f"✓ indexed {len(chunks):,} chunks for {author} ({rcfg['backend']})")


@app.command()
def stats():
    """Corpus statistics per author."""
    t = Table("author", "books", "words")
    raw = path_for("raw")
    for a in sorted(p for p in raw.glob("*") if p.is_dir()):
        metas = [json.loads(m.read_text(encoding="utf-8")) for m in a.glob("*/meta.json")]
        t.add_row(a.name, str(len(metas)), f"{sum(m['n_words'] for m in metas):,}")
    console.print(t)


def _dataset_path() -> Path:
    return path_for("processed", "dataset.csv")


def _load_dataset():
    import pandas as pd

    p = _dataset_path()
    if not p.exists():
        console.print(f"[red]{p} not found — run `awlad-haretna dataset --authors ...` first.[/red]")
        raise typer.Exit(1)
    return pd.read_csv(p)


@app.command()
def dataset(
    authors: str = typer.Option(..., help="comma-separated author ids with imported books, e.g. mahfouz,taha_hussein,hakim"),
    words: int = typer.Option(None, help="target words per passage (default: config)"),
    max_per_book: int = typer.Option(0, help="cap passages per book (0 = no cap)"),
    unknown: str = typer.Option("", help="comma-separated OTHER authors (imported, never trained on) for the "
                                         "open-set 'unknown author' test → data/processed/unknown.csv"),
):
    """Build the labelled passage dataset with a book-level train/val/test split."""
    from .nlp.dataset import build_dataset, summary

    cfg = load_config()["dataset"]
    df = build_dataset(
        [a.strip() for a in authors.split(",") if a.strip()], path_for("raw"),
        target_words=words or cfg["passage_words"], min_words=cfg["min_words"],
        max_per_book=max_per_book or None, seed=cfg["seed"],
    )
    out = _dataset_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    s = summary(df)
    t = Table("author", "books", "passages", "words", "train", "val", "test")
    for a, v in s["by_author"].items():
        sp = v["per_split"]
        t.add_row(a, str(v["books"]), str(v["passages"]), f"{v['words']:,}",
                  str(sp.get("train", 0)), str(sp.get("val", 0)), str(sp.get("test", 0)))
    console.print(t)
    console.print(f"✓ {s['n_passages']:,} passages → {out}")
    if s["n_passages"] < 5000:
        console.print("[yellow]Requirement 2 asks for ≥ 5,000 instances (unless justified): add books/authors "
                      "or lower --words.[/yellow]")
    if unknown.strip():
        names = [a.strip() for a in unknown.split(",") if a.strip()]
        overlap = set(names) & set(df["author"])
        if overlap:
            console.print(f"[red]{', '.join(sorted(overlap))} is already a known author; --unknown must be other writers.[/red]")
            raise typer.Exit(1)
        udf = build_dataset(
            names, path_for("raw"), target_words=words or cfg["passage_words"], min_words=cfg["min_words"],
            max_per_book=max_per_book or None, seed=cfg["seed"],
        )
        udf["split"] = "unknown"
        uout = path_for("processed", "unknown.csv")
        udf.to_csv(uout, index=False)
        console.print(f"✓ {len(udf):,} passages by unknown authors ({', '.join(names)}) → {uout} (never used for training)")


@app.command()
def eda():
    """Exploratory data analysis: 6 figures + stats.json in reports/figures/."""
    from .nlp.eda import run_eda

    out = path_for("reports", "figures")
    stats = run_eda(_load_dataset(), out)
    console.print(f"✓ figures and stats.json → {out}  (vocabulary {stats['vocabulary_size']:,} types)")


@app.command()
def experiments(
    only: str = typer.Option("", help="comma-separated subset, e.g. e1,e3 (default: all of e1..e6)"),
    sbert: Annotated[
        list[str] | None, typer.Option(help="sentence-encoder(s) to include; default intfloat/multilingual-e5-base")
    ] = None,
    no_sbert: bool = typer.Option(False, help="skip pretrained sentence encoders (no model download)"),
    fast: bool = typer.Option(False, help="smaller grids and feature caps for a quick check"),
):
    """Run experiments E1–E6 → reports/RESULTS.md, ERROR_ANALYSIS.md and reports/results/*.csv."""
    from .nlp.experiments import DEFAULT_SBERT, run_suite

    models = [] if no_sbert else (sbert or [DEFAULT_SBERT])
    info = run_suite(
        _load_dataset(), path_for("reports"), only={s.strip() for s in only.split(",") if s.strip()} or None,
        sbert=models, fast=fast, cache_dir=path_for("cache"),
        log=lambda m: console.print(m, markup=False, highlight=False),
    )
    console.print(f"✓ best configuration (by validation F1): {info['config']}")
    console.print(f"  → {path_for('reports', 'RESULTS.md')}  ·  {path_for('reports', 'ERROR_ANALYSIS.md')}")


@app.command("error-analysis")
def error_analysis_cmd():
    """Re-generate the error analysis from the saved best-model predictions."""
    import pandas as pd

    from .nlp.error_analysis import write_report

    res = path_for("reports", "results")
    if not (res / "best_predictions.csv").exists():
        console.print("[red]Run `awlad-haretna experiments` first.[/red]")
        raise typer.Exit(1)
    val = res / "best_val_predictions.csv"
    errors = write_report(pd.read_csv(res / "best_predictions.csv"), _load_dataset(), path_for("reports"),
                          val_preds=pd.read_csv(val) if val.exists() else None)
    console.print(f"✓ {len(errors)} failure cases → {path_for('reports', 'ERROR_ANALYSIS.md')}")


@app.command("open-set")
def open_set_cmd(
    keep: float = typer.Option(0.95, help="share of known-author validation passages the threshold must still accept"),
    unknown_csv: Annotated[
        Path | None, typer.Option(help="passages by other authors (default: data/processed/unknown.csv if it exists)")
    ] = None,
    representation: str = typer.Option(None, help="default: the best configuration from `experiments`"),
    preprocess: str = typer.Option(None),
    model: str = typer.Option(None),
):
    """Test 'unknown author' rejection: leave-one-author-out, plus real unknown authors if available."""
    import pandas as pd

    from .nlp.experiments import Spec
    from .nlp.openset import default_spec, run_open_set

    df = _load_dataset()
    spec = default_spec(path_for("reports"))
    if representation or preprocess or model:
        spec = Spec("open-set", representation or spec.representation, model or spec.model, preprocess or spec.preprocess)
    ucsv = unknown_csv or path_for("processed", "unknown.csv")
    unknown = pd.read_csv(ucsv) if Path(ucsv).exists() else None
    if unknown is None:
        console.print("[yellow]No unknown-author passages found: only leave-one-author-out will run. For the realistic "
                      "test import 1-2 other writers and run `dataset --authors ... --unknown other1,other2`.[/yellow]")
    info = run_open_set(df, path_for("reports"), unknown=unknown, spec=spec, keep=keep, cache_dir=path_for("cache"),
                        log=lambda m: console.print(m, markup=False, highlight=False))
    console.print(f"✓ {spec.name}: threshold {info['threshold']} keeps {keep:.0%} of known validation passages")
    console.print(f"  → {path_for('reports', 'OPEN_SET.md')}")


@app.command("train-style")
def train_style(
    representation: str = typer.Option(None, help="default: the best configuration from `experiments`"),
    model: str = typer.Option(None, help="lr | svm | nb | mlp"),
    preprocess: str = typer.Option(None),
    keep: float = typer.Option(0.95, help="'unknown author' threshold keeps this share of known validation passages"),
    no_threshold: bool = typer.Option(False, help="train without an 'unknown author' threshold"),
):
    """Train the final author classifier on all passages → models/style_detector.joblib (used by the demo)."""
    from .nlp.openset import default_spec
    from .nlp.style import train_style_detector

    spec = default_spec(path_for("reports"))
    det = train_style_detector(
        _load_dataset(), representation or spec.representation, model or spec.model, cache_dir=path_for("cache"),
        preprocess=preprocess or (spec.preprocess if not (representation or model) else None),
        keep=None if no_threshold else keep,
    )
    out = path_for("models", "style_detector.joblib")
    det.save(out)
    note = f", unknown-author threshold {det.threshold}" if det.threshold is not None else ""
    console.print(f"✓ style detector for {det.classes}{note} → {out}")


@app.command()
def chat(
    author: str = typer.Option(...),
    offline: bool = typer.Option(False, help="no LLM; echo mode for testing retrieval"),
    no_rag: bool = typer.Option(False, help="prompt-only ablation"),
    show_sources: bool = typer.Option(True),
):
    """Interactive terminal chat."""
    from .loader import make_engine

    eng = make_engine(author, offline=offline, use_retrieval=not no_rag)
    console.print(Panel(eng.persona.disclaimer, style="yellow"))
    if eng.index is None and not no_rag:
        console.print("[yellow]No index found — run `awlad-haretna build` first. Continuing without retrieval.[/yellow]")
    console.print(f"[bold]{eng.persona.name_ar}:[/bold] {eng.persona.greeting}\n(اكتب 'خروج' للإنهاء)")
    while True:
        q = console.input("[cyan]أنت: [/cyan]").strip()
        if q in {"خروج", "exit", "quit"}:
            break
        if not q:
            continue
        turn = eng.ask(q)
        console.print(f"[bold]{eng.persona.name_ar}:[/bold] {turn.assistant}\n")
        if show_sources and turn.hits:
            for i, h in enumerate(turn.hits, 1):
                console.print(f"  [dim][{i}] {h.chunk.title} {h.chunk.chapter} ({h.score:.2f})[/dim]")


if __name__ == "__main__":
    app()
