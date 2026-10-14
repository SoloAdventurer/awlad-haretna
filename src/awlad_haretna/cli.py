"""awlad_haretna CLI: import-epub | scrape | build | chat | stats"""
from __future__ import annotations

import json

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import load_config, path_for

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
