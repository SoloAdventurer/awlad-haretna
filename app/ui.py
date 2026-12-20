"""Look & feel shared by both tabs: Gradio theme, fonts, CSS, and small HTML building blocks.

Design: an old Cairo literary salon — warm paper and ink, Amiri (naskh) for the writers' words,
IBM Plex Sans Arabic for the interface, brass and teal accents. Fully RTL, with a dark mode.
"""
from __future__ import annotations

from html import escape

import gradio as gr

from awlad_haretna.persona import AR_NUM

# one colour per author, used in meters and the detective timeline
AUTHOR_COLORS = {
    "hakim": "#b07d2b", "mahfouz": "#1f6f66", "taha_hussein": "#a3483a", "manfaluti": "#7b4b94",
    "gibran": "#3a6ea5", "aqqad": "#4d5a66", "rafii": "#6b8e23", "mazini": "#d0782f", "haykal": "#b5507a",
    "ahmad_amin": "#5b4636",
}

_TEAL = gr.themes.Color(
    c50="#eef6f5", c100="#d5e9e6", c200="#acd3cd", c300="#7fb8b0", c400="#4f9a90", c500="#2f7d73",
    c600="#1f6f66", c700="#1b5a53", c800="#174843", c900="#123a36", c950="#0b2523", name="teal_ink",
)

THEME = gr.themes.Base(
    primary_hue=_TEAL,
    neutral_hue="stone",
    radius_size="lg",
    font=[gr.themes.GoogleFont("IBM Plex Sans Arabic"), "system-ui", "sans-serif"],
).set(
    body_background_fill="#f4ede1",
    body_background_fill_dark="#14110e",
    body_text_color="#2a211a",
    body_text_color_dark="#f1e8da",
    block_background_fill="#fbf7f0",
    block_background_fill_dark="#1e1915",
    block_border_color="#e4d8c5",
    block_border_color_dark="#3a3129",
    block_label_text_color="#7a6a58",
    block_label_text_color_dark="#a8977f",
    input_background_fill="#fffdf9",
    input_background_fill_dark="#262019",
    button_primary_background_fill="#1f6f66",
    button_primary_background_fill_hover="#174843",
    button_primary_background_fill_dark="#2f7d73",
    button_primary_background_fill_hover_dark="#4f9a90",
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#efe5d4",
    button_secondary_background_fill_dark="#2c251e",
    button_secondary_text_color="#2a211a",
    button_secondary_text_color_dark="#f1e8da",
)

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&display=swap" rel="stylesheet">
<meta name="theme-color" content="#1f6f66">
"""

CSS = """
:root {
  --paper: #f4ede1; --surface: #fbf7f0; --ink: #2a211a; --muted: #7a6a58; --line: #e4d8c5;
  --accent: #1f6f66; --accent-soft: #d5e9e6; --brass: #b07d2b; --good: #2e7d4f; --bad: #a3483a;
  --bubble-user: #1f6f66; --bubble-user-ink: #ffffff; --shadow: 0 1px 2px rgba(42,33,26,.06), 0 8px 24px rgba(42,33,26,.07);
  --naskh: "Amiri", "Noto Naskh Arabic", serif;
}
.dark {
  --paper: #14110e; --surface: #1e1915; --ink: #f1e8da; --muted: #a8977f; --line: #3a3129;
  --accent: #5fb3a6; --accent-soft: #1b3a36; --brass: #d9a54c; --good: #5cb97f; --bad: #e07a68;
  --bubble-user: #2f7d73; --shadow: 0 1px 2px rgba(0,0,0,.3), 0 8px 24px rgba(0,0,0,.35);
}

/* ---------- page ---------- */
.gradio-container { direction: rtl; max-width: 1180px !important; margin: 0 auto !important; }
body, .gradio-container {
  background:
    radial-gradient(circle at 1px 1px, color-mix(in srgb, var(--brass) 14%, transparent) 1px, transparent 0) 0 0 / 22px 22px,
    var(--paper) !important;
}
footer { display: none !important; }
* { scrollbar-width: thin; scrollbar-color: color-mix(in srgb, var(--muted) 45%, transparent) transparent; }
.prose { text-align: right; }
.hero, .card, .intro, .empty { direction: rtl; }

/* ---------- hero ---------- */
.hero { text-align: center; padding: 28px 12px 8px; }
.hero .ornament { color: var(--brass); letter-spacing: .6em; font-size: 14px; opacity: .8; }
.hero h1 { font-family: var(--naskh); font-weight: 700; font-size: 52px; line-height: 1.25; margin: 6px 0 0;
           color: var(--ink); }
.hero .latin { font-size: 13px; letter-spacing: .3em; text-transform: uppercase; color: var(--muted); margin-top: 2px; }
.hero p { color: var(--muted); font-size: 16px; margin: 10px auto 0; max-width: 560px; }

/* ---------- tabs ---------- */
.tab-wrapper, [role=tablist] { justify-content: center !important; border: none !important; gap: 6px; }
button[role=tab] { border-radius: 999px !important; padding: 8px 22px !important; font-weight: 600;
                   border: 1px solid var(--line) !important; background: var(--surface) !important; color: var(--muted) !important; }
button[role=tab].selected { background: var(--accent) !important; color: #fff !important; border-color: var(--accent) !important; }
button[role=tab].selected::after { display: none !important; }

/* ---------- cards ---------- */
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 18px; padding: 18px 20px;
        box-shadow: var(--shadow); color: var(--ink); }
.eyebrow { font-size: 12px; letter-spacing: .08em; color: var(--muted); font-weight: 600; }
.chip { display: inline-block; padding: 3px 12px; margin: 3px 0 0 6px; border-radius: 999px; font-size: 13px;
        background: color-mix(in srgb, var(--accent) 12%, transparent); color: var(--accent); }
.note { font-size: 13px; color: var(--muted); margin-top: 10px; }

/* persona card */
.persona { display: flex; gap: 16px; align-items: center; }
.monogram { flex: none; width: 64px; height: 64px; border-radius: 50%; display: grid; place-items: center;
            font-family: var(--naskh); font-size: 30px; color: #fff; box-shadow: var(--shadow); }
.persona h2 { font-family: var(--naskh); font-size: 30px; margin: 0; line-height: 1.3; color: var(--ink); }
.persona .meta { color: var(--muted); font-size: 14px; }

/* ---------- author picker / radio cards ---------- */
.cards-radio .wrap { gap: 10px !important; }
.cards-radio label { flex: 1 1 140px; justify-content: center; border-radius: 14px !important; padding: 12px 14px !important;
                     border: 1px solid var(--line) !important; background: var(--surface) !important;
                     font-family: var(--naskh); font-size: 19px; transition: all .15s ease; cursor: pointer; }
.cards-radio label:hover { border-color: var(--accent) !important; transform: translateY(-1px); }
.cards-radio label.selected { background: var(--accent) !important; color: #fff !important; border-color: var(--accent) !important; }
.cards-radio input { display: none !important; }
.segmented label { font-family: inherit; font-size: 14px; }

/* ---------- chat ---------- */
.chat .bubble-wrap, .chat .message-wrap { background: transparent !important; }
.chat .message.bot, .chat .message.user { border: none !important; background: transparent !important;
                                          box-shadow: none !important; padding: 0 !important; }
.chat [data-testid=bot], .chat [data-testid=user] { padding: 10px 16px !important; }
.chat [data-testid=bot] { background: var(--surface) !important; border: 1px solid var(--line) !important;
                          border-radius: 18px 18px 18px 4px !important; box-shadow: var(--shadow); }
.chat [data-testid=bot] .prose, .chat [data-testid=bot] .prose * { font-family: var(--naskh) !important;
                          font-size: 19px !important; line-height: 1.95 !important; color: var(--ink) !important; }
.chat [data-testid=user] { background: var(--bubble-user) !important; border: none !important;
                           border-radius: 18px 18px 4px 18px !important; }
.chat [data-testid=user] .prose, .chat [data-testid=user] .prose * { color: var(--bubble-user-ink) !important; font-size: 15px !important; }
.chat { border-radius: 20px !important; }
.composer textarea { border-radius: 16px !important; font-size: 16px !important; padding: 12px 16px !important; }
.suggestions { gap: 6px !important; flex-wrap: wrap !important; }
.suggestions button { flex: 0 1 auto !important; min-width: 0 !important; border-radius: 999px !important; font-size: 13px !important;
                      padding: 5px 14px !important; background: transparent !important; border: 1px dashed var(--line) !important;
                      color: var(--muted) !important; }
.suggestions button:hover { border-color: var(--accent) !important; color: var(--accent) !important; }

/* ---------- sources ---------- */
.sources-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
.sources-head h3 { margin: 0; font-size: 16px; color: var(--ink); }
.sources-list { max-height: 520px; overflow-y: auto; padding-left: 6px; }
.source { border-right: 3px solid var(--brass); padding: 8px 12px 8px 4px; margin: 10px 0; }
.source .title { font-weight: 700; color: var(--ink); }
.source .chapter { color: var(--muted); font-size: 13px; }
.source blockquote { font-family: var(--naskh); font-size: 16px; line-height: 1.8; color: var(--ink); margin: 6px 0 0;
                     opacity: .9; border: none; padding: 0; }
.source a { font-size: 13px; color: var(--accent); }
.empty { color: var(--muted); text-align: center; padding: 28px 8px; font-size: 14px; }

/* meters (style detector) */
.meter { display: grid; grid-template-columns: 7.5em 1fr 3em; gap: 8px; align-items: center; font-size: 13px; margin: 5px 0; }
.meter .bar { height: 8px; border-radius: 99px; background: color-mix(in srgb, var(--muted) 18%, transparent); overflow: hidden; }
.meter .bar span { display: block; height: 100%; border-radius: 99px; }
.meter .pct { color: var(--muted); text-align: left; font-variant-numeric: tabular-nums; }
.meter.mine { font-weight: 700; }

@media (max-width: 720px) {
  .hero h1 { font-size: 38px; }
  .hero { padding-top: 14px; }
  .chat [data-testid=bot] .prose, .chat [data-testid=bot] .prose * { font-size: 17px !important; }
  .card { padding: 14px; }
}
"""


def ar(n) -> str:
    return str(n).translate(AR_NUM)


def hero_html() -> str:
    return """<div class="hero">
  <div class="ornament">✦ ✦ ✦</div>
  <h1>أولاد حارتنا</h1>
  <div class="latin">Awlad Haretna</div>
  <p>اجلس إلى كبار الأدباء العرب، وحاورهم بأصواتهم ومن نصوصهم — أو خمّن من يحادثك.</p>
</div>"""


def monogram(pid: str, name: str) -> str:
    color = AUTHOR_COLORS.get(pid, "#7a6a58")
    return f'<div class="monogram" style="background:{color}">{escape(name[:1])}</div>'


def persona_card(pid: str, p) -> str:
    themes = "".join(f'<span class="chip">{escape(t)}</span>' for t in p.card.get("themes", [])[:4])
    return f"""<div class="card"><div class="persona">
  {monogram(pid, p.name_ar)}
  <div><h2>{escape(p.name_ar)}</h2>
  <div class="meta"><bdi>{ar(p.born)}–{ar(p.died)}</bdi> · <bdi dir="ltr">{escape(p.name_en)}</bdi></div></div></div>
  <div style="margin-top:10px">{themes}</div>
  <div class="note">⚠︎ {escape(p.disclaimer.lstrip("⚠️ "))}</div></div>"""


def meters(scores: dict[str, float], names: dict[str, str], mine: str | None = None) -> str:
    rows = []
    for pid, p in sorted(scores.items(), key=lambda kv: -kv[1]):
        color = AUTHOR_COLORS.get(pid, "#7a6a58")
        rows.append(f'<div class="meter{" mine" if pid == mine else ""}"><span>{escape(names.get(pid, pid))}</span>'
                    f'<div class="bar"><span style="width:{p * 100:.0f}%;background:{color}"></span></div>'
                    f'<span class="pct">{ar(f"{p:.0%}")}</span></div>')
    return "".join(rows)


def sources_html(hits, scores: dict[str, float], names: dict[str, str], pid: str) -> str:
    if not hits:
        body = '<div class="empty">ستظهر هنا المقاطع التي يستند إليها الكاتب في إجابته.</div>'
    else:
        items = []
        for i, h in enumerate(hits, 1):
            excerpt = escape(h.chunk.text[:320].replace("\n", " ")) + "…"
            link = f'<a href="{escape(h.chunk.url)}" target="_blank">اقرأ في المصدر ↗</a>' if h.chunk.url else ""
            chapter = f' <span class="chapter">— {escape(h.chunk.chapter)}</span>' if h.chunk.chapter else ""
            items.append(f'<div class="source"><span class="title">[{ar(i)}] «{escape(h.chunk.title)}»</span>{chapter}'
                         f"<blockquote>{excerpt}</blockquote>{link}</div>")
        body = '<div class="sources-list">' + "".join(items) + "</div>"
    style = ""
    if scores:
        style = ('<div style="margin-top:14px"><div class="eyebrow">كاشف الأسلوب — من كتب هذه الإجابة؟</div>'
                 + meters(scores, names, pid) + "</div>")
    return f'<div class="card"><div class="sources-head"><h3>المصادر</h3></div>{body}{style}</div>'
