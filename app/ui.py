"""Look & feel shared by both tabs: Gradio theme, fonts, CSS, and small HTML building blocks.

Design: an old Cairo literary salon in the presentation's soft palette — cream paper, warm ink, clay, sage,
butter and rose accents; Amiri (naskh) for the writers' words, IBM Plex Sans Arabic for the interface.
Fully RTL, with a dark mode.
"""
from __future__ import annotations

import base64
import io
import json
from functools import lru_cache
from html import escape
from pathlib import Path

import gradio as gr

from awlad_haretna.persona import AR_NUM

# one colour per author, used in meters and the detective timeline
AUTHOR_COLORS = {
    "hakim": "#d9b25f", "mahfouz": "#c47f5e", "taha_hussein": "#8fa77c", "manfaluti": "#a58bb0",
    "gibran": "#d29a93", "aqqad": "#8ea7b8", "rafii": "#7d9a9a", "mazini": "#e3a46f", "haykal": "#c4799a",
    "ahmad_amin": "#8a735a",
}

# writer portraits: app/assets/portraits/<author_id>.jpg|.jpeg|.png|.webp
PORTRAITS = Path(__file__).parent / "assets" / "portraits"
_MIME = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "webp": "webp"}


def portrait_file(pid: str | None) -> Path | None:
    for ext in _MIME:
        if pid and (f := PORTRAITS / f"{pid}.{ext}").exists():
            return f
    return None


@lru_cache(maxsize=64)
def portrait_url(pid: str, blur: float = 0.0, size: tuple[int, int] = (240, 288)) -> str | None:
    """The portrait as a data URL, cropped to `size`; blurred here on the server so the sharp image never
    reaches the browser before the reveal."""
    f = portrait_file(pid)
    if f is None:
        return None
    if not blur:
        return f"data:image/{_MIME[f.suffix[1:].lower()]};base64," + base64.b64encode(f.read_bytes()).decode()
    from PIL import Image, ImageFilter, ImageOps

    im = ImageOps.fit(Image.open(f).convert("RGB"), size, centering=(0.5, 0.3))
    im = ImageOps.grayscale(im).filter(ImageFilter.GaussianBlur(blur)).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@lru_cache(maxsize=32)
def portrait_thumb(pid: str, size: int = 200) -> str | None:
    """Small square sepia portrait (data URL) for decoration, toned like the presentation slides."""
    f = portrait_file(pid)
    if f is None:
        return None
    from PIL import Image, ImageOps

    im = ImageOps.fit(Image.open(f).convert("L"), (size, size), centering=(0.5, 0.3))
    im = ImageOps.colorize(ImageOps.autocontrast(im, cutoff=1), black="#3b2f26", white="#f8f1e4", mid="#a08a72")
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# where the floating portraits drift: (left %, top %, size px, seconds per drift) — mostly in the side margins
_FLOAT_SPOTS = [(3, 14, 130, 19), (88, 9, 110, 23), (6, 52, 96, 21), (91, 44, 140, 17), (2, 84, 116, 25),
                (86, 78, 100, 20), (16, 30, 72, 27), (78, 26, 78, 22), (13, 70, 84, 24), (75, 62, 70, 26)]


def floating_head(names: dict[str, str]) -> str:
    """Writers' portraits (or their initials) floating behind the page. Injected via <head>, so the layer
    sits directly on <body> behind the app. Decorative only: hidden from screen readers and from clicks."""
    items = []
    for i, (pid, name) in enumerate(names.items()):
        left, top, size, secs = _FLOAT_SPOTS[i % len(_FLOAT_SPOTS)]
        pos = f"left:{left}%;top:{top}%;width:{size}px;height:{size}px;animation-duration:{secs}s;animation-delay:-{i * 3}s"
        if url := portrait_thumb(pid):
            items.append(f'<i style="{pos};background-image:url({url})"></i>')
        else:
            color = AUTHOR_COLORS.get(pid, "#e2d4bc")
            items.append(f'<i class="ini" style="{pos};background:{color};font-size:{size // 2}px">{escape(name[:1])}</i>')
    layer = f'<div class="floaters" aria-hidden="true">{"".join(items)}</div>'
    return f"""
<style>
body {{ background: var(--paper, #f6efe2); }}
gradio-app, .gradio-container {{ position: relative; z-index: 1; }}
.floaters {{ position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden; }}
.floaters i {{ position: absolute; border-radius: 50%; background-size: cover; background-position: center;
              opacity: .22; border: 5px solid #fbf7ef; box-shadow: 0 8px 24px rgba(62,51,40,.08);
              animation: drift ease-in-out infinite alternate; display: grid; place-items: center;
              font-family: Amiri, serif; font-style: normal; color: #3e3328; }}
.floaters i.ini {{ opacity: .28; }}
.dark .floaters i {{ opacity: .12; border-color: #25201b; }}
@keyframes drift {{ 0% {{ transform: translate(0, 0) rotate(-3deg); }} 50% {{ transform: translate(14px, -22px) rotate(2deg); }}
                    100% {{ transform: translate(-10px, 16px) rotate(-1deg); }} }}
@media (prefers-reduced-motion: reduce) {{ .floaters i {{ animation: none; }} }}
@media (max-width: 720px) {{ .floaters i {{ opacity: .12; }} }}
</style>
<script>
(() => {{  // Gradio may inject this after the page has loaded, so run now if we are late
  const add = () => document.querySelector(".floaters") || document.body.insertAdjacentHTML("afterbegin", {json.dumps(layer)});
  document.readyState === "loading" ? document.addEventListener("DOMContentLoaded", add) : add();
}})();
</script>"""


_CLAY = gr.themes.Color(
    c50="#fbf3ee", c100="#f3e1d6", c200="#e7c3ae", c300="#d9a184", c400="#c98b6b", c500="#b27454",
    c600="#9a5f45", c700="#804d38", c800="#663d2d", c900="#4d2e22", c950="#331f17", name="clay",
)

THEME = gr.themes.Base(
    primary_hue=_CLAY,
    neutral_hue="stone",
    radius_size="lg",
    font=[gr.themes.GoogleFont("IBM Plex Sans Arabic"), "system-ui", "sans-serif"],
).set(
    body_background_fill="#f6efe2",
    body_background_fill_dark="#1c1814",
    body_text_color="#3e3328",
    body_text_color_dark="#f1e8da",
    block_background_fill="#fbf7ef",
    block_background_fill_dark="#25201b",
    block_border_color="#e2d4bc",
    block_border_color_dark="#3d342b",
    block_label_text_color="#8a7b69",
    block_label_text_color_dark="#b0a08b",
    input_background_fill="#fffdf8",
    input_background_fill_dark="#2b251f",
    button_primary_background_fill="#9a5f45",
    button_primary_background_fill_hover="#804d38",
    button_primary_background_fill_dark="#c98b6b",
    button_primary_background_fill_hover_dark="#d9a184",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#1c1814",
    button_secondary_background_fill="#ecdfca",
    button_secondary_background_fill_dark="#332b24",
    button_secondary_text_color="#3e3328",
    button_secondary_text_color_dark="#f1e8da",
)

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Playfair+Display:wght@600&display=swap" rel="stylesheet">
<meta name="theme-color" content="#f6efe2">
"""

CSS = """
:root {
  --paper: #f6efe2; --surface: #fbf7ef; --ink: #3e3328; --muted: #8a7b69; --line: #e2d4bc;
  --accent: #9a5f45; --accent-soft: #f3e1d6; --brass: #c98b6b; --sand: #ecdfca;
  --sage: #9db08c; --butter: #e6c98a; --rose: #d8aea8; --good: #5f7d4f; --bad: #a85a52;
  --bubble-user: #9a5f45; --bubble-user-ink: #ffffff; --shadow: 0 1px 2px rgba(62,51,40,.05), 0 8px 24px rgba(62,51,40,.07);
  --naskh: "Amiri", "Noto Naskh Arabic", serif;
}
.dark {
  --paper: #1c1814; --surface: #25201b; --ink: #f1e8da; --muted: #b0a08b; --line: #3d342b;
  --accent: #d9a184; --accent-soft: #3a2a21; --brass: #d9a184; --sand: #332b24;
  --sage: #a9c294; --butter: #e6c98a; --rose: #e3b3ad; --good: #a9c294; --bad: #e3968c;
  --bubble-user: #8a5640; --shadow: 0 1px 2px rgba(0,0,0,.3), 0 8px 24px rgba(0,0,0,.35);
}

/* ---------- page ---------- */
.gradio-container { direction: rtl; max-width: 1180px !important; margin: 0 auto !important; }
body {
  background:
    radial-gradient(circle at 92% -10%, color-mix(in srgb, var(--sand) 90%, transparent) 0 340px, transparent 341px),
    var(--paper) !important;
}
.gradio-container, gradio-app { background: transparent !important; }
footer { display: none !important; }
* { scrollbar-width: thin; scrollbar-color: color-mix(in srgb, var(--muted) 45%, transparent) transparent; }
.prose { text-align: right; }
.hero, .card, .intro, .empty { direction: rtl; }

/* ---------- hero ---------- */
.hero { text-align: center; padding: 28px 12px 8px; }
.hero .ornament { color: var(--brass); letter-spacing: .6em; font-size: 14px; opacity: .8; }
.hero h1 { font-family: var(--naskh); font-weight: 700; font-size: 52px; line-height: 1.25; margin: 6px 0 0;
           color: var(--ink); }
.hero h1 { color: var(--accent); }
.hero .latin { font-family: "Playfair Display", serif; font-size: 15px; letter-spacing: .2em; text-transform: uppercase;
               color: var(--muted); margin-top: 2px; }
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
        background: color-mix(in srgb, var(--sage) 28%, transparent); color: var(--ink); }
.note { font-size: 13px; color: var(--muted); margin-top: 10px; }

/* persona card */
.persona { display: flex; gap: 16px; align-items: center; }
.monogram { flex: none; width: 64px; height: 64px; border-radius: 50%; display: grid; place-items: center;
            font-family: var(--naskh); font-size: 30px; color: #3e3328; box-shadow: var(--shadow);
            background-size: cover; background-position: center 20%; border: 3px solid var(--surface); }
.monogram.photo { width: 76px; height: 76px; }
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
    if url := portrait_url(pid):
        return f'<div class="monogram photo" style="background-image:url({url})" role="img" aria-label="{escape(name)}"></div>'
    color = AUTHOR_COLORS.get(pid, "#8a7b69")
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
