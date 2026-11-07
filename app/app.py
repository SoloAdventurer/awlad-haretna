"""Gradio web UI: author picker, RTL chat, sources panel, simulation banner, and the «من أنا؟» game.

Run:  python app/app.py   (add --offline to test without an LLM)
"""
from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr

from awlad_haretna.config import path_for
from awlad_haretna.loader import make_engine
from awlad_haretna.persona import AR_NUM, list_personas

sys.path.insert(0, str(Path(__file__).parent))  # sibling module, also when loaded via runpy (tests)
from game_tab import GAME_CSS, build_game_tab  # noqa: E402

OFFLINE = "--offline" in sys.argv
PERSONAS = list_personas(path_for("personas"))
CHOICES = [(f"{p.name_ar} · {p.name_en}", pid) for pid, p in PERSONAS.items()]
_engines: dict[str, object] = {}


def _load_detector():
    """The authorship classifier trained by `awlad-haretna train-style` (optional)."""
    from awlad_haretna.nlp.style import StyleDetector

    f = path_for("models", "style_detector.joblib")
    try:
        return StyleDetector.load(f) if f.exists() else None
    except Exception:
        return None


DETECTOR = _load_detector()


def style_scores(text: str) -> dict[str, float]:
    """Probability that each known author wrote `text` (empty if no detector is trained)."""
    if DETECTOR is None or not text.strip():
        return {}
    return DETECTOR.proba(text)


def style_line(text: str, pid: str) -> str:
    sc = style_scores(text)
    if not sc:
        return ""
    top = max(sc, key=sc.get)
    mine = sc.get(pid)
    mine_txt = f"، واحتمال أسلوب «{pid}» = {mine:.0%}" if mine is not None else ""
    return f"\n\n---\n_كاشف الأسلوب: أقرب كاتب هو **{top}** ({sc[top]:.0%}){mine_txt}_"

CSS = """
.rtl, .rtl * { direction: rtl; text-align: right; }
#banner { background: #fff4d6; border-radius: 8px; padding: 8px 12px; }
"""


def engine(pid: str):
    if pid not in _engines:
        _engines[pid] = make_engine(pid, offline=OFFLINE)
    return _engines[pid]


def switch(pid: str):
    e = engine(pid)
    e.reset()
    return [{"role": "assistant", "content": e.persona.greeting}], e.persona.disclaimer, ""


def respond(message: str, history: list, pid: str):
    e = engine(pid)
    try:
        turn = e.ask(message)
    except Exception as err:  # LLM server down, wrong model name, ...
        msg = (
            f"⚠️ تعذّر الاتصال بالنموذج اللغوي ({type(err).__name__}). "
            "تأكد أن الخادم يعمل (مثل Ollama) وأن متغيرات AWLAD_HARETNA_LLM_* مضبوطة."
        )
        return history + [{"role": "user", "content": message}, {"role": "assistant", "content": msg}], "", ""
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": turn.assistant},
    ]
    sources = "\n\n".join(
        f"**[{str(i).translate(AR_NUM)}] {h.chunk.title}** {h.chunk.chapter} — _{h.score:.2f}_\n\n> "
        + h.chunk.text[:400].replace("\n", " ")
        + "…"
        + (f"\n\n[المصدر]({h.chunk.url})" if h.chunk.url else "")
        for i, h in enumerate(turn.hits, 1)
    ) or "_لا مصادر_"
    return history, sources + style_line(turn.assistant, pid), ""


with gr.Blocks(title="أولاد حارتنا · Awlad Haretna") as demo:
    gr.Markdown("# أولاد حارتنا · Awlad Haretna\nتحدّث مع كبار الأدباء العرب — بأصواتهم، ومن نصوصهم.", elem_classes="rtl")
    with gr.Tab("حوار · Chat"):
        with gr.Row():
            pid = gr.Dropdown(CHOICES, value=CHOICES[0][1], label="اختر الكاتب", elem_classes="rtl")
        banner = gr.Markdown(elem_id="banner", elem_classes="rtl")
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(height=520, rtl=True)
                box = gr.Textbox(placeholder="اكتب سؤالك…", rtl=True, label="")
            with gr.Column(scale=2):
                gr.Markdown("### المصادر", elem_classes="rtl")
                sources = gr.Markdown(elem_classes="rtl")

        with gr.Accordion("كاشف الأسلوب · Style detector (author attribution)", open=False):
            gr.Markdown("الصق نصًّا عربيًّا لمعرفة أقرب كاتب من حيث الأسلوب (النموذج الذي اختاره التقييم).", elem_classes="rtl")
            probe = gr.Textbox(lines=4, rtl=True, label="نص")
            verdict = gr.Label(label="الاحتمالات", num_top_classes=5)
            probe.change(lambda t: style_scores(t) or None, probe, verdict)

    demo.load(switch, pid, [chat, banner, sources])
    pid.change(switch, pid, [chat, banner, sources])
    box.submit(respond, [box, chat, pid], [chat, sources, box])

    with gr.Tab("من أنا؟ · Guess who"):
        build_game_tab(PERSONAS, DETECTOR, OFFLINE)

if __name__ == "__main__":
    demo.launch(css=CSS + GAME_CSS)  # Gradio >= 6: css is a launch() argument
