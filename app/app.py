"""Gradio web UI: chat with a writer (RTL, sources, style detector) and the «من أنا؟» guessing game.

Run:  python app/app.py   (add --offline to test without an LLM)
"""
from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr

from awlad_haretna.config import path_for
from awlad_haretna.loader import make_engine
from awlad_haretna.persona import list_personas

sys.path.insert(0, str(Path(__file__).parent))  # sibling modules, also when loaded via runpy (tests)
from game_tab import (
    GAME_CSS,  # noqa: E402
    build_game_tab,  # noqa: E402
)
from ui import CSS, HEAD, THEME, floating_head, hero_html, persona_card, sources_html  # noqa: E402

OFFLINE = "--offline" in sys.argv
PERSONAS = list_personas(path_for("personas"))
NAMES = {pid: p.name_ar for pid, p in PERSONAS.items()}
FIRST = next(iter(PERSONAS))
SUGGESTIONS = ["ما الذي يدفعك إلى الكتابة؟", "ما رأيك في الحب؟", "كيف ترى الموت؟", "ما نصيحتك لكاتب شاب؟"]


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


def probe_view(text: str):
    """Style detector panel: probabilities plus a verdict that says 'unknown' below the threshold."""
    if DETECTOR is None or not text.strip():
        return None, ""
    label, conf, scores = DETECTOR.identify(text)
    bars = {NAMES.get(k, k): v for k, v in scores.items()}
    if label == "unknown":
        return bars, (f"**غير معروف** — لا يشبه النص أسلوب أيٍّ من الكتّاب المعروفين بدرجة كافية "
                      f"(أعلى احتمال {conf:.0%}، والحدّ الأدنى {DETECTOR.threshold:.0%}).")
    return bars, f"**الأقرب أسلوبًا: {NAMES.get(label, label)}** ({conf:.0%})"


def switch(pid: str):
    """New conversation with `pid`; each browser session gets its own engine (and history)."""
    e = make_engine(pid, offline=OFFLINE)
    return e, [{"role": "assistant", "content": e.persona.greeting}], persona_card(pid, e.persona), \
        sources_html([], {}, NAMES, pid)


def respond(message: str, history: list, e):
    if not message.strip():
        return history, gr.update(), ""
    try:
        turn = e.ask(message)
    except Exception as err:  # LLM server down, wrong model name, quota, ...
        msg = (f"⚠️ تعذّر الاتصال بالنموذج اللغوي ({type(err).__name__}). "
               "تأكد من إعدادات AWLAD_HARETNA_LLM_* في ملف ‎.env.")
        return history + [{"role": "user", "content": message}, {"role": "assistant", "content": msg}], gr.update(), ""
    history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": turn.assistant}]
    pid = e.persona.id
    return history, sources_html(turn.hits, style_scores(turn.assistant), NAMES, pid), ""


with gr.Blocks(title="أولاد حارتنا · Awlad Haretna") as demo:
    gr.HTML(hero_html())
    with gr.Tab("حوار"):
        engine_state = gr.State(None)
        pid = gr.Radio([(n, p) for p, n in NAMES.items()], value=FIRST, show_label=False,
                       elem_classes="cards-radio")
        with gr.Row(equal_height=False):
            with gr.Column(scale=3, min_width=320):
                header = gr.HTML()
                chat = gr.Chatbot(height=500, rtl=True, show_label=False, elem_classes="chat", layout="bubble")
                box = gr.Textbox(placeholder="اكتب سؤالك…", rtl=True, show_label=False, submit_btn="إرسال",
                                 elem_classes="composer")
                with gr.Row(elem_classes="suggestions"):
                    chips = [gr.Button(s, size="sm") for s in SUGGESTIONS]
            with gr.Column(scale=2, min_width=280):
                sources = gr.HTML()
                with gr.Accordion("كاشف الأسلوب — الصق نصًّا", open=False):
                    probe = gr.Textbox(lines=4, rtl=True, show_label=False,
                                       placeholder="الصق فقرة عربية لمعرفة أقرب كاتب إليها أسلوبًا…")
                    verdict = gr.Label(show_label=False, num_top_classes=3)
                    verdict_note = gr.Markdown(rtl=True)
                    probe.change(probe_view, probe, [verdict, verdict_note])

        demo.load(switch, pid, [engine_state, chat, header, sources])
        pid.change(switch, pid, [engine_state, chat, header, sources])
        box.submit(respond, [box, chat, engine_state], [chat, sources, box])
        for chip in chips:
            chip.click(lambda s: s, chip, box).then(respond, [box, chat, engine_state], [chat, sources, box])

    with gr.Tab("من أنا؟"):
        build_game_tab(PERSONAS, DETECTOR, OFFLINE)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS + GAME_CSS, head=HEAD + floating_head(NAMES))  # Gradio >= 6: theme/css/head are launch() arguments
