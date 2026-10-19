"""Gradio web UI: author picker, RTL chat, sources panel, simulation banner.

Run:  python app/app.py   (add --offline to test without an LLM)
"""
from __future__ import annotations

import sys

import gradio as gr

from awlad_haretna.config import path_for
from awlad_haretna.loader import make_engine
from awlad_haretna.persona import AR_NUM, list_personas

OFFLINE = "--offline" in sys.argv
PERSONAS = list_personas(path_for("personas"))
CHOICES = [(f"{p.name_ar} · {p.name_en}", pid) for pid, p in PERSONAS.items()]
_engines: dict[str, object] = {}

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
    return history, sources, ""


with gr.Blocks(title="أولاد حارتنا · Awlad Haretna") as demo:
    gr.Markdown("# أولاد حارتنا · Awlad Haretna\nتحدّث مع كبار الأدباء العرب — بأصواتهم، ومن نصوصهم.", elem_classes="rtl")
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

    demo.load(switch, pid, [chat, banner, sources])
    pid.change(switch, pid, [chat, banner, sources])
    box.submit(respond, [box, chat, pid], [chat, sources, box])

if __name__ == "__main__":
    demo.launch(css=CSS)  # Gradio >= 6: css is a launch() argument
