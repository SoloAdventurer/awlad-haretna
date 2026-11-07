"""«من أنا؟» tab: chat with a hidden author behind a blurred portrait, then guess who it was.

Portraits are optional: put app/assets/portraits/<author_id>.jpg (or .png/.webp) — only images you have
the right to use. Without one, a neutral silhouette is shown.
"""
from __future__ import annotations

import base64
from pathlib import Path

import gradio as gr

from awlad_haretna.game import (
    GREETING,
    MAX_QUESTIONS,
    Redactor,
    Round,
    blur_px,
    game_engine_kw,
    pick_author,
)
from awlad_haretna.loader import load_index, make_engine

PORTRAITS = Path(__file__).parent / "assets" / "portraits"
DIFF_CHOICES = [("سهل — يجوز الحديث عن السيرة", "easy"), ("صعب — الأسلوب وحده", "hard")]

SILHOUETTE = """<svg viewBox="0 0 200 240" xmlns="http://www.w3.org/2000/svg" width="100%" height="100%">
<rect width="200" height="240" fill="#d9cdb4"/><circle cx="100" cy="92" r="46" fill="#6b5b45"/>
<path d="M22 240c4-62 38-92 78-92s74 30 78 92z" fill="#6b5b45"/></svg>"""

GAME_CSS = """
.portrait { width: 220px; height: 264px; margin: 0 auto; border-radius: 14px; overflow: hidden;
            position: relative; box-shadow: 0 4px 18px rgba(0,0,0,.18); }
.portrait .img { width: 100%; height: 100%; background-size: cover; background-position: center;
                 transform: scale(1.15); transition: filter .8s ease; }
.portrait .q { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
               font-size: 84px; color: rgba(255,255,255,.85); text-shadow: 0 2px 12px rgba(0,0,0,.4); }
.portrait .name { position: absolute; bottom: 0; width: 100%; padding: 8px; text-align: center;
                  background: rgba(0,0,0,.55); color: #fff; font-size: 20px; }
"""


def _portrait_url(author: str | None) -> str:
    if author:
        for ext, mime in (("jpg", "jpeg"), ("jpeg", "jpeg"), ("png", "png"), ("webp", "webp")):
            f = PORTRAITS / f"{author}.{ext}"
            if f.exists():
                return f"data:image/{mime};base64," + base64.b64encode(f.read_bytes()).decode()
    return "data:image/svg+xml;base64," + base64.b64encode(SILHOUETTE.encode()).decode()


def portrait_html(author: str | None, blur: float, name: str | None = None) -> str:
    # the real portrait is only sent to the browser once revealed: a blurred <img> can be un-blurred in devtools
    url = _portrait_url(author if name else None)
    overlay = f'<div class="name">{name}</div>' if name else '<div class="q">؟</div>'
    return (f'<div class="portrait"><div class="img" style="background-image:url({url});'
            f'filter: blur({blur}px) grayscale({0 if name else 60}%)"></div>{overlay}</div>')


def build_game_tab(personas: dict, detector, offline: bool) -> None:
    redactor = Redactor(
        list(personas.values()),
        extra_titles=[c.title for a in personas if (ix := load_index(a)) for c in ix.chunks],
    )
    names = {pid: p.name_ar for pid, p in personas.items()}

    def status(rnd: Round | None) -> str:
        if rnd is None:
            return "اضغط «جولة جديدة» لتبدأ."
        if rnd.over:
            return "انتهت الجولة — ابدأ جولة جديدة."
        left = MAX_QUESTIONS - rnd.asked
        return f"الأسئلة المتبقية: **{left}** من {MAX_QUESTIONS} · خمّن متى شئت — كلما أسرعت زادت نقاطك."

    def score_line(score: dict) -> str:
        return f"🏆 النقاط: **{score['total']}** · الجولات: {score['rounds']} · الإصابات: {score['correct']}"

    def new_round(difficulty: str, score: dict):
        author = pick_author(list(personas), score.get("last"))
        engine = make_engine(author, offline=offline, **game_engine_kw(difficulty))
        rnd = Round(author, difficulty, engine, redactor, detector)
        score = {**score, "last": author}
        return (rnd, score, [{"role": "assistant", "content": GREETING}], portrait_html(None, blur_px(0)),
                status(rnd), "", gr.update(value=None, interactive=True), gr.update(interactive=True))

    def ask(message: str, history: list, rnd: Round | None):
        if not message.strip():
            return history, rnd, gr.update(), status(rnd), ""
        if rnd is None or not rnd.can_ask:
            return history, rnd, gr.update(), status(rnd) + (" **حان وقت التخمين!**" if rnd and not rnd.over else ""), ""
        try:
            clue = rnd.ask(message)
            reply = clue.answer
        except Exception as err:  # LLM down, quota, …
            reply = f"⚠️ تعذّر الاتصال بالنموذج اللغوي ({type(err).__name__})."
        history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]
        st = status(rnd) + (" **انتهت أسئلتك — خمّن الآن!**" if not rnd.can_ask and not rnd.over else "")
        return history, rnd, portrait_html(None, blur_px(rnd.asked)), st, ""

    def guess(choice: str | None, rnd: Round | None, score: dict):
        if rnd is None or rnd.over or not choice:
            hint = "اختر كاتبًا أولًا." if rnd is not None and not rnd.over else gr.update()
            return rnd, score, gr.update(), gr.update(), hint, gr.update(), gr.update()
        res = rnd.make_guess(choice)
        score = {**score, "total": score["total"] + res["points"], "rounds": score["rounds"] + 1,
                 "correct": score["correct"] + res["correct"]}
        who = names[rnd.author]
        lines = [f"## {'✅ أصبت!' if res['correct'] else '❌ لم تُصب.'} كان محدّثك: **{who}**",
                 f"نقاط هذه الجولة: **{res['points']}** (بعد {rnd.asked} سؤال)"]
        if detector is not None and rnd.clues:
            at = res["detective_solved_at"]
            lines.append("🕵️ **كاشف الأسلوب** (مصنِّف المؤلف): "
                         + (f"عرفه بعد **{at}** سؤال وثبت عليه." if at else "لم يستقر على الإجابة الصحيحة."))
            for i, c in enumerate(rnd.clues, 1):
                top = max(c.detective, key=c.detective.get)
                lines.append(f"- بعد السؤال {i}: {names.get(top, top)} ({c.detective[top]:.0%})")
        books = sorted({b for c in rnd.clues for b in c.books})
        if books:
            lines.append("📚 استند في إجاباته إلى: " + "، ".join(f"«{b}»" for b in books))
        lines.append(f"\n_{personas[rnd.author].disclaimer}_")
        return (rnd, score, portrait_html(rnd.author, 0, who), status(rnd), "\n\n".join(lines),
                score_line(score), gr.update(interactive=False))

    rnd_state = gr.State(None)
    score_state = gr.State({"total": 0, "rounds": 0, "correct": 0, "last": None})

    gr.Markdown("## من أنا؟\nأحد الأدباء يختبئ خلف الصورة. حاوره، ثم خمّن من هو. "
                "كل سؤال يكشف الصورة قليلًا — لكنه يُنقص نقاطك.", elem_classes="rtl")
    with gr.Row():
        difficulty = gr.Radio(DIFF_CHOICES, value="easy", label="المستوى", elem_classes="rtl")
        start = gr.Button("🎲 جولة جديدة", variant="primary")
        score_md = gr.Markdown(score_line(score_state.value), elem_classes="rtl")
    with gr.Row():
        with gr.Column(scale=1, min_width=240):
            portrait = gr.HTML(portrait_html(None, blur_px(0)))
            status_md = gr.Markdown(status(None), elem_classes="rtl")
            pick = gr.Radio([(n, pid) for pid, n in names.items()], label="من تظنه؟", elem_classes="rtl")
            guess_btn = gr.Button("خمّن", variant="secondary")
        with gr.Column(scale=3):
            chat = gr.Chatbot(height=460, rtl=True)
            box = gr.Textbox(placeholder="اسأله عن الحب، الموت، المدينة، الكتابة…", rtl=True, label="")
    reveal = gr.Markdown(elem_classes="rtl")

    start.click(new_round, [difficulty, score_state],
                [rnd_state, score_state, chat, portrait, status_md, reveal, pick, guess_btn])
    box.submit(ask, [box, chat, rnd_state], [chat, rnd_state, portrait, status_md, box])
    guess_btn.click(guess, [pick, rnd_state, score_state],
                    [rnd_state, score_state, portrait, status_md, reveal, score_md, guess_btn])
