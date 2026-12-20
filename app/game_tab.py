"""«من أنا؟» tab: chat with a hidden author behind a blurred portrait, then guess who it was.

Portraits are optional: put app/assets/portraits/<author_id>.jpg (or .png/.webp) — only images you have
the right to use. A portrait is shown at the reveal. Once every writer has one, the hidden writer's portrait
is also shown during the round, blurred on the server; until then a silhouette is shown, so that "has a photo"
is not itself a clue.
"""
from __future__ import annotations

import base64
from html import escape

import gradio as gr
from ui import AUTHOR_COLORS, ar, meters, monogram, portrait_file, portrait_url

from awlad_haretna import tts
from awlad_haretna.game import (
    GREETING,
    MAX_QUESTIONS,
    Redactor,
    Round,
    blur_px,
    game_engine_kw,
    pick_author,
    points,
)
from awlad_haretna.loader import load_index, make_engine

DIFF_CHOICES = [("سهل · السيرة مسموحة", "easy"), ("صعب · الأسلوب وحده", "hard")]
SUGGESTIONS = ["ما الذي يُضحكك؟", "صف لي شارعًا تحبه", "ما رأيك في المرأة؟", "كيف تبدأ يومك في الكتابة؟"]

SILHOUETTE = """<svg viewBox="0 0 200 240" xmlns="http://www.w3.org/2000/svg" width="100%" height="100%">
<defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#f3e8d6"/>
<stop offset="1" stop-color="#e2d0b4"/></linearGradient></defs>
<rect width="200" height="240" fill="url(#g)"/><circle cx="100" cy="92" r="44" fill="#a08a72"/>
<path d="M24 240c4-60 36-90 76-90s72 30 76 90z" fill="#a08a72"/></svg>"""

GAME_CSS = """
.board { text-align: center; }
.frame { width: 200px; height: 240px; margin: 4px auto 0; border-radius: 18px; padding: 6px;
         background: linear-gradient(135deg, var(--brass), var(--butter));
         box-shadow: var(--shadow); }
.portrait { width: 100%; height: 100%; border-radius: 13px; overflow: hidden; position: relative; }
.portrait .img { width: 100%; height: 100%; background-size: cover; background-position: center;
                 transform: scale(1.12); transition: filter 1s ease; }
.portrait .q { position: absolute; inset: 0; display: grid; place-items: center; font-family: var(--naskh);
               font-size: 96px; color: rgba(255,255,255,.9); text-shadow: 0 4px 18px rgba(0,0,0,.35); }
.portrait.initial { display: grid; place-items: center; }
.portrait.initial span { font-family: var(--naskh); font-size: 110px; color: #3e3328; margin-top: -30px; }
.portrait .name { position: absolute; bottom: 0; inset-inline: 0; padding: 10px 6px; color: #fff; font-family: var(--naskh);
                  font-size: 24px; background: linear-gradient(transparent, rgba(0,0,0,.7)); }
.dots { display: flex; justify-content: center; gap: 6px; margin: 16px 0 6px; }
.dots i { width: 10px; height: 10px; border-radius: 50%; background: color-mix(in srgb, var(--muted) 25%, transparent); }
.dots i.used { background: var(--brass); }
.stake { font-size: 14px; color: var(--muted); }
.stake b { color: var(--ink); font-size: 18px; }
.status { margin-top: 8px; font-size: 14px; color: var(--ink); min-height: 1.4em; }
.status.alert { color: var(--bad); font-weight: 700; }
.scoreboard { display: flex; gap: 8px; justify-content: center; direction: rtl; }
.controls { align-items: center !important; }
.controls .start { height: 52px; font-size: 17px !important; }
.stat { flex: 1; background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 6px 10px;
        text-align: center; }
.stat b { display: block; font-size: 20px; color: var(--ink); font-variant-numeric: tabular-nums; }
.stat span { font-size: 12px; color: var(--muted); }
.intro { color: var(--muted); font-size: 15px; text-align: center; margin: 0 auto 6px; max-width: 640px; }
.reveal { margin-top: 6px; animation: rise .45s ease both; }
.reveal .verdict { display: flex; gap: 14px; align-items: center; }
.reveal .verdict h2 { font-family: var(--naskh); font-size: 30px; margin: 0; }
.reveal .badge { padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: 14px; color: #fff; }
.reveal .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 18px; margin-top: 14px; }
.timeline .step { display: grid; grid-template-columns: 4.5em 1fr; gap: 8px; align-items: center; font-size: 13px; margin: 4px 0; }
.timeline .seg { height: 10px; border-radius: 99px; }
.legend span { display: inline-flex; align-items: center; gap: 5px; margin-left: 12px; font-size: 12px; color: var(--muted); }
.legend i { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.voice-row { align-items: center !important; gap: 10px !important; }
.voice-row .voice { min-width: 0 !important; }
.guess-panel { margin-top: 14px; border-radius: 18px !important; overflow: hidden; }
@keyframes rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
"""


SILHOUETTE_URL = "data:image/svg+xml;base64," + base64.b64encode(SILHOUETTE.encode()).decode()


def message_text(content) -> str:
    """Chatbot history comes back from the browser as a list of parts ({"type": "text", "text": ...}) in Gradio 6."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text") or ""
    if isinstance(content, list):
        return " ".join(message_text(c) for c in content).strip()
    return ""


def all_portraits(authors) -> bool:
    return all(portrait_file(a) for a in authors)


def portrait_html(author: str | None, blur: float, name: str | None = None, progressive: bool = False) -> str:
    """Revealed (`name` given): the sharp portrait. Hidden: a server-blurred portrait if `progressive`, else a
    silhouette blurred in CSS. A sharp image blurred only in CSS could be un-blurred in devtools."""
    overlay = f'<div class="name">{escape(name)}</div>' if name else '<div class="q">؟</div>'
    if name and not portrait_url(author):  # revealed, but no photo: the writer's initial, as in the slides
        color = AUTHOR_COLORS.get(author, "#8a7b69")
        return (f'<div class="frame"><div class="portrait initial" style="background:{color}">'
                f'<span>{escape(name[:1])}</span><div class="name">{escape(name)}</div></div></div>')
    if name:
        url, css = portrait_url(author), "none"
    elif progressive and author:
        url, css = portrait_url(author, blur), "none"
    else:
        url, css = SILHOUETTE_URL, f"blur({blur}px) grayscale(50%)"
    return (f'<div class="frame"><div class="portrait"><div class="img" style="background-image:url({url});'
            f'filter: {css}"></div>{overlay}</div></div>')


def board_html(rnd: Round | None, names: dict[str, str], note: str = "") -> str:
    asked = rnd.asked if rnd else 0
    revealed = rnd is not None and rnd.over
    portrait = portrait_html(rnd.author if rnd else None, 0 if revealed else blur_px(asked),
                             names[rnd.author] if revealed else None, progressive=all_portraits(names))
    dots = "".join(f'<i class="{"used" if i < asked else ""}"></i>' for i in range(MAX_QUESTIONS))
    if rnd is None:
        stake, status = "", "اختر المستوى ثم ابدأ جولة جديدة."
    elif revealed:
        stake, status = "", "انتهت الجولة."
    else:
        stake = f"الجائزة إن أصبت الآن: <b>{ar(points(True, max(asked, 1)))}</b> نقاط"
        status = (f"بقي {ar(MAX_QUESTIONS - asked)} من {ar(MAX_QUESTIONS)} أسئلة" if rnd.can_ask
                  else "انتهت أسئلتك — خمّن الآن!")
    alert = " alert" if note or (rnd and not rnd.over and not rnd.can_ask) else ""
    return (f'<div class="card board">{portrait}<div class="dots">{dots}</div><div class="stake">{stake}</div>'
            f'<div class="status{alert}">{escape(note) if note else status}</div></div>')


def scoreboard_html(score: dict) -> str:
    acc = f"{score['correct'] / score['rounds']:.0%}" if score["rounds"] else "—"
    stats = [(score["total"], "نقطة"), (score["rounds"], "جولة"), (acc, "دقة")]
    return '<div class="scoreboard">' + "".join(
        f'<div class="stat"><b>{ar(v)}</b><span>{label}</span></div>' for v, label in stats) + "</div>"


def reveal_html(rnd: Round, res: dict, names: dict[str, str], disclaimer: str, has_detector: bool) -> str:
    who = names[rnd.author]
    ok = res["correct"]
    badge = (f'<span class="badge" style="background:var(--good)">أصبت · {ar(res["points"])} نقاط</span>' if ok
             else '<span class="badge" style="background:var(--bad)">لم تُصب</span>')
    verdict = (f'<div class="verdict">{monogram(rnd.author, who)}<div>'
               f'<div class="eyebrow">كان محدّثك</div><h2>{escape(who)}</h2></div>{badge}</div>')
    cols = []
    if has_detector and rnd.clues:
        at = res["detective_solved_at"]
        head = (f"عرفه بعد السؤال {ar(at)} ولم يتراجع." if at else "لم يستقر على الإجابة الصحيحة.")
        steps = []
        for i, c in enumerate(rnd.clues, 1):
            segs = "".join(f'<div class="seg" style="flex:{p:.3f};background:{AUTHOR_COLORS.get(a, "#999")}"></div>'
                           for a, p in sorted(c.detective.items()))
            steps.append(f'<div class="step"><span>بعد {ar(i)}</span><div style="display:flex;gap:2px">{segs}</div></div>')
        legend = "".join(f'<span><i style="background:{AUTHOR_COLORS.get(a, "#999")}"></i>{escape(n)}</span>'
                         for a, n in sorted(names.items()))
        final = meters(rnd.clues[-1].detective, names, rnd.author)
        cols.append(f'<div class="timeline"><div class="eyebrow">🕵️ كاشف الأسلوب</div><p>{head}</p>{"".join(steps)}'
                    f'<div class="legend" style="margin-top:6px">{legend}</div>'
                    f'<div style="margin-top:12px">{final}</div></div>')
    books = sorted({b for c in rnd.clues for b in c.books})
    if books:
        chips = "".join(f'<span class="chip">«{escape(b)}»</span>' for b in books)
        cols.append(f'<div><div class="eyebrow">📚 استند في إجاباته إلى</div><div style="margin-top:6px">{chips}</div></div>')
    grid = f'<div class="grid">{"".join(cols)}</div>' if cols else ""
    return f'<div class="card reveal">{verdict}{grid}<div class="note">{escape(disclaimer)}</div></div>'


def build_game_tab(personas: dict, detector, offline: bool) -> None:
    redactor = Redactor(
        list(personas.values()),
        extra_titles=[c.title for a in personas if (ix := load_index(a)) for c in ix.chunks],
    )
    names = {pid: p.name_ar for pid, p in personas.items()}

    def new_round(difficulty: str, score: dict):
        author = pick_author(list(personas), score.get("last"))
        engine = make_engine(author, offline=offline, **game_engine_kw(difficulty))
        rnd = Round(author, difficulty, engine, redactor, detector)
        return (rnd, {**score, "last": author}, [{"role": "assistant", "content": GREETING}], board_html(rnd, names),
                gr.update(value="", visible=False), gr.update(value=None, interactive=True),
                gr.update(interactive=True))

    def ask(message: str, history: list, rnd: Round | None):
        if not message.strip():
            return history, rnd, gr.update(), ""
        if rnd is None:
            return history, rnd, board_html(None, names, "ابدأ جولة جديدة أولًا."), message
        if not rnd.can_ask:
            return history, rnd, board_html(rnd, names), ""
        try:
            reply = rnd.ask(message).answer
        except Exception as err:  # LLM down, quota, …
            reply = f"⚠️ تعذّر الاتصال بالنموذج اللغوي ({type(err).__name__})."
        history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]
        return history, rnd, board_html(rnd, names), ""

    def guess(choice: str | None, rnd: Round | None, score: dict):
        if rnd is None or rnd.over:
            return rnd, score, gr.update(), gr.update(), gr.update(), gr.update()
        if not choice:
            return rnd, score, board_html(rnd, names, "اختر كاتبًا أولًا."), gr.update(), gr.update(), gr.update()
        res = rnd.make_guess(choice)
        score = {**score, "total": score["total"] + res["points"], "rounds": score["rounds"] + 1,
                 "correct": score["correct"] + res["correct"]}
        card = reveal_html(rnd, res, names, personas[rnd.author].disclaimer, detector is not None)
        return (rnd, score, board_html(rnd, names), gr.update(value=card, visible=True), scoreboard_html(score),
                gr.update(interactive=False))

    def voice(history: list, on: bool, rnd: Round | None):
        """The last answer, read aloud in the shared "mysterious writer" voice (None = stay silent)."""
        if not on or rnd is None or not history or history[-1]["role"] != "assistant":
            return None
        text = message_text(history[-1]["content"])
        if not text or text.startswith("⚠️"):
            return None
        path = tts.speak(text)
        return str(path) if path else None

    rnd_state = gr.State(None)
    score_state = gr.State({"total": 0, "rounds": 0, "correct": 0, "last": None})

    gr.HTML('<p class="intro">أحد الأدباء يختبئ خلف الصورة. حاوره، ثم خمّن من هو. '
            "كل سؤال يكشف الصورة قليلًا… لكنه يُنقص جائزتك.</p>")
    with gr.Row(equal_height=False, elem_classes="controls"):
        difficulty = gr.Radio(DIFF_CHOICES, value="easy", show_label=False, elem_classes=["cards-radio", "segmented"],
                              scale=3, container=False)
        start = gr.Button("جولة جديدة", variant="primary", scale=1, min_width=150, elem_classes="start")
    reveal = gr.HTML(visible=False)
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=260):
            score_md = gr.HTML(scoreboard_html(score_state.value))
            board = gr.HTML(board_html(None, names))
        with gr.Column(scale=3, min_width=320):
            chat = gr.Chatbot(height=470, rtl=True, show_label=False, elem_classes="chat", layout="bubble",
                              placeholder="<div class='empty'>ابدأ جولة جديدة… ثم اسأل ما شئت.</div>")
            box = gr.Textbox(placeholder="اسأله عن الحب، الموت، المدينة، الكتابة…", rtl=True, show_label=False,
                             submit_btn="إرسال", elem_classes="composer")
            with gr.Row(elem_classes="suggestions"):
                chips = [gr.Button(s, size="sm") for s in SUGGESTIONS]
            with gr.Row(elem_classes="voice-row", visible=tts.enabled()):
                voice_on = gr.Checkbox(value=True, label="🔊 صوت الكاتب", scale=1, min_width=140)
                audio = gr.Audio(autoplay=True, interactive=False, show_label=False, scale=4, elem_classes="voice")
            with gr.Group(elem_classes="guess-panel"):
                pick = gr.Radio([(n, pid) for pid, n in names.items()], label="من تظنه؟", elem_classes="cards-radio")
                guess_btn = gr.Button("خمّن", variant="primary")

    start.click(new_round, [difficulty, score_state],
                [rnd_state, score_state, chat, board, reveal, pick, guess_btn]).then(
        voice, [chat, voice_on, rnd_state], audio)
    box.submit(ask, [box, chat, rnd_state], [chat, rnd_state, board, box]).then(
        voice, [chat, voice_on, rnd_state], audio)
    for chip in chips:
        chip.click(lambda s: s, chip, box).then(ask, [box, chat, rnd_state], [chat, rnd_state, board, box]).then(
            voice, [chat, voice_on, rnd_state], audio)
    guess_btn.click(guess, [pick, rnd_state, score_state],
                    [rnd_state, score_state, board, reveal, score_md, guess_btn]).then(
        None, js="() => setTimeout(() => document.querySelector('.reveal')?.scrollIntoView("
                 "{behavior: 'smooth', block: 'center'}), 150)")
