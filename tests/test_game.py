"""«من أنا؟» game: redaction, scoring, and a full round with the offline LLM."""
import pytest

from awlad_haretna.chat import ChatEngine
from awlad_haretna.config import path_for
from awlad_haretna.game import (
    MASK,
    MAX_QUESTIONS,
    NEUTRAL_CUTOFF,
    Redactor,
    Round,
    blur_px,
    game_engine_kw,
    game_rules,
    pick_author,
    points,
)
from awlad_haretna.llm import EchoLLM
from awlad_haretna.persona import list_personas

PERSONAS = list_personas(path_for("personas"))


@pytest.fixture(scope="module")
def redact():
    return Redactor(list(PERSONAS.values()), extra_titles=["لحظات"])


@pytest.mark.parametrize("text, difficulty, expected", [
    ("أنا نَجِيبُ مَحْفُوظ، كتبت «أولاد حارتنا» [٢].", "easy", f"أنا {MASK}، كتبت «{MASK}»."),
    # quoted title masked, the same word used normally is kept
    ("كتب «الأيام»، وفي تلك الأيام كنت صغيرًا.", "easy", f"كتب «{MASK}»، وفي تلك الأيام كنت صغيرًا."),
    # names inside longer words are not touched
    ("بالتوفيق يا صديقي، والطهارة من الإيمان.", "easy", "بالتوفيق يا صديقي، والطهارة من الإيمان."),
    # proclitics stay, ل + الحمير → للحمير is recognised
    ("وللحمير حكمة، ولحماري رأي.", "hard", f"ول{MASK} حكمة، ول{MASK} رأي."),
    # biography and years only on hard
    ("درست في الأزهر سنة ١٩١٤.", "easy", "درست في الأزهر سنة ١٩١٤."),
    ("درست في الأزهر سنة ١٩١٤.", "hard", f"درست في {MASK} سنة {MASK}."),
])
def test_redactor(redact, text, difficulty, expected):
    assert redact(text, difficulty) == expected


def test_masks_are_pooled_across_authors(redact):
    # Mahfouz mentioning Taha Hussein is masked too, so masks don't tell you who is NOT speaking
    assert MASK in redact("تعلمت كثيرًا من طه حسين.")


def test_points_and_blur():
    assert points(True, 1) == 10 and points(True, MAX_QUESTIONS) == 1 and points(False, 3) == 0
    assert blur_px(0) > blur_px(5) > blur_px(MAX_QUESTIONS) > 0  # never fully sharp before the reveal


def test_pick_author_avoids_repeat():
    assert {pick_author(["a", "b"], last="a") for _ in range(20)} == {"b"}
    assert pick_author(["a"], last="a") == "a"


def test_game_prompt_hides_death_year_and_hard_mode_is_style_only():
    p = PERSONAS["taha_hussein"]
    for difficulty in ("easy", "hard"):
        engine = ChatEngine(p, None, EchoLLM(), use_retrieval=False, **game_engine_kw(difficulty))
        sys = engine.build_messages("سؤال", [])[0]["content"]
        assert p.card["knowledge_cutoff_reply_ar"] not in sys and NEUTRAL_CUTOFF in sys
        assert "من أنا" in sys
        signature = "كالماء والهواء"  # in the card's biography
        assert (signature in sys) == (difficulty == "easy")
    assert "أسلوبك وطريقة تفكيرك" in game_rules("hard")


class FakeDetector:
    def __init__(self, sequence):
        self.sequence = iter(sequence)

    def proba(self, text):
        top = next(self.sequence)
        return {a: (0.8 if a == top else 0.1) for a in ("hakim", "mahfouz", "taha_hussein")}


def test_round_flow(redact):
    engine = ChatEngine(PERSONAS["mahfouz"], None, EchoLLM(), use_retrieval=False, **game_engine_kw("easy"))
    rnd = Round("mahfouz", "easy", engine, redact,
                FakeDetector(["hakim", "mahfouz", "hakim", "mahfouz", "mahfouz"]))
    for q in ["هل أنت نجيب محفوظ؟", "ما الحب؟", "ما الموت؟", "والمدينة؟", "والزمن؟"]:
        clue = rnd.ask(q)
    assert MASK in rnd.clues[0].answer  # the echo repeats the name back; it gets masked
    assert rnd.detective_solved_at() == 4  # right at 2, wrong at 3, right from 4 on
    res = rnd.make_guess("mahfouz")
    assert res == {"correct": True, "points": points(True, 5), "answer": "mahfouz", "detective_solved_at": 4}
    assert rnd.over and not rnd.can_ask
    with pytest.raises(RuntimeError):
        rnd.ask("سؤال آخر")
    with pytest.raises(RuntimeError):
        rnd.make_guess("hakim")
    assert clue.books == []


def test_round_question_limit(redact):
    engine = ChatEngine(PERSONAS["hakim"], None, EchoLLM(), use_retrieval=False)
    rnd = Round("hakim", "hard", engine, redact)
    for i in range(MAX_QUESTIONS):
        rnd.ask(f"سؤال {i}")
    assert not rnd.can_ask and not rnd.over and rnd.detective_solved_at() is None
    assert rnd.make_guess("taha_hussein")["points"] == 0
