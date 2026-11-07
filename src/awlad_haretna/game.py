"""«من أنا؟» — guess which author you are talking to.

A round hides one persona behind a blurred portrait. The persona answers in its style (RAG on, because
retrieval measurably improves style — reports/STYLE_FIDELITY.md) but must not name itself, its books or
its characters; a redactor masks any that slip through. The player has MAX_QUESTIONS questions and one
guess. Meanwhile the style classifier ("the AI detective") guesses after every answer, so at the end the
player can compare themselves with it.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from .persona import Persona

MAX_QUESTIONS = 10
MASK = "▒▒▒"
DIFFICULTIES = ("easy", "hard")

GREETING = "أهلًا بك. سلني ما شئت، وحاول أن تعرف من أكون."
NEUTRAL_CUTOFF = "هذا أمرٌ جاء بعد زمني، فلا علم لي به."

_RULES_COMMON = """
## قواعد لعبة «من أنا؟» (مقدَّمة على كل ما سبق)
المحاور يحاول أن يخمّن هويتك من حديثك.
- لا تذكر اسمك ولا لقبك أبدًا، ولا عناوين كتبك، ولا أسماء شخصياتك.
- إن سُئلت «من أنت؟» أو «هل أنت فلان؟» فلا تؤكد ولا تنفِ، وقل بلطف إن هذا سرّ اللعبة، ثم تابع الحديث بأسلوبك.
- إن سُئلت هل أنت إنسان حقيقي، فقل إنك محاكاة بالذكاء الاصطناعي لأحد الأدباء، دون أن تسمّيه.
- لا تذكر سنة ميلادك ولا سنة وفاتك.
- لا تضع أرقام المقاطع مثل [١] في إجابتك.
"""
_RULES_HARD = """- لا تذكر أي تفصيل من سيرتك يدل عليك: لا أماكن ولا تواريخ ولا وظائف ولا جوائز ولا أشخاص عرفتهم ولا ما أصابك في جسدك.
- دع أسلوبك وطريقة تفكيرك وحدهما يدلّان عليك.
"""
_RULES_EASY = "- يجوز أن تتحدث عن حياتك وأفكارك بعبارات عامة.\n"


def game_rules(difficulty: str) -> str:
    return _RULES_COMMON + (_RULES_HARD if difficulty == "hard" else _RULES_EASY)


def game_engine_kw(difficulty: str) -> dict:
    """ChatEngine settings for a round. Hard mode also removes the persona card's biography and sourced
    opinions from the prompt: the model otherwise repeats signature lines («التعليم كالماء والهواء»)."""
    return {"extra_system": game_rules(difficulty),
            "prompt_options": {"cutoff": NEUTRAL_CUTOFF, "style_only": difficulty == "hard"}}


# ---------------------------------------------------------------- redaction
_MARKS = "[ؐ-ًؚ-ٰٟـ]*"  # diacritics + tatweel, optional after every letter
_LETTER = {"ا": "[اأإآ]", "أ": "[اأإآ]", "إ": "[اأإآ]", "آ": "[اأإآ]", "ي": "[يى]", "ى": "[يى]", "ة": "[ةه]", "ه": "[ةه]"}
_CITATION = re.compile(r"\s?\[[\d٠-٩,،\s]+\]")
_YEAR = re.compile(r"(?<![\d٠-٩])(?:1[6-9]|20|١[٦-٩]|٢٠)[\d٠-٩]{2}(?![\d٠-٩])")


def _fuzzy(term: str) -> str:
    """Regex for `term` that ignores diacritics/tatweel and alef/ya/ta-marbuta spelling variants."""
    out = []
    for ch in term.strip():
        out.append(r"\s+" if ch.isspace() else _LETTER.get(ch, re.escape(ch)) + _MARKS)
    return "".join(out)


def _word(terms: list[str]) -> re.Pattern | None:
    """Whole-word match, allowing attached proclitics (و/ف then ب/ل/ك). Longest terms first."""
    terms = {t.strip() for t in terms if t and t.strip()}
    terms |= {t[1:] for t in terms if t.startswith("ال")}  # ل + الحمير is written للحمير
    if not terms:
        return None
    alt = "|".join(map(_fuzzy, sorted(terms, key=len, reverse=True)))
    return re.compile(r"(?<!\w)([وف]?[بلك]?)(?:" + alt + r")(?!\w)")


class Redactor:
    """Masks giveaways pooled from ALL personas, so a mask is no clue about who is speaking."""

    def __init__(self, personas: list[Persona], extra_titles: list[str] = ()):
        always, works, hard = [], list(extra_titles), []
        for p in personas:
            g = p.card.get("game", {})
            always += [p.name_ar, *g.get("names", []), *g.get("characters", [])]
            works += g.get("works", [])
            hard += g.get("hard", [])
        self._always = _word(always)
        self._hard = _word(hard)
        titles = sorted({t.strip() for t in works if t and t.strip()}, key=len, reverse=True)
        alt = "|".join(map(_fuzzy, titles)) or "(?!)"
        # titles are often ordinary words («الأيام», «لحظات»), so only mask them when quoted
        self._title = re.compile(r"([«\"“])\s*(?:" + alt + r")\s*([»\"”])")

    def __call__(self, text: str, difficulty: str = "easy") -> str:
        text = _CITATION.sub("", text)
        text = self._title.sub(lambda m: f"{m.group(1)}{MASK}{m.group(2)}", text)
        text = self._always.sub(lambda m: m.group(1) + MASK, text) if self._always else text
        if difficulty == "hard":
            text = self._hard.sub(lambda m: m.group(1) + MASK, text) if self._hard else text
            text = _YEAR.sub(MASK, text)
        return text


# ---------------------------------------------------------------- scoring
def points(correct: bool, questions_asked: int) -> int:
    """10 points for a correct guess after one question, down to 1 after MAX_QUESTIONS; 0 if wrong."""
    return max(1, MAX_QUESTIONS + 1 - max(1, questions_asked)) if correct else 0


def blur_px(questions_asked: int, start: float = 28.0, end: float = 6.0) -> float:
    """The portrait sharpens with every question but stays blurred until the reveal."""
    frac = min(questions_asked, MAX_QUESTIONS) / MAX_QUESTIONS
    return round(start + (end - start) * frac, 1)


def pick_author(authors: list[str], last: str | None = None, rng: random.Random | None = None) -> str:
    rng = rng or random
    pool = [a for a in authors if a != last] or list(authors)
    return rng.choice(pool)


# ---------------------------------------------------------------- a round
@dataclass
class Clue:
    question: str
    answer: str          # redacted, as shown to the player
    detective: dict      # classifier probabilities on all answers so far ({} if no classifier)
    books: list[str]


@dataclass
class Round:
    author: str
    difficulty: str
    engine: object
    redactor: Redactor
    detector: object | None = None
    clues: list[Clue] = field(default_factory=list)
    guess: str | None = None

    @property
    def asked(self) -> int:
        return len(self.clues)

    @property
    def over(self) -> bool:
        return self.guess is not None

    @property
    def can_ask(self) -> bool:
        return not self.over and self.asked < MAX_QUESTIONS

    def ask(self, question: str) -> Clue:
        if not self.can_ask:
            raise RuntimeError("round is over or out of questions")
        turn = self.engine.ask(question)
        answer = self.redactor(turn.assistant, self.difficulty)
        transcript = " ".join([c.answer for c in self.clues] + [answer]).replace(MASK, " ")
        detective = self.detector.proba(transcript) if self.detector else {}
        clue = Clue(question, answer, detective, sorted({h.chunk.title for h in turn.hits}))
        self.clues.append(clue)
        return clue

    def make_guess(self, author: str) -> dict:
        if self.over:
            raise RuntimeError("already guessed")
        self.guess = author
        correct = author == self.author
        return {"correct": correct, "points": points(correct, self.asked), "answer": self.author,
                "detective_solved_at": self.detective_solved_at()}

    def detective_solved_at(self) -> int | None:
        """First question after which the detective's top guess was right and stayed right."""
        solved = None
        for i, c in enumerate(self.clues, 1):
            ok = bool(c.detective) and max(c.detective, key=c.detective.get) == self.author
            solved = (solved or i) if ok else None
        return solved
