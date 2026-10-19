"""Text preprocessing operations (requirement 4) as small, composable steps.

Operations (each can be switched on/off, which is what experiment E2 ablates):
  1. cleaning            Unicode NFKC, tatweel removal, whitespace            (always on)
  2. diacritic removal   strip tashkeel (Hindawi text is fully vowelled)
  3. letter normalization  unify alef forms (أإآ→ا) and ى→ي
  4. tokenization        keep Arabic-letter tokens only (drops punctuation/digits)
  5. stop-word removal   drop function words
  6. stemming            ISRI root-based stemmer (NLTK)
  +  function-word mode  keep ONLY stop-words → a content-free, style-only view of the text
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from sklearn.base import BaseEstimator, TransformerMixin

from ..data.normalize import clean, for_index, strip_diacritics

TOKEN = re.compile(r"[ء-ي]+")

_RAW_STOPWORDS = """
في من على إلى الى عن أن إن أنّ إنّ ما لا لم لن لما ليس ليست كان كانت كانوا كانا يكون تكون
هذا هذه هذان هذين هاتان هؤلاء ذلك تلك أولئك الذي التي الذين اللذان اللاتي
هو هي هم هن هما أنا نحن أنت أنتم أنتن كل بعض غير بين حتى عند عندما إذا اذا إذ ثم أو أم لكن بل
قد كما كيف لماذا متى أين أي أيّ ماذا مع منذ حيث حين بعد قبل فوق تحت أمام خلف دون سوى إلا الا
فقط أيضا هنا هناك هكذا جدا لقد وقد فقد به بها بهم له لها لهم لك لي لنا منه منها منهم عنه عنها
فيه فيها فيهم عليه عليها عليهم إليه اليه إليها بذلك لذلك ولكن وما ولا ومن وهو وهي وكان
ذات ذو أحد إحدى كلا كلتا عنها لدى لديه لديها نحو مثل مثله بعد
"""

# Stored in the same normalized form the pipeline produces, so matching is exact.
STOPWORDS: frozenset[str] = frozenset(for_index(w) for w in _RAW_STOPWORDS.split())


@dataclass(frozen=True)
class PreprocessConfig:
    strip_diacritics: bool = True
    normalize_letters: bool = True
    tokenize: bool = False
    remove_stopwords: bool = False
    stem: bool = False
    keep_only_stopwords: bool = False


PRESETS: dict[str, PreprocessConfig] = {
    "raw": PreprocessConfig(strip_diacritics=False, normalize_letters=False),
    "norm": PreprocessConfig(),
    "tokens": PreprocessConfig(tokenize=True),
    "no_stopwords": PreprocessConfig(tokenize=True, remove_stopwords=True),
    "stem": PreprocessConfig(tokenize=True, stem=True),
    "no_stopwords_stem": PreprocessConfig(tokenize=True, remove_stopwords=True, stem=True),
    "function_words": PreprocessConfig(tokenize=True, keep_only_stopwords=True),
}


@lru_cache(maxsize=1)
def _stemmer():
    from nltk.stem.isri import ISRIStemmer

    return ISRIStemmer()


@lru_cache(maxsize=300_000)
def stem_word(word: str) -> str:
    return _stemmer().stem(word)


def preprocess(text: str, cfg: PreprocessConfig) -> str:
    text = clean(text)
    token_ops = cfg.tokenize or cfg.remove_stopwords or cfg.stem or cfg.keep_only_stopwords
    if cfg.strip_diacritics or token_ops:
        text = strip_diacritics(text)
    if cfg.normalize_letters or token_ops:  # stop-word/stem matching needs normalized letters
        text = for_index(text, diacritics=False)
    if not token_ops:
        return text
    tokens = TOKEN.findall(text)
    if cfg.keep_only_stopwords:
        tokens = [t for t in tokens if t in STOPWORDS]
    elif cfg.remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if cfg.stem:
        tokens = [stem_word(t) for t in tokens]
    return " ".join(tokens)


class Preprocessor(BaseEstimator, TransformerMixin):
    """sklearn step so a preset name is just another hyper-parameter of the pipeline."""

    def __init__(self, preset: str = "norm"):
        self.preset = preset

    def fit(self, X, y=None):
        if self.preset not in PRESETS:
            raise ValueError(f"unknown preprocessing preset {self.preset!r}; choose from {list(PRESETS)}")
        return self

    def transform(self, X):
        cfg = PRESETS[self.preset]
        return [preprocess(t, cfg) for t in X]
