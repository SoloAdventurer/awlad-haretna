"""Arabic text normalization.

Two levels:
- `clean()`        light cleanup, safe for display and generation (keeps diacritics/spelling).
- `for_index()`    aggressive normalization used ONLY for search/matching.
"""
from __future__ import annotations

import re
import unicodedata

TATWEEL = "ـ"
DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
ALEF_VARIANTS = re.compile(r"[إأآٱ]")
WS = re.compile(r"[ \t ]+")
MANY_NEWLINES = re.compile(r"\n{3,}")
ARABIC_LETTER = re.compile(r"[ء-ي]")


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace(TATWEEL, "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = WS.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


def strip_diacritics(text: str) -> str:
    return DIACRITICS.sub("", text)


def for_index(
    text: str,
    *,
    diacritics: bool = True,
    alef: bool = True,
    ya: bool = True,
    ta_marbuta: bool = False,
) -> str:
    text = clean(text)
    if diacritics:
        text = strip_diacritics(text)
    if alef:
        text = ALEF_VARIANTS.sub("ا", text)
    if ya:
        text = text.replace("ى", "ي")
    if ta_marbuta:
        text = text.replace("ة", "ه")
    return text


def arabic_ratio(text: str) -> float:
    """Share of letters that are Arabic — useful to drop boilerplate/English pages."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(bool(ARABIC_LETTER.match(c)) for c in letters) / len(letters)


# Eastern Arabic digits → Western (for years in metadata)
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def western_digits(text: str) -> str:
    return text.translate(DIGITS)
