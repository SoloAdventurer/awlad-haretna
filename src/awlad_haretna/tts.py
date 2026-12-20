"""Text-to-speech for the guessing game: one shared "mysterious writer" voice (ElevenLabs).

Configured in .env (git-ignored):
    TTS_KEY        ElevenLabs API key (needs only the Text to Speech permission)
    TTS_VOICE_ID   optional, default: Bill (old, wise-sounding premade voice)
    TTS_MODEL      optional, default: eleven_multilingual_v2 (speaks Arabic)

Every clip is cached by (voice, model, text), so the same answer is never paid for twice.
Without a key, or if the service fails, `speak` returns None and the game stays text-only.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from .config import ROOT

DEFAULT_VOICE = "pqHfZKP75CvOlQylNhV4"  # "Bill - Wise, Mature, Balanced"
DEFAULT_MODEL = "eleven_multilingual_v2"
API = "https://api.elevenlabs.io/v1/text-to-speech/{voice}?output_format=mp3_44100_128"
CACHE = ROOT / "runs" / "tts"   # runs/ is git-ignored
MAX_CHARS = 600                 # caps the cost of one answer (ElevenLabs bills per character)

_MASKED = re.compile(r"▒+")
_CITATION = re.compile(r"\[\s*[\d٠-٩]+\s*\]")
_MARKDOWN = re.compile(r"[*_`#>]+")


def _env() -> dict[str, str]:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")  # real environment variables take precedence
    except ImportError:
        pass
    return {"key": os.getenv("TTS_KEY", ""), "voice": os.getenv("TTS_VOICE_ID") or DEFAULT_VOICE,
            "model": os.getenv("TTS_MODEL") or DEFAULT_MODEL}


def enabled() -> bool:
    return bool(_env()["key"])


def clean(text: str, limit: int = MAX_CHARS) -> str:
    """What the voice reads: hidden names become a pause; citations and markdown are dropped; long answers
    are cut at the last sentence end before `limit`."""
    text = _MASKED.sub("…", text)
    text = _CITATION.sub("", text)
    text = _MARKDOWN.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        cut = text[:limit]
        end = max(cut.rfind(c) for c in ".!؟?…")
        text = cut[: end + 1] if end > limit // 2 else cut.rsplit(" ", 1)[0] + "…"
    return text


def speak(text: str, cache_dir: Path = CACHE, timeout: float = 60.0) -> Path | None:
    """MP3 of `text` in the shared voice, or None (no key, empty text, or the service failed)."""
    env = _env()
    text = clean(text)
    if not env["key"] or not text:
        return None
    digest = hashlib.sha256(f"{env['voice']}|{env['model']}|{text}".encode()).hexdigest()[:24]
    out = cache_dir / f"{digest}.mp3"
    if out.exists():
        return out
    import httpx

    try:
        r = httpx.post(API.format(voice=env["voice"]), headers={"xi-api-key": env["key"]},
                       json={"text": text, "model_id": env["model"]}, timeout=timeout)
        r.raise_for_status()
    except httpx.HTTPError:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    out.write_bytes(r.content)
    return out
