"""The game's voice: text cleanup, caching, and silence without a key (no network calls)."""
from awlad_haretna import tts


def test_clean_hides_names_and_drops_noise():
    out = tts.clean("قال **▒▒▒** في كتابه [2]:  إن الحياة   قصيرة.")
    assert "▒" not in out and "[2]" not in out and "*" not in out
    assert "…" in out and "  " not in out


def test_clean_cuts_long_answers_at_a_sentence_end():
    text = ("جملة قصيرة هنا. " * 60).strip()
    out = tts.clean(text, limit=100)
    assert len(out) <= 100 and out.endswith(".")


def test_no_key_means_silence(monkeypatch, tmp_path):
    monkeypatch.setattr(tts, "_env", lambda: {"key": "", "voice": "v", "model": "m"})
    assert tts.speak("مرحبا", cache_dir=tmp_path) is None


def test_cached_clip_is_reused_without_a_request(monkeypatch, tmp_path):
    import hashlib

    monkeypatch.setattr(tts, "_env", lambda: {"key": "k", "voice": "v", "model": "m"})
    digest = hashlib.sha256("v|m|مرحبا".encode()).hexdigest()[:24]
    (tmp_path / f"{digest}.mp3").write_bytes(b"mp3")

    def no_network(*a, **k):
        raise AssertionError("should not call the API")

    import httpx

    monkeypatch.setattr(httpx, "post", no_network)
    assert tts.speak("مرحبا", cache_dir=tmp_path).read_bytes() == b"mp3"
