"""Smoke test for the Gradio UI — catches Gradio API changes (e.g. the 6.0 breaking changes)."""
import runpy
import sys
from pathlib import Path

import pytest

pytest.importorskip("gradio")

APP = Path(__file__).resolve().parents[1] / "app" / "app.py"


def test_ui_builds_and_handlers_work(monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setattr(sys, "argv", ["app", "--offline"])
    ns = runpy.run_path(str(APP), run_name="not_main")

    engine, history, header, _ = ns["switch"]("mahfouz")
    assert history[0]["role"] == "assistant"
    assert "محاكاة" in header  # the simulation disclaimer is always shown

    history, _sources, cleared = ns["respond"]("من هو عاشور الناجي؟", history, engine)
    assert [m["role"] for m in history] == ["assistant", "user", "assistant"]
    assert cleared == ""

    other, *_ = ns["switch"]("mahfouz")  # every session gets its own conversation
    assert other is not engine and other.history == [] and len(engine.history) == 1


def test_game_tab_html_pieces(monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setattr(sys, "argv", ["app", "--offline"])
    runpy.run_path(str(APP), run_name="not_main")  # puts app/ on sys.path
    import game_tab

    names = {"hakim": "توفيق الحكيم"}
    assert "؟" in game_tab.board_html(None, names)          # hidden portrait before a round
    assert "<script" not in game_tab.board_html(None, names, "<script>x</script>")  # notes are escaped


def test_hidden_portrait_never_sends_the_sharp_photo(monkeypatch, tmp_path):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setattr(sys, "argv", ["app", "--offline"])
    runpy.run_path(str(APP), run_name="not_main")
    import game_tab
    import ui
    from PIL import Image

    Image.new("RGB", (60, 80), "#c98b6b").save(tmp_path / "hakim.png")
    monkeypatch.setattr(ui, "PORTRAITS", tmp_path)
    ui.portrait_url.cache_clear()
    sharp = ui.portrait_url("hakim")
    assert sharp.startswith("data:image/png")
    assert sharp not in game_tab.portrait_html("hakim", 12)                     # silhouette while hidden
    assert sharp not in game_tab.portrait_html("hakim", 12, progressive=True)   # blurred copy, not the original
    assert "image/jpeg" in game_tab.portrait_html("hakim", 12, progressive=True)
    assert sharp in game_tab.portrait_html("hakim", 0, "توفيق الحكيم")          # the reveal shows it
    assert not game_tab.all_portraits({"hakim": "", "mahfouz": ""})            # one photo missing → no blur-reveal
    ui.portrait_url.cache_clear()


def test_style_detector_hooks_are_optional(monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setattr(sys, "argv", ["app", "--offline"])
    ns = runpy.run_path(str(APP), run_name="not_main")
    assert ns["style_scores"]("نص") in ({}, ns["style_scores"]("نص"))
    if ns["DETECTOR"] is None:  # no trained model → no meters, no crash
        assert "كاشف الأسلوب" not in ns["sources_html"]([], {}, ns["NAMES"], "mahfouz")


def test_probe_view_without_detector_is_empty(monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setattr(sys, "argv", ["app", "--offline"])
    ns = runpy.run_path(str(APP), run_name="not_main")
    ns["DETECTOR"] = None
    probe_view = ns["probe_view"]
    probe_view.__globals__["DETECTOR"] = None
    assert probe_view("نص عربي") == (None, "")


def test_voice_reads_gradio6_message_parts(monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setattr(sys, "argv", ["app", "--offline"])
    runpy.run_path(str(APP), run_name="not_main")
    import game_tab

    parts = [{"type": "text", "text": "أهلًا بك."}]       # how the browser sends history back in Gradio 6
    assert game_tab.message_text(parts) == "أهلًا بك."
    assert game_tab.message_text("نص") == "نص"
    assert game_tab.message_text(None) == ""
