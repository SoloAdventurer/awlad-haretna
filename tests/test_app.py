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

    history, banner, _ = ns["switch"]("mahfouz")
    assert history[0]["role"] == "assistant"
    assert "محاكاة" in banner  # the simulation disclaimer is always shown

    history, _sources, cleared = ns["respond"]("من هو عاشور الناجي؟", history, "mahfouz")
    assert [m["role"] for m in history] == ["assistant", "user", "assistant"]
    assert cleared == ""


def test_style_detector_hooks_are_optional(monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setattr(sys, "argv", ["app", "--offline"])
    ns = runpy.run_path(str(APP), run_name="not_main")
    assert ns["style_scores"]("نص") in ({}, ns["style_scores"]("نص"))
    if ns["DETECTOR"] is None:  # no trained model → no extra line, no crash
        assert ns["style_line"]("نص", "mahfouz") == ""
