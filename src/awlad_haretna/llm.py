"""Thin OpenAI-compatible client: works with Ollama, vLLM, LM Studio, OpenRouter, hosted APIs."""
from __future__ import annotations

import os
from collections.abc import Iterator


class LLM:
    def __init__(self, cfg: dict):
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv()  # repo-root .env (git-ignored); real env vars take precedence
        self.cfg = cfg
        self.model = os.getenv(cfg["model_env"], cfg["default_model"])
        self.client = OpenAI(
            base_url=os.getenv(cfg["base_url_env"], "http://localhost:11434/v1"),
            api_key=os.getenv(cfg["api_key_env"], "not-needed-for-local"),
        )

    def chat(self, messages: list[dict], stream: bool = False) -> str | Iterator[str]:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.cfg.get("temperature", 0.7),
            max_tokens=self.cfg.get("max_tokens", 600),
            stream=stream,
        )
        if not stream:
            return resp.choices[0].message.content or ""
        return (c.choices[0].delta.content or "" for c in resp if c.choices)


class EchoLLM:
    """Offline stand-in for tests and demos without a model."""

    model = "echo"

    def chat(self, messages: list[dict], stream: bool = False):
        out = "(وضع تجريبي بلا نموذج) سؤالك كان: " + messages[-1]["content"]
        return iter([out]) if stream else out
