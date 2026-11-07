"""RAG chat engine: retrieve from one author's index, build prompt, call LLM."""
from __future__ import annotations

from dataclasses import dataclass, field

from .persona import Persona, context_block, system_prompt
from .retrieval.index import AuthorIndex, Hit


@dataclass
class Turn:
    user: str
    assistant: str
    hits: list[Hit] = field(default_factory=list)


class ChatEngine:
    def __init__(
        self,
        persona: Persona,
        index: AuthorIndex | None,
        llm,
        *,
        top_k: int = 5,
        min_score: float = 0.25,
        history_turns: int = 6,
        use_retrieval: bool = True,   # False = "prompt-only" ablation
        extra_system: str = "",       # appended to the system prompt (e.g. game rules)
        prompt_options: dict | None = None,  # passed to system_prompt (cutoff=…, style_only=…)
    ):
        self.persona = persona
        self.index = index
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score
        self.history_turns = history_turns
        self.use_retrieval = use_retrieval
        self.extra_system = extra_system
        self.prompt_options = prompt_options or {}
        self.history: list[Turn] = []

    def retrieve(self, question: str) -> list[Hit]:
        if not (self.use_retrieval and self.index):
            return []
        # include the previous user turn so follow-ups ("and why?") still retrieve well
        q = (self.history[-1].user + " " + question) if self.history else question
        return self.index.search(q, self.top_k)

    def build_messages(self, question: str, hits: list[Hit]) -> list[dict]:
        sys = system_prompt(self.persona, **self.prompt_options)
        if self.extra_system:
            sys += "\n" + self.extra_system
        if self.use_retrieval:
            weak = not hits or max(h.score for h in hits) < self.min_score
            sys += "\n\n" + context_block(hits, weak)
        msgs = [{"role": "system", "content": sys}]
        for t in self.history[-self.history_turns :]:
            msgs += [{"role": "user", "content": t.user}, {"role": "assistant", "content": t.assistant}]
        msgs.append({"role": "user", "content": question})
        return msgs

    def ask(self, question: str) -> Turn:
        hits = self.retrieve(question)
        answer = self.llm.chat(self.build_messages(question, hits))
        turn = Turn(question, answer, hits)
        self.history.append(turn)
        return turn

    def reset(self) -> None:
        self.history.clear()
