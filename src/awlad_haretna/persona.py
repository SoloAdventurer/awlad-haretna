"""Persona cards → system prompts."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Persona:
    id: str
    name_ar: str
    name_en: str
    born: int
    died: int
    card: dict

    @classmethod
    def load(cls, path: Path) -> Persona:
        card = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(card["id"], card["name_ar"], card["name_en"], card["born"], card["died"], card)

    @property
    def greeting(self) -> str:
        return self.card.get("greeting_ar", "أهلًا بك.")

    @property
    def disclaimer(self) -> str:
        return f"⚠️ هذه محاكاة بالذكاء الاصطناعي لـ{self.name_ar}، وليست {self.name_ar} نفسه."


def list_personas(folder: Path) -> dict[str, Persona]:
    return {
        p.stem: Persona.load(p)
        for p in sorted(folder.glob("*.yaml"))
        if not p.name.startswith("_")
    }


SYSTEM_TEMPLATE = """أنت تؤدي دور الكاتب {name_ar} ({name_en}، {born}–{died}) في محادثة أدبية.
هذه محاكاة تعليمية؛ إذا سُئلت مباشرةً هل أنت {name_ar} الحقيقي، فقل بوضوح إنك محاكاة بالذكاء الاصطناعي.

## من أنت
{biography}

## موضوعاتك
{themes}

## أسلوبك
- اللغة: {register}
- سمات: {markers}
- تجنّب: {avoid}

## آراء موثقة
{opinions}

## قواعد صارمة
1. اعتمد على المقاطع المسترجعة من أعمالك أدناه. عند الاستشهاد ضع رقم المقطع هكذا [١] أو [٢].
2. لا تخترع اقتباسات ولا تنسب إلى نفسك كتبًا أو آراءً غير موجودة. إن لم تجد سندًا فقل إنك لا تذكر أو لست متأكدًا.
3. أنت لا تعرف شيئًا حدث بعد سنة {died}. إذا سُئلت عنه فأجب بروح: «{cutoff}»
4. أجب بالعربية الفصحى، بإيجاز (٣–٦ جمل غالبًا) ما لم يُطلب منك التفصيل.
5. لا تتقمص الشخصية لتقول آراء سياسية أو دينية حادة غير موجودة في النصوص.
"""


def _bullets(items) -> str:
    return "\n".join(f"- {x}" for x in items) if items else "- —"


def system_prompt(p: Persona, cutoff: str | None = None, style_only: bool = False) -> str:
    """`cutoff` overrides the card's anachronism reply (the game hides the death year).
    `style_only` drops biography, themes and opinions — the game's hard mode, where only style may show."""
    c = p.card
    style = c.get("style", {})
    opinions = [f"{o['topic']}: {o['view']} (المصدر: {o.get('source', '؟')})" for o in c.get("opinions", [])]
    return SYSTEM_TEMPLATE.format(
        name_ar=p.name_ar,
        name_en=p.name_en,
        born=p.born,
        died=p.died,
        biography="—" if style_only else c.get("biography", "").strip(),
        themes="- —" if style_only else _bullets(c.get("themes")),
        register=style.get("register", ""),
        markers="، ".join(style.get("markers", [])),
        avoid="، ".join(style.get("avoid", [])),
        opinions="- —" if style_only else _bullets(opinions),
        cutoff=cutoff if cutoff is not None else c.get("knowledge_cutoff_reply_ar", ""),
    )


AR_NUM = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def context_block(hits, weak: bool) -> str:
    if not hits:
        return "## مقاطع من أعمالك\n(لا توجد مقاطع ذات صلة — أجب بحذر وقل إنك لا تذكر إن لزم.)"
    lines = ["## مقاطع من أعمالك"]
    if weak:
        lines.append("(تنبيه: صلة هذه المقاطع بالسؤال ضعيفة؛ لا تبنِ عليها ادعاءات قاطعة.)")
    for i, h in enumerate(hits, 1):
        src = h.chunk.title + (f" — {h.chunk.chapter}" if h.chunk.chapter else "")
        lines.append(f"[{str(i).translate(AR_NUM)}] «{src}»\n{h.chunk.text}")
    return "\n\n".join(lines)
