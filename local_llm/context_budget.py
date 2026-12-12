"""Бюджет контекста локального RAG (День 28): урезать K, обрезать чанки, сжать, окно.

Модуль не печатает и не вызывает модель: он получает готовую выдачу `Hit`,
вопрос и лимит токенов, а возвращает `ContextPlan` — фрагменты, которые
помещаются в промпт, отдельную сводку отброшенного (если стратегия её пишет)
и оценку израсходованных токенов. Лимит — это весь промпт: системный текст,
вопрос, фрагменты и сводка (§7.3 договора).

Токены оцениваются по длине текста (`CHARS_PER_TOKEN` знаков на токен): у
qwen2.5 на русском это около 2,6 знака (калибровано по `prompt_eval_count`
в окне 28.1), точное число даёт `prompt_eval_count` Ollama — с оценкой его и
сверяет `LocalRagAgent`.

Стратегии:

    drop      — урезать K: оставить первые (самые релевантные) фрагменты;
    truncate  — обрезать чанки: сохранить все, но сократить каждый текст;
    summary   — оставить помещающееся, из отброшенного собрать короткую сводку;
    sliding   — скользящее окно: непрерывный отрезок выдачи, сдвигом к тем,
                которые помещаются целиком.

«Влезает ли» проверяется явно: у промпта с `truncate: false` Ollama вернёт 400
при переполнении (`local_llm/runtime.py`), поэтому обрезка фрагментов на
стороне клиента — единственный способ потерять контекст молча, и она
считается в `ContextPlan.dropped`/`truncated`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Sequence

from rag.schema import Chunk, Hit

# Оценка длины: знаков на токен и постоянная на системный промпт и каркас вопроса.
# 2,6 знака/токен калибровано окном 28.1 по `prompt_eval_count` qwen2.5 на русском
# (оценка промпта расходится с Ollama в пределах ±5%).
CHARS_PER_TOKEN = 2.6
PROMPT_OVERHEAD = 700
MESSAGE_OVERHEAD = 8  # служебные токены одного сообщения chat
MIN_HIT_TOKENS = 30  # меньше — fragment уже не несёт ответа
SUMMARY_TEXT_LIMIT = 200  # знаков от отброшенного фрагмента в сводке

STRATEGIES = ("drop", "truncate", "summary", "sliding")


@dataclass
class ContextPlan:
    """Итог подбора контекста: фрагменты, сводка и израсходованный бюджет."""

    hits: list[Hit] = field(default_factory=list)
    summary: str = ""  # сводка отброшенных фрагментов (стратегия summary)
    tokens_used: int = 0  # оценка всего промпта, токены
    budget: int = 0  # лимит max_tokens, с которым сверялись
    strategy: str = "drop"
    dropped: int = 0  # сколько фрагментов не вошло
    truncated: list[str] = field(default_factory=list)  # chunk_id обрезанных
    fits: bool = True  # промпт укладывается в бюджет
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        """Короткое представление для трассы прогона (без текстов фрагментов)."""
        return {
            "strategy": self.strategy,
            "budget": self.budget,
            "tokens_used": self.tokens_used,
            "hits": len(self.hits),
            "dropped": self.dropped,
            "truncated": list(self.truncated),
            "summary_chars": len(self.summary),
            "fits": self.fits,
            "notes": list(self.notes),
        }


def estimate_tokens(text: str) -> int:
    """Оценить число токенов по длине текста; пустая строка — 0."""
    raw = str(text or "")
    if not raw:
        return 0
    return max(1, int(math.ceil(len(raw) / CHARS_PER_TOKEN)))


def estimate_messages(messages: Sequence[dict]) -> int:
    """Оценить промпт из сообщений chat: текст и служебные токены сообщений."""
    total = 0
    for message in messages or ():
        total += MESSAGE_OVERHEAD + estimate_tokens(message.get("content") or "")
    return total


def fit_context(
    hits: Sequence[Hit],
    question: str,
    *,
    max_tokens: int,
    strategy: str = "drop",
    window: int | None = None,
) -> ContextPlan:
    """Подобрать фрагменты под `max_tokens` выбранной стратегией.

    `hits` — выдача поиска/реранка в порядке релевантности. Возвращает
    `ContextPlan`; исходные `Chunk` не меняются: обрезанный фрагмент — копия
    с укороченным текстом. `window` — размер окна для стратегии `sliding`
    (по умолчанию 3 фрагмента или вся выдача, если она короче).
    """
    strategy = (strategy or "drop").lower()
    if strategy not in STRATEGIES:
        raise ValueError(f"неизвестная стратегия бюджета: {strategy!r}")
    budget = int(max_tokens)
    if budget <= 0:
        raise ValueError("max_tokens должен быть больше нуля")

    items = list(hits or ())
    plan = ContextPlan(budget=budget, strategy=strategy)
    if not items:
        plan.tokens_used = _tokens(question, [], "")
        plan.fits = True
        return plan

    if strategy == "truncate":
        _truncate(items, question, budget, plan)
    elif strategy == "summary":
        _summarise(items, question, budget, plan)
    elif strategy == "sliding":
        _sliding(items, question, budget, plan, window)
    else:
        _drop(items, question, budget, plan)
    return plan


def _tokens(question: str, hits: Sequence[Hit], summary: str) -> int:
    """Оценка промпта: запас, вопрос, заголовки и тексты фрагментов, сводка."""
    total = PROMPT_OVERHEAD + estimate_tokens(question)
    for hit in hits:
        total += _hit_header_tokens(hit) + estimate_tokens(hit.chunk.text)
    if summary:
        total += estimate_tokens(summary)
    return total


def _hit_header_tokens(hit: Hit) -> int:
    """Служебная часть фрагмента в промпте: chunk_id, источник, раздел."""
    chunk = hit.chunk
    return estimate_tokens(f"{chunk.chunk_id}{chunk.source}{chunk.section}") + 12


def _drop(items: list[Hit], question: str, budget: int, plan: ContextPlan) -> None:
    """Урезать K: оставить префикс выдачи, который укладывается в бюджет."""
    chosen: list[Hit] = []
    for hit in items:
        if _tokens(question, [*chosen, hit], "") <= budget:
            chosen.append(hit)
        else:
            break
    _finish(plan, items, chosen, question, "")


def _truncate(items: list[Hit], question: str, budget: int, plan: ContextPlan) -> None:
    """Обрезать чанки: сохранить все, сократив каждый текст до общей доли."""
    fixed = PROMPT_OVERHEAD + estimate_tokens(question)
    headers = sum(_hit_header_tokens(hit) for hit in items)
    available = budget - fixed - headers
    if available <= 0:
        plan.hits = []
        plan.dropped = len(items)
        plan.fits = False
        plan.tokens_used = _tokens(question, [], "")
        plan.notes.append("бюджет меньше служебной части промпта")
        return

    # Пока доля на фрагмент слишком мала, отбрасываем хвост выдачи.
    kept = list(items)
    while kept and available // len(kept) < MIN_HIT_TOKENS:
        kept.pop()
    if not kept:
        _finish(plan, items, [], question, "")
        plan.fits = False
        return
    headers = sum(_hit_header_tokens(hit) for hit in kept)
    available = budget - fixed - headers
    share = max(MIN_HIT_TOKENS, available // len(kept))

    cut_hits: list[Hit] = []
    truncated: list[str] = []
    for hit in kept:
        chars = max(80, int(share * CHARS_PER_TOKEN))
        text = str(hit.chunk.text or "").strip()
        if len(text) > chars:
            text = _cut_words(text, chars)
            truncated.append(hit.chunk.chunk_id)
        cut_hits.append(_with_text(hit, text))
    _finish(plan, items, cut_hits, question, "")
    plan.truncated = truncated


def _summarise(items: list[Hit], question: str, budget: int, plan: ContextPlan) -> None:
    """Оставить помещающееся, а из отброшенного собрать короткую сводку."""
    chosen: list[Hit] = []
    rest: list[Hit] = []
    for hit in items:
        if _tokens(question, [*chosen, hit], "") <= budget:
            chosen.append(hit)
        else:
            rest.append(hit)
    summary = ""
    for hit in rest:
        snippet = _snippet(hit.chunk)
        candidate = f"{summary}\n{snippet}".strip()
        if _tokens(question, chosen, candidate) <= budget:
            summary = candidate
        else:
            break
    _finish(plan, items, chosen, question, summary)
    if rest and not summary:
        plan.notes.append("сводка не поместилась в бюджет")


def _sliding(items: list[Hit], question: str, budget: int, plan: ContextPlan,
             window: int | None) -> None:
    """Непрерывное окно выдачи: сдвиг, пока окно не поместится целиком."""
    start = 0
    size = int(window or min(3, len(items)))
    size = max(1, min(size, len(items)))
    chosen: list[Hit] = []
    while start + size <= len(items):
        part = items[start:start + size]
        if _tokens(question, part, "") <= budget:
            chosen = part
            break
        start += 1
    if not chosen and size > 1:
        # Даже одно окно не влезло: остаётся лучший одиночный фрагмент.
        for hit in items:
            if _tokens(question, [hit], "") <= budget:
                chosen = [hit]
                break
    _finish(plan, items, chosen, question, "")
    if start:
        plan.notes.append(f"окно сдвинуто на {start} фрагмент(ов)")


def _finish(plan: ContextPlan, items: list[Hit], chosen: list[Hit],
            question: str, summary: str) -> None:
    """Записать выбранное в план и посчитать бюджет."""
    plan.hits = list(chosen)
    plan.summary = summary
    plan.dropped = len(items) - len(chosen)
    plan.tokens_used = _tokens(question, chosen, summary)
    plan.fits = bool(chosen) and plan.tokens_used <= plan.budget


def _with_text(hit: Hit, text: str) -> Hit:
    """Копия `Hit` с укороченным текстом фрагмента (исходный `Chunk` цел)."""
    chunk: Chunk = replace(hit.chunk, text=text)
    return Hit(chunk=chunk, score=hit.score, rank=hit.rank, via=hit.via)


def _cut_words(text: str, limit: int) -> str:
    """Обрезать по границе слова и пометить многоточием."""
    if len(text) <= limit:
        return text
    cut = text[: max(1, limit - 1)].rstrip()
    space = cut.rfind(" ")
    if space > limit // 2:
        cut = cut[:space]
    return cut.rstrip(" ,.;:—-") + "…"


def _snippet(chunk: Chunk) -> str:
    """Короткий фрагмент для сводки: источник, раздел и начало текста."""
    text = " ".join(str(chunk.text or "").split())
    if len(text) > SUMMARY_TEXT_LIMIT:
        text = _cut_words(text, SUMMARY_TEXT_LIMIT)
    where = " / ".join(part for part in (chunk.source, chunk.section) if part)
    return f"- {where}: {text}" if where else f"- {text}"
