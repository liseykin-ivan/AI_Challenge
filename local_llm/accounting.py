"""Учёт гибридного запроса Дня 30: стоимость, экономия и приватность.

`account_request` считает по готовому ответу и решению роутера, сколько байт
ушло в облако и сколько осталось на устройстве, сколько стоил фактический
облачный вызов и сколько стоило бы отправить в облако всё (`price_for`,
День 8). Приватные поля помечаются отдельно: приватный запрос всегда идёт
локально, а байты его текста и фрагментов остаются на устройстве.

Фактическая стоимость считается по `usage` ответа с учётом кэша префиксов:
cached-токены тарифицируются по `price.cached`, как в `rag.report.cost`
(ревизия 30). Оценка «всё в облако» кэша не предполагает — это верхняя
граница без прогрева.

Облачный tok/s не считается здесь: у API нет `eval_duration`, оценка
`completion/latency` живёт в трассе `router._cloud_answer` (§5.2 договора).
Модуль ничего не печатает.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from day8_tokens import price_for
from rag.cite import build_messages
from rag.schema import RagAnswer

from .context_budget import estimate_messages

if TYPE_CHECKING:  # только для подсказок, без цикла импорта с router.py
    from .router import Request

# Если облачного ответа не было, «всё в облако» оценивается типичным ответом.
CLOUD_COMPLETION_ESTIMATE = 150


def cost_for(model: str, prompt_tokens: int, completion_tokens: int,
             cached_tokens: int = 0) -> dict:
    """Стоимость запроса по `price_for`: доллары и тариф; нет цены — пусто.

    `cached_tokens` — часть `prompt_tokens`, взятая из кэша префиксов: она
    тарифицируется по `price.cached` (как `rag.report.cost`), остальной вход —
    по `price.input`. Оценка «всё в облако» передаёт 0.
    """
    cached = max(0, min(int(cached_tokens), int(prompt_tokens)))
    found = price_for(model)
    if not found:
        return {"usd": 0.0, "tier": "", "known": False,
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "cached_tokens": cached}
    price, tier = found
    fresh = int(prompt_tokens) - cached
    usd = (fresh * price.input + cached * price.cached
           + completion_tokens * price.output) / 1_000_000
    return {"usd": usd, "tier": tier, "known": True,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "cached_tokens": cached}


def account_request(answer: RagAnswer, req: "Request", *, route_used: str,
                    cloud_model: str) -> dict:
    """Поля/байты приватности, фактическая стоимость и экономия одного запроса.

    Вход — вопрос и всё вложение (если оно есть). В облако уходит вопрос и
    выбранные фрагменты (RAG/вложение) либо вопрос с полным текстом (plain);
    `bytes_kept_device` — байты входа, которые в облако не ушли. Приватные
    байты включают текст вложения, а не только имена полей.
    """
    text_bytes = len(req.text.encode("utf-8")) + len(req.context.encode("utf-8"))
    context_bytes = sum(len(hit.chunk.text.encode("utf-8"))
                        + len(hit.chunk.source.encode("utf-8"))
                        for hit in answer.hits)
    if route_used == "cloud":
        sent = (len(req.text.encode("utf-8")) + context_bytes
                if answer.hits else text_bytes)
    else:
        sent = 0
    kept = max(0, text_bytes - sent)
    private_bytes = (len(req.context.encode("utf-8")) if req.privacy == "private" else 0)
    private_bytes += sum(len(name.encode("utf-8")) for name in req.private_fields)
    result = {
        "bytes_input": text_bytes,
        "bytes_sent_cloud": sent,
        "bytes_kept_device": kept,
        "bytes_private": private_bytes,
        "private_stayed_local": bool(req.privacy == "private" and route_used == "local"),
        "privacy_violation": bool(req.privacy == "private" and route_used == "cloud"),
    }
    if req.context:
        from .modes import plain_messages
        est_prompt = estimate_messages(plain_messages(req.text, req.context))
    elif answer.hits:
        est_prompt = estimate_messages(build_messages(req.text, answer.hits))
    else:
        from .modes import plain_messages
        est_prompt = estimate_messages(plain_messages(req.text, req.context))
    usage = answer.usage or {}
    est_completion = int(usage.get("completion_tokens") or CLOUD_COMPLETION_ESTIMATE)
    cached = int(usage.get("prompt_cache_hit_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached = cached or int(details.get("cached_tokens") or 0)
    all_cloud = cost_for(cloud_model, est_prompt, est_completion)
    if route_used == "cloud":
        actual = cost_for(cloud_model, int(usage.get("prompt_tokens") or 0),
                          int(usage.get("completion_tokens") or 0), cached)
    else:
        actual = cost_for(cloud_model, 0, 0)
    result.update({
        "estimate_prompt_tokens": est_prompt,
        "estimate_completion_tokens": est_completion,
        "cost_all_cloud": all_cloud,
        "cost_actual": actual,
        "savings_usd": all_cloud["usd"] - actual["usd"],
    })
    return result
