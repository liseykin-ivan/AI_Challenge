"""Общие помощники отчётов RAG: набор, токены и стоимость, Markdown, время.

Модуль перенесён из `day22_rag.py` в окне 23.1 (§3.1): те же функции, то же
поведение, но их используют скрипты нескольких дней. Модуль ничего не печатает
и не создаёт клиентов: он только читает файлы, считает суммы и форматирует
строки для консоли и Markdown.

Токены считаются по `usage` ответов API (`Usage.parse` из `day8_tokens`),
стоимость — по прайсу `price_for`, а если цены модели нет — по `list_cost`
провайдера. Эти правила общие для прогонов Дней 22–25.
"""
from __future__ import annotations

import json
from pathlib import Path

from day8_tokens import Usage, price_for


def short(text: str, limit: int = 300) -> str:
    """Одна строка без лишних пробелов, не длиннее limit знаков."""
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def md_cell(text: str, limit: int = 300) -> str:
    """Короткая ячейка Markdown: без переводов строк и с экранированным `|`."""
    return short(text, limit).replace("|", "\\|")


def duration(seconds: float) -> str:
    """Время в секундах или минутах с секундами."""
    if seconds < 60:
        return f"{seconds:.1f} с"
    return f"{int(seconds // 60)} мин {seconds % 60:.0f} с"


def num(value: float) -> str:
    """Целое с пробелами между тысячами: 12 345."""
    return f"{int(round(value)):,}".replace(",", " ")


def load_list(path: Path, preferred_key: str) -> list[dict]:
    """Прочитать JSON-массив или объект с массивом под ожидаемым ключом.

    Формат набора — массив (§6), но допускаем и обёртку `{"questions": [...]}`:
    так файл удобнее править вручную, не меняя проверки.
    """
    if not path.is_file():
        raise FileNotFoundError(f"файл набора не найден: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = data.get(preferred_key)
        if items is None:
            for value in data.values():
                if isinstance(value, list):
                    items = value
                    break
    else:
        items = None
    if not isinstance(items, list):
        raise ValueError(f"{path.name}: ожидался массив объектов")
    if not all(isinstance(item, dict) for item in items):
        raise ValueError(f"{path.name}: элементы должны быть объектами")
    return items


def usage_total() -> dict:
    """Накопитель токенов и стоимости по usage ответов API."""
    return {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0,
            "calls": 0, "list_cost": 0.0}


def usage_add(total: dict, usage: dict | None) -> None:
    """Прибавить один ответ `usage` к накопителю."""
    parsed = Usage.parse(usage or {})
    total["prompt"] += parsed.prompt
    total["completion"] += parsed.completion
    total["cached"] += parsed.cached
    total["reasoning"] += parsed.reasoning
    total["calls"] += 1
    provider = (usage or {}).get("opencode") or {}
    try:
        total["list_cost"] += float(provider.get("list_cost") or 0)
    except (TypeError, ValueError):
        pass


def usage_from_total(usage: dict) -> Usage:
    """Накопитель в формате `Usage`: у сумм ключи `prompt`/`completion`, а не `*_tokens`."""
    if "prompt" in usage and "prompt_tokens" not in usage:
        return Usage(
            prompt=int(usage.get("prompt") or 0),
            completion=int(usage.get("completion") or 0),
            cached=int(usage.get("cached") or 0),
            reasoning=int(usage.get("reasoning") or 0),
        )
    return Usage.parse(usage)


def cost(model: str, usage: dict) -> float | None:
    """Стоимость по прайсу `day8_tokens`, иначе — `list_cost` провайдера."""
    if not usage.get("calls"):
        return None
    found = price_for(model)
    if found:
        price, _ = found
        parsed = usage_from_total(usage)
        paid_input = max(parsed.prompt - parsed.cached, 0)
        return (
            paid_input * price.input
            + parsed.cached * price.cached
            + parsed.completion * price.output
        ) / 1_000_000
    provider_cost = float(usage.get("list_cost") or 0)
    return provider_cost if provider_cost > 0 else None
