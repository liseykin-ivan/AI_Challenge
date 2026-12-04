"""Общие помощники отчётов RAG: набор, токены и стоимость, Markdown, время.

Перенос из `day22_rag.py` начат в окне 23.1 и завершён в окне 24.1 (§3.1):
функции ведут себя как раньше, но ими пользуются скрипты нескольких дней.
Модуль ничего не печатает и не создаёт клиентов: он только читает файлы,
считает суммы и возвращает готовые строки для консоли и Markdown.

Токены считаются по `usage` ответов API (`Usage.parse` из `day8_tokens`),
стоимость — по прайсу `price_for`, а если цены модели нет — по `list_cost`
провайдера. Эти правила общие для прогонов Дней 22–25.
"""
from __future__ import annotations

import json
from pathlib import Path

from day8_tokens import Usage, money, price_for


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


# --- ячейки таблиц Дня 22 ----------------------------------------------------


def evidence_cell(found: list[str], cut: bool) -> str:
    """Ячейка таблицы улик: найденные chunk_id или пометка разреза."""
    if not found:
        return "⚠ разрез" if cut else "—"
    first = found[0]
    return first if len(found) == 1 else f"{first} +{len(found) - 1}"


def rank_cell(row: dict) -> str:
    """Ячейка выдачи: ранг и chunk_id или «мимо»."""
    if not row.get("hit"):
        return "мимо"
    return f"{row['rank']}: {row['chunk_id']}"


# --- отчёт полного прогона Дня 22 --------------------------------------------


def demo_summary_lines(payload: dict) -> list[str]:
    """Короткая сводка полного прогона Дня 22 (до ~40 строк)."""
    summary = payload["summary"]
    lines = [
        f"  с RAG верно: {summary['rag_correct']}/{payload['questions']}; "
        f"без RAG: {summary['plain_correct']}/{payload['questions']}",
    ]
    for name, search in summary["search"].items():
        exact = search.get("exact", {})
        lines.append(f"  hit@5 {name}: {search['hit']}/{search['total']}; "
                     f"exact {exact.get('hit', 0)}/{exact.get('total', 0)}; "
                     f"промахи: {', '.join(search.get('misses', [])) or 'нет'}")
    lines.append("  классы RAG: " + ", ".join(
        f"{name} — {count}" for name, count in sorted(summary["classes_rag"].items())))
    lines.append(
        f"  улика не найдена ни в одном индексе: {len(summary.get('both_miss', []))} "
        f"({', '.join(summary.get('both_miss', [])) or 'нет'}); "
        f"расхождений кода и судьи: {len(summary.get('discrepancies', []))}")
    usage = payload["usage"]
    lines.append(f"  токены ответов: {num(usage['answer']['prompt'])} вход / "
                 f"{num(usage['answer']['completion'])} выход; "
                 f"судья: {num(usage['judge']['prompt'])} / "
                 f"{num(usage['judge']['completion'])}")
    if payload["cost"]["answer"] is not None:
        lines.append(f"  стоимость ответов: {money(payload['cost']['answer'])}")
    if payload["cost"]["judge"] is not None:
        lines.append(f"  стоимость судьи: {money(payload['cost']['judge'])}")
    if payload["cost"].get("total") is not None:
        lines.append(f"  стоимость всего: {money(payload['cost']['total'])}")
    return lines


def day22_markdown(payload: dict) -> str:
    """Отчёт полного прогона Дня 22 в Markdown."""
    summary = payload["summary"]
    misses = {
        name: search.get("misses", []) for name, search in summary["search"].items()
    }
    lines = [
        f"# День 22 · Первый RAG-запрос — прогон {payload['stamp']}",
        "",
        f"Ответы: `{payload['answer_model']}`; судья: `{payload['judge_model']}`; "
        f"индекс ответа: `{payload['strategy']}`; K = {payload['k']}.",
        "",
        "## Итог",
        "",
        f"- С RAG верно: **{summary['rag_correct']} из {payload['questions']}**.",
        f"- Без RAG верно: **{summary['plain_correct']} из {payload['questions']}**.",
    ]
    for name, search in summary["search"].items():
        exact = search.get("exact", {})
        lines.append(
            f"- hit@{payload['k']} `{name}`: {search['hit']}/{search['total']}; "
            f"exact {exact.get('hit', 0)}/{exact.get('total', 0)}; "
            f"промахи: {', '.join(search.get('misses', [])) or 'нет'}."
        )
    both_miss = summary.get("both_miss", [])
    lines += [
        f"- Улика не попала в top-{payload['k']}: `fixed` — "
        f"{len(misses.get('fixed', []))} ({', '.join(misses.get('fixed', [])) or 'нет'}), "
        f"`structure` — {len(misses.get('structure', []))} "
        f"({', '.join(misses.get('structure', [])) or 'нет'}); "
        f"ни в одном индексе — {len(both_miss)} ({', '.join(both_miss) or 'нет'}).",
        "- Классы RAG: " + ", ".join(
            f"{name} — {count}" for name, count in sorted(summary["classes_rag"].items())
        ) + ".",
        "",
        "## Вопросы",
        "",
        "| # | Вопрос | Ожидание | Источник | Без RAG | С RAG | Верно? plain / rag | Улика в top-5 fixed / structure | Класс RAG |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in payload["rows"]:
        fixed = row["hit"]["fixed"]
        structure = row["hit"]["structure"]
        hit_cell = (
            f"{fixed['rank'] if fixed['hit'] else '—'} / "
            f"{structure['rank'] if structure['hit'] else '—'}"
        )
        lines.append(
            f"| {row['id']} | {md_cell(row['question'], 80)} | "
            f"{md_cell(row['expected'], 160)} | {row['source']} | "
            f"{md_cell(row['plain']['text'], 300)} | {md_cell(row['rag']['text'], 300)} | "
            f"{'да' if row['class']['plain'] == 'correct' else 'нет'} / "
            f"{'да' if row['class']['rag'] == 'correct' else 'нет'} | "
            f"{hit_cell} | {row['class']['rag']} |"
        )

    lines += ["", "## Разбор ошибок", ""]
    errors = [row for row in payload["rows"] if row["class"]["rag"] != "correct"]
    if not errors:
        lines.append("Ошибок RAG нет.")
    for row in errors:
        fixed = row["hit"]["fixed"]
        structure = row["hit"]["structure"]
        context = (
            "улика в контексте есть" if structure["hit"]
            else "в контексте ответа улики нет"
        )
        lines += [
            f"- **{row['id']} — {row['class']['rag']}.** Улика в top-5: `structure` — "
            f"{'да, ранг ' + str(structure['rank']) if structure['hit'] else 'нет'}, "
            f"`fixed` — {'да, ранг ' + str(fixed['rank']) if fixed['hit'] else 'нет'}; "
            f"{context}. Ответ: «{short(row['rag']['text'], 300)}».",
            f"  Ожидание: {short(row['expected'], 300)}; судья: «{short(row['judge']['rag'].get('why', ''), 300)}»; "
            f"мусор: {', '.join(row['noise']) or 'нет'}.",
        ]

    lines += ["", "## Расхождения фактов и судьи", ""]
    discrepancies = summary.get("discrepancies", [])
    if not discrepancies:
        lines.append("Расхождений нет: код и судья совпали по всем ответам RAG.")
    for item in discrepancies:
        found = ", ".join(item["facts"].get("found", [])) or "—"
        missing = ", ".join(item["facts"].get("missing", [])) or "—"
        lines += [
            f"- **{item['id']}** — {item['kind']}. Факты найдены: {short(found, 300)}; "
            f"не найдены: {short(missing, 300)}. Судья: `{item['verdict']}`, "
            f"«{short(item['why'], 300)}».",
        ]

    judge_cost = (
        money(payload["cost"]["judge"]) if payload["cost"]["judge"] is not None
        else "— (цены модели-судьи нет в `day8_tokens`)"
    )
    total_cost = (
        money(payload["cost"]["total"]) if payload["cost"].get("total") is not None
        else "—"
    )
    lines += [
        "",
        "## Токены и стоимость",
        "",
        f"- Ответы: {num(payload['usage']['answer']['prompt'])} вход, "
        f"{num(payload['usage']['answer']['completion'])} выход; "
        f"стоимость: {money(payload['cost']['answer'])}.",
        f"- Судья: {num(payload['usage']['judge']['prompt'])} вход, "
        f"{num(payload['usage']['judge']['completion'])} выход; "
        f"стоимость: {judge_cost}.",
        f"- Итого: {total_cost}.",
        "",
        f"Время прогона: {duration(payload['timing']['total'])}.",
        "",
    ]
    return "\n".join(lines)
