"""Консольная сводка и проверки отчёта Дня 29.

Модуль не печатает и не вызывает модель: получает payload прогона, отдаёт
короткую сводку для консоли и список расхождений для `--demo --only report`.
Markdown и выводы собирает `local_llm/optimize_report.py`.
"""
from __future__ import annotations

from .report import fmt


def summary_lines(payload: dict) -> list[str]:
    """Короткая консольная сводка прогона (до ~20 строк)."""
    variants = payload.get("variants") or []
    chosen = payload.get("chosen") or {}
    axes = payload.get("comparisons") or {}
    ceiling = payload.get("ceiling") or {}
    timing = payload.get("timing") or {}
    cost = payload.get("cost") or {}
    best = max((int(item.get("correct") or 0) for item in variants), default=0)
    lines = [
        f"  вариант: {fmt(len(variants))}; лучший результат {best}/"
        f"{fmt(payload.get('questions'))}; судья "
        f"{(payload.get('usage') or {}).get('judge', {}).get('calls')} вызовов",
        f"  выбран: {chosen.get('key')} — {fmt(chosen.get('correct'))}/"
        f"{fmt(chosen.get('total'))}, RAM {fmt(chosen.get('ram_peak_gb'))} ГБ, "
        f"VRAM {fmt(chosen.get('vram_gb'))} ГБ, {fmt(chosen.get('eval_tps'))} tok/s",
        "  квант: " + _axis_short(axes.get("quant") or {}),
        "  размер: " + _axis_short(axes.get("size") or {}),
        "  шаблоны: " + ", ".join(
            f"{item.get('title', '').split('→')[-1].split('(')[0].strip()} "
            f"{fmt(item.get('other_correct'))}/{fmt(item.get('total'))} "
            f"({item.get('delta'):+d})"
            for item in axes.get("templates") or [] if not item.get("missing")),
        "  контекст: " + ", ".join(
            f"{item.get('title', '').split('→')[-1].split('(')[0].strip()} "
            f"{fmt(item.get('other_correct'))}/{fmt(item.get('total'))}"
            + (f", 400 {', '.join(item.get('other_overflow') or [])}"
               if item.get("other_overflow") else "")
            for item in axes.get("context") or [] if not item.get("missing")),
        f"  потолок кэша: {fmt(ceiling.get('ceiling'))}/"
        f"{fmt(payload.get('questions'))} жёсткий ("
        f"{', '.join(ceiling.get('hard_ids') or []) or '—'}), база "
        f"{fmt(ceiling.get('base_correct'))}, генерацией — "
        f"{', '.join(ceiling.get('recoverable_ids') or []) or 'ничего'}",
        f"  расхождений кода и судьи: {len(payload.get('discrepancies') or [])}",
        f"  время: {_duration(timing.get('total'))}, судья {_money(cost.get('judge'))}",
    ]
    return lines


def validate(payload: dict) -> list[str]:
    """Сверить отчёт с JSON: все варианты, суммы, средние только по генерациям."""
    problems: list[str] = []
    variants = payload.get("variants") or []
    total = int(payload.get("questions") or 0)
    if not variants:
        return ["нет вариантов в payload"]
    if len({item.get("key") for item in variants}) != len(variants):
        problems.append("ключи вариантов повторяются")
    by_key = {item.get("key"): item for item in variants}
    for item in variants:
        rows = item.get("rows") or []
        key = item.get("key")
        if len(rows) != total:
            problems.append(f"{key}: вопросов {len(rows)}, ожидалось {total}")
        computed = sum(1 for row in rows if row.get("correct"))
        if computed != int(item.get("correct") or 0):
            problems.append(f"{key}: correct {item.get('correct')} != {computed}")
        if [row.get("id") for row in rows if row.get("correct")] \
                != list(item.get("correct_ids") or []):
            problems.append(f"{key}: correct_ids не совпадают со строками")
        generated = [row for row in rows if int(row.get("completion_tokens") or 0)]
        tps = [float(row.get("eval_tps") or 0.0) for row in generated
               if row.get("eval_tps")]
        expected_tps = sum(tps) / len(tps) if tps else 0.0
        if abs(expected_tps - float(item.get("eval_tps") or 0.0)) > 0.2:
            problems.append(f"{key}: средний tok/s {item.get('eval_tps')} != "
                            f"{expected_tps:.1f} по генерациям")
        empty = [row.get("id") for row in rows
                 if row.get("refusal") == "empty_retrieval"]
        if sorted(empty) != sorted(item.get("skipped_ids") or []):
            problems.append(f"{key}: skipped_ids не совпадают со строками")

    chosen = payload.get("chosen") or {}
    if chosen.get("key") not in by_key:
        problems.append("выбранной конфигурации нет среди вариантов")
    else:
        best = max(int(item.get("correct") or 0) for item in variants)
        if int(chosen.get("correct") or 0) != best:
            problems.append("выбран не лучший по верным вариант")
        best_items = [item for item in variants
                      if int(item.get("correct") or 0) == best]
        minimal = min(float(item.get("ram_peak_gb") or 0.0) for item in best_items)
        if abs(float(chosen.get("ram_peak_gb") or 0.0) - minimal) > 0.01:
            problems.append("при равном качестве выбран не самый экономный по RAM")
        else:
            fast = max(float(item.get("eval_tps") or 0.0) for item in best_items
                       if abs(float(item.get("ram_peak_gb") or 0.0) - minimal) <= 0.01)
            if abs(float(chosen.get("eval_tps") or 0.0) - fast) > 0.2:
                problems.append("при равных качестве и RAM выбран не самый быстрый")

    ceiling = payload.get("ceiling") or {}
    hard = ceiling.get("hard_ids") or []
    if int(ceiling.get("ceiling") or 0) + len(hard) != total:
        problems.append("потолок кэша не сходится с числом жёстких вопросов")
    if int(ceiling.get("ceiling") or 0) > total:
        problems.append("потолок кэша больше числа вопросов")
    axes = payload.get("comparisons") or {}
    for name in ("quant", "size"):
        if (axes.get(name) or {}).get("missing"):
            problems.append(f"ось {name} не покрыта вариантами")
    if len(axes.get("templates") or []) != 3:
        problems.append("в сравнении шаблонов не 3 варианта")
    if len(axes.get("context") or []) != 2:
        problems.append("в сравнении контекста не 2 варианта")
    for entry in payload.get("discrepancies") or []:
        if entry.get("variant") not in by_key:
            problems.append(f"расхождение ссылается на неизвестный вариант "
                            f"{entry.get('variant')}")
    return problems


def _axis_short(item: dict) -> str:
    """Короткая запись оси для консоли."""
    if not item or item.get("missing"):
        return "—"
    return (f"{fmt(item['base_correct'])} -> {fmt(item['other_correct'])} "
            f"({item['delta']:+d}), offload {fmt(item['other_offload'])} ГБ")


def _duration(seconds) -> str:
    """Секунды в «X мин Y с»; None — прочерк."""
    if seconds is None:
        return "—"
    total = int(round(float(seconds)))
    if total < 60:
        return f"{total} с"
    return f"{total // 60} мин {total % 60} с"


def _money(value) -> str:
    """Стоимость в долларах; None — прочерк."""
    return "—" if value is None else f"${value:.6f}"
