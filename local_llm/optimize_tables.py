"""Мелкие таблицы отчёта Дня 29: время, стоимость, расхождения и верные по type.

Модуль ничего не печатает и не вызывает модель: собирает Markdown-фрагменты из
payload прогона для `local_llm/optimize_report.py`, чтобы сам отчёт оставался
в пределах ~400 строк.
"""
from __future__ import annotations

from rag.report import md_cell

from .report import fmt, table

# Примечания к замерам (ревизия 29): что средние TTFT и RAM-пик включают помимо
# самой генерации. Добавляются к «Как мерили» и в ограничения выводов.
MEASUREMENT_NOTES = (
    "Средний TTFT варианта со сменой `num_ctx` включает перезагрузку раннера "
    "на первом вопросе (2k/8k/structured: 6,6–6,9 с при загрузке 5,7–6,0 с); "
    "установившийся TTFT остальных генераций ≈ 0,8 с, как у base. Рост среднего "
    "TTFT на оси контекста — эффект перезагрузки, а не латентности.",
    "RAM-пик — системный, включает фон других процессов: у вариантов с одной "
    "моделью и тем же VRAM пики различаются до 1,6 ГБ (base 9,2 → concise 10,8) — "
    "это не цена варианта. Память модели сравнивается по файлу и VRAM/offload; "
    "системный RAM-пик — бюджет устройства, а не модели.",
)


def discrepancies_lines(items: list[dict]) -> str:
    """Расхождения кода и судьи: список или явное «нет»."""
    if not items:
        return "Расхождений нет: код и судья совпали по всем ответам."
    return "\n".join(
        f"- `{item['variant']}`, {item['id']}: факты кодом "
        f"{'сошлись' if item['facts_correct'] else 'не сошлись'}, судья "
        f"`{item['judge']}` — {md_cell(item.get('why'), 140)}" for item in items)


def timing_table(payload: dict) -> str:
    """Время по частям и стоимость облачного судьи."""
    timing = payload.get("timing") or {}
    cost = payload.get("cost") or {}
    usage = payload.get("usage") or {}
    judge = usage.get("judge") or {}
    local = usage.get("local") or {}
    return table(
        ["Статья", "Значение"],
        [["Всего", _duration(timing.get("total"))],
         ["Варианты (сумма)", _duration(timing.get("local"))],
         ["Судья", _duration(timing.get("judge"))],
         ["Локальные токены: вход / выход",
          f"{fmt(local.get('prompt_tokens'))} / {fmt(local.get('completion_tokens'))}"],
         ["Судья: вход / выход, ток.", f"{fmt(judge.get('prompt'))} / "
                                      f"{fmt(judge.get('completion'))}"],
         ["Судья: вызовов", fmt(judge.get("calls"))],
         ["Стоимость судьи", _money(cost.get("judge"))]],
        align="lr")


def type_table(variants: list[dict]) -> str:
    """Верные по type вопросов: строки — варианты, столбцы — типы (ревизия 29)."""
    types: list[str] = []
    for item in variants:
        for row in item.get("rows") or []:
            kind = row.get("type") or "—"
            if kind not in types:
                types.append(kind)
    rows = []
    for item in variants:
        counts = {kind: [0, 0] for kind in types}
        for row in item.get("rows") or []:
            cell = counts[row.get("type") or "—"]
            cell[1] += 1
            cell[0] += 1 if row.get("correct") else 0
        rows.append([f"`{item.get('key')}`",
                     *[f"{counts[kind][0]}/{counts[kind][1]}" for kind in types]])
    return table(["Вариант", *types], rows, align="l" + "r" * len(types))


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
