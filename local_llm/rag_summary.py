"""Консольная сводка и проверки отчёта Дня 28.

Модуль не печатает и не вызывает модель: получает payload прогона, отдаёт
короткую сводку для консоли и список расхождений для `--only report`.
Markdown собирает `local_llm/rag_report.py`.
"""
from __future__ import annotations

from .report import fmt

TYPE_ORDER = ("world", "canon", "design", "data", "table")
CONFIG_LABELS = {
    "local_budget": "локально, бюджет",
    "local_full": "локально, полный",
    "cloud": "облако (День 24)",
    "ablation": "локальная генерация + облачный retrieval",
}


def _score(block: dict | None) -> str:
    """Верные/всего из блока конфига."""
    if not block:
        return "—"
    return f"{fmt(block.get('correct'))}/{fmt(block.get('total'))}"


def _type_line(runs: dict) -> str:
    """Верные по типам одной строкой для консоли."""
    parts = []
    for name in TYPE_ORDER:
        values = []
        for key in ("local_budget", "local_full", "cloud"):
            item = ((runs.get(key) or {}).get("by_type") or {}).get(name)
            values.append(fmt(item.get("correct")) if item else "—")
        parts.append(f"{name} {values[0]}/{values[1]}/{values[2]}")
    return ", ".join(parts)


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


def summary_lines(payload: dict) -> list[str]:
    """Короткая консольная сводка прогона (до ~40 строк)."""
    runs = payload.get("runs") or {}
    loss = payload.get("budget_loss") or {}
    lines = [
        f"  верных: локально с бюджетом {_score(runs.get('local_budget'))}; "
        f"локально без бюджета {_score(runs.get('local_full'))}; "
        f"облако {_score(runs.get('cloud'))}"
        + (f"; абляция {_score(runs.get('ablation'))}" if runs.get("ablation") else ""),
        "  по типам: " + _type_line(runs),
        f"  потеря от бюджета {fmt(loss.get('budget'))}: "
        f"{fmt(loss.get('lost'))} ({', '.join(loss.get('lost_ids') or []) or 'нет'})",
    ]
    for key in ("local_budget", "cloud"):
        traps = (runs.get(key) or {}).get("traps") or {}
        lines.append(f"  ловушки {CONFIG_LABELS[key]}: «не знаю» "
                     f"{fmt(traps.get('unknown'))}/{fmt(traps.get('total'))}, сочинено "
                     f"{fmt(traps.get('fabricated'))}"
                     + (f" ({', '.join(traps.get('fabricated_ids') or [])})"
                        if traps.get("fabricated_ids") else ""))
    local_retries = (runs.get("local_budget") or {}).get("retries") or {}
    lines.append(
        f"  ретраи локально: попыток {fmt(local_retries.get('generation_attempts'))}, "
        f"перезапросов {fmt(local_retries.get('generation_retries'))}, "
        f"обрывов стрима {fmt(local_retries.get('stream_retries'))}, "
        f"отказов формата {fmt(local_retries.get('format_failures'))}"
    )
    speed = (runs.get("local_budget") or {}).get("speed") or {}
    cloud_speed = (runs.get("cloud") or {}).get("speed") or {}
    lines.append(
        f"  скорость: локально {fmt(speed.get('eval_tps_mean'), 1)} tok/s, "
        f"TTFT {fmt(speed.get('ttft_mean'), 2)} с, латентность "
        f"{fmt(speed.get('latency_mean'), 1)} с; облако латентность "
        f"{fmt(cloud_speed.get('latency_mean'), 1)} с"
    )
    timing = payload.get("timing") or {}
    cost = payload.get("cost") or {}
    lines.append(
        f"  время: {_duration(timing.get('total'))}; облако и судья — "
        f"{_money(cost.get('total'))}"
    )
    return lines


def validate(payload: dict) -> list[str]:
    """Проверить, что все 15 записей покрыты и сводки сходятся с JSON."""
    problems: list[str] = []
    expected = int(payload.get("questions") or 0)
    traps_expected = int(payload.get("traps_count") or 0)
    runs = payload.get("runs") or {}
    if (payload.get("runs") or {}).get("local_budget", {}).get("rows"):
        base_ids = [row["id"] for row in runs["local_budget"]["rows"]]
    else:
        base_ids = []
    for name, block in runs.items():
        rows = block.get("rows") or []
        if len(rows) != expected:
            problems.append(f"{name}: вопросов {len(rows)}, ожидалось {expected}")
        if base_ids and [row["id"] for row in rows] != base_ids:
            problems.append(f"{name}: другой порядок или состав вопросов")
        computed = sum(1 for row in rows if row.get("correct"))
        if computed != int(block.get("correct") or 0):
            problems.append(f"{name}: correct {block.get('correct')} != {computed}")
        by_type = sum(int(item.get("correct") or 0)
                      for item in (block.get("by_type") or {}).values())
        if by_type != computed:
            problems.append(f"{name}: сумма по type {by_type} != {computed}")
        if name in ("local_budget", "cloud"):
            traps = block.get("traps") or {}
            if int(traps.get("total") or 0) != traps_expected:
                problems.append(f"{name}: ловушек {traps.get('total')}, "
                                f"ожидалось {traps_expected}")
            if int(traps.get("unknown") or 0) + int(traps.get("fabricated") or 0) \
                    != int(traps.get("total") or 0):
                problems.append(f"{name}: ловушки не сходятся по known")
    loss = payload.get("budget_loss") or {}
    if int(loss.get("correct_full") or 0) - int(loss.get("correct_budget") or 0) \
            != int(loss.get("net") or 0):
        problems.append("budget_loss: net не равен разнице верных")
    if int(loss.get("lost") or 0) != len(loss.get("lost_ids") or []):
        problems.append("budget_loss: lost не равен числу lost_ids")
    return problems



