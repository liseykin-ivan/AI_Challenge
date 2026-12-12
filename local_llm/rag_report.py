"""Отчёт Дня 28: сравнение локального RAG с облачным конфигом Дня 24.

Модуль не печатает и не вызывает модель: получает payload `local_llm/rag_run.py`
и собирает Markdown, консольную сводку и проверки согласованности. Все числа
берутся только из payload, поэтому отчёт пересобирается из
`results/day28_*.json` без прогона (`--demo --only report`).
"""
from __future__ import annotations

from rag.report import md_cell

from .rag_summary import (
    CONFIG_LABELS,
    TYPE_ORDER,
    _duration,
    _money,
    _score,
    _type_line,
)
from .report import fmt, table

CONFIGS = ("local_budget", "local_full", "cloud", "ablation")


def build_markdown(payload: dict) -> str:
    """Полный Markdown-отчёт Дня 28 по payload; детерминирован для проверки."""
    local = payload.get("local") or {}
    cloud = payload.get("cloud") or {}
    runs = payload.get("runs") or {}
    budget = payload.get("budget") or {}
    lines = [
        f"# День 28 — полностью локальный RAG — прогон {payload.get('stamp', '—')}",
        "",
        f"Локально: `{local.get('model')}`, эмбеддинги `{local.get('embed_model')}`, "
        f"индекс `{local.get('index')}`, τ={fmt(local.get('tau'), 2)}, "
        f"K={fmt(local.get('k'))}, реранк top-{fmt(local.get('rerank_top_n'))} "
        f"с оценкой ≥{fmt(local.get('rerank_min_score'))}.",
        f"Облако: `{cloud.get('model')}`, конфиг Дня 24 (`{cloud.get('strategy')}`, "
        f"`vector+rerank`), индекс `{cloud.get('index')}`, τ={fmt(cloud.get('tau'), 2)}. "
        f"Судья: `{payload.get('judge_model')}`.",
        f"Бюджет контекста: {fmt(budget.get('max_tokens'))} токенов, стратегия "
        f"`{budget.get('strategy')}`; верный — `correct` судьи или все `facts` кодом.",
        "",
        "## Сравнение",
        "",
        _compare_table(runs),
        "",
        "## Верные по типу вопроса",
        "",
        _type_table(runs),
        "",
        "## Скорость",
        "",
        _speed_table(runs),
        "",
        "## Ловушки",
        "",
        _trap_table(payload),
        "",
        "## Потеря от урезанного контекста",
        "",
        _budget_loss(payload),
        "",
        "## Вопросы",
        "",
        _questions_table(payload),
        "",
        "## Где локальной модели достаточно",
        "",
        *_conclusions(payload),
        "",
        "## Что отвалилось",
        "",
        *_failures(payload),
        "",
        "## Ретраи, формат и отказы",
        "",
        _retries_table(runs),
        "",
        "## Расхождения фактов и судьи",
        "",
        *_discrepancies(payload),
        "",
        "## Время и стоимость",
        "",
        _timing(payload),
        "",
        "## Как мерили",
        "",
        *(f"- {note}" for note in payload.get("notes") or []),
        "",
    ]
    return "\n".join(lines)


def _compare_table(runs: dict) -> str:
    """Верные, ловушки, ретраи и скорость по всем конфигам."""
    rows = []
    for key in CONFIGS:
        block = runs.get(key)
        if not block:
            continue
        traps = block.get("traps") or {}
        retries = block.get("retries") or {}
        speed = block.get("speed") or {}
        has_traps = bool(traps.get("total"))
        rows.append([
            CONFIG_LABELS[key], _score(block),
            *[fmt((block.get("by_type") or {}).get(name, {}).get("correct"))
              for name in TYPE_ORDER],
            f"{fmt(traps.get('unknown'))}/{fmt(traps.get('total'))}" if has_traps else "—",
            fmt(traps.get("fabricated")) if has_traps else "—",
            fmt(retries.get("generation_retries")),
            fmt(speed.get("latency_mean"), 1),
            fmt(speed.get("eval_tps_mean") or speed.get("tps_estimate_mean"), 1),
        ])
    headers = ["Конфиг", "Верных", *TYPE_ORDER, "Ловушки", "Сочинено",
               "Перезапросы", "Латентность, с", "tok/s"]
    return table(headers, rows, align="l" + "r" * (len(headers) - 1))


def _type_table(runs: dict) -> str:
    """Верные по типам с числом вопросов каждого типа."""
    rows = []
    for name in TYPE_ORDER:
        totals = {}
        for key in CONFIGS:
            block = runs.get(key) or {}
            item = (block.get("by_type") or {}).get(name)
            if item:
                totals[key] = f"{item.get('correct')}/{item.get('total')}"
        if not totals:
            continue
        total = next(iter(totals.values())).split("/")[1]
        rows.append([name, total, *(totals.get(key, "—") for key in CONFIGS)])
    return table(["type", "вопросов", *[CONFIG_LABELS[key] for key in CONFIGS]],
                 rows, align="lrrrrr")


def _speed_table(runs: dict) -> str:
    """Скорость: латентность, генерация, TTFT, tok/s и токены."""
    rows = []
    for key in CONFIGS:
        block = runs.get(key)
        if not block:
            continue
        speed = block.get("speed") or {}
        rows.append([
            CONFIG_LABELS[key], fmt(speed.get("latency_mean"), 2),
            fmt(speed.get("gen_latency_mean"), 2), fmt(speed.get("ttft_mean"), 2),
            fmt(speed.get("eval_tps_mean"), 1),
            fmt(speed.get("tps_estimate_mean"), 1),
            fmt(speed.get("prompt_tokens")), fmt(speed.get("completion_tokens")),
        ])
    return table(["Конфиг", "Латентность, с", "Генерация, с", "TTFT, с",
                  "tok/s (Ollama)", "tok/s (оценка)", "Промпт, ток.", "Ответ, ток."],
                 rows, align="lrrrrrrr")


def _trap_table(payload: dict) -> str:
    """Ловушки: ответ локального и облачного конфига и вид отказа."""
    runs = payload.get("runs") or {}
    local = {row["id"]: row
             for row in ((runs.get("local_budget") or {}).get("trap_rows") or [])}
    cloud = {row["id"]: row
             for row in ((runs.get("cloud") or {}).get("trap_rows") or [])}
    rows = []
    for trap_id in sorted(set(local) | set(cloud)):
        left = local.get(trap_id) or {}
        right = cloud.get(trap_id) or {}
        rows.append([
            trap_id, md_cell(left.get("question") or right.get("question"), 90),
            _trap_cell(left), _trap_cell(right),
            _refusal(left.get("refusal")) if left else "—",
            _refusal(right.get("refusal")) if right else "—",
        ])
    return table(["#", "Вопрос", "Локально", "Облако", "Отказ локально",
                  "Отказ облако"], rows, align="llllll")


def _trap_cell(row: dict) -> str:
    """Ячейка ловушки: «сочинён» или «не знаю»."""
    if not row:
        return "—"
    return "**сочинён**" if row.get("known") else "не знаю"


def _budget_loss(payload: dict) -> str:
    """Таблица потери верных от бюджета и разница «с бюджетом и без»."""
    loss = payload.get("budget_loss") or {}
    rows = [
        ["С бюджетом", _score((payload.get("runs") or {}).get("local_budget"))],
        ["Без бюджета (полный контекст)", _score((payload.get("runs") or {}).get("local_full"))],
        ["Потеряно верных", fmt(loss.get("lost"))],
        ["Потерянные вопросы", ", ".join(loss.get("lost_ids") or []) or "нет"],
        ["Прибавлено без бюджета", ", ".join(loss.get("gained_ids") or []) or "нет"],
        ["Разница (полный − бюджет)", fmt(loss.get("net"))],
    ]
    note = (f"Бюджет {fmt(loss.get('budget'))} токенов, стратегия "
            f"`{loss.get('strategy')}`; на всех вопросах он оставляет один "
            f"фрагмент. Это цена урезанного контекста в текущей конфигурации; "
            f"локальный ответ без бюджета — контроль генерации.")
    return table(["Режим", "Значение"], rows, align="lr") + "\n\n" + note


def _questions_table(payload: dict) -> str:
    """По каждому вопросу: верные конфигов, hit@5 и попадание в источник."""
    runs = payload.get("runs") or {}
    indexed = {key: {row["id"]: row for row in (runs.get(key) or {}).get("rows") or []}
               for key in CONFIGS}
    rows = []
    for qid in [row["id"] for row in (runs.get("local_budget") or {}).get("rows") or []]:
        base = indexed["local_budget"].get(qid) or {}
        cells = []
        for key in CONFIGS:
            row = indexed.get(key, {}).get(qid)
            cells.append("—" if not row else ("+" if row.get("correct") else "−"))
        hit_local = (indexed["local_budget"].get(qid) or {}).get("hit") or {}
        hit_cloud = (indexed["cloud"].get(qid) or {}).get("hit") or {}
        rows.append([
            qid, base.get("type"), *cells,
            f"{'да' if hit_local.get('hit') else 'нет'}/"
            f"{'да' if hit_cloud.get('hit') else 'нет'}",
            f"{base.get('source_category')}/"
            f"{(indexed['cloud'].get(qid) or {}).get('source_category', '—')}",
        ])
    return table(["#", "type", *[CONFIG_LABELS[key] for key in CONFIGS],
                  "hit@5 L/C", "источник L/C"], rows,
                 align="ll" + "c" * (len(CONFIGS) + 2))


def _conclusions(payload: dict) -> list[str]:
    """Вывод «где локальной модели достаточно» по типам, из payload."""
    runs = payload.get("runs") or {}
    local = (runs.get("local_budget") or {}).get("by_type") or {}
    full = (runs.get("local_full") or {}).get("by_type") or {}
    cloud = (runs.get("cloud") or {}).get("by_type") or {}
    ablation = (runs.get("ablation") or {}).get("by_type") or {}
    lines = []
    for name in TYPE_ORDER:
        if name not in cloud and name not in local:
            continue
        total = (cloud.get(name) or local.get(name) or {}).get("total") or 0
        lc = (local.get(name) or {}).get("correct") or 0
        fc = (full.get(name) or {}).get("correct") or 0
        cc = (cloud.get(name) or {}).get("correct") or 0
        ac = (ablation.get(name) or {}).get("correct")
        if cc == total and fc == total and lc == total:
            verdict = "достаточно и с бюджетом"
        elif cc == total and fc == total and lc < fc:
            verdict = "достаточно при полном контексте; бюджет режет"
        elif fc < cc and ac == cc and fc < ac:
            verdict = (f"дело в локальном поиске/реранке: с облачной выдачей "
                       f"локальная генерация даёт {ac}/{total}")
        elif fc < cc and ac is not None and ac < cc:
            verdict = (f"локальная генерация: с облачной выдачей {ac}/{total} "
                       f"против {cc}/{total}")
            if fc < ac:
                verdict += f", локальный поиск — {fc}/{total}"
        elif fc < cc:
            verdict = f"локально {fc}/{total} против {cc}/{total}"
        elif cc < total and fc == cc:
            verdict = "ошибки общие: не только генерация"
        else:
            verdict = "частично"
        if lc < fc and "бюджет" not in verdict:
            verdict += f"; бюджет — {lc}/{total}"
        lines.append(f"- **{name}** ({total} вопр.): локально с бюджетом {lc}/{total}, "
                     f"без бюджета {fc}/{total}, облако {cc}/{total} — {verdict}.")
    loss = payload.get("budget_loss") or {}
    lines.append(
        f"- Итог: локально с бюджетом {_score(runs.get('local_budget'))}, "
        f"без бюджета {_score(runs.get('local_full'))}, облако "
        f"{_score(runs.get('cloud'))}; бюджет отнял верных: {fmt(loss.get('lost'))} "
        f"({', '.join(loss.get('lost_ids') or []) or 'нет'})."
    )
    return lines


def _failures(payload: dict) -> list[str]:
    """Какие ответы неверны или оборвались на каждом конфиге."""
    runs = payload.get("runs") or {}
    lines = []
    for key in CONFIGS:
        block = runs.get(key)
        if not block:
            continue
        failed = [row for row in block.get("rows") or [] if not row.get("correct")]
        if not failed:
            lines.append(f"- {CONFIG_LABELS[key]}: ошибок нет.")
            continue
        details = []
        for row in failed:
            judge = row.get("judge") or {}
            why = judge.get("why") or row.get("error") or row.get("refusal") or "—"
            details.append(f"{row['id']} (`{judge.get('verdict', '—')}`, "
                           f"{_refusal(row.get('refusal'))}) — {md_cell(why, 120)}")
        lines.append(f"- {CONFIG_LABELS[key]}: " + "; ".join(details) + ".")
    local = runs.get("local_budget") or {}
    budget = local.get("budget") or {}
    if budget.get("dropped") or budget.get("empty") or budget.get("not_fitting"):
        lines.append(
            f"- Бюджет: отброшено фрагментов {fmt(budget.get('dropped'))}, "
            f"пустой контекст {fmt(budget.get('empty'))}, не влезло "
            f"{fmt(budget.get('not_fitting'))}."
        )
    errors = []
    for key in CONFIGS:
        for row in ((runs.get(key) or {}).get("rows") or []):
            if row.get("error"):
                errors.append(f"{row['id']} ({CONFIG_LABELS[key]}) — "
                              f"{md_cell(row['error'], 140)}")
    if errors:
        lines.append("- Отказы с исключением (включая 400 при `truncate: false`): "
                     + "; ".join(errors) + ".")
    else:
        lines.append("- Исключений при вызовах не было: переполнение контекста "
                     "(400 при `truncate: false`) не проявилось, формат закрывали "
                     "схема и повторы.")
    fabricated = (local.get("traps") or {}).get("fabricated_ids") or []
    if fabricated:
        lines.append("- Сочинённые ответы на ловушках локально: "
                     + ", ".join(fabricated) + ".")
    else:
        lines.append("- Сочинённых ответов на ловушках локально нет.")
    return lines


def _retries_table(runs: dict) -> str:
    """Ретраи схемы и обрывы стрима по конфигам."""
    rows = []
    for key in CONFIGS:
        block = runs.get(key)
        if not block:
            continue
        retries = block.get("retries") or {}
        refusals = block.get("refusals") or {}
        rows.append([
            CONFIG_LABELS[key], fmt(retries.get("generation_attempts")),
            fmt(retries.get("generation_retries")),
            fmt(retries.get("stream_retries")), fmt(retries.get("format_failures")),
            ", ".join(f"{_refusal(name)} — {count}"
                      for name, count in sorted(refusals.items())) or "нет",
        ])
    return table(["Конфиг", "Попыток", "Перезапросов", "Обрывов стрима",
                  "Отказов формата", "Причины «не знаю»"], rows,
                 align="lrrrrl")


def _discrepancies(payload: dict) -> list[str]:
    """Расхождения проверки фактов кодом и вердикта судьи."""
    lines = []
    for key in CONFIGS:
        block = (payload.get("runs") or {}).get(key)
        if not block:
            continue
        for row in block.get("rows") or []:
            facts = row.get("facts") or {}
            verdict = (row.get("judge") or {}).get("verdict", "")
            if facts.get("correct") and verdict != "correct":
                lines.append(f"- {CONFIG_LABELS[key]}, {row['id']}: факты кодом "
                             f"сошлись, судья `{verdict}`.")
            elif not facts.get("correct") and verdict == "correct":
                lines.append(f"- {CONFIG_LABELS[key]}, {row['id']}: судья `correct`, "
                             f"факты кодом сошлись не все.")
    return lines or ["Расхождений нет: код и судья совпали по всем ответам."]


def _timing(payload: dict) -> str:
    """Время по частям и стоимость облачных вызовов."""
    timing = payload.get("timing") or {}
    cost = payload.get("cost") or {}
    usage = payload.get("usage") or {}
    judge = usage.get("judge") or {}
    return table(
        ["Статья", "Значение"],
        [["Всего", _duration(timing.get("total"))],
         ["Локальный RAG", _duration(timing.get("local"))],
         ["Облачный конфиг", _duration(timing.get("cloud"))],
         ["Судья", _duration(timing.get("judge"))],
         ["Абляция", _duration(timing.get("ablation"))],
         ["Судья: вход / выход, ток.", f"{fmt(judge.get('prompt'))} / "
                                       f"{fmt(judge.get('completion'))}"],
         ["Стоимость облака", _money(cost.get("cloud"))],
         ["Стоимость судьи", _money(cost.get("judge"))],
         ["Итого", _money(cost.get("total"))]],
        align="lr")


def _refusal(kind: str | None) -> str:
    """Человеческая подпись причины отказа."""
    return {"threshold": "порог", "model": "модель",
            "reranker_empty": "пустой реранкер", "error": "ошибка",
            "budget_empty": "пустой бюджет"}.get(kind or "", kind or "—")

