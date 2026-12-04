"""Markdown-отчёт Дня 25: диалоги, hit@5, источники, факты и цель.

Модуль вынесен из `rag/day25_report.py`, чтобы каждый модуль отчёта
укладывался в ~400 строк (§3.1): здесь только сборка Markdown по готовому
payload прогона. Сводка и консольные строки остаются в `rag/day25_report.py`;
модуль ничего не печатает и не открывает корпус или индексы.
"""
from __future__ import annotations

from day8_tokens import money

from .day25_report import GOAL_MATCH
from .report import duration, md_cell, num


def _retrieval(row: dict, scope: str) -> dict | None:
    """Выдача поиска по реплике: `standalone` или `original`."""
    return (row.get("retrieval") or {}).get(scope)


def _hit_cell(row: dict, scope: str, pipeline: str) -> str:
    """Ячейка hit@5: «да, ранг N» / «нет» / «—»."""
    item = _retrieval(row, scope)
    if not item:
        return "—"
    hit = item.get(pipeline) or {}
    if not hit.get("hit"):
        return "нет"
    return f"да, {hit.get('rank')}"


def _sources_text(row: dict) -> str:
    """Источники ответа: файл и сохранённые chunk_id, по одному файлу на запись."""
    rows = (row.get("sources") or {}).get("rows") or []
    parts = []
    for item in rows:
        chunks = ", ".join(item.get("chunk_ids") or []) or "—"
        parts.append(f"`{item.get('source')}` ({chunks})")
    return "; ".join(parts) or "—"


def _fraction(part: int, total: int) -> str:
    """Доля как `3/5 (60%)`; пустой знаменатель — прочерк."""
    return f"{part}/{total} ({part / total:.0%})" if total else f"{part}/{total} (—)"


def markdown_report(payload: dict) -> str:
    """Отчёт полного прогона Дня 25 в Markdown."""
    summary = payload["summary"]
    retrieval = summary["retrieval"]
    sources = summary["sources"]
    lines = [
        f"# День 25 · Мини-чат с RAG и памятью задачи — прогон {payload['stamp']}",
        "",
        f"Модель: `{payload['model']}`; конфигурация `{payload['variant']}` / "
        f"`{payload['strategy']}`; K = {payload['k']}; τ `pavilion` = "
        f"{payload['params']['tau_pavilion']:.2f}, `master` = "
        f"{payload['params']['tau_master']:.2f} (τ — для Дня 24 и калибровки); "
        f"гейт `knowledge` — реранкер; сценариев "
        f"{len(payload['dialogs'])}, реплик {summary['turns']}.",
        "",
        "## Итог",
        "",
        f"- Неполных реплик — **{summary['incomplete_turns']}**; с уликами — "
        f"{summary['evidence_turns']}.",
        f"- **hit@5 по исходной фразе** — итоговая выдача "
        f"**{_fraction(retrieval['original']['final']['hit'], retrieval['compared'])}**, "
        f"вектор top-5 "
        f"{_fraction(retrieval['original']['vector']['hit'], retrieval['compared'])}.",
        f"- **hit@5 по восстановленному вопросу** — итоговая выдача "
        f"**{_fraction(retrieval['standalone']['final']['hit'], retrieval['compared'])}**, "
        f"вектор top-5 "
        f"{_fraction(retrieval['standalone']['vector']['hit'], retrieval['compared'])}.",
        f"- Изменение по итоговой выдаче: лучше — "
        f"{len(retrieval['improved_final'])}, хуже — "
        f"{len(retrieval['worsened_final'])}, мимо в обоих — "
        f"{len(retrieval['both_miss_final'])}.",
        f"- Источники в ответах «знаю»: **{sources['with_sources']} из "
        f"{sources['answers']}** (knowledge — {sources['knowledge_with_sources']} "
        f"из {sources['knowledge']}, memory — {sources['memory_with_sources']} "
        f"из {sources['memory']}); дедупликация по файлу без потери `chunk_id` — "
        f"**{sources['knowledge_chunks']}** фрагментов в "
        f"{sources['knowledge_files']} файлах.",
        f"- «Не знаю» на репликах с уликами: "
        f"**{_fraction(summary['refusals']['unknown'], summary['refusals']['evidence_turns'])}**; "
        f"по ролям — "
        + ", ".join(
            f"`{role}` {stats['evidence_turns'] - stats['known']}/"
            f"{stats['evidence_turns']}"
            for role, stats in summary["refusals"]["by_role"].items())
        + ".",
        f"- Цель на последней реплике названа верно: "
        f"**{summary['goals']['named']} из {summary['goals']['total']}** "
        f"(ветка `memory`, порог не применяется).",
        f"- Факты задачи: {summary['facts']['writes']} записей, ключи — "
        f"{', '.join('`' + key + '`' for key in summary['facts']['keys']) or 'нет'}; "
        f"«цель» появилась на реплике {summary['facts']['first_goal_turn'] or '—'}.",
        f"- Реранкер: реальных вызовов **{summary['reranker']['calls']}**, из кэша "
        f"{summary['reranker']['cached']}; кэша Дня 23 для вопросов диалогов нет.",
        "",
        "## Сравнение исходной и восстановленной реплики",
        "",
        "§7: hit@5 — в первых пяти фрагментах выдачи есть хотя бы одна улика. "
        "Показаны `vector` top-5 и итоговая выдача `vector+rerank`.",
        "",
        "| Сценарий | # | Исходная реплика | Восстановленный вопрос | "
        "Исходная: вектор / итог | Восстановленная: вектор / итог |",
        "|---|---|---|---|---|---|",
    ]
    for dialog in payload["dialogs"]:
        for row in dialog["turns"]:
            if not row.get("incomplete"):
                continue
            lines.append(
                f"| {dialog['id']} | {row['turn']} | "
                f"{md_cell(row['user'], 70)} | "
                f"{md_cell(row['standalone'], 90)} | "
                f"{_hit_cell(row, 'original', 'vector')} / "
                f"{_hit_cell(row, 'original', 'final')} | "
                f"{_hit_cell(row, 'standalone', 'vector')} / "
                f"{_hit_cell(row, 'standalone', 'final')} |"
            )

    for dialog in payload["dialogs"]:
        lines += _dialog_markdown(dialog, payload)

    lines += [
        "",
        "## Отказы на репликах с уликами по ролям",
        "",
        "Гейт `knowledge` — LLM-реранкер: ответ строится, если он оставил "
        "фрагменты с оценкой ≥ 2. «Пустой реранкер» — таких фрагментов нет; "
        "«модель» — `known: false` при непустом контексте. Косинус top-1 "
        "стоит рядом для диагностики, отказом в чате он не является.",
        "",
        "| Роль | Реплик с уликами | «Знаю» | Пустой реранкер | Отказ модели | "
        "Реплики с отказом |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for role, stats in summary["refusals"]["by_role"].items():
        turns = ", ".join(
            f"{item['turn']} ({item['kind']}, "
            f"{item['cosine']:.4f})"
            if item.get("cosine") is not None
            else f"{item['turn']} ({item['kind']})"
            for item in stats["refusal_turns"]) or "—"
        lines.append(
            f"| `{role}` | {stats['evidence_turns']} | {stats['known']} | "
            f"{stats['reranker_empty']} | {stats['model']} | {turns} |"
        )

    lines += [
        "",
        "## Токены и стоимость",
        "",
        "| Статья | Вход | Выход | Стоимость |",
        "|---|---:|---:|---:|",
    ]
    names = {"answer": "Ответы", "rerank": "Реранкер",
             "restore": "Восстановление вопроса"}
    for key, label in names.items():
        value = payload["usage"][key]
        price = payload["cost"].get(key)
        lines.append(
            f"| {label} | {num(value['prompt'])} | {num(value['completion'])} | "
            f"{money(price) if price is not None else '—'} |"
        )
    total = payload["cost"].get("total")
    lines.append(f"| **Итого** | | | **{money(total) if total is not None else '—'}** |")

    lines += [
        "",
        f"Время прогона: {duration(payload['timing']['total'])}. "
        f"Для сравнения: кэшированный прогон Дня 24 — $0,007 и 59,7 с.",
        "",
        "## Оговорки",
        "",
        "- **Кэш реранкера.** Прогон шёл со свежим кэшем во временной папке: "
        "у вопросов диалога записей Дня 23 нет, поэтому реранкер вызван на каждой "
        "`knowledge`-реплике. Повторные замеры тех же вопросов внутри прогона "
        "берутся из кэша (см. счётчик выше).",
        "- **Проверка цели.** «Названа верно» — доля значимых основ цели, "
        "покрытая формулировкой в памяти, не ниже "
        f"{GOAL_MATCH:.0%}; точные значения и факты — в JSON.",
        "- **Один прогон.** `temperature=0` снижает, но не убирает разброс модели.",
        "",
    ]
    return "\n".join(lines)


def _dialog_markdown(dialog: dict, payload: dict) -> list[str]:
    """Раздел одного сценария: реплики, источники, отказы, факты и цель."""
    name = dialog.get("id", "")
    role = dialog.get("role", "")
    constraints = "; ".join(dialog.get("constraints") or []) or "—"
    lines = [
        "",
        f"## Сценарий {name} — `{role}`",
        "",
        f"**Цель.** {dialog.get('goal', '')}",
        "",
        f"**Ограничения.** {constraints}",
        "",
        "### Реплики",
        "",
        "| # | Реплика | Ветка | Ответ | Файлов-источников | cos top-1 | Отказ |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for row in dialog.get("turns", []):
        trace = row.get("trace") or {}
        cosine = trace.get("best_cosine")
        answer = row["answer"]
        refusal = row.get("refusal")
        lines.append(
            f"| {row['turn']} | {md_cell(row['user'], 80)} | "
            f"{row['intent']} | "
            f"{'знаю' if answer['known'] else 'не знаю'}"
            f"{' (' + md_cell(answer['text'], 80) + ')' if answer['known'] else ''} | "
            f"{row['sources']['count']} | "
            f"{'—' if cosine is None else f'{cosine:.4f}'} | "
            f"{refusal or '—'} |"
        )

    lines += ["", "### Источники по репликам", ""]
    for row in dialog.get("turns", []):
        if row["answer"]["known"] and row["sources"]["present"]:
            lines.append(f"- **{row['turn']}.** {_sources_text(row)}")
    if not any(row["answer"]["known"] and row["sources"]["present"]
               for row in dialog.get("turns", [])):
        lines.append("Источников нет.")

    bad = [row for row in dialog.get("turns", []) if row.get("evidence")
           and not row["answer"]["known"]]
    lines += ["", "### Отказы на репликах с уликами", ""]
    if not bad:
        lines.append("Отказов нет: на всех репликах с уликами ответ известен.")
    for row in bad:
        trace = row.get("trace") or {}
        cosine = trace.get("best_cosine")
        shown = "—" if cosine is None else f"{cosine:.4f}"
        lines.append(
            f"- **{row['turn']}** — `{row.get('refusal') or 'model'}`; "
            f"косинус top-1 {shown}; ответ: "
            f"«{md_cell(row['answer']['text'], 180)}»."
        )

    lines += [
        "",
        "### Факты задачи",
        "",
        "| # | Записано на реплике | Ключи в памяти | Доля основ цели |",
        "|---|---|---|---:|",
    ]
    for row in dialog.get("turns", []):
        written = "; ".join(
            f"`{item['key']}` = {md_cell(item.get('value') or '', 90)}"
            for item in row["facts"]["written"])
        keys = ", ".join(f"`{key}`" for key in row["facts"]["current"]) or "—"
        lines.append(
            f"| {row['turn']} | {written or '—'} | {keys} | "
            f"{row['facts']['goal_share']:.0%} |"
        )

    goal = next((item for item in payload["summary"]["goals"]["by_dialog"]
                 if item["id"] == name), None)
    lines += ["", "### Цель на последней реплике", ""]
    if goal:
        last = dialog["turns"][-1]
        lines += [
            f"- Ветка ответа: `{goal['last_intent']}` / `{goal['last_mode']}`; "
            f"гейт: "
            f"{'память задачи, реранкер не применялся' if goal.get('gate') == 'memory' else 'реранкер'}.",
            f"- Цель в памяти: «{md_cell(goal.get('goal_fact') or '', 220)}».",
            f"- Ответ: «{md_cell(last['answer']['text'], 400)}».",
            f"- Покрытие значимых основ цели: **{goal['goal_share']:.0%}**; "
            f"итог — {'верно' if goal['named'] else '**не названа**'}.",
            f"- К реплике {goal['checkpoint_turn']} (проверка «не потеряна»): "
            f"«цель» в памяти — "
            f"{'есть' if goal['checkpoint_present'] else '**нет**'}, "
            f"покрытие {goal['checkpoint_share']:.0%}.",
        ]
    return lines
