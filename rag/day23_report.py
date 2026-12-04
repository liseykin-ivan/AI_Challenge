"""Отчёт Дня 23: матрица вариантов, фильтр, переформулировка и порог.

Модуль вынесен из `day23_rerank.py` в окне 23.2, чтобы скрипт дня укладывался
в норму §3.1: здесь только подсчёт метрик по сохранённой матрице и сборка
Markdown. Корпус, индексы и модель модуль не открывает; полная матрица
остаётся в JSON, а в `md` попадают компактные таблицы §8.3.
"""
from __future__ import annotations

from statistics import median

from day8_tokens import money

from .evaluate import has_evidence
from .report import duration, md_cell, num, usage_add

# Порядок стоимости вариантов для правила выбора §8.3: при равенстве hit@5
# и мусора выигрывает более дешёвый.
VARIANT_COST = {
    "vector": 0, "vector+filter": 1, "hybrid": 2,
    "rewrite": 3, "vector+rerank": 4, "combo": 5,
}

INDEXES = ("fixed", "structure")


# --- метрики по матрице -------------------------------------------------------


def hit_payload(hit) -> dict:
    """Краткое описание находки для JSON-отчёта."""
    return {
        "chunk_id": hit.chunk.chunk_id, "source": hit.chunk.source,
        "section": hit.chunk.section, "collection": hit.chunk.collection,
        "length": len(hit.chunk.text), "score": round(float(hit.score), 6),
        "rank": hit.rank, "via": hit.via,
    }


def share(hits, predicate) -> float:
    """Доля находок, удовлетворяющих условию; пустая выдача — 0."""
    hits = list(hits)
    return sum(1 for hit in hits if predicate(hit)) / len(hits) if hits else 0.0


def shares(hits_by_id: dict) -> tuple[float, float]:
    """Доли meta и коротких фрагментов по всем вопросам выдачи."""
    all_hits = [hit for rows in hits_by_id.values() for hit in rows]
    return (share(all_hits, lambda h: h.chunk.collection == "meta"),
            share(all_hits, lambda h: len(hit_text(h)) < 200))


def pooled_share(rows_by_id: dict, key: str) -> float:
    """Доля по всем найденным фрагментам, а не средняя по вопросам.

    Считается по сохранённой матрице: `key` — `meta` или `short`, доля
    во фрагментах вопроса; вес — число фрагментов. Так цифра совпадает
    с `--only search`, где доли считаются по всей выдаче.
    """
    rows = list(rows_by_id.values())
    total = sum(len(row.get("hits") or ()) for row in rows)
    if not total:
        return 0.0
    return sum(float(row.get(key) or 0) * len(row.get("hits") or ())
               for row in rows) / total


def hit_text(hit) -> str:
    """Текст находки как строка (для подсчёта длины)."""
    return str(getattr(hit.chunk, "text", "") or "")


def source_hit(hits, question) -> bool:
    """Попала ли улика во фрагмент из source/also вопроса (§7)."""
    allowed = {question.get("source"), *(question.get("also") or [])} - {None, ""}
    return any(hit.chunk.source in allowed
               and has_evidence(hit.chunk.text, question.get("evidence", ()))
               for hit in hits)


def summary_from_rows(questions, rows_by_id: dict, k: int) -> dict:
    """Сводка hit@K по сохранённым строкам матрицы (без объектов Hit)."""
    rows = []
    for question in questions:
        row = rows_by_id.get(question["id"], {})
        hit = row.get("hit") or {"hit": False, "rank": None, "chunk_id": None}
        rows.append({"id": question["id"], **hit})
    exact = [row for question, row in zip(questions, rows) if question.get("exact")]
    rest = [row for question, row in zip(questions, rows) if not question.get("exact")]
    return {
        "k": k, "total": len(rows),
        "hit": sum(1 for row in rows if row["hit"]),
        "misses": [row["id"] for row in rows if not row["hit"]],
        "rows": rows,
        "exact": {
            "total": len(exact), "hit": sum(1 for row in exact if row["hit"]),
            "misses": [row["id"] for row in exact if not row["hit"]],
        },
        "rest": {
            "total": len(rest), "hit": sum(1 for row in rest if row["hit"]),
            "misses": [row["id"] for row in rest if not row["hit"]],
        },
    }


def account_usage(total: dict, usage: dict | None) -> None:
    """Прибавить `usage` к накопителю, понимая и ответ API, и уже суммы."""
    if not usage:
        return
    if "prompt" in usage and "calls" in usage:
        for key in ("prompt", "completion", "cached", "reasoning", "calls"):
            total[key] += int(usage.get(key) or 0)
        total["list_cost"] += float(usage.get("list_cost") or 0)
        return
    usage_add(total, usage)


def index_totals(payload: dict) -> dict:
    """Суммы по 6 вариантам для сравнения нарезок: hit, мусор, источник."""
    result = {}
    for name in INDEXES:
        result[name] = {
            "hit": sum(payload["summary"][variant][name]["hit"]
                       for variant in payload["variants"]),
            "noise": sum(payload["diagnostics"]["noise"][variant][name]
                         for variant in payload["variants"]),
            "source": sum(payload["diagnostics"]["source_hits"][variant][name]
                          for variant in payload["variants"]),
        }
    return result


def best_index(payload: dict) -> str:
    """Нарезка итоговой конфигурации: лучшая у варианта-победителя.

    Сначала hit@5 у лучшего варианта, затем меньше мусора, затем больше
    попаданий в источник. Так индекс выбирается для той конфигурации, которая
    пойдёт в День 24, а не «в среднем по всем вариантам».
    """
    best = payload.get("best_variant") or best_variant(payload)

    def key(name):
        summary = payload["summary"][best][name]
        noise = payload["diagnostics"]["noise"][best][name]
        source = payload["diagnostics"]["source_hits"][best][name]
        return (-summary["hit"], noise, -source)

    return min(INDEXES, key=key)


def overall_index(payload: dict) -> str:
    """Нарезка по сумме шести вариантов: hit@5, мусор, источник."""
    totals = payload.get("index_totals") or index_totals(payload)

    def key(name):
        row = totals[name]
        return (-row["hit"], row["noise"], -row["source"])

    return min(INDEXES, key=key)


def best_variant(payload: dict) -> str:
    """Лучший вариант: hit@5, затем меньше мусора, затем дешевле (§8.3)."""
    def key(variant):
        total = sum(payload["summary"][variant][name]["hit"] for name in INDEXES)
        noise = sum(payload["diagnostics"]["noise"][variant][name] for name in INDEXES)
        return (-total, noise, VARIANT_COST.get(variant, 99))

    return min(payload["variants"], key=key)


def stats(values) -> dict | None:
    """Минимум, медиана, максимум и среднее для распределения оценок."""
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return None
    return {
        "n": len(clean), "min": round(min(clean), 3),
        "median": round(median(clean), 3), "max": round(max(clean), 3),
        "mean": round(sum(clean) / len(clean), 3),
    }


def threshold_candidates(values, *, step: float, digits: int,
                         limit: int = 3) -> list[float]:
    """Кандидаты τ ниже минимума контрольных top-1: верхняя и ниже."""
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return []
    top = min(clean)
    result = []
    for offset in range(max(1, int(limit))):
        value = round(max(top - offset * step, 0.0), digits)
        if value not in result:
            result.append(value)
    return result


def threshold_summary(payload: dict) -> dict:
    """Распределения top-1 и кандидаты τ Дня 24 по каждой нарезке."""
    result = {}
    for name in INDEXES:
        rows = payload["diagnostics"]["by_index"][name]
        cosine = stats(rows["vector_top1"].values())
        rerank = stats(rows["rerank_top1"].values())
        result[name] = {
            "cosine": cosine,
            "cosine_values": dict(rows["vector_top1"]),
            "cosine_candidates": threshold_candidates(
                rows["vector_top1"].values(), step=0.03, digits=2),
            "rerank": rerank,
            "rerank_values": dict(rows["rerank_top1"]),
            "rerank_candidates": threshold_candidates(
                rows["rerank_top1"].values(), step=1, digits=0, limit=2),
        }
    return result


# --- Markdown -----------------------------------------------------------------


def markdown_report(payload: dict) -> str:
    """Компактный отчёт полного прогона; полная матрица — только в JSON."""
    variants = payload["variants"]
    best = payload["best_variant"]
    won = payload.get("best_index") or best_index(payload)
    overall = payload.get("overall_index") or overall_index(payload)
    other = "fixed" if won == "structure" else "structure"
    overall_other = "fixed" if overall == "structure" else "structure"
    totals = payload.get("index_totals") or index_totals(payload)
    questions = payload["questions_data"]
    thresholds = payload.get("thresholds") or threshold_summary(payload)

    lines = [
        f"# День 23 · Реранкинг и фильтрация — прогон {payload['stamp']}", "",
        f"Модель: `{payload['model']}`; K = {payload['params']['k']}; "
        f"N = {payload['params']['hybrid_n']}; "
        f"реранкер: top-{payload['params']['rerank_top_n']}, "
        f"оценка >= {payload['params']['rerank_min_score']}; "
        f"порог = {payload['params']['filter_threshold']:.2f}; "
        f"RRF k = {payload['params']['rrf_k']}.", "",
        f"Набор: {payload['questions']} вопросов, из них "
        f"{sum(1 for q in questions if q['exact'])} с `exact: true`; "
        "только поиск, без генерации ответов. Полная матрица — в JSON.", "",
        "## Итог", "",
        f"Лучший вариант по §8.3: **{best}** — hit@5 "
        f"{sum(payload['summary'][best][name]['hit'] for name in INDEXES)}/"
        f"{payload['questions'] * len(INDEXES)} по двум индексам, "
        f"мусор {sum(payload['diagnostics']['noise'][best][name] for name in INDEXES)}.",
        "",
        f"Итоговая нарезка для `{best}`: **{won}** — hit@5 "
        f"{payload['summary'][best][won]['hit']}/{payload['summary'][best][won]['total']}, "
        f"мусор {payload['diagnostics']['noise'][best][won]}, в источник "
        f"{payload['diagnostics']['source_hits'][best][won]}/{payload['questions']}; "
        f"у второй — "
        f"{payload['summary'][best][other]['hit']}/"
        f"{payload['summary'][best][other]['total']}, мусор "
        f"{payload['diagnostics']['noise'][best][other]}, в источник "
        f"{payload['diagnostics']['source_hits'][best][other]}/{payload['questions']}. "
        + _config_reason(payload, best, won),
        "",
        f"По сумме шести вариантов впереди **{overall}** — hit@5 "
        f"{totals[overall]['hit']}/{payload['questions'] * len(variants)} против "
        f"{totals[overall_other]['hit']}/{payload['questions'] * len(variants)} у второй, "
        f"мусор {totals[overall]['noise']} против {totals[overall_other]['noise']}. "
        "Разрыв дают `hybrid` и `combo`; у итогового варианта сильнее другая нарезка, "
        "поэтому конфигурация Дня 24 выбирается по варианту-победителю, а не по сумме.",
        "",
        "| Вариант | Индекс | hit@5 | exact (7) | прочие (3) | мусор | "
        "в источник | meta | <200 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in variants:
        for name in INDEXES:
            rows = payload["matrix"][variant][name]
            summary = payload["summary"][variant][name]
            noise = payload["diagnostics"]["noise"][variant][name]
            source = payload["diagnostics"]["source_hits"][variant][name]
            meta = pooled_share(rows, "meta")
            short_share = pooled_share(rows, "short")
            lines.append(
                f"| {variant} | {name} | {summary['hit']}/{summary['total']} | "
                f"{summary['exact']['hit']}/{summary['exact']['total']} | "
                f"{summary['rest']['hit']}/{summary['rest']['total']} | "
                f"{noise} | {source}/{payload['questions']} | "
                f"{meta:.0%} | {short_share:.0%} |")

    lines += ["", "## Top-K до и после фильтра", "",
              "| Вариант | Индекс | кандидатов до | прошло фильтр | в контексте |",
              "|---|---|---:|---:|---:|"]
    for variant in variants:
        for name in INDEXES:
            rows = payload["matrix"][variant][name].values()
            before = sum(row.get("before_count", 0) for row in rows)
            after = sum(row.get("after_count", 0) for row in rows)
            context = sum(row.get("context_count", 0) for row in rows)
            lines.append(f"| {variant} | {name} | {before} | {after} | {context} |")
    lines += ["", "У `vector`, `hybrid` и `rewrite` фильтра нет: «прошло фильтр» "
                  "равно числу кандидатов после слияния. `vector+filter` отсекает "
                  "по косинусу, `vector+rerank` и `combo` — по оценке реранкера; "
                  "в контекст всегда идут первые K.", ""]

    lines += ["## Вопросы по вариантам", ""]
    for name in INDEXES:
        lines += [f"### {name}", "",
                  "| # | exact | Вопрос | " + " | ".join(variants) + " |",
                  "|---|---|---|" + "---|" * len(variants)]
        for question in questions:
            qid = question["id"]
            cells = []
            for variant in variants:
                row = payload["matrix"][variant][name][qid]
                cells.append(str(row["hit"]["rank"]) if row["hit"]["hit"] else "—")
            lines.append(f"| {qid} | {'да' if question['exact'] else '—'} | "
                         f"{md_cell(question['question'], 70)} | "
                         + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## Переформулировка", "",
              "| # | Исходный вопрос | Запрос после переформулировки | "
              "fixed: vector → rewrite | Δhit | structure: vector → rewrite | Δhit |",
              "|---|---|---|---|---|---|---|"]
    for question in questions:
        qid = question["id"]
        query = payload["matrix"]["rewrite"]["fixed"][qid].get("query", "")
        cells = []
        for name in INDEXES:
            base = payload["matrix"]["vector"][name][qid]["hit"]
            new = payload["matrix"]["rewrite"][name][qid]["hit"]
            cells.append(f"{base['rank'] or '—'} → {new['rank'] or '—'}")
            cells.append(_delta(base, new))
        lines.append(f"| {qid} | {md_cell(question['question'], 60)} | "
                     f"{md_cell(query, 60)} | " + " | ".join(cells) + " |")
    lines.append("")

    lines += ["## Ранг улики до реранкера (top-15)", "",
              "| # | vector+rerank: fixed | structure | combo: fixed | structure |",
              "|---|---:|---:|---:|---:|"]
    for question in questions:
        qid = question["id"]
        row = [payload["matrix"][variant][name][qid]
               for variant in ("vector+rerank", "combo") for name in INDEXES]
        lines.append(f"| {qid} | {_rank(row[0])} | {_rank(row[1])} | "
                     f"{_rank(row[2])} | {_rank(row[3])} |")
    counts = []
    for variant in ("vector+rerank", "combo"):
        for name in INDEXES:
            in_top = sum(1 for question in questions
                         if payload["matrix"][variant][name][question["id"]]["before_rank"])
            counts.append(f"{variant} {name} — {in_top}/{payload['questions']}")
    lines += ["", "Входит в top-15 до реранкера: " + "; ".join(counts) + ".", ""]

    lines += ["## Диагностика §8.3", "",
              "| Выдача | Индекс | meta | <200 |",
              "|---|---|---:|---:|"]
    for label, variant in (("вектор top-5", "vector"), ("BM25 top-5", None)):
        for name in INDEXES:
            if variant is None:
                rows = payload["lexical"][name]
                meta = pooled_share(rows, "meta")
                short_share = pooled_share(rows, "short")
            else:
                rows = payload["matrix"][variant][name]
                meta = pooled_share(rows, "meta")
                short_share = pooled_share(rows, "short")
            lines.append(f"| {label} | {name} | {meta:.0%} | {short_share:.0%} |")

    best_meta = {
        name: pooled_share(payload["matrix"][best][name], "meta")
        for name in INDEXES
    }
    meta_note = ", ".join(f"{name} {value:.0%}" for name, value in best_meta.items())
    if max(best_meta.values()) > 0.20:
        meta_note += (" — больше 20%, нужна проверка эвристики фильтра "
                      "`meta` для роли `master` (§8.3).")
    else:
        meta_note += (" — порог 20% не превышен, штраф `meta` не нужен.")
    lines += ["", f"Доля `meta` в top-5 лучшего варианта `{best}`: {meta_note}", ""]

    lines += ["## Порог Дня 24", "",
              "| Оценка | Индекс | 10 значений | мин / медиана / макс | Кандидаты τ |",
              "|---|---|---|---|---|"]
    for label, key, digits in (("косинус top-1", "cosine", 2),
                               ("реранкер top-1", "rerank", 0)):
        for name in INDEXES:
            part = thresholds[name]
            values = sorted(value for value in part[f"{key}_values"].values()
                            if value is not None)
            distribution = part[key]
            shown = ", ".join(
                f"{value:.2f}" if digits else f"{int(value)}" for value in values)
            spread = (f"{distribution['min']:.2f} / {distribution['median']:.2f} / "
                      f"{distribution['max']:.2f}" if distribution else "—")
            candidates = part[f"{key}_candidates"]
            cand = " / ".join(
                f"{value:.2f}" if digits else f"{int(value)}" for value in candidates)
            lines.append(f"| {label} | {name} | {shown} | {spread} | {cand or '—'} |")
    lines += ["", "Кандидаты — верхняя граница (минимум контрольных top-1) и "
                  "значения ниже: у косинуса два шага по 0,03, у целочисленной "
                  "оценки реранкера — на единицу. Порог не должен отсекать вопросы, "
                  "на которые Павильон отвечает. Ловушки в подборе не участвуют (§8.4).", ""]

    lines += ["## Токены и стоимость", "",
              f"- Переформулировка и реранкер: {num(payload['usage']['prompt'])} вход, "
              f"{num(payload['usage']['completion'])} выход, "
              f"вызовов {payload['usage']['calls']}; "
              f"стоимость: {money(payload['cost'])}.", "",
              f"Время прогона: {duration(payload['timing']['total'])}.", ""]
    return "\n".join(lines)


# --- вспомогательные строки ---------------------------------------------------


def _config_reason(payload: dict, variant: str, won: str) -> str:
    """Какие вопросы итоговая нарезка закрывает лучше второй."""
    other = "fixed" if won == "structure" else "structure"
    rows = payload["matrix"][variant]
    only_won = [qid for qid in rows[won]
                if rows[won][qid]["hit"]["hit"] and not rows[other][qid]["hit"]["hit"]]
    only_other = [qid for qid in rows[other]
                  if rows[other][qid]["hit"]["hit"] and not rows[won][qid]["hit"]["hit"]]
    parts = []
    if only_won:
        parts.append(f"`{won}` дополнительно закрывает {', '.join(only_won)}")
    if only_other:
        parts.append(f"`{other}` — {', '.join(only_other)}")
    if not parts:
        return "Наборы попаданий совпадают."
    return "; ".join(parts) + "."


def _rank(row: dict) -> str:
    """Ранг улики до реранкера или прочерк, если её нет в top-15."""
    rank = row.get("before_rank")
    return str(rank) if rank else "—"


def _delta(base: dict, new: dict) -> str:
    """Изменение hit@K: плюс, минус, равно или ноль."""
    if base.get("hit") and new.get("hit"):
        return "="
    if new.get("hit"):
        return "+"
    if base.get("hit"):
        return "−"
    return "0"
