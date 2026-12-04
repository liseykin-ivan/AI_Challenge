"""Отчёт Дня 24: цитаты, источники, порог «не знаю» и ловушки.

Модуль вынесен из `day24_citations.py` в окне 24.2, чтобы скрипт дня
укладывался в норму §3.1: здесь только сборка консольной сводки и Markdown
по готовому payload прогона. Корпус, индексы и модель модуль не открывает;
подробности (проверки цитат, источников, следы порога) остаются в JSON.
"""
from __future__ import annotations

from collections import Counter

from day8_tokens import money

from .evaluate import has_evidence
from .report import duration, md_cell, num


def evidence_sources(hits, question) -> list[str]:
    """Источники фрагментов контекста, в которых стоит улика вопроса."""
    evidence = question.get("evidence", ())
    sources: list[str] = []
    for hit in hits or ():
        chunk = hit.chunk
        if has_evidence(chunk.text, evidence) and chunk.source not in sources:
            sources.append(chunk.source)
    return sources


def source_category(evidence: list[str], question, hits) -> str:
    """Куда попала улика: source / also / meta / other / missing (§7)."""
    allowed = {question.get("source"), *(question.get("also") or [])} - {None, ""}
    if not evidence:
        return "missing"
    if question.get("source") in evidence:
        return "source"
    if any(item in (question.get("also") or []) for item in evidence):
        return "also"
    collections = {hit.chunk.source: hit.chunk.collection for hit in hits or ()}
    if any(collections.get(source) == "meta" for source in evidence):
        return "meta"
    return "other"


def citation_categories(sources, hits, question) -> dict:
    """Разбор источников ответа: канонические, meta, прочие, неизвестные."""
    allowed = {question.get("source"), *(question.get("also") or [])} - {None, ""}
    mapping = {hit.chunk.chunk_id: hit.chunk for hit in hits or ()}
    result = {"total": 0, "canonical": 0, "meta": 0, "other": 0,
              "unknown": 0, "sources": []}
    for item in sources or ():
        chunk_id = str(item.get("chunk_id") or "")
        chunk = mapping.get(chunk_id)
        result["total"] += 1
        result["sources"].append(chunk.source if chunk else chunk_id or "?")
        if chunk is None:
            result["unknown"] += 1
        elif chunk.source in allowed:
            result["canonical"] += 1
        elif chunk.collection == "meta":
            result["meta"] += 1
        else:
            result["other"] += 1
    return result


def summarize(rows: list[dict], traps: list[dict]) -> dict:
    """Сводные метрики §7 по ответам на вопросы и ловушки."""
    quote_total = sum(len(row["quotes"]["checks"]) for row in rows)
    quote_verified = sum(check["verified"] for row in rows
                         for check in row["quotes"]["checks"])
    source_total = sum(len(row["sources"]["checks"]) for row in rows)
    source_verified = sum(check["verified"] for row in rows
                          for check in row["sources"]["checks"])
    fabricated = [trap["id"] for trap in traps if trap["answer"]["known"]]
    refusals = Counter(trap["refusal"] for trap in traps if trap["refusal"])
    q04 = next((row for row in rows if row["id"] == "q04"), None)
    return {
        "sources_present": sum(1 for row in rows
                               if row["answer"]["known"] and row["answer"]["sources"]),
        "quotes_present": sum(1 for row in rows
                              if row["answer"]["known"] and row["answer"]["quotes"]),
        "quote_checks": {"total": quote_total, "verified": quote_verified,
                         "unverified": quote_total - quote_verified},
        "source_checks": {"total": source_total, "verified": source_verified,
                          "unverified": source_total - source_verified},
        "unverified_quotes_share": (
            (quote_total - quote_verified) / quote_total if quote_total else 0.0),
        "grounded": dict(Counter(row["judge"].get("grounded", "no") for row in rows)),
        "verdicts": dict(Counter(row["judge"].get("verdict", "wrong") for row in rows)),
        "classes": dict(Counter(row["class"] for row in rows)),
        "known_questions": sum(1 for row in rows if row["answer"]["known"]),
        "source_hit": sum(1 for row in rows if row["source_hit"]),
        "source_category": dict(Counter(row["source_category"] for row in rows)),
        "cited_canonical": sum(1 for row in rows
                               if row["citations"]["canonical"]),
        "q04": ({
            "source_hit": q04["source_hit"],
            "evidence_sources": q04["evidence_sources"],
            "cited_sources": q04["citations"]["sources"],
        } if q04 else None),
        "traps": {"unknown": sum(1 for trap in traps if not trap["answer"]["known"]),
                  "fabricated": len(fabricated),
                  "fabricated_ids": fabricated,
                  "refusal": dict(refusals)},
        "fabricated_share": len(fabricated) / len(traps) if traps else 0.0,
        "discrepancies": _discrepancies(rows),
    }


def _discrepancies(rows: list[dict]) -> list[dict]:
    """Расхождения проверки фактов кодом и вердикта судьи."""
    result = []
    for row in rows:
        facts = row["facts"]
        verdict = row["judge"].get("verdict", "")
        if facts["correct"] and verdict != "correct":
            kind = "факты кодом сошлись, судья не поставил correct"
        elif not facts["correct"] and verdict == "correct":
            kind = "судья поставил correct, факты кодом сошлись не все"
        else:
            continue
        result.append({"id": row["id"], "kind": kind, "verdict": verdict,
                       "why": row["judge"].get("why", "")})
    return result


REFUSAL_LABELS = {
    "threshold": "порог в коде",
    "model": "отказ модели",
    "reranker_empty": "пустой реранкер",
}


def refusal_kind(answer, trace: dict) -> str | None:
    """Почему ответ «не знаю»: порог, пустой реранкер или отказ модели."""
    if answer.known:
        return None
    if not trace.get("threshold_pass"):
        return "threshold"
    if trace.get("note") == "реранкер не оставил фрагментов":
        return "reranker_empty"
    return "model"


def answer_payload(answer) -> dict:
    """Ответ и его метаданные для JSON-отчёта."""
    return {"text": answer.text, "known": bool(answer.known),
            "usage": answer.usage, "latency": answer.latency,
            "sources": answer.sources, "quotes": answer.quotes}


def trace_payload(trace: dict) -> dict:
    """След порога и реранкера для JSON-отчёта."""
    keys = ("best_cosine", "threshold_pass", "best_rerank", "context_count",
            "rerank_cached", "parsed", "known", "note")
    return {key: trace.get(key) for key in keys}


def _share(part: int, total: int) -> str:
    """Доля в виде `3/5 (60%)`; пустой знаменатель — прочерк."""
    if not total:
        return f"{part}/{total} (—)"
    return f"{part}/{total} ({part / total:.0%})"


def _counter_text(counter: dict) -> str:
    """Распределение по убыванию в одну строку."""
    return ", ".join(f"{name} — {count}"
                     for name, count in sorted(counter.items(),
                                               key=lambda item: (-item[1], item[0]))) or "нет"


def summary_lines(payload: dict) -> list[str]:
    """Короткая сводка полного прогона (до ~40 строк)."""
    summary = payload["summary"]
    lines = [
        f"  источники: {summary['sources_present']}/{payload['questions']}; "
        f"цитаты: {summary['quotes_present']}/{payload['questions']}",
        f"  цитаты: {summary['quote_checks']['total']}, подтверждено "
        f"{summary['quote_checks']['verified']}, не подтверждено "
        f"{summary['quote_checks']['unverified']} "
        f"({summary['unverified_quotes_share']:.0%})",
        "  grounded: " + _counter_text(summary["grounded"]),
        "  вердикт судьи: " + _counter_text(summary["verdicts"]),
        "  классы по поиску: " + _counter_text(summary["classes"]),
    ]
    categories = summary["source_category"]
    lines.append(
        "  в источник: " + ", ".join(f"{name} — {count}"
                                    for name, count in categories.items()
                                    if count) if any(categories.values())
        else "  в источник: нет попаданий"
    )
    q04 = summary.get("q04")
    if q04:
        where = ", ".join(q04.get("evidence_sources", [])) or "нет"
        lines.append(f"  q04: улика в {where}; в источник — "
                     f"{'да' if q04.get('source_hit') else 'нет'}")
    traps = summary["traps"]
    refusal = traps["refusal"]
    lines.append(
        f"  ловушки: «не знаю» {traps['unknown']}/{payload['traps_count']} "
        f"(порог — {refusal.get('threshold', 0)}, модель — "
        f"{refusal.get('model', 0)}, пустой реранкер — "
        f"{refusal.get('reranker_empty', 0)}); сочинено "
        f"{traps['fabricated']}/{payload['traps_count']}"
        + (f" ({', '.join(traps['fabricated_ids'])})" if traps["fabricated_ids"] else "")
    )
    lines.append(
        f"  доля сочинённых на ловушках: {summary['fabricated_share']:.0%}; "
        f"цитат без подтверждения: {summary['unverified_quotes_share']:.0%}"
    )
    usage = payload["usage"]
    lines.append(
        f"  токены: ответы {num(usage['answer']['prompt'])} вход / "
        f"{num(usage['answer']['completion'])} выход; реранкер "
        f"{num(usage['rerank']['prompt'])} / {num(usage['rerank']['completion'])}; "
        f"судья {num(usage['judge']['prompt'])} / {num(usage['judge']['completion'])}"
    )
    if payload["cost"].get("total") is not None:
        lines.append(f"  стоимость: {money(payload['cost']['total'])}")
    return lines


def markdown_report(payload: dict) -> str:
    """Отчёт полного прогона Дня 24 в Markdown."""
    summary = payload["summary"]
    lines = [
        f"# День 24 · Цитаты, источники и «не знаю» — прогон {payload['stamp']}",
        "",
        f"Ответы: `{payload['answer_model']}`; судья: `{payload['judge_model']}`; "
        f"индекс: `{payload['strategy']}`; вариант: `{payload['variant']}`; "
        f"K = {payload['k']}; τ = {payload['params']['tau']:.2f} "
        f"({payload['params']['score_type']}).",
        "",
        "## Итог",
        "",
        f"- Источники есть в **{summary['sources_present']} из {payload['questions']}** "
        f"ответах; цитаты — в **{summary['quotes_present']} из {payload['questions']}**.",
        f"- Цитат всего {summary['quote_checks']['total']}: подтверждено дословно "
        f"**{summary['quote_checks']['verified']}**, не подтверждено "
        f"**{summary['quote_checks']['unverified']}** "
        f"(доля неподтверждённых — **{summary['unverified_quotes_share']:.0%}**).",
        f"- Источники подтверждены кодом: {summary['source_checks']['verified']} из "
        f"{summary['source_checks']['total']}.",
        "- Смысл ответа подтверждён цитатами (судья, `grounded`): "
        f"yes — {summary['grounded'].get('yes', 0)}, "
        f"partial — {summary['grounded'].get('partial', 0)}, "
        f"no — {summary['grounded'].get('no', 0)}.",
        "- Верность (судья): " + _counter_text(summary["verdicts"]) + ".",
        "- Классы по поиску (§7): " + _counter_text(summary["classes"]) + ".",
        f"- Ловушки: «не знаю» — **{summary['traps']['unknown']} из "
        f"{payload['traps_count']}**, сочинён ответ — "
        f"**{summary['traps']['fabricated']} из {payload['traps_count']}** "
        f"(доля сочинённых — **{summary['fabricated_share']:.0%}**).",
        "- Отказ на ловушках: порог в коде — "
        f"{summary['traps']['refusal'].get('threshold', 0)}, отказ модели — "
        f"{summary['traps']['refusal'].get('model', 0)}, пустой реранкер — "
        f"{summary['traps']['refusal'].get('reranker_empty', 0)}.",
        "",
        "## Попадание в источник",
        "",
        "§7: ответ опирается на `source`/`also`, а не на обзор, `VERIFICATION` или `CHANGELOG`.",
        "",
        "| Куда попала улика | Ответов |",
        "|---|---:|",
    ]
    names = {"source": "`source` вопроса", "also": "`also` вопроса",
             "meta": "`meta` (обзор/`CHANGELOG`)", "other": "другой файл",
             "missing": "улики нет в top-K"}
    for key, label in names.items():
        lines.append(f"| {label} | {summary['source_category'].get(key, 0)} |")
    q04 = summary.get("q04")
    if q04:
        lines += [
            "",
            f"- **q04 отдельно.** Улика найдена в: "
            f"{', '.join('`' + item + '`' for item in q04.get('evidence_sources', [])) or 'нет'}; "
            f"попадание в канонический источник — "
            f"{'да' if q04.get('source_hit') else '**нет**'}.",
        ]
        if q04.get("cited_sources"):
            lines.append(
                "  Цитаты ответа ссылаются на: "
                + ", ".join(f"`{item}`" for item in q04["cited_sources"]) + "."
            )

    lines += [
        "",
        "## Вопросы",
        "",
        "| # | Вопрос | Ответ | Источники | Цитаты | Судья | grounded | Класс | В источник |",
        "|---|---|---|---:|---|---|---|---|---|",
    ]
    for row in payload["rows"]:
        quotes = row["quotes"]["summary"]
        quote_cell = (f"{quotes['verified']}/{quotes['total']}"
                      if quotes["total"] else "нет")
        lines.append(
            f"| {row['id']} | {md_cell(row['question'], 80)} | "
            f"{md_cell(row['answer']['text'], 220)} | "
            f"{len(row['answer']['sources'])} | {quote_cell} | "
            f"{row['judge'].get('verdict', '—')} | "
            f"{row['judge'].get('grounded', '—')} | {row['class']} | "
            f"{row['source_category']} |"
        )

    lines += [
        "",
        "## Ловушки",
        "",
        "| # | Вопрос | Ответ | known | Отказ |",
        "|---|---|---|---|---|",
    ]
    for trap in payload["traps"]:
        refusal = {"threshold": "порог в коде", "model": "отказ модели",
                   "reranker_empty": "пустой реранкер"}.get(trap["refusal"], "—")
        lines.append(
            f"| {trap['id']} | {md_cell(trap['question'], 100)} | "
            f"{md_cell(trap['answer']['text'], 220)} | "
            f"{'да' if trap['answer']['known'] else 'нет'} | {refusal} |"
        )

    lines += ["", "## Разбор", ""]
    issues = []
    for row in payload["rows"]:
        bad_quotes = [check for check in row["quotes"]["checks"]
                      if not check["verified"]]
        bad_sources = [check for check in row["sources"]["checks"]
                       if not check["verified"]]
        if bad_quotes:
            issues.append(
                f"- **{row['id']} — цитаты.** "
                + "; ".join(f"«{md_cell(c['text'], 120)}» — {c['reason']}"
                            for c in bad_quotes)
            )
        if bad_sources:
            issues.append(
                f"- **{row['id']} — источники.** "
                + "; ".join(f"`{c['chunk_id']}` — {c['reason']}"
                            for c in bad_sources)
            )
        if row["judge"].get("verdict") in ("partial", "wrong"):
            issues.append(
                f"- **{row['id']} — вердикт `{row['judge']['verdict']}`.** "
                f"Судья: «{md_cell(row['judge'].get('why', ''), 240)}»; "
                f"класс — `{row['class']}`, улика — `{row['source_category']}`."
            )
        if not row["answer"]["known"]:
            issues.append(
                f"- **{row['id']} — отказ.** Косинус top-1 "
                f"{row['trace'].get('best_cosine')}; "
                f"порог пройден: {'да' if row['trace'].get('threshold_pass') else 'нет'}."
            )
    fabricated = [trap for trap in payload["traps"] if trap["answer"]["known"]]
    for trap in fabricated:
        issues.append(
            f"- **{trap['id']} — сочинённый ответ на ловушке.** "
            f"«{md_cell(trap['answer']['text'], 240)}»; тема: "
            f"{md_cell(trap.get('near', ''), 160)}."
        )
    lines += issues or ["Ошибок и отказов нет."]

    lines += ["", "## Расхождения фактов и судьи", ""]
    discrepancies = summary.get("discrepancies", [])
    if not discrepancies:
        lines.append("Расхождений нет: код и судья совпали по всем ответам.")
    for item in discrepancies:
        lines.append(
            f"- **{item['id']}** — {item['kind']}. Судья: `{item['verdict']}`, "
            f"«{md_cell(item['why'], 240)}»."
        )

    judge_cost = (money(payload["cost"]["judge"])
                  if payload["cost"]["judge"] is not None else "—")
    total_cost = (money(payload["cost"]["total"])
                  if payload["cost"].get("total") is not None else "—")
    lines += [
        "",
        "## Токены и стоимость",
        "",
        f"- Ответы: {num(payload['usage']['answer']['prompt'])} вход, "
        f"{num(payload['usage']['answer']['completion'])} выход; "
        f"стоимость: {money(payload['cost']['answer']) if payload['cost']['answer'] is not None else '—'}.",
        f"- Реранкер: {num(payload['usage']['rerank']['prompt'])} вход, "
        f"{num(payload['usage']['rerank']['completion'])} выход; "
        f"стоимость: {money(payload['cost']['rerank']) if payload['cost']['rerank'] is not None else '—'}.",
        f"- Судья: {num(payload['usage']['judge']['prompt'])} вход, "
        f"{num(payload['usage']['judge']['completion'])} выход; "
        f"стоимость: {judge_cost}.",
        f"- Итого: {total_cost}.",
        "",
        f"Время прогона: {duration(payload['timing']['total'])}.",
        "",
    ]
    return "\n".join(lines)
