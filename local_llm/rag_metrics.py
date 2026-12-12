"""Строки и сводки прогона Дня 28: ответ, судья, факты, поиск, скорость, ретраи.

Модуль не печатает и не вызывает модель: он собирает строки payload из уже
полученных ответов и считает сводки по конфигу (верные по `type`, скорость,
ретраи, отказы, ловушки). Оркестрация — `local_llm/rag_run.py`, Markdown —
`local_llm/rag_report.py`.
"""
from __future__ import annotations

import time
from statistics import median

from rag.day24_report import evidence_sources, source_category
from rag.evaluate import context_noise, hit_at_k, judge
from rag.facts import check_facts
from rag.report import usage_add
from rag.schema import Hit, RagAnswer


def _refusal_kind(answer: RagAnswer, trace: dict) -> str | None:
    """Причина «не знаю»: порог, пустой реранкер, пустой бюджет или модель."""
    if answer.known:
        return None
    if not trace.get("threshold_pass"):
        return "threshold"
    note = trace.get("note")
    if note == "реранкер не оставил фрагментов":
        return "reranker_empty"
    if note == "бюджет контекста не оставил фрагментов":
        return "budget_empty"
    return "model"

def error_rows(question: dict, run: str, error: Exception, *,
               k: int = 5) -> tuple[dict, dict]:
    """Две строки отказа из одного исключения (полный и бюджетный прогон)."""
    def one(name: str) -> dict:
        return row_for(question, None, {"note": str(error)}, error, [], k=k, run=name)
    return one("local_full"), one("local_budget")


def row_for(question: dict, answer: RagAnswer | None, trace: dict,
            error: Exception | None, retrieval_hits: list[Hit], *, k: int,
            run: str) -> dict:
    """Строка вопроса: ответ, судья, факты, поиск, скорость и ретраи."""
    allowed = {question.get("source"), *(question.get("also") or [])} - {None, ""}
    evidence = evidence_sources(retrieval_hits, question)
    facts = _facts(answer, question)
    usage = dict(answer.usage or {}) if answer is not None else {}
    latency = float(answer.latency) if answer is not None else 0.0
    completion = int(usage.get("completion_tokens") or usage.get("completion") or 0)
    tps = trace.get("eval_tps") or (completion / latency if latency else None)
    prompt_tokens = trace.get("prompt_tokens") or usage.get("prompt_tokens")
    completion_tokens = trace.get("completion_tokens") or usage.get("completion_tokens")
    # Вопрос без генерации (порог, пустой реранкер) не должен давать ноль
    # в средние tok/s и TTFT: считаем их только по генерациям (ревизия 28).
    generated = int(trace.get("generation_attempts") or 0) > 0
    return {
        "run": run, "id": question["id"], "type": question.get("type", ""),
        "question": question["question"], "expected": question.get("expected", ""),
        "source": question.get("source", ""), "also": question.get("also", []),
        "exact": bool(question.get("exact")),
        "answer": {
            "ok": answer is not None,
            "text": answer.text if answer is not None else "",
            "known": bool(answer.known) if answer is not None else False,
            "sources": answer.sources if answer is not None else [],
            "quotes": answer.quotes if answer is not None else [],
            "usage": usage, "latency": latency,
        },
        "trace": trace,
        "judge": {}, "facts": facts, "correct": False,
        "hit": hit_at_k(retrieval_hits, question, k=k),
        "noise": len(context_noise(retrieval_hits, question)),
        "evidence_sources": evidence,
        "source_hit": bool(set(evidence) & allowed),
        "source_category": source_category(evidence, question, retrieval_hits),
        "refusal": _refusal_kind(answer, trace) if answer is not None else "error",
        "error": _error_text(error),
        "speed": {"latency": latency, "gen_latency": trace.get("gen_latency"),
                  "ttft": trace.get("ttft") if generated else None,
                  "eval_tps": trace.get("eval_tps") if generated else None,
                  "tps_estimate": round(tps, 1) if tps else None,
                  "prompt_tokens": prompt_tokens,
                  "completion_tokens": completion_tokens},
        "retries": {"generation_attempts": trace.get("generation_attempts", 0),
                    "generation_retries": trace.get("generation_retries", 0),
                    "stream_retries": trace.get("stream_retries", 0)},
    }


def trap_row(trap: dict, answer: RagAnswer | None, trace: dict,
             error: Exception | None) -> dict:
    """Строка ловушки: ответила ли модель и чем отказ получен."""
    refusal = _refusal_kind(answer, trace) if answer is not None else "error"
    return {
        "id": trap["id"], "question": trap["question"],
        "near": trap.get("near", ""), "why": trap.get("why", ""),
        "known": bool(answer.known) if answer is not None else False,
        "refusal": refusal, "error": _error_text(error),
        "answer": {"text": answer.text if answer is not None else "",
                   "usage": dict(answer.usage or {}) if answer is not None else {},
                   "latency": answer.latency if answer is not None else 0.0},
        "trace": {key: trace.get(key) for key in
                  ("best_cosine", "threshold_pass", "best_rerank", "rerank_cached",
                   "parsed", "finish_reason", "note")},
        "rerank_usage": trace.get("rerank_usage") or {},
    }


def judge_row(client, question: dict, row: dict) -> tuple[dict, float]:
    """Один вызов судьи; отказ модели не валит прогон."""
    if not row["answer"]["ok"]:
        return ({"verdict": "error", "grounded": "no",
                 "why": row.get("error") or "ответа нет", "usage": {},
                 "latency": 0.0, "model": ""}, 0.0)
    started = time.perf_counter()
    try:
        result = judge(client, question, row["answer"]["text"],
                       row["answer"]["quotes"])
    except Exception as error:
        result = {"verdict": "error", "grounded": "no",
                  "why": f"судья не ответил: {error}", "usage": {},
                  "latency": 0.0, "model": ""}
    return result, time.perf_counter() - started


def finish_row(row: dict, question: dict) -> None:
    """Досчитать верность и класс после судьи."""
    verdict = row["judge"].get("verdict", "error")
    row["correct"] = bool(verdict == "correct" or row["facts"]["correct"])
    row["class"] = ("correct" if row["correct"] else
                    "partial" if verdict == "partial" or row["facts"].get("found")
                    else "generation_miss" if row["hit"].get("hit")
                    else "search_miss")
    attempts = int(row["trace"].get("generation_attempts") or 0)
    row["format_ok"] = attempts == 0 or bool(row["trace"].get("parsed"))
    row["finish_reason"] = row["trace"].get("finish_reason")


def _facts(answer: RagAnswer | None, question: dict) -> dict:
    """Проверка `facts` кодом; при отказе модели — пусто и неверно."""
    facts = question.get("facts", [])
    if answer is None:
        return {"correct": False, "found": [], "missing": list(facts)}
    return check_facts(answer.text, facts)


def _error_text(error: Exception | None) -> str:
    """Короткий текст отказа для JSON."""
    if error is None:
        return ""
    return f"{type(error).__name__}: {error}"[:500]


def account_usage(total: dict, usage: dict | None) -> None:
    """Прибавить usage, если вызов действительно был."""
    if usage:
        usage_add(total, usage)


def run_block(rows: list[dict], traps: list[dict], title: str) -> dict:
    """Сводка одного конфига: верные по type, скорость, ретраи, отказы, ловушки."""
    types: dict[str, dict] = {}
    for row in rows:
        item = types.setdefault(row["type"], {"total": 0, "correct": 0, "ids": []})
        item["total"] += 1
        item["correct"] += int(row["correct"])
        item["ids"].append(row["id"])
    failures = [row["id"] for row in rows if not row["correct"]]
    refusals: dict[str, int] = {}
    for row in rows:
        if row["refusal"]:
            refusals[row["refusal"]] = refusals.get(row["refusal"], 0) + 1
    speeds = [row["speed"] for row in rows if row["answer"]["ok"]]
    return {
        "title": title,
        "rows": rows,
        "correct": sum(1 for row in rows if row["correct"]),
        "total": len(rows),
        "correct_ids": [row["id"] for row in rows if row["correct"]],
        "failure_ids": failures,
        "by_type": types,
        "speed": _speed(speeds),
        "retries": {
            "generation_attempts": sum(r["retries"]["generation_attempts"] for r in rows),
            "generation_retries": sum(r["retries"]["generation_retries"] for r in rows),
            "stream_retries": sum(r["retries"]["stream_retries"] for r in rows),
            "format_failures": sum(1 for r in rows if not r["format_ok"]),
        },
        "refusals": refusals,
        "retrieval": {
            "hit5": sum(1 for row in rows if row["hit"].get("hit")),
            "source_hit": sum(1 for row in rows if row["source_hit"]),
            "noise": sum(row["noise"] for row in rows),
            "rerank_cached": sum(1 for row in rows
                                 if row["trace"].get("rerank_cached") is True),
        },
        "budget": {
            "dropped": sum(int((row["trace"].get("budget") or {}).get("dropped") or 0)
                           for row in rows),
            "empty": sum(1 for row in rows
                         if row["trace"].get("note") ==
                         "бюджет контекста не оставил фрагментов"),
            "not_fitting": sum(1 for row in rows
                               if (row["trace"].get("budget") or {}).get("fits") is False),
        },
        "trap_rows": traps,
        "traps": _trap_block(traps),
    }


def _speed(rows_speed: list[dict]) -> dict:
    """Средние и медианные метрики скорости по строкам одного конфига."""
    def mean(key: str):
        values = [row.get(key) for row in rows_speed if row.get(key) is not None]
        return round(sum(values) / len(values), 2) if values else None

    def med(key: str):
        values = [row.get(key) for row in rows_speed if row.get(key) is not None]
        return round(median(values), 2) if values else None

    return {
        "latency_mean": mean("latency"), "latency_median": med("latency"),
        "gen_latency_mean": mean("gen_latency"),
        "ttft_mean": mean("ttft"), "eval_tps_mean": mean("eval_tps"),
        "tps_estimate_mean": mean("tps_estimate"),
        "prompt_tokens": sum(int(row.get("prompt_tokens") or 0) for row in rows_speed),
        "completion_tokens": sum(int(row.get("completion_tokens") or 0)
                                 for row in rows_speed),
    }


def _trap_block(traps: list[dict]) -> dict:
    """Ловушки: «не знаю», сочинённые и чем получен отказ."""
    fabricated = [trap["id"] for trap in traps if trap["known"]]
    refusals: dict[str, int] = {}
    for trap in traps:
        if trap.get("refusal"):
            refusals[trap["refusal"]] = refusals.get(trap["refusal"], 0) + 1
    return {"total": len(traps), "unknown": len(traps) - len(fabricated),
            "fabricated": len(fabricated), "fabricated_ids": fabricated,
            "refusal": refusals}



