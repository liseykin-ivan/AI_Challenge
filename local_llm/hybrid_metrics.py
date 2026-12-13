"""Строки и сводки прогона Дня 30: маршрут, валидация, ответ, судья и учёт.

Модуль не печатает и не вызывает модель: собирает строки из уже полученных
ответов `HybridAgent` и считает агрегаты (доля локальных, байты, стоимость,
экономия, расхождения маршрута и проверок с судьёй). Оркестрация —
`local_llm/hybrid_run.py`, Markdown — `local_llm/hybrid_report.py`, консоль и
сверка — `local_llm/hybrid_summary.py`.

Верность ответа оценивает облачный судья `glm-5.3-flash` через прокси; это
измерение, а не часть приложения. В `requests_v2.json` есть эталон
(`expected`/`facts`), поэтому вердикт читается как «верно / частично / неверно»;
`wrong` у отказа `known=false` — это не сочинение, а нерешённая задача.
Код проверяет форму и улики локального ответа (`validation` роутера), поэтому
расхождение «код/судья» — это разница между «ответ прошёл схему, порог и
цитаты» и «судья счёл задачу решённой». `check_facts` — вспомогательный
сигнал, но в Дне 30 он же служит поводом для эскалации, если эталон задан.
Реранк в среднем считается только по выполнявшимся вызовам (ревизия 30).
"""
from __future__ import annotations

import time

from rag.evaluate import judge
from rag.report import cost, usage_add, usage_total

TRACE_KEYS = (
    "best_cosine", "threshold_pass", "before_count", "best_rerank", "after_count",
    "context_count", "prompt_estimate", "prompt_tokens", "completion_tokens",
    "finish_reason", "eval_tps", "ttft", "gen_latency", "gen_load_s",
    "parsed", "generation_attempts", "generation_retries",
    "quote_summary", "source_summary",
    "rerank_cached", "rerank_latency", "budget", "note", "retrieval",
    "cloud_model", "cloud_prompt_tokens", "cloud_completion_tokens", "cloud_latency",
    "cloud_tps", "cloud_rag", "cloud_finish_reason", "cloud_attempts",
    "cloud_quote_summary", "cloud_source_summary", "cloud_mode",
    "request_mode", "local_first", "local_first_ok", "retrieval",
)

ACCOUNT_KEYS = (
    "bytes_input", "bytes_sent_cloud", "bytes_kept_device", "bytes_private",
    "private_stayed_local", "privacy_violation", "estimate_prompt_tokens",
    "estimate_completion_tokens", "cost_all_cloud", "cost_actual", "savings_usd",
)

VERDICTS = ("correct", "partial", "wrong", "error")
GROUNDED = ("yes", "partial", "no")

# Судья Дня 30 оценивает открытые запросы и пишет подробное объяснение.
# Штатные 300 токенов Дня 24 его обрывают: JSON не разбирается, вердикт
# молча становится `wrong` с пустым `why`, поэтому запас увеличен.
JUDGE_MAX_TOKENS = 1000


class JudgeAdapter:
    """Клиент судьи с запасом токенов на объяснение; остальное — как есть."""

    def __init__(self, client, max_tokens: int = JUDGE_MAX_TOKENS):
        self.client = client
        self.max_tokens = int(max_tokens)

    def chat(self, messages, **params):
        """Вызвать судью, заменив лимит ответа на достаточный."""
        params["max_tokens"] = self.max_tokens
        return self.client.chat(messages, **params)


def hybrid_row(req, answer, trace: dict, *, judge_result: dict | None = None,
               error: Exception | None = None) -> dict:
    """Строка запроса: решение правила, фактический маршрут, ответ и учёт.

    `req` — `Request`, `answer` — `RagAnswer` (None при исключении), `trace` —
    `HybridAgent.last_trace` после ответа. Судья дописывается отдельно.
    """
    decision = trace.get("route") or {}
    usage = dict(answer.usage or {}) if answer is not None else {}
    validation = trace.get("validation")
    code_ok = None if validation is None else bool(validation.get("ok"))
    route_used = trace.get("route_used") or "local"
    accounting = {key: trace.get(key) for key in ACCOUNT_KEYS}
    audit = {key: trace.get(key) for key in TRACE_KEYS}
    retrieval = trace.get("retrieval") or {}
    for key in ("best_cosine", "threshold_pass", "after_count", "best_rerank"):
        if audit.get(key) is None and key in retrieval:
            audit[key] = retrieval[key]
    # Прямой облачный маршрут держит данные реранка только в `retrieval`
    # (ключ кэша там `cached`): без переноса 7 живых реранков выпадали из
    # среднего, а нули отказов ниже порога занижали его (ревизия 30).
    for key in ("rerank_latency", "rerank_cached"):
        if audit.get(key) is None and key in retrieval:
            audit[key] = retrieval[key]
    if audit.get("rerank_cached") is None and retrieval.get("cached") is not None:
        audit["rerank_cached"] = retrieval["cached"]
    return {
        "id": req.id,
        "request": req.text,
        "privacy": req.privacy,
        "complexity": req.complexity,
        "context_tokens": req.context_tokens,
        "scope": req.scope,
        "expected_route": req.expected_route,
        "note": req.note,
        "private_fields": list(req.private_fields),
        "request_mode": trace.get("request_mode") or req.mode,
        "expected": req.expected,
        "facts": list(req.facts),
        "route": decision.get("route"),
        "route_reason": decision.get("reason") or "",
        "offline": bool(decision.get("offline")),
        "mode": decision.get("mode") or "",
        "route_used": route_used,
        "escalated": bool(trace.get("escalated")),
        "local_first": bool(trace.get("local_first")),
        "local_first_ok": trace.get("local_first_ok"),
        "escalation_reason": trace.get("escalation_reason") or "",
        "route_match": decision.get("route") == req.expected_route,
        "validation": validation,
        "code_ok": code_ok,
        "answer": {
            "ok": answer is not None,
            "text": answer.text if answer is not None else "",
            "known": bool(answer.known) if answer is not None else False,
            "mode": answer.mode if answer is not None else "",
            "quotes": answer.quotes if answer is not None else [],
            "sources": answer.sources if answer is not None else [],
            "usage": usage,
            "latency": float(answer.latency) if answer is not None else 0.0,
        },
        "trace": audit,
        "accounting": accounting,
        "speed": _speed(answer, audit, route_used),
        "judge": judge_result or {},
        "error": _error_text(error),
    }


def _speed(answer, trace: dict, route_used: str) -> dict:
    """Скорость строки: локальные метрики Ollama или оценка облака (§5.2).

    Локальные tok/s и TTFT остаются в строке и после эскалации: это замер
    локальной генерации, даже если ответ в итоге пришёл из облака. Пустые
    значения (вопроса без генерации) — None, чтобы не занижать средние.
    """
    latency = float(answer.latency) if answer is not None else 0.0
    generated = (trace.get("eval_tps") is not None
                 or int(trace.get("generation_attempts") or 0) > 0)
    return {
        "latency": latency,
        "eval_tps": trace.get("eval_tps") if generated else None,
        "ttft": trace.get("ttft") if generated else None,
        "cloud_tps": trace.get("cloud_tps") if route_used == "cloud" else None,
        "rerank_latency": trace.get("rerank_latency"),
        "rerank_cached": trace.get("rerank_cached"),
    }


def judge_row(client, req, answer) -> tuple[dict, float]:
    """Один вызов судьи по ответу; отказ судьи не валит прогон.

    Эталон (`expected`/`facts`) передаётся из `requests_v2.json`; если его нет,
    вердикт читается как «решено / не решено».
    """
    if answer is None:
        return ({"verdict": "error", "grounded": "no", "why": "ответа нет",
                 "usage": {}, "latency": 0.0, "model": ""}, 0.0)
    started = time.perf_counter()
    try:
        result = judge(client, {"question": req.text, "expected": req.expected,
                                "facts": list(req.facts)},
                       answer.text, answer.quotes)
    except Exception as error:  # сеть судьи не должна ронять прогон
        result = {"verdict": "error", "grounded": "no",
                  "why": f"судья не ответил: {error}", "usage": {},
                  "latency": 0.0, "model": ""}
    return result, time.perf_counter() - started


def offline_row(req, answer, trace: dict, *, error: Exception | None = None) -> dict:
    """Строка офлайн-пробы: режим, маршрут и байты при недоступном облаке."""
    decision = trace.get("route") or {}
    accounting = {key: trace.get(key) for key in ACCOUNT_KEYS}
    return {
        "id": req.id, "privacy": req.privacy, "complexity": req.complexity,
        "context_tokens": req.context_tokens,
        "route": decision.get("route"), "route_reason": decision.get("reason") or "",
        "offline": bool(decision.get("offline")),
        "mode": decision.get("mode") or "",
        "request_mode": trace.get("request_mode") or "",
        "route_used": trace.get("route_used") or "local",
        "known": bool(answer.known) if answer is not None else False,
        "text": answer.text if answer is not None else "",
        "bytes_input": int(accounting.get("bytes_input") or 0),
        "bytes_sent_cloud": int(accounting.get("bytes_sent_cloud") or 0),
        "bytes_kept_device": int(accounting.get("bytes_kept_device") or 0),
        "error": _error_text(error),
    }


def totals(rows: list[dict]) -> dict:
    """Доля локальных, байты, стоимость, экономия, валидация и судья."""
    local = [row for row in rows if row["route_used"] == "local"]
    cloud = [row for row in rows if row["route_used"] == "cloud"]
    private = [row for row in rows if row["privacy"] == "private"]
    leaked = [row["id"] for row in private
              if int(row["accounting"].get("bytes_sent_cloud") or 0) > 0]
    sent = sum(int(row["accounting"].get("bytes_sent_cloud") or 0) for row in rows)
    kept = sum(int(row["accounting"].get("bytes_kept_device") or 0) for row in rows)
    input_bytes = sum(int(row["accounting"].get("bytes_input") or 0) for row in rows)
    private_sent = sum(int(row["accounting"].get("bytes_sent_cloud") or 0)
                       for row in private)
    private_kept = sum(int(row["accounting"].get("bytes_kept_device") or 0)
                       for row in private)
    all_cloud = sum(float(_usd(row, "cost_all_cloud")) for row in rows)
    actual = sum(float(_usd(row, "cost_actual")) for row in rows)
    savings = sum(float(row["accounting"].get("savings_usd") or 0.0) for row in rows)
    validation = _validation_counts(rows)
    judge_stats = _judge_counts(rows)
    rerank_stats = _rerank_counts(rows)
    private_fields = sum(int(row["accounting"].get("bytes_private") or 0)
                         for row in private)
    mismatches = [{"id": row["id"], "expected": row["expected_route"],
                   "rule": row["route"], "used": row["route_used"],
                   "escalated": row["escalated"],
                   "reason": row["escalation_reason"] or row["route_reason"]}
                  for row in rows if not row["route_match"]]
    discrepancies = code_judge_discrepancies(rows)
    local_first = [row for row in rows if row.get("local_first")]
    modes: dict[str, int] = {}
    for row in rows:
        mode = row.get("request_mode") or "rag"
        modes[mode] = modes.get(mode, 0) + 1
    return {
        "requests": len(rows),
        "local": len(local),
        "cloud": len(cloud),
        "local_share": len(local) / len(rows) if rows else 0.0,
        "local_first": len(local_first),
        "local_first_ok": sum(1 for row in local_first if row.get("local_first_ok")),
        "local_first_ids": [row["id"] for row in local_first],
        "modes": modes,
        "private": len(private),
        "private_ids": [row["id"] for row in private],
        "private_leak": leaked,
        "private_bytes_sent": private_sent,
        "private_bytes_kept": private_kept,
        "private_field_bytes": private_fields,
        "bytes_sent_cloud": sent,
        "bytes_kept_device": kept,
        "bytes_input": input_bytes,
        "cost_all_cloud": all_cloud,
        "cost_actual": actual,
        "savings_usd": savings,
        "savings_share": (savings / all_cloud) if all_cloud else 0.0,
        "route_matches": len(rows) - len(mismatches),
        "route_mismatches": mismatches,
        "escalated": [row["id"] for row in rows if row["escalated"]],
        "validation": validation,
        "judge": judge_stats,
        "rerank": rerank_stats,
        "discrepancies": discrepancies,
        "generations": sum(1 for row in rows if row["speed"].get("eval_tps") is not None),
        "cloud_calls": len(cloud),
    }


def _usd(row: dict, key: str) -> float:
    """Доллары из вложенного поля учёта; нет — ноль."""
    return float((row["accounting"].get(key) or {}).get("usd") or 0.0)


def _validation_counts(rows: list[dict]) -> dict:
    """Итоги проверки локальных ответов: прошли, корректный отказ, провал."""
    validated = refused = failed = 0
    failed_ids: list[str] = []
    for row in rows:
        info = row.get("validation")
        if info is None:
            continue
        if info.get("ok") and info.get("refusal"):
            refused += 1
        elif info.get("ok"):
            validated += 1
        else:
            failed += 1
            failed_ids.append(row["id"])
    return {"validated": validated, "refused": refused, "failed": failed,
            "failed_ids": failed_ids,
            "checked": validated + refused + failed}


def _judge_counts(rows: list[dict]) -> dict:
    """Вердикты судьи, цитаты и разбивка «содержательный ответ / отказ».

    Судья работает без эталона: `wrong` здесь — «задача не решена», и в
    прогоне Дня 30 это всегда отказ `known=false`, а не сочинённый ответ.
    Поэтому отдельно считаются содержательные ответы (`correct`+`partial`) и
    уверенно неверные (`wrong` при `known=true`) — ревизия 30.
    """
    verdicts = {name: 0 for name in VERDICTS}
    grounded = {name: 0 for name in GROUNDED}
    answered_ids: list[str] = []
    refused_ids: list[str] = []
    confidently_wrong: list[str] = []
    calls = 0
    for row in rows:
        result = row.get("judge") or {}
        verdict = result.get("verdict") or "error"
        mark = result.get("grounded") or "no"
        verdicts[verdict if verdict in VERDICTS else "error"] += 1
        grounded[mark if mark in GROUNDED else "no"] += 1
        calls += int(bool(result.get("usage")))
        if verdict in ("correct", "partial"):
            answered_ids.append(row["id"])
        elif verdict == "wrong":
            if row["answer"].get("known"):
                confidently_wrong.append(row["id"])
            else:
                refused_ids.append(row["id"])
    return {"verdicts": verdicts, "grounded": grounded, "calls": calls,
            "answered": len(answered_ids), "answered_ids": answered_ids,
            "refused": len(refused_ids), "refused_ids": refused_ids,
            "confidently_wrong": len(confidently_wrong),
            "confidently_wrong_ids": confidently_wrong}


def _rerank_counts(rows: list[dict]) -> dict:
    """Реранк только по выполнявшимся вызовам: нули отказов не в среднем.

    Реранк не запускается ниже порога τ и на пустой выдаче: такие строки
    оставляют `rerank_latency=0`, и включение их в среднее занижает замер
    (как tok/s вопросов без генерации, ревизия 28). Знаменатель кэша —
    выполнявшиеся реранки, а не все запросы.
    """
    performed = [row for row in rows
                 if float(row["speed"].get("rerank_latency") or 0.0) > 0]
    seconds = sum(float(row["speed"].get("rerank_latency") or 0.0)
                  for row in performed)
    cached = sum(1 for row in rows if row["speed"].get("rerank_cached"))
    return {
        "requests": len(rows),
        "performed": len(performed),
        "ids": [row["id"] for row in performed],
        "seconds": round(seconds, 3),
        "mean": seconds / len(performed) if performed else None,
        "per_request": seconds / len(rows) if rows else None,
        "cached": cached,
    }


def code_judge_discrepancies(rows: list[dict]) -> list[dict]:
    """Расхождения проверки кодом и вердикта судьи по локальным ответам.

    Код считает ответ годным, если прошли схема, порог и хотя бы одна
    дословная цитата (`validation`); судья отдельно говорит, подтверждают ли
    цитаты смысл ответа (`grounded`). Расхождение — когда эти сигналы
    разошлись. Для облачных запросов кода-проверки нет (ревью 30.1).
    """
    found: list[dict] = []
    for row in rows:
        code_ok = row.get("code_ok")
        if code_ok is None or row.get("request_mode") == "plain":
            continue
        result = row.get("judge") or {}
        grounded = result.get("grounded") or "no"
        if code_ok and grounded != "yes":
            kind = "код ок, судья не подтвердил цитатами"
        elif not code_ok and grounded == "yes":
            kind = "код отказал, судья подтвердил"
        else:
            continue
        found.append({
            "id": row["id"], "kind": kind, "code_ok": code_ok,
            "verdict": result.get("verdict") or "error", "grounded": grounded,
            "why": result.get("why") or "",
            "refusal": bool((row.get("validation") or {}).get("refusal")),
            "reasons": list((row.get("validation") or {}).get("reasons") or []),
        })
    return found


def offline_totals(rows: list[dict]) -> dict:
    """Сводка офлайн-теста: local-only, режим показан, в облако ноль байт."""
    sent = sum(int(row.get("bytes_sent_cloud") or 0) for row in rows)
    return {
        "requests": len(rows),
        "local": sum(1 for row in rows if row.get("route_used") == "local"),
        "all_local": all(row.get("route_used") == "local" for row in rows),
        "offline_mode": all(row.get("offline") for row in rows),
        "mode_text": next((row["mode"] for row in rows if row.get("mode")), ""),
        "bytes_sent_cloud": sent,
        "private": sum(1 for row in rows if row.get("privacy") == "private"),
        "answered": sum(1 for row in rows if row.get("text")),
        "known": sum(1 for row in rows if row.get("known")),
    }


def judge_usage(rows: list[dict]) -> dict:
    """Токены и стоимость вызовов судьи по строкам прогона."""
    total = usage_total()
    for row in rows:
        usage_add(total, (row.get("judge") or {}).get("usage"))
    return total


def cloud_usage(rows: list[dict]) -> dict:
    """Токены облачных ответов (эскалация и прямой облачный маршрут)."""
    total = usage_total()
    for row in rows:
        if row["route_used"] == "cloud":
            usage_add(total, row["answer"].get("usage"))
    return total


def cost_of(model: str, usage: dict) -> float | None:
    """Стоимость usage по тарифу `price_for`; None — тарифа нет."""
    return cost(model, usage)


def _error_text(error: Exception | None) -> str:
    """Короткий текст отказа для JSON."""
    if error is None:
        return ""
    return f"{type(error).__name__}: {error}"[:500]
