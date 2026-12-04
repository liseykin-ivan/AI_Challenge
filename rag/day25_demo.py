"""Полный прогон Дня 25: два сценария §6.3, hit@5 и память задачи.

`run_demo` (`day25_rag_chat.py --demo`) проигрывает `rag_eval/dialogs.json`:
для неполных реплик считает выдачу по исходной фразе и по восстановленному
вопросу (итоговая конфигурация `vector+rerank` и векторный top-5), собирает
источники каждого ответа с дедупликацией по файлу, отказы на репликах
с уликами по ролям, изменение фактов и проверку цели на последней реплике.

Сессии прогона живут во временной папке и удаляются, кэш реранкера — тоже
временный: у вопросов диалогов записей Дня 23 нет, поэтому реранкер
вызывается на каждой `knowledge`-реплике, как и требует окно 25.2.
Подробности прогона остаются в `results/day25_<время>.json`.
"""
from __future__ import annotations

import json
import tempfile
import time
from datetime import datetime
from pathlib import Path

from config import load_settings
from day24_citations import ANSWER_STRATEGY, ANSWER_VARIANT
from rag.chat import (
    K,
    TAU_MASTER,
    TAU_PAVILION,
    dedupe_sources,
)
from rag.day25_agent import PavilionAgent
from rag.day25_markdown import markdown_report
from rag.day25_report import (
    goal_share,
    refusal_kind,
    summarize,
    summary_lines,
)
from rag.evaluate import hit_at_k
from rag.report import cost, duration, load_list, usage_add, usage_total

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
DIALOGS_PATH = ROOT / "rag_eval" / "dialogs.json"


def _account(total: dict, usage: dict | None) -> None:
    """Прибавить `usage`, если вызов действительно был (кэш даёт пустой)."""
    if usage:
        usage_add(total, usage)


def _say(log, text: str = "") -> None:
    """Строка журнала прогона; без переданного `log` модуль молчит."""
    if log is not None:
        log(text)


def _explain(agent: PavilionAgent, query: str, evidence: list[str],
             usage: dict) -> dict | None:
    """Выдача по вопросу: векторный top-5 и итог `vector+rerank`."""
    if not evidence:
        return None
    explained = agent.explain(query, ANSWER_VARIANT, agent.strategy)
    _account(usage, explained.get("usage"))
    question = {"evidence": evidence}
    return {
        "query": query,
        "vector": hit_at_k(explained["before"], question, k=agent.k),
        "final": hit_at_k(explained["hits"], question, k=agent.k),
        "cached": explained.get("cached"),
        "before_count": len(explained.get("before") or []),
        "context_count": len(explained.get("hits") or []),
    }


def _sources_payload(answer) -> dict:
    """Источники ответа с дедупликацией по файлу; `chunk_id` сохраняются."""
    rows = dedupe_sources(answer.sources)
    chunk_ids = [str(item.get("chunk_id") or "") for item in answer.sources
                 if item.get("chunk_id")]
    kept = [chunk_id for row in rows for chunk_id in row["chunk_ids"]]
    return {
        "present": bool(rows),
        "count": len(rows),
        "files": [row["source"] for row in rows],
        "rows": rows,
        "chunk_ids": chunk_ids,
        "dedupe_ok": all(chunk_id in kept for chunk_id in chunk_ids),
    }


def _answer_payload(answer) -> dict:
    """Ответ и его метаданные для JSON-отчёта."""
    return {
        "text": answer.text,
        "known": bool(answer.known),
        "mode": answer.mode,
        "usage": answer.usage,
        "latency": answer.latency,
        "sources": answer.sources,
        "quotes": answer.quotes,
    }


def _trace_payload(trace: dict) -> dict:
    """След порога, реранкера и ответа для JSON-отчёта."""
    keys = ("best_cosine", "gate", "best_rerank", "context_count",
            "rerank_cached", "note", "latency")
    return {key: trace.get(key) for key in keys}


def _dialog_payload(agent: PavilionAgent, dialog: dict, usage: dict,
                    rerank_usage: dict, restore_usage: dict,
                    log=None) -> dict:
    """Проиграть сценарий и собрать строки реплик для отчёта."""
    goal = str(dialog.get("goal") or "")
    rows = []
    _say(log, f"  {dialog['id']} ({dialog['role']}): "
              f"{len(dialog.get('turns', []))} реплик")
    for number, turn in enumerate(dialog.get("turns", []), 1):
        original = str(turn.get("user") or "").strip()
        evidence = list(turn.get("evidence") or [])
        incomplete = bool(turn.get("standalone"))
        answer = agent.turn(original)
        trace = dict(agent.last_trace or {})
        restore = dict(agent.last_restore or {})
        _account(usage, answer.usage)
        _account(rerank_usage, trace.get("rerank_usage"))
        _account(restore_usage, restore.get("usage"))
        written = list((agent.history[-1] or {}).get("facts_written") or [])
        current = dict(agent.facts.current())
        standalone_retrieval = _explain(agent, answer.standalone, evidence,
                                        rerank_usage)
        original_retrieval = (
            _explain(agent, original, evidence, rerank_usage)
            if incomplete and evidence else None
        )
        refusal = refusal_kind(answer, trace)
        row = {
            "turn": number,
            "user": original,
            "reference_standalone": turn.get("standalone"),
            "standalone": answer.standalone,
            "incomplete": incomplete,
            "intent": trace.get("intent", "knowledge"),
            "restore_ok": bool(restore.get("ok")),
            "restore_error": restore.get("error", ""),
            "restore_usage": restore.get("usage") or {},
            "restore_latency": restore.get("latency") or 0.0,
            "evidence": evidence,
            "refusal": refusal,
            "answer": _answer_payload(answer),
            "sources": _sources_payload(answer),
            "trace": _trace_payload(trace),
            "retrieval": {"standalone": standalone_retrieval,
                          "original": original_retrieval},
            "facts": {
                "written": written,
                "current": current,
                "goal_share": goal_share(goal, current.get("цель", "")),
            },
            "goal_share_answer": goal_share(goal, answer.text),
        }
        rows.append(row)

        if incomplete and original_retrieval and standalone_retrieval:
            before = "да" if original_retrieval["final"]["hit"] else "нет"
            after = "да" if standalone_retrieval["final"]["hit"] else "нет"
            _say(log, f"    {number:2d}: исходная — {before}, "
                      f"восстановленная — {after} (hit@5 итога)")
        if evidence and not answer.known:
            cosine = trace.get("best_cosine")
            shown = "—" if cosine is None else f"{cosine:.4f}"
            _say(log, f"    {number:2d}: отказ {refusal}, cos {shown}")

    last = rows[-1] if rows else {}
    current_goal = (last.get("facts") or {}).get("current", {}).get("цель", "")
    _say(log, f"    цель в памяти: {current_goal or 'НЕ ЗАПИСАНА'}")
    return {
        "id": dialog.get("id"),
        "role": dialog.get("role"),
        "goal": goal,
        "constraints": list(dialog.get("constraints") or []),
        "tau": agent.tau,
        "collections": sorted(agent.collections) if agent.collections else "все",
        "turns": rows,
    }


def run_demo(log=None) -> int:
    """Полный прогон двух сценариев; отчёт в `results/`."""
    started = time.perf_counter()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dialogs = load_list(DIALOGS_PATH, "dialogs")
    settings = load_settings()
    usage = {
        "answer": usage_total(),
        "rerank": usage_total(),
        "restore": usage_total(),
    }

    _say(log, "День 25 · мини-чат с RAG и памятью задачи")
    _say(log, f"  модель: {settings.model}; конфигурация {ANSWER_VARIANT} / "
              f"{ANSWER_STRATEGY}; K = {K}; τ pavilion = {TAU_PAVILION:.2f}, "
              f"master = {TAU_MASTER:.2f}")
    _say(log, f"  сценариев: {len(dialogs)}; реплик: "
              f"{sum(len(item.get('turns', [])) for item in dialogs)}; "
              f"кэш реранкера — временный")
    _say(log)

    with tempfile.TemporaryDirectory(prefix="day25_demo_") as temporary:
        temporary = Path(temporary)
        sessions_root = temporary / "sessions"
        rerank_cache = temporary / "rerank_cache.json"
        dialog_rows = []
        for dialog in dialogs:
            agent = PavilionAgent(
                ROOT,
                role=dialog["role"],
                session=f"demo_{dialog.get('id', 'dialog')}",
                sessions_root=sessions_root,
                rerank_cache=rerank_cache,
            )
            dialog_rows.append(_dialog_payload(
                agent, dialog, usage["answer"], usage["rerank"],
                usage["restore"], log,
            ))

    total_time = time.perf_counter() - started
    answer_cost = cost(settings.model, usage["answer"])
    rerank_cost = cost(settings.model, usage["rerank"])
    restore_cost = cost(settings.model, usage["restore"])
    costs = [item for item in (answer_cost, rerank_cost, restore_cost)
             if item is not None]
    payload = {
        "stamp": stamp,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": settings.model,
        "strategy": ANSWER_STRATEGY,
        "variant": ANSWER_VARIANT,
        "k": K,
        "params": {"tau_pavilion": TAU_PAVILION, "tau_master": TAU_MASTER,
                   "k": K},
        "dialogs": dialog_rows,
        "usage": usage,
        "cost": {"answer": answer_cost, "rerank": rerank_cost,
                 "restore": restore_cost,
                 "total": sum(costs) if costs else None},
        "timing": {"total": total_time},
    }
    payload["summary"] = summarize(payload)
    RESULTS_DIR.mkdir(exist_ok=True)
    json_path = RESULTS_DIR / f"day25_{stamp}.json"
    md_path = RESULTS_DIR / f"day25_{stamp}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    _say(log)
    for line in summary_lines(payload):
        _say(log, line)
    _say(log)
    _say(log, f"Итог: {duration(total_time)}, отчёт: "
              f"{md_path.relative_to(ROOT)}, {json_path.name}")
    return 0
