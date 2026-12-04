"""Отчёт Дня 25: диалоги, hit@5 до/после восстановления, источники и память.

Модуль собирает сводку и Markdown по готовому payload прогона `--demo`:
сравнение выдачи по исходной неполной фразе и восстановленному вопросу,
источники ответов с дедупликацией по файлу, отказы на репликах с
уликами по ролям, изменение фактов задачи и проверку цели на последней
реплике. Корпус, индексы и модель модуль не открывает; подробности
(выдача, следы порога, факты) остаются в JSON.
"""
from __future__ import annotations

from day8_tokens import money

from .facts import significant_words
from .report import num

# Доля значимых основ цели, которую должна покрыть формулировка в памяти,
# чтобы считаться верной (в отчёте рядом стоит точное значение).
GOAL_MATCH = 0.6


def refusal_kind(answer, trace: dict) -> str | None:
    """Почему ответ «не знаю»: пустой реранкер или отказ модели.

    Гейт ветки `knowledge` — LLM-реранкер; отказ порога по косинусу в чате
    не возникает, косинус остаётся в следе для диагностики (окно 25.3).
    """
    if answer.known:
        return None
    if trace.get("note") == "реранкер не оставил фрагментов":
        return "reranker_empty"
    return "model"


def goal_share(goal: str, text: str) -> float:
    """Доля значимых основ цели, найденных в тексте; 0.0–1.0."""
    need = set(significant_words(goal))
    if not need:
        return 0.0
    have = set(significant_words(text))
    return len(need & have) / len(need)


def _turns(payload: dict):
    """Пары «сценарий, реплика» по всем диалогам payload."""
    for dialog in payload.get("dialogs", []):
        for row in dialog.get("turns", []):
            yield dialog, row


def _retrieval(row: dict, scope: str) -> dict | None:
    """Выдача поиска по реплике: `standalone` или `original`."""
    return (row.get("retrieval") or {}).get(scope)


def _count_hit(retrieval: dict | None, scope: str) -> bool:
    """Попала ли улика в top-K выдачи указанного канала."""
    item = (retrieval or {}).get(scope) or {}
    return bool(item.get("hit"))


def summarize(payload: dict) -> dict:
    """Сводные метрики Дня 25: hit@5, источники, отказы, цель и факты."""
    dialogs = payload.get("dialogs", [])
    rows = [row for _, row in _turns(payload)]
    incomplete = [row for row in rows if row.get("incomplete")]

    compared = [row for row in incomplete
                if _retrieval(row, "original") and _retrieval(row, "standalone")]
    original_hits = {name: sum(_count_hit(row["retrieval"]["original"], name)
                               for row in compared)
                     for name in ("vector", "final")}
    standalone_hits = {name: sum(_count_hit(row["retrieval"]["standalone"], name)
                                 for row in compared)
                       for name in ("vector", "final")}
    improved = [row["turn"] for row in compared
                if not _count_hit(row["retrieval"]["original"], "final")
                and _count_hit(row["retrieval"]["standalone"], "final")]
    worsened = [row["turn"] for row in compared
                if _count_hit(row["retrieval"]["original"], "final")
                and not _count_hit(row["retrieval"]["standalone"], "final")]
    both_miss = [row["turn"] for row in compared
                 if not _count_hit(row["retrieval"]["original"], "final")
                 and not _count_hit(row["retrieval"]["standalone"], "final")]

    known = [row for row in rows if row["answer"]["known"]]
    knowledge = [row for row in known if row["answer"]["mode"] == "rag"]
    memory = [row for row in known if row["answer"]["mode"] == "memory"]
    with_sources = [row for row in known if row["sources"]["present"]]
    knowledge_files = sorted({name for row in knowledge
                              for name in row["sources"]["files"]})
    knowledge_chunks = sum(len(row["sources"]["chunk_ids"]) for row in knowledge)
    dedupe_loss = [row["turn"] for row in rows
                   if not row["sources"]["dedupe_ok"]]

    refusals = _refusals(dialogs)
    evidence_turns = sum(1 for row in rows if row.get("evidence"))
    goals = [_goal(dialog) for dialog in dialogs]
    writes = [item for row in rows for item in row["facts"]["written"]]
    fact_keys = sorted({item["key"] for item in writes if item.get("key")})
    first_goal = next((row["turn"] for row in rows
                       if "цель" in row["facts"]["current"]), None)

    rerank_calls = rerank_cached = 0
    for row in rows:
        trace = row.get("trace") or {}
        if trace.get("gate") == "reranker" and trace.get("rerank_cached") is not None:
            rerank_calls += int(not trace["rerank_cached"])
            rerank_cached += int(bool(trace["rerank_cached"]))
        for scope in ("standalone", "original"):
            item = _retrieval(row, scope)
            if item and item.get("cached") is not None:
                rerank_calls += int(not item["cached"])
                rerank_cached += int(bool(item["cached"]))

    return {
        "turns": len(rows),
        "knowledge_turns": sum(1 for row in rows if row["intent"] == "knowledge"),
        "memory_turns": sum(1 for row in rows if row["intent"] == "memory"),
        "evidence_turns": evidence_turns,
        "incomplete_turns": len(incomplete),
        "retrieval": {
            "compared": len(compared),
            "original": {name: {"hit": original_hits[name],
                                "total": len(compared)}
                         for name in original_hits},
            "standalone": {name: {"hit": standalone_hits[name],
                                  "total": len(compared)}
                           for name in standalone_hits},
            "improved_final": improved,
            "worsened_final": worsened,
            "both_miss_final": both_miss,
        },
        "sources": {
            "answers": len(known),
            "with_sources": len(with_sources),
            "knowledge": len(knowledge),
            "knowledge_with_sources": sum(1 for row in knowledge
                                          if row["sources"]["present"]),
            "memory": len(memory),
            "memory_with_sources": sum(1 for row in memory
                                       if row["sources"]["present"]),
            "knowledge_files": len(knowledge_files),
            "knowledge_chunks": knowledge_chunks,
            "dedupe_loss": dedupe_loss,
        },
        "refusals": {
            "evidence_turns": evidence_turns,
            "unknown": sum(1 for row in rows
                           if row.get("evidence") and not row["answer"]["known"]),
            "share": (sum(1 for row in rows if row.get("evidence")
                          and not row["answer"]["known"]) / evidence_turns
                      if evidence_turns else 0.0),
            "by_role": refusals,
        },
        "goals": {
            "named": sum(1 for item in goals if item["named"]),
            "total": len(goals),
            "by_dialog": goals,
        },
        "facts": {
            "writes": len(writes),
            "keys": fact_keys,
            "first_goal_turn": first_goal,
        },
        "reranker": {"calls": rerank_calls, "cached": rerank_cached},
        "restore": {
            "calls": len(rows),
            "fallbacks": sum(1 for row in rows if not row.get("restore_ok")),
        },
    }


def _refusals(dialogs: list[dict]) -> dict:
    """Отказы на репликах с уликами отдельно по ролям (§8.5).

    Гейт `knowledge` — реранкер: «пустой реранкер» — ни одного фрагмента
    с оценкой ≥ 2, «модель» — `known: false` после непустого контекста.
    Косинус top-1 остаётся рядом для диагностики, но отказом не является.
    """
    result: dict[str, dict] = {}
    for dialog in dialogs:
        role = dialog.get("role", "")
        stats = result.setdefault(role, {
            "evidence_turns": 0, "known": 0, "model": 0,
            "reranker_empty": 0, "refusal_turns": [],
        })
        for row in dialog.get("turns", []):
            if not row.get("evidence"):
                continue
            stats["evidence_turns"] += 1
            if row["answer"]["known"]:
                stats["known"] += 1
                continue
            kind = row.get("refusal") or "model"
            stats[kind] = stats.get(kind, 0) + 1
            stats["refusal_turns"].append({
                "turn": row["turn"],
                "kind": kind,
                "cosine": (row.get("trace") or {}).get("best_cosine"),
            })
    return result


def _goal(dialog: dict) -> dict:
    """Цель на последней реплике и к 15-й реплике сценария."""
    turns = dialog.get("turns", [])
    if not turns:
        return {"id": dialog.get("id"), "role": dialog.get("role"),
                "named": False, "last_turn": None, "checkpoint_turn": None,
                "goal_share": 0.0, "checkpoint_share": 0.0,
                "checkpoint_present": False, "last_intent": "",
                "last_mode": "", "gate": None}
    last = turns[-1]
    checkpoint = min(15, len(turns))
    point = turns[checkpoint - 1]
    named = bool(
        last.get("intent") == "memory"
        and last["answer"].get("mode") == "memory"
        and (last.get("trace") or {}).get("gate") == "memory"
        and last["answer"].get("known")
        and last.get("goal_share_answer", 0.0) >= GOAL_MATCH
    )
    return {
        "id": dialog.get("id"),
        "role": dialog.get("role"),
        "named": named,
        "last_turn": last.get("turn"),
        "checkpoint_turn": checkpoint,
        "goal_share": last.get("goal_share_answer", 0.0),
        "goal_fact": (last.get("facts") or {}).get("current", {}).get("цель", ""),
        "checkpoint_share": (point.get("facts") or {}).get("goal_share", 0.0),
        "checkpoint_present": "цель" in (point.get("facts") or {}).get("current", {}),
        "last_intent": last.get("intent", ""),
        "last_mode": last["answer"].get("mode", ""),
        "gate": (last.get("trace") or {}).get("gate"),
    }


def summary_lines(payload: dict) -> list[str]:
    """Короткая сводка прогона для консоли (до ~40 строк)."""
    summary = payload["summary"]
    retrieval = summary["retrieval"]
    original = retrieval["original"]
    standalone = retrieval["standalone"]
    total = retrieval["compared"]
    lines = [
        f"  реплик: {summary['turns']} (knowledge {summary['knowledge_turns']}, "
        f"memory {summary['memory_turns']}); неполных {summary['incomplete_turns']}; "
        f"с уликами {summary['evidence_turns']}",
        f"  hit@5 исходной фразы: итог {original['final']['hit']}/{total}, "
        f"вектор {original['vector']['hit']}/{total}",
        f"  hit@5 восстановленного вопроса: итог {standalone['final']['hit']}/{total}, "
        f"вектор {standalone['vector']['hit']}/{total}",
        f"  изменение: лучше {len(retrieval['improved_final'])}, "
        f"хуже {len(retrieval['worsened_final'])}, "
        f"мимо в обоих {len(retrieval['both_miss_final'])}",
    ]
    sources = summary["sources"]
    lines.append(
        f"  источники: {sources['with_sources']}/{sources['answers']} ответов «знаю» "
        f"(knowledge {sources['knowledge_with_sources']}/{sources['knowledge']}, "
        f"memory {sources['memory_with_sources']}/{sources['memory']}); "
        f"файлов {sources['knowledge_files']}, chunk_id {sources['knowledge_chunks']}; "
        f"потерь дедупликации {len(sources['dedupe_loss'])}"
    )
    for role, stats in summary["refusals"]["by_role"].items():
        lines.append(
            f"  отказы {role}: «не знаю» {stats['evidence_turns'] - stats['known']}"
            f"/{stats['evidence_turns']} на репликах с уликами "
            f"(пустой реранкер {stats['reranker_empty']}, "
            f"модель {stats['model']})"
        )
    goals = summary["goals"]
    lines.append(f"  цель на последней реплике: {goals['named']}/{goals['total']} "
                 f"(ветка memory, гейт не применялся)")
    for item in goals["by_dialog"]:
        lines.append(
            f"    {item['id']}: {item['last_intent']}/{item['last_mode']}, "
            f"доля основ {item['goal_share']:.0%}; к реплике "
            f"{item['checkpoint_turn']} — "
            f"{'есть' if item['checkpoint_present'] else 'НЕТ'} "
            f"({item['checkpoint_share']:.0%})"
        )
    facts = summary["facts"]
    lines.append(f"  факты задачи: {facts['writes']} записей; ключи: "
                 f"{', '.join(facts['keys']) or 'нет'}; цель в памяти с реплики "
                 f"{facts['first_goal_turn'] or '—'}")
    reranker = summary["reranker"]
    lines.append(f"  реранкер: реальных вызовов {reranker['calls']}, "
                 f"из кэша {reranker['cached']}; восстановление вопроса: "
                 f"{summary['restore']['calls']} вызовов, сбоев "
                 f"{summary['restore']['fallbacks']}")
    usage = payload["usage"]
    lines.append(
        f"  токены: ответы {num(usage['answer']['prompt'])} / "
        f"{num(usage['answer']['completion'])}; реранкер "
        f"{num(usage['rerank']['prompt'])} / {num(usage['rerank']['completion'])}; "
        f"восстановление {num(usage['restore']['prompt'])} / "
        f"{num(usage['restore']['completion'])}"
    )
    if payload["cost"].get("total") is not None:
        lines.append(f"  стоимость: {money(payload['cost']['total'])}")
    return lines
