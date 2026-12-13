"""День 28, оговорка «стратегии контекста»: сравнение drop/truncate/summary/sliding.

Задание Дня 28 просит применить стратегии управления контекстом и замерить,
сколько верных ответов теряется. В основном прогоне 28.2 измерен только `drop`;
этот модуль закрывает оговорку: 10 контрольных вопросов, фиксированная выдача
(retrieval+реранк из кэша), 5 вариантов (полный контекст и 4 стратегии при
бюджете 1200), судья `glm-5.3-flash` через прокси. Генерация локальная.
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from local_llm import models
from local_llm.cloud import JUDGE_MODEL, judge_client
from local_llm.context_budget import fit_context
from local_llm.hybrid_metrics import JudgeAdapter
from local_llm.rag_local import LOCAL_TAU, LocalRagAgent
from local_llm.rag_run import load_retrieval_cache
from local_llm.runtime import OllamaClient
from rag.evaluate import judge
from rag.facts import check_facts
from rag.report import load_list
from rag.schema import Hit
from rag.store import IndexStore

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
LOCAL_DIR = ROOT / "memory" / "local"
LOCAL_INDEX = LOCAL_DIR / "index_local.sqlite"
QUESTIONS_PATH = ROOT / "rag_eval" / "questions.json"
BUDGET = 1200
STRATEGIES = ("drop", "truncate", "summary", "sliding")
VARIANTS = ("full",) + STRATEGIES

Progress = Callable[[str], None]


def run(settings, *, progress: Progress | None = None) -> dict:
    """Прогнать 5 вариантов на 10 вопросах; файлов не пишет."""
    say = progress or (lambda line: None)
    questions = load_list(QUESTIONS_PATH, "questions")
    cache = load_retrieval_cache()
    if not cache.get("questions"):
        raise RuntimeError("нет `memory/local/retrieval_cache.json`: сначала День 28")
    store = IndexStore.open(LOCAL_INDEX)
    client = OllamaClient(settings.ollama_url, timeout=900.0)
    if not client.health():
        raise RuntimeError(f"Ollama не отвечает по адресу {settings.ollama_url}.")
    tags = client.tags()
    found = models.find("qwen2.5:7b-instruct-q8_0")
    if found is None or not models.is_installed(found, tags):
        raise RuntimeError("нет qwen2.5:7b-instruct-q8_0: сделайте ollama pull.")
    spec = models.with_sizes([found], tags)[0]
    agent = LocalRagAgent(client, spec, index_path=LOCAL_INDEX, strategy="fixed",
                          tau=LOCAL_TAU, k=5, rerank_top_n=15, rerank_min_score=2,
                          budget=None, budget_strategy="drop", max_tokens=1024,
                          schema_retries=2)
    judge_client_obj = JudgeAdapter(judge_client(settings))
    started_all = time.perf_counter()
    variants: dict[str, dict] = {}
    try:
        for variant in VARIANTS:
            rows = []
            say(f"{variant}: {len(questions)} вопросов, бюджет "
                f"{'полный' if variant == 'full' else BUDGET}")
            for question in questions:
                hits = _hits(store, cache, question["id"])
                plan = None
                if variant != "full":
                    plan = fit_context(hits, question["question"], max_tokens=BUDGET,
                                       strategy=variant)
                    hits = plan.hits
                started = time.perf_counter()
                trace = {"question": question["question"], "budget": None}
                answer = agent.answer_hits(
                    question["question"], hits, budget=0, trace=trace,
                    max_tokens=1024,
                    extra_summary=(plan.summary if plan is not None else ""),
                )
                result = judge(judge_client_obj,
                               {"question": question["question"],
                                "expected": question.get("expected") or "",
                                "facts": question.get("facts") or []},
                               answer.text, answer.quotes)
                facts = check_facts(answer.text, question.get("facts") or [])
                correct = result.get("verdict") == "correct" or bool(facts.get("correct"))
                rows.append({
                    "id": question["id"], "type": question.get("type"),
                    "verdict": result.get("verdict"), "correct": correct,
                    "facts": bool(facts.get("correct")),
                    "latency": round(time.perf_counter() - started, 3),
                    "prompt_tokens": int((answer.usage or {}).get("prompt_tokens") or 0),
                    "completion_tokens": int((answer.usage or {}).get("completion_tokens") or 0),
                    "hits": len(answer.hits), "known": answer.known,
                    "dropped": (plan.dropped if plan is not None else 0),
                    "truncated": len(plan.truncated) if plan is not None else 0,
                    "summary_chars": len(plan.summary) if plan is not None else 0,
                    "text": answer.text,
                })
                say(f"  {question['id']}: {result.get('verdict')} "
                    f"({'верно' if correct else 'нет'}), "
                    f"{rows[-1]['prompt_tokens']} ток. промпта")
            variants[variant] = {
                "correct": sum(1 for row in rows if row["correct"]),
                "known": sum(1 for row in rows if row["known"]),
                "rows": rows,
                "mean_latency": sum(row["latency"] for row in rows) / len(rows),
                "mean_prompt": sum(row["prompt_tokens"] for row in rows) / len(rows),
            }
    finally:
        agent.close(unload=False)
    return {
        "stamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": {"model": spec.tag, "budget": BUDGET, "strategies": list(STRATEGIES),
                   "questions": len(questions), "judge": JUDGE_MODEL,
                   "tau": LOCAL_TAU},
        "variants": variants,
        "timing": time.perf_counter() - started_all,
    }


def _hits(store: IndexStore, cache: dict, question_id: str) -> list[Hit]:
    """Восстановить выдачу вопроса из кэша Дня 28/29."""
    item = (cache.get("questions") or {}).get(question_id) or {}
    hits = []
    for rank, row in enumerate(item.get("hits") or [], 1):
        try:
            chunk = store.get(row["chunk_id"])
        except KeyError:
            continue
        hits.append(Hit(chunk=chunk, score=float(row.get("score") or 0.0),
                        rank=rank, via="cached"))
    return hits


def build_markdown(payload: dict) -> str:
    """Короткий Markdown-отчёт по стратегиям."""
    lines = [
        f"# День 28 — стратегии контекста — {payload.get('stamp')}",
        "",
        f"Модель `{payload['config']['model']}`, бюджет {payload['config']['budget']}, "
        f"10 контрольных вопросов, выдача из кэша, судья `{payload['config']['judge']}`.",
        "",
        "| Вариант | Верных / 10 | Известных | Промпт, ток. | Латентность, с |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, variant in payload["variants"].items():
        lines.append(f"| `{name}` | **{variant['correct']}** | {variant['known']} | "
                     f"{variant['mean_prompt']:.0f} | {variant['mean_latency']:.1f} |")
    lines += ["", "| Вопрос | full | drop | truncate | summary | sliding |",
              "|---|---|---|---|---|---|"]
    ids = [row["id"] for row in payload["variants"]["full"]["rows"]]
    for qid in ids:
        cells = []
        for name in VARIANTS:
            row = next(item for item in payload["variants"][name]["rows"]
                       if item["id"] == qid)
            cells.append("+" if row["correct"] else "−")
        lines.append("| " + qid + " | " + " | ".join(cells) + " |")
    lines += ["", "Потери и добавления относительно полного контекста — в JSON."]
    return "\n".join(lines)
