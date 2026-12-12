"""Прогон Дня 28: локальный RAG против облачного конфига Дня 24.

Модуль не печатает в консоль: строки прогресса отдаёт `progress`, файлы
`results/` пишет скрипт дня. Что делает прогон:

    1) локальный RAG (`LocalRagAgent`): bge-m3, локальный реранк, генерация
       7B, схема+ретрай, бюджет контекста;
    2) облачный конфиг Дня 24 (`CitingAgent`: vector+rerank, fixed, τ=0,59)
       на том же наборе;
    3) 10 вопросов и 5 ловушек на локальном (с бюджетом) и облачном
       конфигах; судья — облачный `glm-5.3-flash` (измерение, не приложение);
    4) те же 10 вопросов локально без бюджета (полный контекст) — разница
       верных показывает цену урезанного контекста;
    5) опциональная абляция: локальная генерация поверх облачной выдачи;
    6) кэш retrieval+реранка на вопрос для Дня 29 (`memory/local/`).

Верный ответ — `correct` судьи ИЛИ все `facts` найдены кодом (`check_facts`),
как в §7 договора RAG. Верных считаем и по `type` вопроса: это ответ дня
«на каких типах локальной модели достаточно».
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from day24_citations import CitingAgent
from llm_client import LLMClient
from rag.cite import TAU as CLOUD_TAU
from rag.report import cost, load_list, usage_add, usage_total
from rag.schema import Hit

from . import models
from .rag_local import LOCAL_TAU, LocalRagAgent
from .rag_metrics import (
    account_usage,
    error_rows,
    finish_row,
    judge_row,
    row_for,
    run_block,
    trap_row,
)
from .runtime import OllamaClient

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
LOCAL_DIR = ROOT / "memory" / "local"
RAG_DIR = ROOT / "memory" / "rag"
QUESTIONS_PATH = ROOT / "rag_eval" / "questions.json"
TRAPS_PATH = ROOT / "rag_eval" / "traps.json"
LOCAL_INDEX = LOCAL_DIR / "index_local.sqlite"
CLOUD_INDEX = RAG_DIR / "index_fixed.sqlite"
RETRIEVAL_CACHE = LOCAL_DIR / "retrieval_cache.json"

JUDGE_MODEL = "glm-5.3-flash"
CLOUD_STRATEGY = "fixed"
CLOUD_EMBED_MODEL = "qwen3-embedding-8b"
BUDGET_TOKENS = 1200
BUDGET_STRATEGY = "drop"
K = 5
RERANK_TOP_N = 15
RERANK_MIN_SCORE = 2

Progress = Callable[[str], None]


def run(
    settings,
    *,
    progress: Progress | None = None,
    with_ablation: bool = True,
    budget: int = BUDGET_TOKENS,
    budget_strategy: str = BUDGET_STRATEGY,
) -> dict:
    """Выполнить полный прогон и вернуть payload отчёта (файлов не пишет)."""
    say = progress or (lambda line: None)
    _check_files()
    client = _ollama(settings)
    questions = load_list(QUESTIONS_PATH, "questions")
    traps = load_list(TRAPS_PATH, "traps")

    spec = models.base()
    local = LocalRagAgent(
        client, spec, index_path=LOCAL_INDEX, strategy="fixed",
        tau=LOCAL_TAU, k=K, rerank_top_n=RERANK_TOP_N,
        rerank_min_score=RERANK_MIN_SCORE,
        rerank_cache=LOCAL_DIR / "rerank_cache.json",
        max_tokens=1024, schema_retries=2, budget=budget,
        budget_strategy=budget_strategy,
    )
    cloud = CitingAgent(strategy=CLOUD_STRATEGY, model=settings.model,
                        tau=CLOUD_TAU, k=K, rerank_top_n=RERANK_TOP_N,
                        rerank_min_score=RERANK_MIN_SCORE)
    judge_client = LLMClient(settings.base_url, settings.api_key, JUDGE_MODEL,
                             timeout=settings.timeout, retries=settings.retries)

    started = time.perf_counter()
    rows = {"local_budget": [], "local_full": [], "cloud": [], "ablation": []}
    trap_rows = {"local_budget": [], "cloud": []}
    local_usage, cloud_usage = usage_total(), usage_total()
    judge_usage = usage_total()
    timings = {"local": 0.0, "cloud": 0.0, "judge": 0.0, "ablation": 0.0}
    retrieval: dict[str, dict] = {}

    say(f"Локальный RAG: `{spec.tag}`, эмбеддинги `{settings.local_embed_model or 'bge-m3'}`, "
        f"τ={LOCAL_TAU:.2f}; облако: `{settings.model}`, конфиг Дня 24, τ={CLOUD_TAU:.2f}; "
        f"бюджет {budget} (`{budget_strategy}`).")

    try:
        for number, question in enumerate(questions, 1):
            qid = question["id"]
            local_row, full_row, retrieval[qid], local_seconds = _local_pair(
                local, question, budget=budget, strategy=budget_strategy)
            timings["local"] += local_seconds
            cloud_started = time.perf_counter()
            cloud_answer, cloud_trace, cloud_error = _ask_cloud(cloud, question)
            timings["cloud"] += time.perf_counter() - cloud_started
            cloud_row = row_for(question, cloud_answer, cloud_trace, cloud_error,
                                cloud_answer.hits if cloud_answer else [], k=K,
                                run="cloud")
            account_usage(cloud_usage, cloud_trace.get("rerank_usage"))

            for name, row in (("local_budget", local_row), ("local_full", full_row),
                              ("cloud", cloud_row)):
                judged, judge_seconds = judge_row(judge_client, question, row)
                timings["judge"] += judge_seconds
                account_usage(judge_usage, judged.get("usage"))
                row["judge"] = judged
                finish_row(row, question)
                account_usage(cloud_usage if name == "cloud" else local_usage,
                               row["answer"].get("usage"))
                rows[row["run"]].append(row)

            if with_ablation and cloud_answer is not None:
                ablation_started = time.perf_counter()
                ablation_row = _ablation(local, question, cloud_answer.hits, budget=0)
                timings["ablation"] += time.perf_counter() - ablation_started
                judged, judge_seconds = judge_row(judge_client, question, ablation_row)
                timings["judge"] += judge_seconds
                account_usage(judge_usage, judged.get("usage"))
                ablation_row["judge"] = judged
                finish_row(ablation_row, question)
                account_usage(local_usage, ablation_row["answer"].get("usage"))
                rows["ablation"].append(ablation_row)

            flags = " ".join(
                f"{label} {'+' if row['correct'] else '−'}"
                for label, row in (("бюджет", local_row), ("полный", full_row),
                                   ("облако", cloud_row))
            )
            say(f"[{number}/{len(questions)}] {qid} {question.get('type', '?'):6s}: {flags}")

        for number, trap in enumerate(traps, 1):
            local_answer, local_trace, local_error = _ask_local(
                local, trap, budget=budget)
            local_trap = trap_row(trap, local_answer, local_trace, local_error)
            cloud_answer, cloud_trace, cloud_error = _ask_cloud(cloud, trap)
            cloud_trap = trap_row(trap, cloud_answer, cloud_trace, cloud_error)
            trap_rows["local_budget"].append(local_trap)
            trap_rows["cloud"].append(cloud_trap)
            says = []
            for label, row in (("локально", local_trap), ("облако", cloud_trap)):
                says.append(f"{label} {'СОЧИНЁН' if row['known'] else 'не знаю'}")
            say(f"[ловушка {number}/{len(traps)}] {trap['id']}: " + ", ".join(says))
            account_usage(local_usage, local_trap["answer"].get("usage"))
            account_usage(cloud_usage, cloud_trap.get("rerank_usage") or {})
            account_usage(cloud_usage, cloud_trap["answer"].get("usage"))

    finally:
        local.close(unload=False)
        _write_retrieval_cache(retrieval, local, questions)

    runs = {
        "local_budget": run_block(rows["local_budget"], trap_rows["local_budget"],
                                   "локальный RAG с бюджетом"),
        "local_full": run_block(rows["local_full"], [],
                                 "локальный RAG без бюджета"),
        "cloud": run_block(rows["cloud"], trap_rows["cloud"], "облачный конфиг Дня 24"),
    }
    if with_ablation:
        runs["ablation"] = run_block(rows["ablation"], [],
                                      "локальная генерация + облачный retrieval")

    lost = [row["id"] for budget_row, row in zip(rows["local_budget"], rows["local_full"])
            if row["correct"] and not budget_row["correct"]]
    gained = [row["id"] for budget_row, row in zip(rows["local_budget"], rows["local_full"])
              if budget_row["correct"] and not row["correct"]]
    budget_loss = {
        "budget": budget, "strategy": budget_strategy,
        "correct_budget": runs["local_budget"]["correct"],
        "correct_full": runs["local_full"]["correct"],
        "lost": len(lost), "lost_ids": lost,
        "gained": len(gained), "gained_ids": gained,
        "net": runs["local_full"]["correct"] - runs["local_budget"]["correct"],
    }

    elapsed = time.perf_counter() - started
    cloud_cost = cost(settings.model, cloud_usage)
    judge_cost = cost(JUDGE_MODEL, judge_usage)
    costs = [item for item in (cloud_cost, judge_cost) if item is not None]
    payload = {
        "stamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "runtime": {"ollama_url": settings.ollama_url,
                    "ollama_version": _version(client)},
        "local": {"model": spec.tag, "embed_model": settings.local_embed_model or "bge-m3",
                  "index": str(LOCAL_INDEX.relative_to(ROOT)), "tau": LOCAL_TAU,
                  "k": K, "rerank_top_n": RERANK_TOP_N,
                  "rerank_min_score": RERANK_MIN_SCORE, "max_tokens": 1024,
                  "schema_retries": 2},
        "cloud": {"model": settings.model, "index": str(CLOUD_INDEX.relative_to(ROOT)),
                  "strategy": CLOUD_STRATEGY, "embed_model": CLOUD_EMBED_MODEL,
                  "tau": CLOUD_TAU, "k": K, "rerank_top_n": RERANK_TOP_N,
                  "rerank_min_score": RERANK_MIN_SCORE},
        "judge_model": JUDGE_MODEL,
        "budget": {"max_tokens": budget, "strategy": budget_strategy,
                   "description": "весь промпт: система, вопрос и фрагменты"},
        "questions": len(questions), "traps_count": len(traps),
        "runs": runs,
        "budget_loss": budget_loss,
        "retrieval_cache": str(RETRIEVAL_CACHE.relative_to(ROOT)),
        "timing": {"total": elapsed, **{key: round(value, 3)
                                        for key, value in timings.items()}},
        "usage": {"local": local_usage, "cloud": cloud_usage, "judge": judge_usage},
        "cost": {"cloud": cloud_cost, "judge": judge_cost,
                 "total": sum(costs) if costs else None},
        "notes": [
            "Верный — `correct` судьи или все `facts` найдены кодом.",
            "Локальные метрики — из Ollama; TTFT локально включает загрузку модели.",
            "Облачный tok/s — completion_tokens / latency (без отдельного TTFT).",
            "Реранк облачного конфига берётся из кэша Дня 23/24, если он есть.",
            "Бюджет применяется только к локальному конфигу: облако отвечает на все 5 фрагментов.",
            "Средние tok/s и TTFT — только по вопросам с генерацией; латентность — по всем вопросам, включая отказы.",
            "Латентность бюджета и абляции — без retrieval (выдача общая с полным / готовая облачная); полного и облачного — с retrieval.",
            "hit@5, источник и мусор — по выдаче после реранка (до бюджета), общей у обоих локальных конфигов.",
        ],
    }
    return payload


def _check_files() -> None:
    """Понятные ошибки до вызова модели: индексы и набор на месте."""
    for path in (LOCAL_INDEX, CLOUD_INDEX):
        if not path.is_file():
            raise FileNotFoundError(
                f"нет индекса {path.relative_to(ROOT)}: для локального — "
                f"`day28_local_rag.py --demo --only index`, для облачного — День 21."
            )
    for path in (QUESTIONS_PATH, TRAPS_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"нет набора {path.relative_to(ROOT)}")


def _ollama(settings) -> OllamaClient:
    """Живой Ollama и скачанные модели bge-m3 и 7B (иначе — понятная ошибка)."""
    client = OllamaClient(settings.ollama_url, timeout=900.0)
    if not client.health():
        raise RuntimeError(f"Ollama не отвечает по адресу {settings.ollama_url}.")
    tags = client.tags()
    for spec in (models.base(), models.embed_spec()):
        if not models.is_installed(spec, tags):
            raise RuntimeError(f"нет модели {spec.tag}: сделайте ollama pull {spec.tag}.")
    return client


def _version(client) -> str:
    """Версия сервера Ollama; ошибка версии не должна валить прогон."""
    try:
        return str(client.version() or "")
    except Exception:
        return ""


def _local_pair(agent: LocalRagAgent, question: dict, *, budget: int,
                strategy: str) -> tuple[dict, dict, dict, float]:
    """Полный и бюджетный ответы по одной выдаче: без повторного retrieval."""
    started = time.perf_counter()
    try:
        full_answer = agent.ask(question["question"], budget=0)
        full_trace = dict(agent.last_trace)
    except Exception as error:  # отказ одной модели не должен ронять прогон
        full_row, budget_row = error_rows(question, "local_full", error, k=K)
        budget_row["run"] = "local_budget"
        return budget_row, full_row, {"error": str(error)}, time.perf_counter() - started

    full_row = row_for(question, full_answer, full_trace, None,
                    full_answer.hits, k=K, run="local_full")
    retrieval = {
        "question": question["question"], "type": question.get("type"),
        "best_cosine": full_trace.get("best_cosine"),
        "threshold_pass": full_trace.get("threshold_pass"),
        "best_rerank": full_trace.get("best_rerank"),
        "after_count": full_trace.get("after_count"),
        "rerank_cached": full_trace.get("rerank_cached"),
        "rerank_scores": full_trace.get("rerank_scores") or {},
        "hits": [{"chunk_id": hit.chunk.chunk_id,
                  "score": hit.score,
                  "source": hit.chunk.source,
                  "section": hit.chunk.section} for hit in full_answer.hits],
    }
    if not full_answer.hits:
        budget_row = row_for(question, full_answer, full_trace, None,
                          full_answer.hits, k=K, run="local_budget")
        budget_row["trace"] = dict(full_trace)
        budget_row["trace"]["budget"] = {"strategy": strategy, "budget": budget,
                                         "tokens_used": 0, "hits": 0, "dropped": 0,
                                         "truncated": [], "fits": True,
                                         "summary_chars": 0,
                                         "notes": ["контекста не было до бюджета"]}
        return budget_row, full_row, retrieval, time.perf_counter() - started

    try:
        budget_answer = agent.answer_hits(question["question"], full_answer.hits,
                                          budget=budget, trace=dict(full_trace))
        budget_trace = dict(agent.last_trace)
        budget_error = None
    except Exception as error:
        budget_answer, budget_trace = None, dict(full_trace)
        budget_error = error
    budget_row = row_for(question, budget_answer, budget_trace, budget_error,
                      full_answer.hits, k=K, run="local_budget")
    retrieval["budget"] = budget_trace.get("budget")
    retrieval["budget_hits"] = [hit.chunk.chunk_id
                                for hit in (budget_answer.hits if budget_answer else [])]
    return budget_row, full_row, retrieval, time.perf_counter() - started


def _ask_local(agent: LocalRagAgent, item: dict, *, budget: int | None):
    """Локальный ответ с перехватом отказа: возвращает (answer, trace, error)."""
    try:
        answer = agent.ask(item["question"], budget=budget)
        return answer, dict(agent.last_trace), None
    except Exception as error:
        return None, dict(getattr(agent, "last_trace", {}) or {}), error


def _ask_cloud(agent: CitingAgent, item: dict):
    """Облачный ответ Дня 24 с перехватом отказа."""
    try:
        answer = agent.ask(item["question"], "rag")
        return answer, dict(agent.last_trace), None
    except Exception as error:
        return None, dict(getattr(agent, "last_trace", {}) or {}), error


def _ablation(agent: LocalRagAgent, question: dict, hits: list[Hit], *,
              budget: int) -> dict:
    """Локальная генерация по готовой облачной выдаче (без своего retrieval)."""
    try:
        answer = agent.answer_hits(question["question"], hits, budget=budget)
        error = None
    except Exception as failure:
        answer, error = None, failure
    trace = dict(getattr(agent, "last_trace", {}) or {})
    trace.setdefault("threshold_pass", True)
    return row_for(question, answer, trace, error, hits, k=K, run="ablation")


def _write_retrieval_cache(retrieval: dict, agent: LocalRagAgent,
                           questions: list[dict]) -> None:
    """Зафиксировать retrieval+реранк на вопрос для Дня 29 (без генерации)."""
    if not retrieval:
        return
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "index": str(LOCAL_INDEX.relative_to(ROOT)),
        "embed_model": agent.embedder.model,
        "tau": agent.tau, "k": agent.k,
        "rerank_top_n": agent.rerank_top_n,
        "rerank_min_score": agent.rerank_min_score,
        "questions": retrieval,
        "order": [question["id"] for question in questions],
    }
    RETRIEVAL_CACHE.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                               encoding="utf-8")


def load_retrieval_cache() -> dict:
    """Прочитать кэш retrieval+реранка Дня 29; пустой — если файла нет."""
    try:
        return json.loads(RETRIEVAL_CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}



