"""Прогон матрицы Дня 29: варианты на кэше retrieval, судья, payload отчёта.

Модуль не печатает в консоль и не пишет файлов: строки прогресса отдаёт
`progress`, файлы `results/` пишет скрипт дня, Markdown — `optimize_report`.
Retrieval и реранк берутся из кэша Дня 28, поэтому между вариантами меняется
только генерация (квант, размер, `num_ctx`, шаблон). Судья `glm-5.3-flash`
идёт через `LLMClient` — это измерение, а не часть приложения.

Верных — `correct` судьи или все `facts` кодом. Средние tok/s и TTFT — только
по вопросам с генерацией; переполнение контекста (400 при `truncate: false`)
остаётся отказом по вопросу. Потолок кэша считается по уликам вопросов:
пустая выдача и отсутствие улики в тексте фрагментов не лечатся генерацией.
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

from llm_client import LLMClient
from rag.facts import check_facts
from rag.report import cost, load_list, usage_add, usage_total
from rag.store import IndexStore

from . import models, optimize
from .optimize_analysis import ceiling_note, chosen_block, compare, discrepancies, pick
from .runtime import OllamaClient

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = ROOT / "rag_eval" / "questions.json"
INDEX_PATH = ROOT / "memory" / "local" / "index_local.sqlite"
JUDGE_MODEL = "glm-5.3-flash"


def run(settings, variants, *, with_judge: bool = True,
        progress=None) -> dict:
    """Прогнать варианты и собрать payload отчёта (без записи на диск)."""
    say = progress or (lambda line: None)
    questions = load_list(QUESTIONS_PATH, "questions")
    cache = optimize.load_retrieval()
    if not (cache.get("questions") or {}):
        raise FileNotFoundError(
            f"нет кэша retrieval+реранка {optimize.RETRIEVAL_CACHE.relative_to(ROOT)}: "
            "сначала выполните `day28_local_rag.py --demo`.")
    if not INDEX_PATH.is_file():
        raise FileNotFoundError(f"нет локального индекса {INDEX_PATH.relative_to(ROOT)}: "
                                "сначала `day28_local_rag.py --demo --only index`.")

    client = OllamaClient(settings.ollama_url, timeout=900.0)
    if not client.health():
        raise RuntimeError(f"Ollama не отвечает по адресу {settings.ollama_url}.")
    tags = client.tags()
    missing = [spec.tag for spec in optimize.unique_specs(variants)
               if not models.is_installed(spec, tags)]
    if missing:
        raise RuntimeError("нет моделей: " + ", ".join(missing)
                           + ". Скачайте нужные `ollama pull` и повторите.")

    store = IndexStore.open(INDEX_PATH)
    coverage = cache_coverage(cache, store, questions)
    judge_client = None
    if with_judge:
        judge_client = LLMClient(settings.base_url, settings.api_key, JUDGE_MODEL,
                                 timeout=settings.timeout, retries=settings.retries)
    say(f"Матрица: {len(variants)} вариантов, {len(questions)} вопросов, "
        f"судья {'`' + JUDGE_MODEL + '`' if judge_client else '—'}; "
        f"кэш {cache.get('generated_at', '—')}, жёсткий потолок "
        f"{coverage['ceiling']}/{len(questions)}.")

    started = time.perf_counter()
    results = optimize.run_matrix(client, variants, questions, retrieval=cache,
                                  store=store, judge_client=judge_client,
                                  progress=say)
    total = time.perf_counter() - started

    axes = compare(results)
    base = pick(results, params_b=7.0, quant="Q4_K_M", num_ctx=4096,
                template="base")
    chosen = optimize.choose_config(results)
    judge_usage = usage_total()
    for result in results:
        for row in result.rows:
            if row.get("judge_usage"):
                usage_add(judge_usage, row["judge_usage"])
    judge_cost = cost(JUDGE_MODEL, judge_usage) if judge_client else None
    judge_latency = sum(float(row.get("judge_latency") or 0.0)
                        for result in results for row in result.rows)
    local_prompt = sum(result.prompt_tokens for result in results)
    local_completion = sum(result.completion_tokens for result in results)

    payload = {
        "stamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "runtime": {"ollama_url": settings.ollama_url,
                    "ollama_version": _version(client)},
        "judge_model": JUDGE_MODEL if judge_client else "",
        "fixed": {"temperature": 0.0, "seed": 42, "truncate": False,
                  "retrieval": "кэш Дня 28 (retrieval+реранк, budget=0)",
                  "embed_model": settings.local_embed_model or "bge-m3"},
        "questions": len(questions),
        "cache": {
            "path": optimize.RETRIEVAL_CACHE.relative_to(ROOT).as_posix(),
            "generated_at": cache.get("generated_at", ""),
            "questions": len(cache.get("order") or []),
            "generating": len(questions) - len(coverage["empty_ids"]),
            "empty_ids": coverage["empty_ids"],
        },
        "variants": [result.as_dict(with_rows=True) for result in results],
        "comparisons": axes,
        "chosen": chosen_block(chosen, axes),
        "ceiling": ceiling_note(coverage, base),
        "discrepancies": discrepancies(results),
        "timing": {"total": round(total, 1),
                   "local": round(sum(result.elapsed for result in results), 1),
                   "judge": round(judge_latency, 1)},
        "usage": {"judge": judge_usage,
                  "local": {"prompt_tokens": local_prompt,
                            "completion_tokens": local_completion}},
        "cost": {"judge": judge_cost, "total": judge_cost},
        "notes": [
            "Retrieval и реранк взяты из кэша Дня 28: между вариантами меняется только генерация.",
            "Верный — `correct` судьи или все `facts` найдены кодом (`check_facts`).",
            "Судья — облачный `glm-5.3-flash`, измерение агента, а не часть приложения.",
            "`temperature=0`, `seed=42`, `truncate: false`: переполнение контекста — 400 по вопросу.",
            "Средние tok/s и TTFT — только по вопросам с генерацией; латентность — по всем вопросам.",
            "Время варианта включает вызовы судьи; время судьи в таблице показано отдельно.",
            "RAM-пик — система во время генерации варианта; VRAM и offload — `/api/ps` после варианта.",
            "Загрузка — явная загрузка приложения или `load_duration` первой генерации после смены модели/контекста.",
            "Потолок кэша: пустая выдача и отсутствие фактов в выдаче (`check_facts`) генерацией не лечатся.",
        ],
    }
    return payload


def _version(client) -> str:
    """Версия сервера Ollama; сбой версии не валит прогон."""
    try:
        return str(client.version() or "")
    except Exception:
        return ""


def cache_coverage(cache: dict, store: IndexStore, questions: list[dict]) -> dict:
    """Жёсткий потолок кэша: пустая выдача и вопросы без факта в тексте фрагментов.

    Потолок не зависит от генерации: q10 в кэше Дня 28 пуст, а факты q07/q08
    не встречаются в выданных фрагментах (`check_facts` не нашёл ни одного).
    Остальные промахи (q09) — отказы генерации при найденной улике, их шаблон
    или квант может вылечить.
    """
    questions_map = cache.get("questions") or {}
    empty_ids: list[str] = []
    missing: dict[str, list[str]] = {}
    for question in questions:
        qid = question["id"]
        hits = optimize.hits_from_cache(cache, store, qid)
        if not hits:
            empty_ids.append(qid)
            continue
        facts = list(question.get("facts") or [])
        text = " ".join(hit.chunk.text for hit in hits)
        if not check_facts(text, facts)["found"]:
            missing[qid] = facts
    hard_ids = empty_ids + [qid for qid in questions_map if qid in missing]
    return {"empty_ids": empty_ids, "missing_facts": missing,
            "hard_ids": hard_ids, "ceiling": len(questions) - len(hard_ids)}
