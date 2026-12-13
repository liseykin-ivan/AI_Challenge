"""День 28 — полностью локальный RAG: индекс bge-m3, агент, прогон и отчёт.

Индекс на локальных эмбеддингах (вызывает только Ollama `/api/embed`):
    .\\.venv\\Scripts\\python.exe day28_local_rag.py --demo --only index

Поиск и сравнение с облачным индексом Дня 21 (только эмбеддинги):
    .\\.venv\\Scripts\\python.exe day28_local_rag.py --demo --only search

Проверка набора `rag_eval/` без модели:
    .\\.venv\\Scripts\\python.exe day28_local_rag.py --demo --only evidence

Проверка цитат, схемы, порога и бюджета без модели:
    .\\.venv\\Scripts\\python.exe day28_local_rag.py --demo --only verify

Полный прогон 10 вопросов и 5 ловушек: локальный RAG (с бюджетом и без)
против облачного конфига Дня 24, судья `glm-5.3-flash`, отчёт в `results/`:
    .\\.venv\\Scripts\\python.exe day28_local_rag.py --demo

Пересборка Markdown из последнего JSON и сверка без модели:
    .\\.venv\\Scripts\\python.exe day28_local_rag.py --demo --only report

Сравнение стратегий контекста (drop/truncate/summary/sliding) на 10 вопросах:
    .\\.venv\\Scripts\\python.exe day28_local_rag.py --demo --only strategies

`--only search` заодно считает косинусы top-1 по 10 контрольным вопросам —
по ним перекалибровывается порог «не знаю» τ (§4.3, §7.3 договора). Ловушки
в подборе порога не участвуют, но их косинусы печатаются отдельно.
Проверки печатают в консоль и файлов в `results/` не пишут.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from config import Settings, load_settings
from llm_client import LLMClient
from local_llm import models, rag_report, rag_run, rag_strategies, rag_summary
from local_llm.app import LocalApp
from local_llm.context_budget import fit_context
from local_llm.rag_local import (
    ANSWER_SCHEMA,
    LOCAL_TAU,
    LocalEmbedder,
    valid_answer,
)
from local_llm.report import latest_run, load_json, normalise
from local_llm.runtime import OllamaClient
from local_llm.schema import LocalReply
from rag.chunking import FixedChunker
from rag.cite import check_quotes, parse_answer, threshold_decision
from rag.corpus import load_corpus
from rag.embeddings import Embedder
from rag.evaluate import context_noise, hit_at_k
from rag.report import duration, load_list
from rag.schema import Chunk, Hit
from rag.search import vector_search
from rag.store import IndexStore

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
LOCAL_DIR = ROOT / "memory" / "local"
INDEX_PATH = LOCAL_DIR / "index_local.sqlite"
RERANK_CACHE = LOCAL_DIR / "rerank_cache.json"
RAG_DIR = ROOT / "memory" / "rag"
CLOUD_INDEX_PATH = RAG_DIR / "index_fixed.sqlite"
CLOUD_EMBED_CACHE = RAG_DIR / "embed_cache.sqlite"
QUESTIONS_PATH = ROOT / "rag_eval" / "questions.json"
TRAPS_PATH = ROOT / "rag_eval" / "traps.json"

EMBED_MODEL = "bge-m3"
CLOUD_EMBED_MODEL = "qwen3-embedding-8b"
EMBED_DIMS = 1024
FIXED_SIZE, FIXED_OVERLAP = 800, 150
K = 5
RERANK_TOP_N = 15
RERANK_MIN_SCORE = 2
TYPE_COMPOSITION = {"world": 2, "canon": 3, "design": 2, "data": 2, "table": 1}
REQUIRED_QUESTION_FIELDS = ("id", "question", "expected", "facts", "evidence", "source", "type")
REQUIRED_TRAP_FIELDS = ("id", "question", "near", "absent_terms", "why")


# --- общие помощники ---------------------------------------------------------


def _gb(size: int) -> str:
    """Размер файла в мегабайтах или гигабайтах."""
    if size >= 1024 ** 3:
        return f"{size / 1024 ** 3:.2f} ГБ"
    return f"{size / 1024 ** 2:.1f} МБ"


def _corpus_sha(docs: list) -> str:
    """Отпечаток корпуса как в Дне 21: пути и тексты документов."""
    digest = hashlib.sha256()
    for doc in docs:
        digest.update(doc.source.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(doc.text.encode("utf-8")).digest())
    return digest.hexdigest()[:16]


def _questions() -> list[dict]:
    """10 контрольных вопросов набора `rag_eval/`."""
    return load_list(QUESTIONS_PATH, "questions")


def _traps() -> list[dict]:
    """5 вопросов-ловушек набора `rag_eval/`."""
    return load_list(TRAPS_PATH, "traps")


def _source_hit(hits: list[Hit], question: dict) -> bool:
    """Попал ли в выдачу источник вопроса (или `also`) хотя бы одним фрагментом."""
    allowed = {question.get("source"), *(question.get("also") or [])} - {None, ""}
    return any(hit.chunk.source in allowed for hit in hits)


# --- индекс ------------------------------------------------------------------


def run_index(settings: Settings) -> int:
    """Собрать `memory/local/index_local.sqlite` на bge-m3 (только Ollama embed)."""
    client = OllamaClient(settings.ollama_url, timeout=900.0)
    if not client.health():
        print(f"Ollama не отвечает по адресу {settings.ollama_url}. Запустите сервер.")
        return 1
    tags = client.tags()
    spec = models.embed_spec()
    if not models.is_installed(spec, tags):
        print(f"Нет модели эмбеддингов {spec.tag}: сделайте ollama pull {spec.tag}.")
        return 1

    started = time.perf_counter()
    docs = load_corpus(ROOT)
    chunker = FixedChunker(FIXED_SIZE, FIXED_OVERLAP)
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunker.split(doc))
    print("День 28 · локальный индекс bge-m3")
    print(f"Корпус: {len(docs)} документов, {len(chunks)} фрагментов "
          f"(fixed {FIXED_SIZE}/{FIXED_OVERLAP}), отпечаток {_corpus_sha(docs)}")

    embedder = LocalEmbedder(client, model=settings.local_embed_model or EMBED_MODEL)
    embed_started = time.perf_counter()
    vectors = embedder.docs([chunk.text for chunk in chunks])
    embed_time = time.perf_counter() - embed_started
    dims = int(vectors.shape[1]) if vectors.size else EMBED_DIMS
    meta = {
        "strategy": "fixed",
        "params": {"size": FIXED_SIZE, "overlap": FIXED_OVERLAP},
        "embed_model": settings.local_embed_model or EMBED_MODEL,
        "dims": dims,
        "corpus_sha": _corpus_sha(docs),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_chunks": len(chunks),
    }
    build_started = time.perf_counter()
    store = IndexStore.build(INDEX_PATH, chunks, vectors, meta)
    build_time = time.perf_counter() - build_started
    norms = np.linalg.norm(store.matrix, axis=1) if store.matrix.size else np.array([0.0])
    stats = embedder.stats
    speed = stats["texts"] / stats["latency"] if stats["latency"] else 0.0
    print(f"Эмбеддинги: {stats['texts']} текстов, {stats['requests']} пакетов, "
          f"{duration(embed_time)}, {speed:.1f} текстов/с")
    print(f"Индекс: {INDEX_PATH.relative_to(ROOT)}, {len(store.chunks)} векторов × {dims}, "
          f"норма {float(norms.min()):.3f}…{float(norms.max()):.3f}, "
          f"{_gb(INDEX_PATH.stat().st_size)}, сборка {duration(build_time)}")
    print(f"Всего: {duration(time.perf_counter() - started)}; облачный кэш эмбеддингов "
          f"не переиспользовался.")
    return 0


# --- поиск и калибровка порога -----------------------------------------------


def run_search(settings: Settings) -> int:
    """hit@5, попадание в источник и мусор: локальный bge-m3 против облака Дня 21."""
    if not INDEX_PATH.exists():
        print(f"Нет локального индекса {INDEX_PATH.relative_to(ROOT)}: "
              f"сначала --demo --only index.")
        return 1
    if not CLOUD_INDEX_PATH.exists():
        print(f"Нет облачного индекса {CLOUD_INDEX_PATH.relative_to(ROOT)} (День 21).")
        return 1
    local_store = IndexStore.open(INDEX_PATH)
    cloud_store = IndexStore.open(CLOUD_INDEX_PATH)
    local_client = OllamaClient(settings.ollama_url, timeout=900.0)
    if not local_client.health():
        print(f"Ollama не отвечает по адресу {settings.ollama_url}. Запустите сервер.")
        return 1
    local_embedder = LocalEmbedder(local_client, model=settings.local_embed_model or EMBED_MODEL)
    cloud_client = LLMClient(settings.base_url, settings.api_key, settings.model,
                             timeout=settings.timeout, retries=settings.retries)
    cloud_embedder = Embedder(cloud_client, CLOUD_EMBED_CACHE,
                              model=CLOUD_EMBED_MODEL, dims=EMBED_DIMS)

    questions = _questions()
    traps = _traps()
    rows = []
    local_best = []
    cloud_best = []
    local_hits_total = cloud_hits_total = 0
    local_source = cloud_source = 0
    local_noise = cloud_noise = 0
    started = time.perf_counter()
    print(f"День 28 · поиск top-{K}: локальный {INDEX_PATH.name} ({EMBED_MODEL}) "
          f"vs облачный {CLOUD_INDEX_PATH.name} ({CLOUD_EMBED_MODEL})")
    for question in questions:
        local = vector_search(local_store, local_embedder, question["question"], k=K)
        cloud = vector_search(cloud_store, cloud_embedder, question["question"], k=K)
        local_row = hit_at_k(local, question, K)
        cloud_row = hit_at_k(cloud, question, K)
        local_hits_total += int(local_row["hit"])
        cloud_hits_total += int(cloud_row["hit"])
        local_source += int(_source_hit(local, question))
        cloud_source += int(_source_hit(cloud, question))
        local_noise += len(context_noise(local, question))
        cloud_noise += len(context_noise(cloud, question))
        if local:
            local_best.append(float(local[0].score))
        if cloud:
            cloud_best.append(float(cloud[0].score))
        rows.append((question["id"], question["type"], local_row, cloud_row,
                     _source_hit(local, question), _source_hit(cloud, question)))
        mark_l = "ок" if local_row["hit"] else "мимо"
        mark_c = "ок" if cloud_row["hit"] else "мимо"
        cloud_score = cloud[0].score if cloud else 0.0
        print(f"  {question['id']} {question['type']:6s} локально {mark_l:4s} "
              f"(ранг {local_row['rank'] or '—'}, cos {local[0].score:.3f})  "
              f"облако {mark_c:4s} (cos {cloud_score:.3f})")

    tau_local = _tau(local_best)
    tau_cloud = _tau(cloud_best)
    trap_cosines = [(trap["id"], float(vector_search(local_store, local_embedder,
                                                     trap["question"], k=1)[0].score))
                    for trap in traps]
    print()
    print(f"hit@5 локально: {local_hits_total}/{len(questions)}; "
          f"облако: {cloud_hits_total}/{len(questions)}")
    print(f"попадание в источник: локально {local_source}/{len(questions)}, "
          f"облако {cloud_source}/{len(questions)}")
    print(f"мусор в top-{K} (фрагментов без улики): локально {local_noise}, "
          f"облако {cloud_noise}")
    print(f"косинус top-1: локально {min(local_best):.3f}…{max(local_best):.3f} "
          f"(медиана {float(np.median(local_best)):.3f}); "
          f"облако {min(cloud_best):.3f}…{max(cloud_best):.3f}")
    print(f"предлагаемый τ по 10 вопросам: {tau_local:.2f} "
          f"(текущий в rag_local.py: {LOCAL_TAU:.2f}); облачный ориентир {tau_cloud:.2f}")
    trap_line = ", ".join(f"{ident}={score:.3f}" for ident, score in trap_cosines)
    print(f"ловушки (в подборе τ не участвуют): {trap_line}")
    print(f"Проверка заняла {duration(time.perf_counter() - started)}; файлов не пишет.")
    return 0


def _tau(scores: list[float]) -> float:
    """Порог как в Дне 24: минимум косинусов top-1, усечённый до сотых."""
    if not scores:
        return 0.0
    return math.floor(min(scores) * 100) / 100


# --- проверка набора ---------------------------------------------------------


def run_evidence() -> int:
    """Проверить состав и поля замороженного набора `rag_eval/` без модели."""
    problems: list[str] = []
    try:
        questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        traps = json.loads(TRAPS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(f"Набор не читается: {error}")
        return 1
    if not isinstance(questions, list) or len(questions) != 10:
        problems.append(f"вопросов {len(questions) if isinstance(questions, list) else '?'}, ожидалось 10")
        questions = questions if isinstance(questions, list) else []
    if not isinstance(traps, list) or len(traps) != 5:
        problems.append(f"ловушек {len(traps) if isinstance(traps, list) else '?'}, ожидалось 5")
        traps = traps if isinstance(traps, list) else []

    ids = [item.get("id") for item in questions + traps]
    if len(ids) != len(set(ids)):
        problems.append("id повторяются между вопросами и ловушками")
    types = Counter(item.get("type") for item in questions)
    if dict(types) != TYPE_COMPOSITION:
        problems.append(f"состав type {dict(types)}, ожидался {TYPE_COMPOSITION}")
    for item in questions:
        missing = [name for name in REQUIRED_QUESTION_FIELDS if not item.get(name)]
        if missing:
            problems.append(f"{item.get('id')}: нет поля {', '.join(missing)}")
        if not (item.get("facts") and item.get("evidence")):
            problems.append(f"{item.get('id')}: пустые facts или evidence")
        if not item.get("exact") in (True, False):
            problems.append(f"{item.get('id')}: exact должен быть bool")
    for item in traps:
        missing = [name for name in REQUIRED_TRAP_FIELDS if not item.get(name)]
        if missing:
            problems.append(f"{item.get('id')}: нет поля {', '.join(missing)}")

    print("День 28 · проверка набора rag_eval (без модели)")
    print(f"Вопросы: {len(questions)}, ловушки: {len(traps)}, "
          f"type: {dict(types)}")
    if problems:
        print("Набор не прошёл проверку:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("Набор заморожен и пригоден: поля, id и состав совпадают с Днём 22.")
    return 0


# --- проверка без модели -----------------------------------------------------


def _chunk(chunk_id: str, text: str, source: str = "synthetic/local.md") -> Chunk:
    """Синтетический фрагмент индекса нарезки fixed."""
    return Chunk(chunk_id=chunk_id, strategy="fixed", source=source, title="Проверка",
                 section="раздел", collection="world", kind="text", canon="",
                 entity_id="", spoiler=False, seq=0, char_start=0, char_end=len(text),
                 text=text)


class _RetryFake:
    """Фейковый клиент: оборванный стрим с повтором и проверкой per-request полей."""

    def __init__(self, tag: str):
        self.tag = tag
        self.loaded: list[dict] = []
        self.calls = 0
        self.seen: list[dict] = []

    def tags(self) -> list[dict]:
        return [{"name": self.tag, "model": self.tag, "size": 4_700_000_000}]

    def ps(self) -> list[dict]:
        return list(self.loaded)

    def load(self, model: str, *, keep_alive=None) -> None:
        if not any(item.get("name") == model for item in self.loaded):
            self.loaded.append({"name": model, "model": model})

    def unload(self, model: str) -> None:
        self.loaded = [item for item in self.loaded if item.get("name") != model]

    def chat(self, messages, *, model, stream=False, options=None, format=None,
             keep_alive=None, on_token=None, cancel=None, truncate=False,
             on_retry=None) -> LocalReply:
        self.calls += 1
        self.seen.append({"options": dict(options or {}), "format": format})
        if self.calls == 1:
            if on_token:
                on_token("старое ")
            if on_retry:
                on_retry({"attempt": 1, "retries": 1, "delay": 0.0,
                          "error": RuntimeError("обрыв тестового стрима")})
        text = "новое"
        if on_token:
            on_token(text)
        return LocalReply(text=text, model=model,
                          usage={"prompt_tokens": 10, "completion_tokens": 2},
                          latency=0.0, ttft=0.0, load_s=0.0, eval_tps=0.0,
                          prompt_tps=0.0, finish_reason="stop", raw={}, attempts=self.calls)


def run_verify() -> int:
    """Проверить схему, цитаты, порог, бюджет и расширение `LocalApp` без модели."""
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, note: str = "") -> None:
        checks.append((name, ok, note))

    # 1. JSON-схема и разбор ответа.
    schema_ok = (isinstance(ANSWER_SCHEMA, dict)
                 and set(ANSWER_SCHEMA.get("required", [])) == {"known", "answer", "sources", "quotes"}
                 and isinstance(ANSWER_SCHEMA.get("properties"), dict))
    check("схема ответа", schema_ok, "поля known/answer/sources/quotes обязательны")
    valid = parse_answer(json.dumps({"known": True, "answer": "Ответ по фрагменту",
                                     "sources": [{"chunk_id": "c1", "source": "s.md", "section": "р"}],
                                     "quotes": [{"chunk_id": "c1", "text": "Ответ по фрагменту"}]},
                                    ensure_ascii=False))
    check("разбор валидного JSON", valid["ok"] and valid["known"], "")
    broken = parse_answer("не JSON")
    check("мусор — отказ", not broken["ok"] and not broken["known"], "")
    check("finish_reason=length — отказ формата",
          not valid_answer(valid, LocalReply("", "", {}, 0, 0, 0, 0, 0, "length", {}))
          and valid_answer(valid, LocalReply("", "", {}, 0, 0, 0, 0, 0, "stop", {})), "")

    # 2. Цитаты: дословная подтверждается, пересказ — нет.
    text = "Туманный питон боится киновари, а его добыча — желчь."
    chunk = _chunk("c1", text)
    hits = [Hit(chunk=chunk, score=0.8, rank=1, via="vector")]
    good = check_quotes([{"chunk_id": "c1", "text": "питон боится киновари"}], hits)
    bad = check_quotes([{"chunk_id": "c1", "text": "питон не любит золото"}], hits)
    check("дословная цитата", bool(good and good[0]["verified"]), "")
    check("пересказ не цитата", bool(bad and not bad[0]["verified"]), bad[0]["reason"] if bad else "")

    # 3. Порог «не знаю» с τ локального индекса.
    check("порог пропускает", threshold_decision(min(1.0, LOCAL_TAU + 0.05), LOCAL_TAU)["known"], "")
    check("порог отсекает", not threshold_decision(LOCAL_TAU - 0.05, LOCAL_TAU)["known"], "")
    check("пустая выдача — «не знаю»", not threshold_decision(None, LOCAL_TAU)["known"], "")

    # 4. Бюджет контекста: все стратегии укладываются в лимит.
    long_hits = [Hit(chunk=_chunk(f"b{index}", "Длинный фрагмент про Павильон. " * 60),
                     score=1.0 - index * 0.05, rank=index + 1, via="rerank")
                 for index in range(5)]
    budget_checks = []
    for strategy in ("drop", "truncate", "summary", "sliding"):
        plan = fit_context(long_hits, "Что такое Павильон?", max_tokens=1800,
                           strategy=strategy)
        ok = plan.tokens_used <= plan.budget and bool(plan.hits)
        budget_checks.append(f"{strategy}: {len(plan.hits)} фрагм., "
                             f"{plan.tokens_used}/{plan.budget}")
        check(f"бюджет {strategy}", ok, budget_checks[-1])
    tight = fit_context(long_hits, "Что такое Павильон?", max_tokens=900, strategy="summary")
    check("summary заполняется", bool(tight.summary) or tight.dropped == 0,
          f"сводка {len(tight.summary)} знаков")
    truncate = fit_context(long_hits, "Что такое Павильон?", max_tokens=1000, strategy="truncate")
    check("truncate обрезает", bool(truncate.truncated), f"{len(truncate.truncated)} фрагм.")
    empty = fit_context([], "Что такое Павильон?", max_tokens=500)
    check("пустая выдача в бюджете", empty.fits and not empty.hits and empty.dropped == 0, "")

    # 5. Расширение LocalApp: format и per-request num_ctx доходят до клиента,
    #    а повтор стрима сбрасывает уже полученный текст.
    spec = models.base()
    fake = _RetryFake(spec.tag)
    app = LocalApp(fake, spec, max_tokens=16)
    try:
        handle = app.submit("Проверка", num_ctx=8192, format={"type": "object"},
                            options={"temperature": 0}, max_tokens=32)
        handle.wait(10.0)
        check("ответ после повтора не задвоен", handle.answer == "новое", repr(handle.answer))
        check("повтор посчитан", handle.retries == 1, f"повторов {handle.retries}")
        seen = fake.seen[-1] if fake.seen else {}
        options = seen.get("options") or {}
        check("format и num_ctx на запрос",
              seen.get("format") == {"type": "object"} and options.get("num_ctx") == 8192
              and options.get("num_predict") == 32,
              f"format={seen.get('format')}, num_ctx={options.get('num_ctx')}, "
              f"num_predict={options.get('num_predict')}")
    finally:
        app.close(unload=False)

    # 6. Локальный индекс, если уже собран: модель, размерность и нормировка.
    if INDEX_PATH.exists():
        store = IndexStore.open(INDEX_PATH)
        norms = np.linalg.norm(store.matrix, axis=1) if store.matrix.size else np.array([0.0])
        meta = store.meta
        check("индекс bge-m3", meta.get("embed_model") == EMBED_MODEL
              and int(meta.get("dims") or 0) == EMBED_DIMS
              and len(store.chunks) == int(meta.get("n_chunks") or -1),
              f"{len(store.chunks)} фрагментов, dims={meta.get('dims')}")
        check("векторы нормированы", float(np.abs(norms - 1.0).max()) < 1e-3,
              f"отклонение {float(np.abs(norms - 1.0).max()):.5f}")
    else:
        check("индекс ещё не собран", True, "соберётся в --demo --only index")

    print("День 28 · проверка схемы, цитат, порога и бюджета (без модели)")
    for name, ok, note in checks:
        mark = "ок  " if ok else "ОШИБКА"
        print(f"  {mark} {name}" + (f" — {note}" if note else ""))
    passed = sum(1 for _, ok, _ in checks if ok)
    print(f"\nИтог: {passed}/{len(checks)} проверок прошли.")
    return 0 if passed == len(checks) else 1


# --- полный прогон и отчёт ----------------------------------------------------


def run_demo(settings: Settings, *, with_ablation: bool = True) -> int:
    """Полный прогон 10 вопросов и 5 ловушек; отчёт в `results/`."""
    print("День 28 · полностью локальный RAG против облачного конфига Дня 24")
    try:
        payload = rag_run.run(settings, progress=print, with_ablation=with_ablation)
    except Exception as error:  # понятная причина вместо трассы на весь экран
        print(f"Прогон не выполнен: {type(error).__name__}: {error}")
        return 1

    RESULTS_DIR.mkdir(exist_ok=True)
    json_path = RESULTS_DIR / f"day28_{payload['stamp']}.json"
    md_path = json_path.with_suffix(".md")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    md_path.write_text(rag_report.build_markdown(payload), encoding="utf-8")
    print()
    for line in rag_summary.summary_lines(payload):
        print(line)
    print(f"\nИтог: {duration(payload['timing']['total'])}, отчёт: "
          f"{md_path.relative_to(ROOT)}, {json_path.name}")
    return 0


def run_report() -> int:
    """Пересобрать Markdown из последнего JSON и сверить без модели."""
    json_path = latest_run(RESULTS_DIR, "day28_")
    if json_path is None:
        print("Нет JSON прогона Day 28 в results/: сначала выполните --demo.")
        return 1
    payload = load_json(json_path)
    markdown = rag_report.build_markdown(payload)
    md_path = json_path.with_suffix(".md")
    old = md_path.read_text(encoding="utf-8") if md_path.is_file() else ""
    same = normalise(old) == normalise(markdown)
    if not same:
        md_path.write_text(markdown, encoding="utf-8")

    print("День 28 · пересборка отчёта без модели")
    print(f"JSON: {json_path.relative_to(ROOT)}")
    for line in rag_summary.summary_lines(payload):
        print(line)
    problems = rag_summary.validate(payload)
    if problems:
        print("Сверка не прошла:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"Сверка: {'Markdown сходится с JSON' if same else 'Markdown пересобран'}; "
          f"все 15 записей покрыты на конфигах, сводки совпадают.")
    return 0


# --- стратегии контекста (оговорка 28) --------------------------------------


def run_strategies(settings: Settings) -> int:
    """Сравнить 4 стратегии бюджета и полный контекст на 10 вопросах."""
    print("День 28 · стратегии контекста: drop / truncate / summary / sliding")
    try:
        payload = rag_strategies.run(settings, progress=print)
    except Exception as error:
        print(f"Прогон не выполнен: {type(error).__name__}: {error}")
        return 1
    RESULTS_DIR.mkdir(exist_ok=True)
    json_path = RESULTS_DIR / f"day28_strategies_{payload['stamp']}.json"
    md_path = json_path.with_suffix(".md")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    md_path.write_text(rag_strategies.build_markdown(payload), encoding="utf-8")
    for name, variant in payload["variants"].items():
        print(f"  {name:9s}: {variant['correct']}/10 верных, "
              f"промпт {variant['mean_prompt']:.0f} ток., "
              f"{variant['mean_latency']:.1f} с")
    print(f"Отчёт: {md_path.relative_to(ROOT)}; время "
          f"{duration(payload['timing'])}.")
    return 0




# --- запуск ------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Режимы Дня 28: прогон, отчёт, индекс, поиск и проверки без модели."""
    parser = argparse.ArgumentParser(description="День 28: локальный RAG на bge-m3.")
    parser.add_argument("--demo", action="store_true", help="демо-режим проверки")
    parser.add_argument("--only",
                        choices=("index", "search", "evidence", "verify", "report",
                                 "strategies"),
                        help="часть работы: index | search | evidence | verify | "
                             "report | strategies")
    parser.add_argument("--no-ablation", action="store_true",
                        help="не запускать абляцию «локальная генерация + облачный retrieval»")
    return parser


def main() -> int:
    """Выполнить выбранную часть; без `--only` — полный прогон."""
    args = build_parser().parse_args()
    if not args.demo:
        print("Скрипт рассчитан на демо-режим: добавьте --demo.")
        return 2
    if args.only == "evidence":
        return run_evidence()
    if args.only == "verify":
        return run_verify()
    if args.only == "index":
        return run_index(load_settings())
    if args.only == "search":
        return run_search(load_settings())
    if args.only == "report":
        return run_report()
    if args.only == "strategies":
        return run_strategies(load_settings())
    return run_demo(load_settings(), with_ablation=not args.no_ablation)


if __name__ == "__main__":
    from run_timer import run_timed
    sys.exit(run_timed(main))
