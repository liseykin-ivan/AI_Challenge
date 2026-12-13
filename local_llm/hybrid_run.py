"""Прогон Дня 30: 20 запросов гибрида, судья через прокси и офлайн-тест.

Модуль не печатает в консоль: строки прогресса отдаёт `progress`, файлы
`results/` пишет скрипт дня. Что делает прогон:

    1) строит `HybridAgent` на выбранной конфигурации Дня 29
       (`qwen2.5:7b-instruct-q8_0`, шаблон `base`, `num_ctx=4096`, реранк 8192,
       `temperature=0`/`seed=42`) и клиент облака через прокси без ключа;
    2) офлайн-тест: агент с недоступным облачным эндпоинтом (подменённый
       `base_url`) — приложение работает local-only и показывает режим,
       в облако уходит 0 байт (§8, п. 6 договора; сеть физически не рвём);
    3) 20 запросов `local_eval/requests_v2.json`: правило роутера, режимы
       `rag`/`plain`/`attachment`, local-first → эскалация в облако, живой
       реранк новых запросов;
    4) судья `glm-5.3-flash` через прокси на каждый ответ (верность);
    5) учёт: доля локальных/облачных, байты в облако и на устройстве,
       приватные поля, оценка «всё в облако» и фактическая стоимость,
       экономия; облачный tok/s — `completion/latency` (§5.2);
    6) снимок VRAM после прогона: `size_vram` против размера файла (offload).

Расхождения фактического маршрута с `expected_route` и проверок кода с судьёй
считаются в `local_llm/hybrid_metrics.py` и попадают в отчёт.
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from llm_client import LLMClient
from rag.report import load_list

from . import models
from .cloud import (
    JUDGE_MODEL,
    cloud_available,
    judge_client,
    proxy_cloud_client,
)
from .hybrid_metrics import (
    JudgeAdapter,
    cloud_usage,
    cost_of,
    hybrid_row,
    judge_row,
    judge_usage,
    offline_row,
    offline_totals,
    totals,
)
from .rag_local import LOCAL_TAU
from .router import (
    LOCAL_MODEL_TAG,
    LOCAL_NUM_CTX,
    RERANK_NUM_CTX,
    HybridAgent,
    Request,
    infer_mode,
)
from .runtime import OllamaClient

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
LOCAL_DIR = ROOT / "memory" / "local"
REQUESTS_PATH = ROOT / "local_eval" / "requests_v2.json"
LOCAL_INDEX = LOCAL_DIR / "index_local.sqlite"
# Свой кэш реранка: запросы Дня 30 не должны попадать в кэш Дня 28/29, иначе
# повторный прогон шёл бы без живого реранка. Удалите файл — реранк снова живой.
RERANK_CACHE = LOCAL_DIR / "rerank_cache_day30.json"

K = 5
RERANK_TOP_N = 15
RERANK_MIN_SCORE = 2
MAX_TOKENS = 1024
SCHEMA_RETRIES = 2
DEAD_PROXY_URL = "http://127.0.0.1:8099"  # недоступный эндпоинт: офлайн-тест
# Офлайн-проба: private, public plain, public rag и public attachment — чтобы
# показать не только отказы, но и полноценные локальные ответы без облака.
OFFLINE_PICK = ("private", "plain", "rag", "attachment")
GB = 1024 ** 3

Progress = Callable[[str], None]

# Примечания «как мерили»: одни и те же в прогоне, в пересборке и в патче JSON.
NOTES = (
    "Набор `local_eval/requests_v2.json` самодостаточен: у запросов с вложением есть текст, у судьи — `expected`/`facts`.",
    "Судья `glm-5.3-flash` идёт через прокси: это измерение агента, а не часть приложения.",
    "Офлайн демонстрируется подменой `base_url` на недоступный порт: сеть физически не отключается (§8, п. 6).",
    "Правило маршрута живёт в `local_llm/router.py` (код), не в промпте; режимы `rag`/`plain`/`attachment` тоже в коде.",
    "Сложный публичный запрос, который влезает в локальное окно, проходит local-first: локальная попытка, затем облако при провале.",
    "Приватный запрос не эскалируется никогда; его вложение обрабатывается локальной нарезкой и bge-m3.",
    "Живой реранк корпуса — `num_ctx=8192`, генерация — 4096; вложения режутся локально и в облако уходят только выбранные фрагменты.",
    "Реранк Дня 30 кэшируется отдельно (`memory/local/rerank_cache_day30.json`), чтобы кэш Дня 28/29 не делал прогон «без реранка».",
    "TTFT локальной генерации сразу после реранка включает перезагрузку раннера; установившийся TTFT — у коротких запросов.",
    "Отказ «не знаю» при пройденном пороге и пустом реранке — корректный отказ для корпусного вопроса; для публичного запроса он может эскалироваться.",
    "Облачный tok/s — `completion_tokens / latency`, у API нет `eval_duration` (§5.2).",
)


def run(settings, *, progress: Progress | None = None) -> dict:
    """Выполнить офлайн-тест и прогон 20 запросов; файлов не пишет."""
    say = progress or (lambda line: None)
    _check_files()
    client = _ollama(settings)
    found = models.find(LOCAL_MODEL_TAG)
    if found is None:
        raise RuntimeError(f"нет записи модели {LOCAL_MODEL_TAG} в реестре.")
    spec = models.with_sizes([found], client.tags())[0]
    requests = _requests()
    proxy_before = cloud_available(settings.proxy_url)
    if not proxy_before:
        raise RuntimeError(
            f"прокси {settings.proxy_url} не отвечает: запустите "
            f"`python -m local_llm.proxy` в отдельном процессе.")

    judge = JudgeAdapter(judge_client(settings))
    started = time.perf_counter()
    say(f"Гибрид: локально `{spec.tag}` (ctx {LOCAL_NUM_CTX}, реранк {RERANK_NUM_CTX}), "
        f"облако `{settings.model}` через прокси, судья `{JUDGE_MODEL}`; "
        f"запросов {len(requests)}.")

    cloud = proxy_cloud_client(settings)
    agent = _agent(client, spec, settings, cloud=cloud)
    rows: list[dict] = []
    judge_seconds = 0.0
    run_started = time.perf_counter()
    try:
        for number, req in enumerate(requests, 1):
            req_started = time.perf_counter()
            answer, trace, error = _ask(agent, req)
            judged, judged_seconds = judge_row(judge, req, answer)
            judge_seconds += judged_seconds
            row = hybrid_row(req, answer, trace, judge_result=judged, error=error)
            rows.append(row)
            marks = [row["route_used"]]
            if row["escalated"]:
                marks.append("эскалация")
            if row["validation"] is not None:
                marks.append("валидация " + ("ок" if row["code_ok"] else "отказ"))
            say(f"[{number}/{len(requests)}] {req.id} {req.privacy:7s} "
                f"{req.complexity:7s} ctx={req.context_tokens:4d}: "
                f"{' + '.join(marks)}, судья {(judged.get('verdict') or '—')}, "
                f"{time.perf_counter() - req_started:.1f} с")
    finally:
        agent.close(unload=False)
    run_seconds = time.perf_counter() - run_started

    # Офлайн-тест после основного прогона: у всех 20 запросов реранк живой,
    # а офлайн-проба (private и public) идёт с недоступным облаком.
    offline_started = time.perf_counter()
    offline_rows = _offline_probe(client, spec, settings, requests)
    offline_seconds = time.perf_counter() - offline_started
    say(f"Офлайн-тест: {len(offline_rows)} запроса, режим "
        f"«{offline_rows[0]['mode']}», в облако "
        f"{sum(row['bytes_sent_cloud'] for row in offline_rows)} байт.")

    vram = _vram(client, spec)
    proxy_after = cloud_available(settings.proxy_url)
    offline = {
        "proxy_url": settings.proxy_url,
        "dead_proxy_url": DEAD_PROXY_URL,
        "proxy_before": proxy_before,
        "proxy_after": proxy_after,
        "restored": bool(proxy_before and proxy_after),
        "rows": offline_rows,
        "totals": offline_totals(offline_rows),
    }
    totals_info = totals(rows)
    cloud_usage_info = cloud_usage(rows)
    judge_usage_info = judge_usage(rows)
    cloud_cost = cost_of(settings.model, cloud_usage_info)
    judge_cost = cost_of(JUDGE_MODEL, judge_usage_info)
    costs = [item for item in (cloud_cost, judge_cost) if item is not None]
    expected = {"local": sum(1 for req in requests if req.expected_route == "local"),
                "cloud": sum(1 for req in requests if req.expected_route == "cloud")}
    rule = {"local": sum(1 for row in rows if row["route"] == "local"),
            "cloud": sum(1 for row in rows if row["route"] == "cloud")}

    return {
        "stamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "runtime": {"ollama_url": settings.ollama_url,
                    "ollama_version": _version(client),
                    "proxy_url": settings.proxy_url},
        "config": {
            "local_model": spec.tag, "local_num_ctx": LOCAL_NUM_CTX,
            "rerank_num_ctx": RERANK_NUM_CTX, "template": "base", "schema": False,
            "temperature": 0.0, "seed": 42, "max_tokens": MAX_TOKENS,
            "schema_retries": SCHEMA_RETRIES, "tau": LOCAL_TAU, "k": K,
            "rerank_top_n": RERANK_TOP_N, "rerank_min_score": RERANK_MIN_SCORE,
            "index": str(LOCAL_INDEX.relative_to(ROOT)),
            "rerank_cache": str(RERANK_CACHE.relative_to(ROOT)),
            "cloud_model": settings.model, "judge_model": JUDGE_MODEL,
            "cloud_via": "прокси (ключ на серверной стороне)",
            "budget": "canon — полный контекст, вложение — 2400/drop, остальные 1200/drop",
            "rule": ("офлайн → private → context_tokens > 3072 → complex → local; "
                     "сложный public в окне — local-first; эскалация public при "
                     "провале схемы/порога/цитат или обычного ответа; режимы "
                     "rag/plain/attachment"),
        },
        "requests": len(requests),
        "expected": expected,
        "rule_routes": rule,
        "rows": rows,
        "totals": totals_info,
        "offline": offline,
        "vram": vram,
        "timing": {"total": time.perf_counter() - started,
                   "offline": offline_seconds, "run": run_seconds,
                   "judge": judge_seconds},
        "usage": {"cloud": cloud_usage_info, "judge": judge_usage_info},
        "cost": {"cloud": cloud_cost, "judge": judge_cost,
                 "total": sum(costs) if costs else None},
        "notes": list(NOTES),
    }


def _check_files() -> None:
    """Понятные ошибки до вызова модели: набор и локальный индекс на месте."""
    for path in (REQUESTS_PATH, LOCAL_INDEX):
        if not path.is_file():
            hint = ("`day28_local_rag.py --demo --only index`" if "index" in path.name
                    else "проверьте набор `local_eval/requests_v2.json`")
            raise FileNotFoundError(
                f"нет файла {path.relative_to(ROOT)}: сначала {hint}.")


def _requests() -> list[Request]:
    """20 запросов набора `requests_v2.json` (самодостаточные, с эталоном)."""
    items = load_list(REQUESTS_PATH, "requests")
    if len(items) != 20:
        raise ValueError(f"в наборе {len(items)} запросов, ожидалось 20")
    return [Request.from_dict(item) for item in items]


def _ollama(settings) -> OllamaClient:
    """Живой Ollama и скачанные bge-m3 и выбранная Q8 (иначе — понятная ошибка)."""
    client = OllamaClient(settings.ollama_url, timeout=900.0)
    if not client.health():
        raise RuntimeError(f"Ollama не отвечает по адресу {settings.ollama_url}.")
    tags = client.tags()
    for spec in (models.find(LOCAL_MODEL_TAG), models.embed_spec()):
        if spec is None or not models.is_installed(spec, tags):
            raise RuntimeError(f"нет модели {spec.tag if spec else LOCAL_MODEL_TAG}: "
                               f"сделайте ollama pull.")
    return client


def _agent(client, spec, settings, *, cloud,
           proxy_url: str | None = None) -> HybridAgent:
    """Гибридный агент выбранной конфигурации с локальным индексом bge-m3."""
    return HybridAgent(
        client, spec, cloud=cloud, proxy_url=proxy_url or settings.proxy_url,
        index_path=LOCAL_INDEX, strategy="fixed", tau=LOCAL_TAU, k=K,
        rerank_top_n=RERANK_TOP_N, rerank_min_score=RERANK_MIN_SCORE,
        rerank_cache=RERANK_CACHE, num_ctx=LOCAL_NUM_CTX,
        rerank_num_ctx=RERANK_NUM_CTX, max_tokens=MAX_TOKENS,
        schema_retries=SCHEMA_RETRIES,
    )


def _ask(agent: HybridAgent, req: Request):
    """Ответ гибрида с перехватом отказа: (answer, trace, error)."""
    try:
        answer = agent.ask(req)
        return answer, dict(agent.last_trace), None
    except Exception as error:
        return None, dict(getattr(agent, "last_trace", {}) or {}), error


def _offline_probe(client, spec, settings, requests: list[Request]) -> list[dict]:
    """Local-only при недоступном облаке: private и public, 0 байт в облако.

    В пробе есть не только отказы: r20 — полноценный локальный ответ с
    подтверждёнными цитатами, он показывает работу приложения без сети.
    """
    dead = LLMClient(f"{DEAD_PROXY_URL}/v1", "proxy", settings.model,
                     timeout=5.0, retries=0)
    agent = _agent(client, spec, settings, cloud=dead, proxy_url=DEAD_PROXY_URL)
    if agent.is_online():
        raise RuntimeError(f"подменённый эндпоинт {DEAD_PROXY_URL} неожиданно отвечает.")
    chosen: list[Request] = []
    for kind in OFFLINE_PICK:
        for req in requests:
            mode = infer_mode(req.privacy, req.scope, req.context, req.mode)
            if kind == "private" and req.privacy == "private":
                chosen.append(req)
                break
            if kind == "plain" and req.privacy == "public" and mode == "plain":
                chosen.append(req)
                break
            if kind == "rag" and req.privacy == "public" and mode == "rag":
                chosen.append(req)
                break
            if kind == "attachment" and req.privacy == "public" and mode == "attachment":
                chosen.append(req)
                break
    unique: list[Request] = []
    for req in chosen:
        if req.id not in {item.id for item in unique}:
            unique.append(req)
    for req in requests:
        if len(unique) >= 4:
            break
        if req.id not in {item.id for item in unique}:
            unique.append(req)
    rows = []
    try:
        for req in unique[:4]:
            answer, trace, error = _ask(agent, req)
            rows.append(offline_row(req, answer, trace, error=error))
    finally:
        agent.close(unload=False)
    return rows


def _vram(client, spec) -> dict:
    """Снимок VRAM после прогона: `size_vram` против размера файла модели."""
    entries = client.ps()
    found = next((item for item in entries
                  if item.get("name") == spec.tag or item.get("model") == spec.tag), None)
    file_bytes = int(spec.file_bytes or 0)
    size_vram = int(found.get("size_vram") or 0) if found else 0
    return {
        "model": spec.tag, "loaded": bool(found),
        "file_gb": file_bytes / GB if file_bytes else None,
        "size_vram_gb": size_vram / GB if size_vram else 0.0,
        "size_total_gb": int(found.get("size") or 0) / GB if found else 0.0,
        "offload_gb": max(0.0, (file_bytes - size_vram) / GB) if found else None,
    }


def _version(client) -> str:
    """Версия сервера Ollama; ошибка версии не должна валить прогон."""
    try:
        return str(client.version() or "")
    except Exception:
        return ""
