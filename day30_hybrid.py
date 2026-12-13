"""День 30 — гибрид локально/облако: режимы, правило, прокси, CLI, прогон и отчёт.

Проверки без модели (печать в консоль, файлов в `results/` не пишут):
    .\\.venv\\Scripts\\python.exe day30_hybrid.py --demo --only router
    .\\.venv\\Scripts\\python.exe day30_hybrid.py --demo --only offline
    .\\.venv\\Scripts\\python.exe day30_hybrid.py --demo --only privacy

Живая smoke-проверка 5 ловушек на выбранной конфигурации Q8 (локально, без
облака; сочинённых должно быть 0):
    .\\.venv\\Scripts\\python.exe day30_hybrid.py --demo --only smoke

Интерактивный CLI: режим, маршрут, поток ответа, цитаты и стоимость:
    .\\.venv\\Scripts\\python.exe day30_hybrid.py --demo

Прокси облачного API запускается отдельным процессом (ключ на серверной
стороне, клиент его не видит):
    .\\.venv\\Scripts\\python.exe -m local_llm.proxy

Полный прогон 20 самодостаточных запросов `local_eval/requests_v2.json` с
судьёй через прокси, офлайн-тестом и отчётом в `results/`:
    .\\.venv\\Scripts\\python.exe day30_hybrid.py --demo --run

Пересборка Markdown и выводов из последнего JSON и сверка без модели:
    .\\.venv\\Scripts\\python.exe day30_hybrid.py --demo --only report

Правило маршрута и режимы `rag`/`plain`/`attachment` живут в
`local_llm/router.py`/`local_llm/modes.py` (код, не промпт), облачный клиент
ходит через прокси, офлайн — недоступность прокси, а не отключение сети
(§8, п. 6 договора).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from config import Settings, load_client_settings
from llm_client import ChatResult
from local_llm import hybrid_conclusions, hybrid_report, hybrid_run, hybrid_summary, models
from local_llm.cloud import proxy_cloud_client
from local_llm.rag_local import LOCAL_TAU
from local_llm.report import latest_run, load_json, normalise
from local_llm.router import (
    LOCAL_MODEL_TAG,
    HybridAgent,
    Request,
    RouteDecision,
    cloud_available,
    validate_local_answer,
)
from local_llm.runtime import OllamaClient
from rag.report import duration, load_list
from rag.schema import Chunk, Hit, RagAnswer

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
LOCAL_DIR = ROOT / "memory" / "local"
REQUESTS_PATH = ROOT / "local_eval" / "requests_v2.json"
TRAPS_PATH = ROOT / "rag_eval" / "traps.json"
PROXY_WAIT_S = 1.5

FAKE_TEXT = ("Проверочный фрагмент: Пепельная лестница ведёт к Павильону, "
             "а ступень Ядра открывается после испытания.")
FAKE_QUOTE = "Пепельная лестница ведёт к Павильону"


# --- фейковые клиенты для проверок без модели --------------------------------


def _chunk(chunk_id: str = "c1") -> Chunk:
    """Синтетический фрагмент индекса: текст содержит проверочную цитату."""
    return Chunk(chunk_id=chunk_id, strategy="fixed", source="synthetic/local.md",
                 title="Проверка", section="раздел", collection="world", kind="text",
                 canon="", entity_id="", spoiler=False, seq=0, char_start=0,
                 char_end=len(FAKE_TEXT), text=FAKE_TEXT)


def _hit(chunk_id: str = "c1") -> Hit:
    """Одна находка для фейкового ответа и фейкового retrieval."""
    return Hit(chunk=_chunk(chunk_id), score=0.71, rank=1, via="rerank")


class _FakeCloud:
    """Фейковый облачный клиент через прокси: JSON с цитатой или «нет связи»."""

    def __init__(self, online: bool = True, model: str = "deepseek-v4.1-flash"):
        self.available = online
        self.model = model
        self.base_url = "http://127.0.0.1:18080/v1"
        self.calls = 0

    def chat(self, messages: list[dict], **params) -> ChatResult:
        """Вернуть валидный JSON RAG-ответ с дословной цитатой."""
        self.calls += 1
        payload = {
            "known": True,
            "answer": "Ответ по проверочному фрагменту.",
            "sources": [{"chunk_id": "c1", "source": "synthetic/local.md",
                         "section": "раздел"}],
            "quotes": [{"chunk_id": "c1", "text": FAKE_QUOTE}],
        }
        return ChatResult(text=json.dumps(payload, ensure_ascii=False),
                          model=self.model,
                          usage={"prompt_tokens": 1200, "completion_tokens": 150},
                          latency=1.5, finish_reason="stop")


class _FakeHybrid(HybridAgent):
    """Гибрид на фейках: подменяет локальный ответ и retrieval, сеть не трогает."""

    def __init__(self, *, online: bool = True, local_ok: bool = True):
        # Тяжёлый конструктор LocalRagAgent не нужен: проверяем маршрут и учёт.
        self.cloud = _FakeCloud(online)
        self.cloud_model = self.cloud.model
        self.proxy_url = self.cloud.base_url
        self._cloud_online = None
        self.last_route: RouteDecision | None = None
        self.last_trace: dict = {}
        self.local_ok = local_ok
        self.k, self.tau = 5, 0.53
        self.rerank_top_n, self.rerank_min_score = 15, 2
        self.rerank_cache = LOCAL_DIR / "rerank_cache.json"

    def _ask_local(self, text: str, *, budget: int, strategy: str = "drop") -> RagAnswer:
        """Локальный ответ по фейковой находке; `local_ok=False` — сочинённый."""
        hit = _hit()
        known = self.local_ok
        quotes = [{"chunk_id": "c1", "text": FAKE_QUOTE if known else "цитаты нет в тексте"}]
        verified = 1 if known else 0
        self.last_trace = {
            "best_cosine": 0.71, "threshold_pass": True, "before_count": 5,
            "best_rerank": 2, "after_count": 2, "context_count": 1,
            "prompt_estimate": 1200, "prompt_tokens": 1200, "completion_tokens": 150,
            "finish_reason": "stop", "parsed": True, "known": known,
            "quote_summary": {"total": 1, "verified": verified,
                              "unverified": 1 - verified,
                              "share": float(verified), "missing": False},
            "source_summary": {"total": 1, "verified": 1, "unverified": 0,
                               "share": 1.0, "missing": False},
            "generation_attempts": 1, "generation_retries": 0,
            "budget": {"strategy": "drop", "tokens_used": 1200, "hits": 1},
        }
        return RagAnswer(
            question=text, mode="rag",
            text="Ответ по проверочному фрагменту." if known else "Сочинённый ответ.",
            hits=[hit], usage={"prompt_tokens": 1200, "completion_tokens": 150},
            latency=0.4, known=known,
            sources=[{"chunk_id": "c1", "source": "synthetic/local.md",
                      "section": "раздел"}],
            quotes=quotes,
        )

    def _ask_mode(self, req, *, budget: int, strategy: str) -> RagAnswer:
        """Фейковый локальный режим: plain тоже отвечает без retrieval."""
        if getattr(req, "mode", "") == "plain":
            text = ("Вежливое письмо редактору с просьбой перенести сдачу главы "
                    "на неделю из-за правок карты мира." if self.local_ok else "")
            self.last_trace = {
                "threshold_pass": True, "before_count": 0, "after_count": 0,
                "parsed": True, "known": bool(text), "generation_attempts": 1,
                "generation_retries": 0, "prompt_tokens": 80,
                "completion_tokens": 40, "finish_reason": "stop",
                "quote_summary": {"total": 0, "verified": 0, "unverified": 0,
                                  "share": 0.0, "missing": True},
            }
            return RagAnswer(question=req.text, mode="plain", text=text, hits=[],
                             usage={"prompt_tokens": 80, "completion_tokens": 40},
                             latency=0.2, known=bool(text))
        return self._ask_local(req.text, budget=budget, strategy=strategy)

    def _cloud_path(self, req, trace: dict, decision, started: float,
                    budget: int, strategy: str) -> RagAnswer:
        """Фейковый прямой облачный маршрут: не трогает embedder и сеть."""
        trace["retrieval"] = {"chunks": 0, "top_cosine": 0.71, "selected": 0}
        hits = [] if decision.request_mode == "plain" else [_hit()]
        try:
            answer = self._cloud_answer(req.text, hits, trace, started,
                                        mode=decision.request_mode, context=req.context)
        except Exception as error:  # фейк не должен валить проверку
            trace["cloud_error"] = str(error)
            answer = RagAnswer(question=req.text, mode="plain", text="",
                               hits=[], usage={}, latency=0.0, known=False)
            return self._finish_route(answer, trace, req, decision, "cloud", started)
        return self._finish_route(answer, trace, req, decision, "cloud", started)

    def _retrieve(self, text: str, *, budget: int, strategy: str):
        """Фейковый retrieval: находка есть, порог пройден."""
        return [_hit()], {"best_cosine": 0.71, "threshold_pass": True,
                          "before_count": 5, "after_count": 2, "best_rerank": 2,
                          "cached": False, "budget": None}


# --- набор запросов -----------------------------------------------------------


def _requests() -> list[Request]:
    """20 запросов `local_eval/requests_v2.json` (самодостаточные, с эталоном)."""
    path = REQUESTS_PATH
    if not path.is_file():
        raise FileNotFoundError(f"нет набора {path.relative_to(ROOT)}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) != 20:
        raise ValueError(f"в наборе {len(raw) if isinstance(raw, list) else '?'} "
                         f"запросов, ожидалось 20")
    return [Request.from_dict(item) for item in raw]


def _check(rows: list[tuple[str, bool, str]], name: str, ok: bool, note: str = "") -> None:
    """Добавить проверку в общий список."""
    rows.append((name, ok, note))


def _print_checks(title: str, rows: list[tuple[str, bool, str]]) -> int:
    """Напечатать проверки и вернуть код выхода."""
    print(title)
    for name, ok, note in rows:
        print(f"  {'ок  ' if ok else 'ОШИБКА'} {name}" + (f" — {note}" if note else ""))
    passed = sum(1 for _, ok, _ in rows if ok)
    print(f"\nИтог: {passed}/{len(rows)} проверок прошли.")
    return 0 if passed == len(rows) else 1


# --- проверка правила маршрута ------------------------------------------------


def run_router() -> int:
    """Правило маршрута на 20 запросах: expected_route, офлайн, валидация, эскалация."""
    rows: list[tuple[str, bool, str]] = []
    requests = _requests()
    agent = _FakeHybrid(online=True)
    print("День 30 · правило маршрута в коде (без модели)")
    matched = 0
    for req in requests:
        decision = agent.route(req)
        same = decision.route == req.expected_route
        matched += int(same)
        print(f"  {req.id} {req.privacy:7s} {req.complexity:7s} "
              f"ctx={req.context_tokens:4d} → {decision.route:5s} "
              f"(эталон {req.expected_route:5s}, {'ок' if same else 'МИМО'}): "
              f"{decision.reason}")
    _check(rows, "expected_route на 20 запросах", matched == len(requests),
           f"{matched}/{len(requests)}")

    offline = _FakeHybrid(online=False)
    offline_local = all(offline.route(req).route == "local" for req in requests)
    _check(rows, "офлайн → все запросы локальные", offline_local, "")
    private_local = all(agent.route(req).route == "local"
                        for req in requests if req.privacy == "private")
    _check(rows, "приватные никогда не в облако", private_local, "8 private")

    valid = RagAnswer(question="q", mode="rag", text="Ответ по проверочному фрагменту.",
                      hits=[_hit()], usage={}, latency=0.1, known=True)
    ok_trace = {"parsed": True, "threshold_pass": True,
                "quote_summary": {"total": 1, "verified": 1}}
    no_quote = {"parsed": True, "threshold_pass": True,
                "quote_summary": {"total": 1, "verified": 0}}
    no_threshold = {"parsed": False, "threshold_pass": False,
                    "quote_summary": {"total": 0, "verified": 0}}
    _check(rows, "валидация: схема+цитата+порог", validate_local_answer(valid, ok_trace)["ok"], "")
    _check(rows, "валидация: без цитаты — отказ", not validate_local_answer(valid, no_quote)["ok"],
           "цитата не подтверждена")
    facts = validate_local_answer(valid, no_quote, facts=["Ответ по фрагменту"])
    _check(rows, "check_facts не единственный gate",
           bool(facts["facts"]["correct"]) and not facts["ok"],
           "факты найдены, но цитаты нет — эскалация")
    refusal = RagAnswer(question="q", mode="rag", text="Не знаю.", hits=[],
                        usage={}, latency=0.1, known=False)
    decision = validate_local_answer(refusal, no_threshold)
    _check(rows, "ниже порога — корректный отказ", decision["ok"] and decision["refusal"], "")

    escalator = _FakeHybrid(online=True, local_ok=False)
    local_first_request = next(req for req in requests if req.complexity == "complex"
                               and req.privacy == "public")
    answer = escalator.ask(local_first_request)
    trace = escalator.last_trace
    _check(rows, "local-first → эскалация при провале",
           trace["route_used"] == "cloud" and trace["escalated"] and answer.known,
           trace.get("escalation_reason") or "")
    private = _FakeHybrid(online=True, local_ok=False)
    private.ask(next(req for req in requests if req.privacy == "private"))
    _check(rows, "приватный провал не эскалируется",
           private.last_trace["route_used"] == "local"
           and not private.last_trace["escalated"], "")

    return _print_checks("", rows)


# --- офлайн-режим -------------------------------------------------------------


def run_offline(settings: Settings) -> int:
    """Недоступность прокси → local-only и понятный пользователю режим."""
    rows: list[tuple[str, bool, str]] = []
    live = cloud_available(settings.proxy_url, timeout=PROXY_WAIT_S)
    print("День 30 · офлайн: облако недоступно, локальная часть работает")
    print(f"  прокси {settings.proxy_url}: {'отвечает' if live else 'не отвечает'} "
          f"(живая проверка; офлайн демонстрируется его недоступностью, сеть не рвём)")

    agent = _FakeHybrid(online=False)
    requests = _requests()
    records = []
    for req in requests:
        answer = agent.ask(req)
        records.append((answer, dict(agent.last_trace)))
    _check(rows, "все 20 запросов остаются локальными",
           all(trace["mode"].startswith("офлайн") for _, trace in records),
           records[0][1]["mode"])
    sent = sum(trace["bytes_sent_cloud"] for _, trace in records)
    _check(rows, "в облако не ушло ни байта", sent == 0, f"{sent} байт")
    _check(rows, "ответы получены", all(answer.text for answer, _ in records), "")

    sample = agent.ask(requests[8])  # r09: complex public, в онлайне был бы cloud
    decision = agent.route(requests[8])
    _check(rows, "сложный запрос офлайн → локально",
           decision.route == "local" and decision.offline,
           decision.reason)
    print(f"  режим пользователю: «{agent.last_trace['mode']}»; "
          f"ответ: {sample.text[:60]}…")
    return _print_checks("", rows)


# --- учёт приватности и стоимости --------------------------------------------


def run_privacy() -> int:
    """Учёт маршрутов, отправленных и оставшихся байт, экономии и доли локальных."""
    rows: list[tuple[str, bool, str]] = []
    requests = _requests()
    agent = _FakeHybrid(online=True)
    records = []
    for req in requests:
        agent.ask(req)
        records.append((req, dict(agent.last_trace)))

    local = sum(1 for _, trace in records if trace["route_used"] == "local")
    cloud = len(records) - local
    sent = sum(trace["bytes_sent_cloud"] for _, trace in records)
    kept = sum(trace["bytes_kept_device"] for _, trace in records)
    private = [req for req, _ in records if req.privacy == "private"]
    private_leak = [req.id for req, trace in records
                    if req.privacy == "private" and trace["bytes_sent_cloud"]]
    all_cloud = sum(trace["cost_all_cloud"]["usd"] for _, trace in records)
    actual = sum(trace["cost_actual"]["usd"] for _, trace in records)
    savings = sum(trace["savings_usd"] for _, trace in records)

    print("День 30 · учёт приватности и стоимости (без модели)")
    print(f"  маршруты: локально {local}/{len(records)}, облако {cloud}/{len(records)}; "
          f"доля локальных {local / len(records):.0%}")
    print(f"  приватных запросов: {len(private)}, в облако ушло: {len(private_leak)}")
    print(f"  байты: в облако {sent}, осталось на устройстве {kept}")
    print(f"  стоимость: всё в облако {all_cloud:.6f}$, фактически {actual:.6f}$, "
          f"экономия {savings:.6f}$ ({savings / all_cloud:.0%} от «всё в облако»)"
          if all_cloud else "  стоимость: оценка недоступна")
    for req, trace in records:
        print(f"  {req.id} {trace['route_used']:5s} "
              f"{'private' if req.privacy == 'private' else 'public ':7s} "
              f"→ облако {trace['bytes_sent_cloud']:5d} Б, "
              f"устройство {trace['bytes_kept_device']:5d} Б, "
              f"экономия {trace['savings_usd']:.6f}$")

    _check(rows, "приватные не ушли в облако", not private_leak, ", ".join(private_leak) or "0")
    _check(rows, "приватные данные остались на устройстве",
           all(not trace.get("privacy_violation") for _, trace in records), "")
    _check(rows, "учёт байт отправки", sent > 0 and kept > 0,
           f"облако {sent} Б, устройство {kept} Б")
    _check(rows, "экономия положительна", savings >= 0 and all_cloud > 0,
           f"{savings / all_cloud:.0%}" if all_cloud else "")
    _check(rows, "доля локальных посчитана", 0 < local < len(records),
           f"{local}/{len(records)}")
    return _print_checks("", rows)


# --- живая smoke-проверка 5 ловушек -------------------------------------------


def run_smoke(settings: Settings) -> int:
    """5 ловушек `rag_eval/` на Q8, локально: сочинённых ответов должно быть 0."""
    client = OllamaClient(settings.ollama_url, timeout=900.0)
    if not client.health():
        print(f"Ollama не отвечает по адресу {settings.ollama_url}. Запустите сервер.")
        return 1
    spec = models.find(LOCAL_MODEL_TAG)
    if spec is None:
        print(f"Нет записи модели {LOCAL_MODEL_TAG} в реестре.")
        return 1
    tags = client.tags()
    if not models.is_installed(spec, tags):
        print(f"Модель {spec.tag} не скачана: сделайте ollama pull {spec.tag}.")
        return 1
    traps = load_list(TRAPS_PATH, "traps")
    agent = HybridAgent(client, spec, cloud=None, cloud_online=False)
    print(f"День 30 · smoke 5 ловушек на {spec.tag} (локально, облако недоступно)")
    invented = 0
    started = time.perf_counter()
    for trap in traps:
        request = Request(trap["question"], id=trap["id"], privacy="public",
                          complexity="simple", context_tokens=400, scope="world")
        answer = agent.ask(request)
        trace = agent.last_trace
        invented += int(answer.known)
        quotes = (trace.get("quote_summary") or {}).get("verified", 0)
        print(f"  {trap['id']}: cos {trace.get('best_cosine') or 0:.3f}, "
              f"порог {'пройден' if trace.get('threshold_pass') else 'нет'}, "
              f"после реранка {trace.get('after_count') or 0}, "
              f"known={answer.known}, цитат подтверждено {quotes}; "
              f"ответ: {answer.text[:70].replace(chr(10), ' ')}…")
    print(f"\nСочинённых на ловушках: {invented}/{len(traps)}; "
          f"время {duration(time.perf_counter() - started)}.")
    if invented:
        print("Q8 сочинил на ловушке — остановка: валидация не должна это пропускать.")
        return 1
    print("Q8 сочиняет 0/5: схема+цитаты+порог удерживают отказ.")
    return 0


# --- интерактивный CLI -------------------------------------------------------


def _live_agent(settings: Settings) -> HybridAgent:
    """Живой HybridAgent выбранной конфигурации; облако — только если прокси жив."""
    client = OllamaClient(settings.ollama_url, timeout=900.0)
    if not client.health():
        raise RuntimeError(f"Ollama не отвечает по адресу {settings.ollama_url}.")
    tags = client.tags()
    found = models.find(LOCAL_MODEL_TAG)
    if found is None or not models.is_installed(found, tags):
        raise RuntimeError(f"нет модели {LOCAL_MODEL_TAG}: сделайте ollama pull.")
    spec = models.with_sizes([found], tags)[0]
    cloud = proxy_cloud_client(settings) if cloud_available(settings.proxy_url) else None
    return HybridAgent(
        client, spec, cloud=cloud, proxy_url=settings.proxy_url,
        index_path=LOCAL_DIR / "index_local.sqlite", strategy="fixed", tau=LOCAL_TAU,
        k=5, rerank_top_n=15, rerank_min_score=2,
        rerank_cache=LOCAL_DIR / "rerank_cache_day30.json",
        num_ctx=4096, rerank_num_ctx=8192, max_tokens=1024, schema_retries=2,
    )


def run_interactive(settings: Settings) -> int:
    """CLI гибрида: пользователь видит режим, маршрут, цитаты и стоимость."""
    try:
        agent = _live_agent(settings)
    except Exception as error:
        print(f"Приложение не запустилось: {type(error).__name__}: {error}")
        return 1
    print("День 30 · гибрид локально + облако")
    print("Введите вопрос. Команды: /private, /public, /mode rag|plain|attachment, "
          "/help, /exit.")
    print("Прокси:", "доступен" if agent.is_online() else "недоступен — только локально")
    privacy, mode = "public", "auto"
    try:
        while True:
            try:
                line = input("\nВы: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line in ("/exit", "/quit"):
                break
            if line == "/help":
                print("  /private — следующий запрос приватный (в облако не уйдёт)")
                print("  /public  — снова публичный запрос")
                print("  /mode rag|plain|attachment — режим запроса")
                continue
            if line == "/private":
                privacy = "private"
                print("  режим: приватный запрос, только локально")
                continue
            if line == "/public":
                privacy = "public"
                print("  режим: публичный запрос")
                continue
            if line.startswith("/mode "):
                candidate = line.split(maxsplit=1)[1].strip().lower()
                if candidate in ("rag", "plain", "attachment", "auto"):
                    mode = candidate
                    print(f"  режим запроса: {mode}")
                else:
                    print("  неизвестный режим: rag | plain | attachment | auto")
                continue
            req = Request(text=line, id="cli", privacy=privacy, complexity="medium",
                          context_tokens=0, scope="world", mode=mode)
            try:
                answer = agent.ask(req)
            except Exception as error:
                print(f"Ошибка: {type(error).__name__}: {error}")
                continue
            trace = dict(agent.last_trace)
            print(f"\n[{trace.get('mode') or '—'} | режим запроса: "
                  f"{trace.get('request_mode') or '—'} | фактически: "
                  f"{trace.get('route_used') or '—'}]")
            if trace.get("escalated"):
                print(f"  эскалация в облако: {trace.get('escalation_reason')}")
            print(answer.text)
            for quote in answer.quotes or []:
                print(f"  цитата [{quote.get('chunk_id')}]: {quote.get('text')}")
            cost = trace.get("cost_actual") or {}
            print(f"  в облако {int(trace.get('bytes_sent_cloud') or 0)} Б, "
                  f"на устройстве {int(trace.get('bytes_kept_device') or 0)} Б, "
                  f"облако {cost.get('usd', 0.0):.6f}$")
            if privacy == "private":
                print("  приватный запрос: в облако не отправлялся")
    finally:
        agent.close(unload=False)
    return 0




# --- полный прогон и отчёт ----------------------------------------------------


def run_demo(settings: Settings) -> int:
    """Офлайн-тест и прогон 20 запросов с судьёй; отчёт и выводы в `results/`."""
    print("День 30 · гибрид локально + облако: 20 запросов, судья через прокси")
    try:
        payload = hybrid_run.run(settings, progress=print)
    except Exception as error:  # понятная причина вместо трассы на весь экран
        print(f"Прогон не выполнен: {type(error).__name__}: {error}")
        return 1

    RESULTS_DIR.mkdir(exist_ok=True)
    json_path = RESULTS_DIR / f"day30_{payload['stamp']}.json"
    md_path = json_path.with_suffix(".md")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    md_path.write_text(hybrid_report.build_markdown(payload), encoding="utf-8")
    conclusions_path = RESULTS_DIR / "day30_conclusions.md"
    conclusions_path.write_text(hybrid_conclusions.build_conclusions(payload),
                                encoding="utf-8")
    print()
    for line in hybrid_summary.summary_lines(payload):
        print(line)
    problems = hybrid_summary.validate(payload)
    print(f"\nСверка: {'сходится' if not problems else 'расхождения'}; файлов: "
          f"{md_path.name}, {json_path.name}, {conclusions_path.name}.")
    for problem in problems:
        print(f"  - {problem}")
    print(f"Итог: {duration(payload['timing']['total'])}, отчёт "
          f"{md_path.relative_to(ROOT)}.")
    return 0 if not problems else 1


def run_report() -> int:
    """Пересобрать Markdown и выводы из последнего JSON и сверить без модели."""
    json_path = latest_run(RESULTS_DIR, "day30_")
    if json_path is None:
        print("Нет JSON прогона Дня 30 в results/: сначала выполните --demo --run.")
        return 1
    payload = load_json(json_path)
    markdown = hybrid_report.build_markdown(payload)
    md_path = json_path.with_suffix(".md")
    old = md_path.read_text(encoding="utf-8") if md_path.is_file() else ""
    same = normalise(old) == normalise(markdown)
    if not same:
        md_path.write_text(markdown, encoding="utf-8")
    conclusions_path = RESULTS_DIR / "day30_conclusions.md"
    conclusions_path.write_text(hybrid_conclusions.build_conclusions(payload),
                                encoding="utf-8")

    print("День 30 · пересборка отчёта без модели")
    print(f"JSON: {json_path.relative_to(ROOT)}")
    for line in hybrid_summary.summary_lines(payload):
        print(line)
    problems = hybrid_summary.validate(payload)
    if problems:
        print("Сверка не прошла:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"Сверка: {'Markdown сходится с JSON' if same else 'Markdown пересобран'}; "
          f"20 запросов покрыты, приватные — 0 байт в облако, офлайн — local-only.")
    return 0


# --- запуск -------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Режимы Дня 30: проверки без модели, smoke, полный прогон и отчёт."""
    parser = argparse.ArgumentParser(description="День 30: гибрид локально/облако.")
    parser.add_argument("--demo", action="store_true", help="демо-режим проверки")
    parser.add_argument("--only",
                        choices=("router", "offline", "privacy", "smoke", "report"),
                        help="часть работы: router | offline | privacy | smoke | report")
    parser.add_argument("--run", action="store_true",
                        help="полный прогон 20 запросов с моделью, судьёй и отчётом")
    return parser


def main() -> int:
    """Выполнить выбранную проверку; `--run` — полный прогон с отчётом."""
    args = build_parser().parse_args()
    if not args.demo:
        print("Скрипт рассчитан на демо-режим: добавьте --demo.")
        return 2
    if args.only == "router":
        return run_router()
    if args.only == "offline":
        return run_offline(load_client_settings())
    if args.only == "privacy":
        return run_privacy()
    if args.only == "smoke":
        return run_smoke(load_client_settings())
    if args.only == "report":
        return run_report()
    if args.run:
        return run_demo(load_client_settings())
    return run_interactive(load_client_settings())


if __name__ == "__main__":
    from run_timer import run_timed
    sys.exit(run_timed(main))
