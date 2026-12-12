"""Сценарии жизненного цикла Дня 27: реальная модель и контролируемые инжекции.

Модуль ничего не печатает в консоль: прогоняет записи `local_eval/lifecycle.json`
через `LocalApp`, собирает события, метрики и замечания в словари, а печать,
отчёт и файлы — дело скрипта дня.

Реальные сценарии (`slow_load`, `stream`, `concurrent`, `cancel`, `missing_model`)
идут на Ollama. Отказы `oom`, `broken_stream`, `no_done` — контролируемая инжекция
через фейковый клиент: реальный OOM (32B + большой контекст) не провоцируем, это
риск свопа и повреждения данных (§5.2 договора).
"""
from __future__ import annotations

import threading
import time
from dataclasses import replace

from llm_client import LLMError

from . import models, report
from .app import LocalApp
from .schema import LocalReply, ModelSpec

EVENTS = ("queued", "loading", "ready", "token", "done", "error")
REAL_KINDS = ("slow_load", "stream", "concurrent", "cancel", "missing_model")
INJECTED_KINDS = ("oom", "broken_stream", "no_done")
FAILURE_KINDS = ("missing_model", "oom", "broken_stream", "no_done")
SAMPLE = ("Локальная модель отвечает по частям: сначала приходит первый токен, "
          "потом следующие, а в конце — метрики. Приложение показывает текст по "
          "мере генерации, а не ждёт весь ответ целиком. ")
# Сколько токенов просить у настоящей модели: `params.tokens` в наборе — для фейка.
REAL_TOKENS = {"slow_load": 48, "stream": 64, "concurrent": 64, "cancel": 512}
SCENARIO_TIMEOUT_S = 180.0
PS_WAIT_S = 15.0


# --- фейковый движок (инжекция отказов) --------------------------------------

def _chunks(count: int) -> list[str]:
    """Поток из `count` кусков текста; короткие слова с пробелами — как токены."""
    words = SAMPLE.split()
    return [words[index % len(words)] + " " for index in range(count)]


class FakeClient:
    """Фейковый `OllamaClient`: задержки, поток, отмена и инжект отказов."""

    def __init__(self, entry: dict):
        self.entry = entry
        self.kind = entry.get("kind") or ""
        self.params = entry.get("params") or {}
        self.calls = 0
        self.loaded: list[dict] = []
        self.intervals: list[tuple[float, float]] = []
        self.tag = self.params.get("model") or models.BASE_TAG

    def tags(self) -> list[dict]:
        """Нет файла модели — пустой список; иначе тег сценарной модели."""
        if self.kind == "missing_model":
            return []
        return [{"name": self.tag, "model": self.tag, "size": 4_700_000_000}]

    def ps(self) -> list[dict]:
        """Что «загружено» в память по мнению фейка."""
        return list(self.loaded)

    def load(self, model: str, *, keep_alive=None) -> None:
        """Медленная загрузка; для OOM — отказ с текстом Ollama про память."""
        if self.kind == "oom":
            message = self.params.get("message") or "model requires more system memory"
            time.sleep(0.05)
            raise LLMError(f"HTTP 500: модели не хватило памяти. Ответ Ollama: {message}",
                           status=500, detail=message)
        time.sleep(float(self.params.get("load_delay_s") or 0.05))
        if not any(item.get("name") == model for item in self.loaded):
            self.loaded.append({"name": model, "model": model, "size_vram": 4_300_000_000})

    def unload(self, model: str) -> None:
        """Снять модель со списка загруженных."""
        self.loaded = [item for item in self.loaded if item.get("name") != model]

    def chat(self, messages: list[dict], *, model: str, stream: bool = False,
             options: dict | None = None, format=None, keep_alive=None,
             on_token=None, cancel=None, truncate: bool = False,
             on_retry=None) -> LocalReply:
        """Один «ответ»: куски текста с задержкой, обрыв или стрим без done."""
        self.calls += 1
        first = self.calls == 1
        if self.kind == "concurrent":
            count = int(self.params.get("first_tokens" if first else "second_tokens") or 12)
        else:
            count = int(self.params.get("tokens") or 10)
        if self.kind == "broken_stream":
            count = int(self.params.get("tokens_before_error") or 6)
        delay = float(self.params.get("token_delay_s") or 0.01)
        started = time.perf_counter()
        ttft = 0.0
        parts: list[str] = []
        for index, token in enumerate(_chunks(count), start=1):
            if cancel is not None and cancel.is_set():
                # keep_alive=0 — приложение просит выгрузить модель при отмене:
                # фейк снимает её сразу, и ожидание раннера не тянется 15 с.
                if keep_alive == 0:
                    self.unload(model)
                self.intervals.append((started, time.perf_counter()))
                raise LLMError("генерация отменена: клиент ушёл.", retryable=False)
            if not ttft:
                ttft = time.perf_counter() - started
            parts.append(token)
            if on_token:
                on_token(token)
            time.sleep(delay)
            if self.kind == "broken_stream" and index >= count:
                self.intervals.append((started, time.perf_counter()))
                raise LLMError("нет связи с Ollama: обрыв посреди ответа.", retryable=False)
        finish = time.perf_counter()
        self.intervals.append((started, finish))
        text = "".join(parts)
        if self.kind == "no_done":
            return LocalReply(text=text, model=model, usage={}, latency=finish - started,
                              ttft=ttft, load_s=0.0, eval_tps=0.0, prompt_tps=0.0,
                              finish_reason=None, raw={})
        return LocalReply(text=text, model=model,
                          usage={"prompt_tokens": 24, "completion_tokens": count},
                          latency=finish - started, ttft=ttft, load_s=0.0,
                          eval_tps=count / max(finish - started, 1e-6), prompt_tps=0.0,
                          finish_reason="stop", raw={"fake": True})


# --- сбор событий ------------------------------------------------------------

class Recorder:
    """Копит события с временем: по ним считаются очередь, TTFT и отмена."""

    def __init__(self):
        self._entries: list[tuple[float, dict]] = []
        self._lock = threading.Lock()

    def __call__(self, event: dict) -> None:
        with self._lock:
            self._entries.append((time.perf_counter(), dict(event)))

    def snapshot(self) -> list[dict]:
        """Все события по порядку (без времени)."""
        with self._lock:
            return [event for _, event in self._entries]

    def tokens(self, handle_id: int) -> int:
        """Сколько токенов пришло по запросу."""
        return sum(1 for _, event in self._entries
                   if event.get("type") == "token" and event.get("handle") == handle_id)

    def stamp(self, kind: str, handle_id: int | None = None) -> float | None:
        """Время первого события вида `kind` (по запросу, если указан)."""
        with self._lock:
            for moment, event in self._entries:
                if event.get("type") == kind and (
                        handle_id is None or event.get("handle") == handle_id):
                    return moment
        return None

    def last(self, kind: str, handle_id: int | None = None) -> dict:
        """Последнее событие вида `kind`; пустой словарь — если его не было."""
        with self._lock:
            for _, event in reversed(self._entries):
                if event.get("type") == kind and (
                        handle_id is None or event.get("handle") == handle_id):
                    return dict(event)
        return {}


# --- прогон одного сценария --------------------------------------------------

def spec_for(entry: dict, base: ModelSpec) -> ModelSpec:
    """Модель сценария: базовая или несуществующий тег из `params.model`."""
    tag = (entry.get("params") or {}).get("model") or base.tag
    if tag == base.tag:
        return base
    return replace(base, tag=tag, file_bytes=0)


def run_scenario(entry: dict, client, spec: ModelSpec, *, num_ctx: int,
                 source: str) -> dict:
    """Прогнать один сценарий; вернуть результат словарём (без печати)."""
    kind = entry.get("kind") or ""
    params = entry.get("params") or {}
    recorder = Recorder()
    handles: dict = {"first": None, "second": None}
    timing: dict = {"second_submitted": None, "cancel_at": None, "finished_at": None}
    problems: list[str] = []
    app = LocalApp(client, spec, num_ctx=num_ctx,
                   max_tokens=REAL_TOKENS.get(kind, 64),
                   keep_alive=0 if kind == "cancel" else None,
                   on_event=recorder)
    try:
        if kind != "missing_model":
            # Каждый реальный сценарий начинается с незагруженной модели, чтобы
            # событие `loading` было настоящим; missing_model проверяется без загрузки.
            _unload(client, spec.tag)
        first = app.submit(entry.get("prompt") or "Привет", on_event=recorder)
        handles["first"] = first
        deadline = time.perf_counter() + SCENARIO_TIMEOUT_S
        while not first.wait(0.05):
            if time.perf_counter() > deadline:
                problems.append(f"запрос не завершился за {SCENARIO_TIMEOUT_S:.0f} с — "
                                "приложение зависло")
                app.cancel(first)
                break
            if kind == "concurrent" and handles["second"] is None:
                if recorder.tokens(first.id) >= int(params.get("start_after_tokens") or 3):
                    timing["second_submitted"] = time.perf_counter()
                    handles["second"] = app.submit(
                        entry.get("second_prompt") or "Второй запрос", on_event=recorder)
            if kind == "cancel" and timing["cancel_at"] is None:
                if recorder.tokens(first.id) >= int(params.get("cancel_after_tokens") or 5):
                    timing["cancel_at"] = time.perf_counter()
                    app.cancel(first)
        timing["finished_at"] = time.perf_counter()
        second = handles["second"]
        if second is not None and not second.wait(SCENARIO_TIMEOUT_S):
            problems.append("второй запрос не завершился — очередь зависла")
    finally:
        release = _wait_released(client, spec.tag) if kind == "cancel" else None
        app.close(wait=True, unload=False)

    events = recorder.snapshot()
    metrics = _metrics(recorder, events, handles, timing, release)
    problems.extend(_checks(entry, events, handles, recorder, params))
    outcome = handles["first"].state if handles["first"] else "error"
    error = recorder.last("error", handles["first"].id) if handles["first"] else {}
    return {
        "id": entry.get("id") or kind,
        "kind": kind,
        "title": entry.get("title") or "",
        "source": source,
        "prompt": entry.get("prompt") or "",
        "expect": list(entry.get("expect") or []),
        "events": report.events_text(events),
        "outcome": outcome,
        "cancelled": bool(handles["first"] and handles["first"].cancelled),
        "error": (error.get("message") or handles["first"].error
                  if handles["first"] else ""),
        "error_kind": (error.get("kind") or handles["first"].kind
                       if handles["first"] else ""),
        "message": _message(handles["first"], metrics, error),
        "partial": _partial(error),
        "metrics": metrics,
        "problems": problems,
        "ok": not problems,
    }


def _unload(client, tag: str) -> None:
    """Выгрузить модель перед сценарием медленной загрузки; ошибка не критична."""
    try:
        client.unload(tag)
    except LLMError:
        pass


def _wait_released(client, tag: str, timeout: float = PS_WAIT_S) -> float | None:
    """Сколько секунд после отмены раннер ещё занят; None — не освободился."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() <= deadline:
        try:
            loaded = client.ps()
        except LLMError:
            return None
        if not any((item.get("name") or item.get("model")) == tag for item in loaded):
            return timeout - max(deadline - time.perf_counter(), 0.0)
        time.sleep(0.25)
    return None


def _metrics(recorder: Recorder, events: list[dict], handles: dict, timing: dict,
             release: float | None) -> dict:
    """Метрики сценария: загрузка, TTFT, tok/s, очередь, отмена, частичный ответ."""
    first = handles["first"]
    second = handles["second"]
    ready = recorder.last("ready", first.id) if first else {}
    done = recorder.last("done", first.id) if first else {}
    values = dict(done.get("metrics") or {})
    metrics = {
        "load_s": _round(ready.get("load_s")),
        "ttft": _round(values.get("ttft")),
        "eval_tps": _round(values.get("eval_tps"), 1),
        "latency": _round(values.get("latency")),
        "completion_tokens": values.get("completion_tokens"),
        "tokens_streamed": recorder.tokens(first.id) if first else 0,
        "cancel_release_s": None,
        "server_release_s": _round(release, 3),
        "queue_wait_s": None,
        "second_tokens": recorder.tokens(second.id) if second else None,
        "partial_chars": 0,
    }
    if timing.get("cancel_at") is not None and timing.get("finished_at") is not None:
        metrics["cancel_release_s"] = _round(timing["finished_at"] - timing["cancel_at"], 3)
    if second is not None and timing.get("second_submitted") is not None:
        started = recorder.stamp("loading", second.id) or recorder.stamp("ready", second.id)
        if started is not None:
            metrics["queue_wait_s"] = _round(started - timing["second_submitted"])
    error = recorder.last("error", first.id) if first else {}
    partial = _partial(error)
    metrics["partial_chars"] = len(partial.strip())
    return metrics


def _checks(entry: dict, events: list[dict], handles: dict, recorder: Recorder,
            params: dict) -> list[str]:
    """Проверки сценария: ожидаемые события, отказ, отмена, очередь, без зависания."""
    kind = entry.get("kind") or ""
    first = handles["first"]
    second = handles["second"]
    problems: list[str] = []
    for expected in entry.get("expect") or []:
        if expected not in [event.get("type") for event in events]:
            problems.append(f"не было события «{expected}»")
    if kind in FAILURE_KINDS:
        if "error" not in [event.get("type") for event in events]:
            problems.append("отказ не дошёл до пользователя (нет события error)")
        if first and first.state != "error":
            problems.append(f"состояние запроса {first.state}, ожидалось error")
    elif kind == "cancel":
        if not (first and first.cancelled):
            problems.append("запрос не отменился")
        if recorder.tokens(first.id) >= int(params.get("tokens") or 200):
            problems.append("отмена не остановила поток")
    elif kind == "concurrent":
        if second is None:
            problems.append("второй запрос не был отправлен")
        elif second.state != "done":
            problems.append(f"второй запрос завершился состоянием {second.state}")
        first_done = recorder.stamp("done", first.id) if first else None
        second_first = recorder.stamp("token", second.id) if second else None
        if first_done and second_first and second_first < first_done:
            problems.append("два запроса выполнялись одновременно, а не по очереди")
        if not (first and first.state == "done"):
            problems.append(f"первый запрос завершился состоянием "
                            f"{first.state if first else '—'}, ожидалось done")
    elif first and first.state != "done":
        problems.append(f"состояние запроса {first.state}, ожидалось done")
    return problems


def _message(handle, metrics: dict, error: dict) -> str:
    """Что увидел пользователь: ответ, отмена с освобождением или текст отказа."""
    if handle is None:
        return "запрос не создан"
    if error:
        return f"отказ «{error.get('kind')}»: {error.get('message')}"
    if handle.cancelled:
        server = metrics.get("server_release_s")
        release = metrics.get("cancel_release_s")
        tail = (f", раннер освободился за {report.fmt(server, 3)} с"
                if server is not None
                else ", раннер не освободился за отведённое время")
        return (f"отменено через {report.fmt(release, 3)} с после запроса"
                f"{tail}; приложение не зависло")
    return (f"ответ получен: {report.fmt(metrics.get('completion_tokens') or 0)} токенов, "
            f"TTFT {report.fmt(metrics.get('ttft') or 0, 2)} с, "
            f"{report.fmt(metrics.get('eval_tps') or 0, 1)} tok/s")


def _partial(error: dict) -> str:
    """Кусок ответа, успевший прийти до отказа."""
    return (error.get("partial") or "") if error else ""


def _round(value, digits: int = 2) -> float | None:
    """Округлить число для JSON; None остаётся прочерком."""
    return None if value is None else round(float(value), digits)


# --- payload, анализ и выводы ------------------------------------------------

def build_payload(*, scenarios: list[dict], runtime: dict, model: str, num_ctx: int,
                  generated_at: str, injection: str, total_s: float) -> dict:
    """Payload отчёта Дня 27: сценарии, анализ, итог и пометки о методе."""
    payload = {
        "day": 27,
        "generated_at": generated_at,
        "runtime": runtime,
        "model": model,
        "num_ctx": num_ctx,
        "injection": injection,
        "scenarios": scenarios,
        "analysis": {},
        "summary": [],
        "notes": [
            "Реальные сценарии — базовая модель qwen2.5 7B Q4 через Ollama; "
            "`params.tokens` набора для живой модели — лимит `num_predict`, а не точное "
            "число токенов.",
            "`oom`, `broken_stream`, `no_done` — контролируемая инжекция фейковым "
            "клиентом; реальный OOM не провоцировался (32B + большой контекст = риск "
            "свопа, §5.2 договора).",
            "TTFT — время до первого токена стрима без загрузки модели; загрузка "
            "показана отдельной метрикой и событием `ready`.",
            "Отмена идёт с `keep_alive=0`; освобождение раннера проверяется по "
            "`/api/ps`, клиентское время — от вызова `cancel` до события `done`.",
            "Второй запрос встаёт в очередь одного воркера: событие `queued`, затем "
            "`loading`/`ready`/`token`; одновременной генерации нет.",
            "Кусок ответа, успевший прийти до отказа, сохраняется в `error.partial` и "
            "показан в отчёте.",
        ],
        "total_s": round(total_s, 1),
    }
    payload["analysis"] = report.analyse(payload)
    payload["summary"] = report.build_summary(payload)
    return payload
