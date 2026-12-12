"""Приложение поверх локальной модели: загрузка, очередь, стриминг, отмена, отказы.

`LocalEngine` — фасад рантайма: обёртка `OllamaClient` и `ModelSpec`, загрузка и
выгрузка модели, состояние `loading`/`ready`/`generating`/`error`. `LocalApp`
добавляет пользовательский слой: `submit` ставит запрос в очередь с одним воркером
(одна GPU), ответ идёт потоком через `on_event`, `cancel` обрывает стрим.

Ядро не печатает в консоль и не зависит от транспорта: события — словари
`{"type": ...}` для любого фронтенда (CLI, Telegram, веб). Типы событий:
`queued` (место в очереди), `loading`, `ready` (время загрузки), `token`,
`done` (в том числе отмена), `error` (`kind`, `message`, `partial`).
Политика второго запроса — **очередь**: один GPU, запросы идут по одному в
порядке прихода, второй ждёт и видит своё место (решение окна 27.1).

Отказы: нет файла модели, не хватило памяти (OOM), обрыв посреди ответа и стрим,
закрывшийся без `done` (нулевые метрики, `finish_reason=None`). Во всех случаях
`done` не придёт — придёт `error` с понятным текстом, приложение не висит молча.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from llm_client import LLMError

from . import models
from .schema import LocalReply, ModelSpec

STATE_LOADING = "loading"
STATE_READY = "ready"
STATE_GENERATING = "generating"
STATE_ERROR = "error"
DEFAULT_MAX_TOKENS = 512


class LocalAppError(Exception):
    """Отказ приложения: понятный пользователю текст и машинный `kind`."""

    def __init__(self, message: str, *, kind: str = "app"):
        super().__init__(message)
        self.kind = kind


@dataclass
class Handle:
    """Запрос в очереди или в работе: отмена, события и переопределения на запрос.

    `messages` заменяет «system + текст»; `format`/`num_ctx`/`options`/`max_tokens`
    уходят в `OllamaClient.chat`; `retries` считает повторы стрима (окно 28.1).
    """

    id: int
    text: str
    cancel: threading.Event = field(default_factory=threading.Event)
    state: str = "queued"  # queued | loading | generating | done | cancelled | error
    answer: str = ""  # накопленный текст ответа (нужен и при обрыве)
    reply: LocalReply | None = None
    error: str = ""
    kind: str = ""
    cancelled: bool = False
    messages: list[dict] | None = None  # готовые сообщения вместо system + text
    format: dict | str | None = None  # json-schema или "json" для этого запроса
    num_ctx: int | None = None  # per-request num_ctx
    options: dict = field(default_factory=dict)  # per-request options Ollama
    max_tokens: int | None = None  # per-request num_predict
    retries: int = 0  # сколько раз стрим повторялся после обрыва
    retry_notes: list[str] = field(default_factory=list)  # причины повторов
    created_at: float = field(default_factory=time.perf_counter)
    started_at: float | None = None
    finished_at: float | None = None
    on_event: Callable[[dict], None] | None = field(default=None, repr=False)
    _finished: threading.Event = field(default_factory=threading.Event, repr=False)

    def wait(self, timeout: float | None = None) -> bool:
        """Ждёт завершения (в том числе отмены или отказа); True — завершился."""
        return self._finished.wait(timeout)

    @property
    def elapsed(self) -> float:
        """Сколько секунд прошло с приёма запроса (или весь путь до финиша)."""
        end = self.finished_at or time.perf_counter()
        return end - self.created_at


class LocalEngine:
    """Рантайм-фасад: загрузка/выгрузка модели и её состояние."""

    def __init__(self, client, spec: ModelSpec, *, num_ctx: int | None = None,
                 options: dict | None = None, system: str | None = None,
                 keep_alive: str | int | None = None,
                 format: dict | str | None = None,
                 on_event: Callable[[dict], None] | None = None):
        self.client = client
        self.spec = spec
        self.options = dict(options or {})
        if num_ctx:
            self.options["num_ctx"] = int(num_ctx)
        self.system = system
        self.keep_alive = keep_alive
        self.format = format  # json-schema или "json": формат ответа по умолчанию
        self._on_event = on_event
        self._state = STATE_READY
        self._loaded = False
        self._load_s = 0.0

    @property
    def state(self) -> str:
        """Состояние рантайма: loading | ready | generating | error."""
        return self._state

    @property
    def load_s(self) -> float:
        """Длительность последней загрузки модели, секунды."""
        return self._load_s

    def load(self) -> None:
        """Загружает модель с индикатором: события `loading` и `ready`.

        Модель, уже загруженная в Ollama, повторно не грузится. Если файла нет или
        не хватило памяти — `LocalAppError` с понятным текстом, состояние `error`.
        """
        if self._state == STATE_LOADING:
            raise LocalAppError("модель уже загружается.", kind="busy")
        if self._state == STATE_GENERATING:
            raise LocalAppError("нельзя перезагрузить модель во время генерации.", kind="busy")
        if self._in_ps():
            self._loaded = True
            self._load_s = 0.0
            self._state = STATE_READY
            self._emit({"type": "ready", "model": self.spec.tag, "load_s": 0.0,
                        "message": "модель уже загружена."})
            return
        self._state = STATE_LOADING
        self._emit({"type": "loading", "model": self.spec.tag,
                    "message": f"загружаю {self.spec.tag} в память…"})
        if not self._installed():
            message = (f"модель «{self.spec.tag}» не найдена: сделайте "
                       f"ollama pull {self.spec.tag}.")
            self._state = STATE_ERROR
            raise LocalAppError(message, kind="missing_model")

        started = time.perf_counter()
        try:
            self.client.load(self.spec.tag, keep_alive=self.keep_alive)
        except LLMError as error:
            self._loaded = False
            self._state = STATE_ERROR
            raise LocalAppError(str(error), kind=error_kind(error)) from error
        self._load_s = time.perf_counter() - started
        self._loaded = True
        self._state = STATE_READY
        self._emit({"type": "ready", "model": self.spec.tag,
                    "load_s": round(self._load_s, 2),
                    "message": f"модель готова за {self._load_s:.1f} с."})

    def unload(self) -> None:
        """Выгружает модель (`keep_alive=0`); во время генерации — отказ."""
        if self._state == STATE_GENERATING:
            raise LocalAppError("нельзя выгрузить модель во время генерации.", kind="busy")
        try:
            self.client.unload(self.spec.tag)
        except LLMError as error:
            self._state = STATE_ERROR
            self._emit({"type": "error", "kind": error_kind(error), "message": str(error)})
            raise LocalAppError(str(error), kind=error_kind(error)) from error
        self._loaded = False
        self._load_s = 0.0
        self._state = STATE_READY
        self._emit({"type": "ready", "model": self.spec.tag, "load_s": 0.0,
                    "message": "модель выгружена из памяти."})

    def _installed(self) -> bool:
        """Есть ли файл модели в `/api/tags`."""
        try:
            return models.is_installed(self.spec, self.client.tags())
        except LLMError as error:
            raise LocalAppError(f"не удалось получить список моделей: {error}",
                                kind="network") from error

    def _in_ps(self) -> bool:
        """Загружена ли модель прямо сейчас (по `/api/ps`)."""
        try:
            loaded = self.client.ps()
        except LLMError:
            return False
        return any((item.get("name") or item.get("model")) == self.spec.tag for item in loaded)

    def _emit(self, event: dict) -> None:
        """Отдать событие фронтенду; `handle` — если событие относится к запросу."""
        event = dict(event)
        event.setdefault("state", self._state)
        current = getattr(self, "_current", None)
        if current is not None:
            event.setdefault("handle", current.id)
        callback = self._on_event
        if callback:
            callback(event)


class LocalApp(LocalEngine):
    """Приложение: очередь с одним воркером, стриминг, отмена, состояния."""

    def __init__(self, client, spec: ModelSpec, *, num_ctx: int | None = None,
                 options: dict | None = None, system: str | None = None,
                 keep_alive: str | int | None = None, max_tokens: int = DEFAULT_MAX_TOKENS,
                 format: dict | str | None = None,
                 on_event: Callable[[dict], None] | None = None):
        super().__init__(client, spec, num_ctx=num_ctx, options=options, system=system,
                         keep_alive=keep_alive, format=format, on_event=on_event)
        self.max_tokens = max_tokens
        self._queue: queue.Queue[Handle | None] = queue.Queue()
        self._lock = threading.Lock()
        self._next_id = 0
        self._current: Handle | None = None
        self._closed = False
        self._worker = threading.Thread(target=self._worker_loop, name="local-app", daemon=True)
        self._worker.start()

    def submit(self, text: str, *, on_event: Callable[[dict], None] | None = None,
               messages: list[dict] | None = None, format: dict | str | None = None,
               num_ctx: int | None = None, options: dict | None = None,
               max_tokens: int | None = None) -> Handle:
        """Принять запрос и вернуть `Handle`; ответ пойдёт событиями `on_event`.

        `messages` — готовые сообщения (например, RAG с фрагментами); если не
        переданы, собираются из `system` и текста. `format`, `num_ctx`,
        `options`, `max_tokens` действуют только на этот запрос (окно 28.1).
        """
        text = (text or "").strip()
        if not text:
            raise LocalAppError("пустой запрос: напишите вопрос модели.", kind="input")
        with self._lock:
            if self._closed:
                raise LocalAppError("приложение закрыто.", kind="closed")
            self._next_id += 1
            handle = Handle(id=self._next_id, text=text, on_event=on_event,
                            messages=[dict(item) for item in messages] if messages else None,
                            format=format, num_ctx=num_ctx,
                            options=dict(options or {}), max_tokens=max_tokens)
            self._queue.put(handle)
            position = self._queue.qsize()
        self._emit_handle(handle, {"type": "queued", "position": position,
                                   "message": f"запрос {handle.id} в очереди, место {position}."})
        return handle

    def cancel(self, handle: Handle) -> None:
        """Остановить запрос: в очереди — пропустить, в генерации — оборвать стрим."""
        if handle.finished_at is not None:
            return
        handle.cancel.set()
        handle.cancelled = True

    def close(self, *, wait: bool = True, unload: bool = True) -> None:
        """Остановить воркер и (по умолчанию) выгрузить модель."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(None)
        if wait and self._worker.is_alive():
            self._worker.join(timeout=10.0)
        if unload:
            try:
                self.client.unload(self.spec.tag)
            except Exception:  # выгрузка при закрытии не должна мешать выходу
                pass
        self._loaded = False

    # --- воркер --------------------------------------------------------------

    def _worker_loop(self) -> None:
        """Один воркер: одна GPU, запросы строго последовательно."""
        while True:
            handle = self._queue.get()
            if handle is None:
                self._queue.task_done()
                return
            try:
                if handle.cancel.is_set():
                    self._finish_cancelled(handle)
                    continue
                self._current = handle
                self._run_handle(handle)
            finally:
                self._current = None
                self._queue.task_done()

    def _run_handle(self, handle: Handle) -> None:
        """Путь одного запроса: загрузка → генерация → done/error."""
        base = self._on_event
        self._on_event = handle.on_event or base
        handle.started_at = time.perf_counter()
        try:
            handle.state = STATE_LOADING
            self.load()
            if handle.cancel.is_set():
                self._finish_cancelled(handle)
                return
            handle.state = STATE_GENERATING
            self._state = STATE_GENERATING
            if handle.messages:
                messages = [dict(item) for item in handle.messages]
            else:
                messages = ([{"role": "system", "content": self.system}] if self.system else [])
                messages.append({"role": "user", "content": handle.text})
            reply = self.client.chat(messages, **self._kwargs(handle))
            if handle.cancel.is_set():
                self._finish_cancelled(handle)
                return
            if _stream_incomplete(reply):
                raise LocalAppError(
                    "генерация упала посреди ответа: стрим закрылся без done "
                    "(нулевые метрики, finish_reason=None).", kind="incomplete")
            handle.reply = reply
            handle.answer = reply.text or handle.answer
            handle.state = "done"
            self._state = STATE_READY
            self._finish(handle, {"type": "done", "text": handle.answer,
                                  "cancelled": False, "metrics": _metrics(reply)})
        except LLMError as error:
            if handle.cancel.is_set() or error_kind(error) == "cancelled":
                self._finish_cancelled(handle)
            else:
                self._finish_error(handle, str(error), error_kind(error))
        except LocalAppError as error:
            self._finish_error(handle, str(error), error.kind)
        except Exception as error:  # неожиданный сбой не должен вешать приложение
            self._finish_error(handle, f"неожиданный сбой приложения: {error}", "unexpected")
        finally:
            self._on_event = base

    def _kwargs(self, handle: Handle) -> dict:
        """Параметры стрима: один воркер, лимит токенов — страховка от «убежавшей» генерации."""
        options = dict(self.options)
        options.update(handle.options or {})
        if handle.num_ctx:
            options["num_ctx"] = int(handle.num_ctx)
        limit = handle.max_tokens if handle.max_tokens is not None else self.max_tokens
        options.setdefault("num_predict", limit)
        format = handle.format if handle.format is not None else self.format
        return {
            "model": self.spec.tag,
            "stream": True,
            "options": options,
            "format": format,
            "keep_alive": self.keep_alive,
            "on_token": lambda token: self._on_token(handle, token),
            "cancel": handle.cancel,
            "on_retry": lambda info: self._on_retry(handle, info),
        }

    def _on_retry(self, handle: Handle, info: dict) -> None:
        """Повтор стрима: сбросить уже полученный текст, чтобы ответ не задвоился."""
        handle.retries += 1
        error = info.get("error")
        note = str(error) if error else ""
        if note:
            handle.retry_notes.append(note)
        if handle.answer:
            handle.answer = ""
        self._emit_handle(handle, {
            "type": "retry",
            "attempt": info.get("attempt"),
            "delay": info.get("delay"),
            "message": f"стрим оборвался, повтор {handle.retries}: {note[:160]}",
        })

    def _on_token(self, handle: Handle, token: str) -> None:
        """Кусок ответа: накопить текст и отправить событие `token`."""
        handle.answer += token
        self._emit_handle(handle, {"type": "token", "text": token})

    def _finish(self, handle: Handle, event: dict) -> None:
        """Завершить запрос событием и отпустить ожидающих."""
        if handle.finished_at is not None:
            return
        handle.finished_at = time.perf_counter()
        handle._finished.set()
        self._emit_handle(handle, event)

    def _finish_cancelled(self, handle: Handle) -> None:
        """Отмена: не ошибка, а `done` с `cancelled=True` и уже полученным текстом."""
        handle.state = "cancelled"
        handle.cancelled = True
        self._state = STATE_READY if self._state != STATE_ERROR else STATE_ERROR
        self._finish(handle, {"type": "done", "text": handle.answer, "cancelled": True,
                              "metrics": _metrics(handle.reply)})

    def _finish_error(self, handle: Handle, message: str, kind: str) -> None:
        """Отказ: событие `error` с причиной и уже полученным куском ответа."""
        handle.state = "error"
        handle.error = message
        handle.kind = kind
        self._state = STATE_ERROR
        handle.finished_at = time.perf_counter()
        handle._finished.set()
        self._emit_handle(handle, {"type": "error", "kind": kind, "message": message,
                                   "partial": handle.answer})

    def _emit_handle(self, handle: Handle, event: dict) -> None:
        """Событие конкретного запроса: сначала его подписчик, потом общий."""
        event = dict(event)
        event.setdefault("handle", handle.id)
        event.setdefault("state", handle.state)
        if handle.on_event:
            handle.on_event(event)
        elif self._on_event:
            self._on_event(event)


def error_kind(error: Exception) -> str:
    """Машинный вид отказа по тексту `LLMError`: для UI и сценариев."""
    text = str(error).lower()
    if "отменена" in text or "cancelled" in text:
        return "cancelled"
    if "не найдена" in text or "not found" in text:
        return "missing_model"
    if "памяти" in text or "out of memory" in text or "memory" in text:
        return "oom"
    if "не помещается" in text or "exceeds" in text or "context" in text:
        return "context"
    if "нет связи" in text or "таймаут" in text or "connect" in text:
        return "network"
    return "model"


def _stream_incomplete(reply: LocalReply | None) -> bool:
    """Стрим закрылся без `done`: нет finish_reason и нулевые метрики."""
    usage = (reply.usage if reply else {}) or {}
    empty = not (usage.get("completion_tokens") or usage.get("prompt_tokens"))
    return reply is None or (reply.finish_reason is None and empty)


def _metrics(reply: LocalReply | None) -> dict:
    """Метрики ответа для события `done` (пусто — если ответа не было)."""
    if reply is None:
        return {}
    return {
        "model": reply.model,
        "prompt_tokens": int((reply.usage or {}).get("prompt_tokens") or 0),
        "completion_tokens": int((reply.usage or {}).get("completion_tokens") or 0),
        "latency": round(reply.latency, 3),
        "ttft": round(reply.ttft, 3),
        "load_s": round(reply.load_s, 3),
        "eval_tps": round(reply.eval_tps, 1),
        "finish_reason": reply.finish_reason,
    }
