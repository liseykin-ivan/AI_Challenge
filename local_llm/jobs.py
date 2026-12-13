"""Запрос приложения: `Handle`, классификация отказов и метрики ответа.

Выделено из `local_llm/app.py` в Дне 30 (ревизия 28, §9): `app.py` вырос до 450
строк, поэтому очередь/`Handle` живут отдельным модулем. Поведение не менялось:
`Handle` хранит переопределения на запрос (`messages`, `format`, `num_ctx`,
`options`, `max_tokens`), отмена — `threading.Event`, ожидание — `_finished`.
`error_kind` переводит текст `LLMError` в машинный вид отказа для UI и
сценариев, `stream_incomplete` узнаёт стрим без `done`, `metrics` собирает
короткий словарь метрик для события `done`.

Модуль ничего не печатает и не зависит от транспорта — как и `app.py`.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from .schema import LocalReply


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


def stream_incomplete(reply: LocalReply | None) -> bool:
    """Стрим закрылся без `done`: нет finish_reason и нулевые метрики."""
    usage = (reply.usage if reply else {}) or {}
    empty = not (usage.get("completion_tokens") or usage.get("prompt_tokens"))
    return reply is None or (reply.finish_reason is None and empty)


def metrics(reply: LocalReply | None) -> dict:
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
