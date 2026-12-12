"""Клиент нативного API Ollama: чат со стримингом, эмбеддинги, управление моделями.

Повторы — общий цикл `llm_client.retry_request` (День 26): та же пауза и те же `LLMError`,
что у облачного `LLMClient`. Метрики Ollama (`load_duration`, `prompt_eval_*`, `eval_*`)
переводятся в `LocalReply`; TTFT считается по первому непустому токену стрима.

Переполнение контекста: по умолчанию Ollama молча обрезает промпт длиннее `num_ctx`
(HTTP 200 и WARN в логе сервера). Методы передают `truncate: false`, и тогда сервер
отвечает 400 — отказ виден явно (§3.5 договора).
"""
from __future__ import annotations

import json
import re
import time
from typing import Callable, Iterable

import httpx

from llm_client import LLMError, is_context_overflow, retry_request, USER_AGENT

from .schema import LocalReply

DEFAULT_BASE_URL = "http://localhost:11434"
NS = 1_000_000_000  # наносекунды в секунде — в них Ollama отдаёт длительности
_LOCALHOST = re.compile(r"//localhost(?=[:/]|$)", re.IGNORECASE)


class OllamaClient:
    """Клиент Ollama: chat/stream, embed, tags/show/ps, unload, health."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout: float = 120.0,
                 retries: int | None = None, on_retry: Callable[[dict], None] | None = None):
        # localhost → 127.0.0.1: на Windows имя резолвится сначала в ::1, где Ollama
        # не слушает; отказ соединения по ::1 стоит ~2 с на каждый запрос (окно 26.2).
        self.base_url = _LOCALHOST.sub("//127.0.0.1", base_url or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout
        self.retries = retries  # None — взять LLM_RETRIES из окружения (как у LLMClient)
        self.on_retry = on_retry
        self.stats = {"requests": 0, "retries": 0, "failed": 0}

    # --- чат -----------------------------------------------------------------

    def chat(self, messages: list[dict], *, model: str, stream: bool = False,
             options: dict | None = None, format: dict | str | None = None,
             keep_alive: str | int | None = None, on_token: Callable[[str], None] | None = None,
             cancel: Callable[[], bool] | object | None = None,
             truncate: bool = False,
             on_retry: Callable[[dict], None] | None = None) -> LocalReply:
        """Запрос к /api/chat; стрим включается `stream=True` (или наличием `on_token`).

        `on_token` получает каждый кусок текста. `cancel` — функция без аргументов или
        `threading.Event`; при срабатывании стрим обрывается, генерация отменена.
        `options` — параметры Ollama (num_ctx, num_predict, temperature…); словарь не меняется.
        `truncate=False` — переполнение контекста даёт 400, а не молчаливую обрезку.
        `on_retry` — колбэк перед паузой повтора (аддитивно, окно 28.1): приложение
        сбрасывает уже полученный текст, чтобы стрим не задвоил начало ответа.
        """
        payload = {"model": model, "messages": messages, "truncate": bool(truncate)}
        if options:
            payload["options"] = dict(options)
        if format is not None:
            payload["format"] = format
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        use_stream = bool(stream or on_token)
        payload["stream"] = use_stream

        def send(attempt: int) -> LocalReply:
            if use_stream:
                return self._chat_stream(payload, model, on_token, cancel)
            return self._chat_once(payload, model)

        return retry_request(send, retries=self.retries,
                             on_retry=on_retry or self.on_retry, stats=self.stats)

    def _chat_once(self, payload: dict, model: str) -> LocalReply:
        """Один нестримовый запрос: весь JSON сразу."""
        start = time.perf_counter()
        response = self._send_checked(lambda attempt: self._post("/api/chat", payload), 1, model)
        latency = time.perf_counter() - start
        try:
            data = response.json()
        except ValueError:
            raise LLMError(f"Ollama вернула не JSON: {response.text[:200]!r}")
        text = ((data.get("message") or {}).get("content")) or ""
        return self._reply(text, model, data, latency, ttft=0.0)

    def _chat_stream(self, payload: dict, model: str, on_token: Callable[[str], None] | None,
                     cancel) -> LocalReply:
        """Стрим NDJSON: собирает текст, TTFT и итоговые метрики последней строки."""
        start = time.perf_counter()
        parts: list[str] = []
        ttft = 0.0
        final: dict = {}
        try:
            with httpx.stream("POST", f"{self.base_url}/api/chat", json=payload,
                              timeout=self.timeout, headers={"User-Agent": USER_AGENT}) as response:
                if not response.is_success:
                    raise self._http_error(response.status_code, _body(response), model)
                for line in response.iter_lines():
                    if _cancelled(cancel):
                        raise LLMError("генерация отменена: клиент ушёл.", status=None, retryable=False)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except ValueError:
                        raise LLMError(f"Ollama прислала не NDJSON: {line[:200]!r}")
                    if data.get("error"):
                        raise self._http_error(200, str(data["error"]), model)
                    token = (data.get("message") or {}).get("content") or ""
                    if token:
                        if not ttft:
                            ttft = time.perf_counter() - start
                        parts.append(token)
                        if on_token:
                            on_token(token)
                    if data.get("done"):
                        final = data
                        break
        except httpx.TimeoutException:
            raise LLMError(f"Ollama не ответила за {self.timeout:g} с (таймаут).", retryable=True)
        except httpx.RequestError as e:
            raise LLMError(f"нет связи с Ollama по адресу {self.base_url}. Запущен ли сервер? ({e})",
                           retryable=True)
        latency = time.perf_counter() - start
        return self._reply("".join(parts), model, final, latency, ttft)

    @staticmethod
    def _reply(text: str, model: str, data: dict, latency: float, ttft: float) -> LocalReply:
        """Собирает LocalReply из метрик Ollama (наносекунды → секунды)."""
        load_s = (data.get("load_duration") or 0) / NS
        eval_count = data.get("eval_count") or 0
        eval_s = (data.get("eval_duration") or 0) / NS
        prompt_count = data.get("prompt_eval_count") or 0
        prompt_s = (data.get("prompt_eval_duration") or 0) / NS
        return LocalReply(
            text=text,
            model=data.get("model") or model,
            usage={"prompt_tokens": prompt_count, "completion_tokens": eval_count},
            latency=latency,
            ttft=ttft,
            load_s=load_s,
            eval_tps=eval_count / eval_s if eval_s else 0.0,
            prompt_tps=prompt_count / prompt_s if prompt_s else 0.0,
            finish_reason=data.get("done_reason"),
            raw=data,
        )

    # --- эмбеддинги и служебные запросы --------------------------------------

    def embed(self, texts: Iterable[str], *, model: str = "bge-m3", truncate: bool = False) -> list[list[float]]:
        """Векторы /api/embed для списка текстов, в порядке запроса (День 28).

        `truncate=False` — слишком длинный текст даёт 400, а не обрезку: целостность индекса.
        """
        rows = list(texts)
        if not rows:
            return []
        payload = {"model": model, "input": rows, "truncate": bool(truncate)}
        response = self._retried(lambda attempt: self._post("/api/embed", payload))
        try:
            vectors = response.json()["embeddings"]
        except (ValueError, KeyError):
            raise LLMError(f"Ollama вернула неожиданный ответ на /api/embed: {response.text[:200]!r}")
        if len(vectors) != len(rows):
            raise LLMError(f"Ollama вернула {len(vectors)} векторов вместо {len(rows)}.")
        return vectors

    def tags(self) -> list[dict]:
        """Скачанные модели: тег, размер блоба, дата изменения."""
        return self._get_json("/api/tags").get("models") or []

    def show(self, model: str) -> dict:
        """Карточка модели: квантование, параметры, обученный контекст."""
        return self._post_json("/api/show", {"model": model})

    def ps(self) -> list[dict]:
        """Загруженные в память модели и их размер в VRAM."""
        return self._get_json("/api/ps").get("models") or []

    def load(self, model: str, *, keep_alive: str | int | None = None) -> None:
        """Загружает модель в память без генерации (`/api/generate` с пустым промптом).

        Нужен приложению Дня 27 для явной загрузки с индикатором: иначе модель
        грузится неявно на первом запросе, и пользователь видит просто паузу.
        """
        payload: dict = {"model": model, "stream": False}
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        self._post_json("/api/generate", payload)

    def unload(self, model: str) -> None:
        """Выгружает модель из памяти (`keep_alive=0`); не загруженную не трогает."""
        if not any(item.get("name") == model or item.get("model") == model for item in self.ps()):
            return
        self._post_json("/api/generate", {"model": model, "keep_alive": 0, "stream": False})

    def health(self) -> bool:
        """Сервер Ollama отвечает на корневом адресе."""
        try:
            response = httpx.get(f"{self.base_url}/", timeout=min(self.timeout, 5.0))
            return response.is_success
        except httpx.HTTPError:
            return False

    def version(self) -> str:
        """Версия сервера Ollama из `/api/version`; пустая строка — не удалось узнать."""
        try:
            return str(self._get_json("/api/version").get("version") or "")
        except LLMError:
            return ""

    # --- транспорт -----------------------------------------------------------

    def _get_json(self, path: str) -> dict:
        response = self._retried(lambda attempt: httpx.get(
            f"{self.base_url}{path}", timeout=self.timeout, headers={"User-Agent": USER_AGENT}))
        return _json(response, path)

    def _post_json(self, path: str, payload: dict) -> dict:
        response = self._retried(lambda attempt: self._post(path, payload))
        return _json(response, path)

    def _retried(self, send) -> httpx.Response:
        """Служебный запрос через общий цикл повторов; ошибки — LLMError."""
        result = retry_request(lambda attempt: self._send_checked(send, attempt),
                               retries=self.retries, on_retry=self.on_retry, stats=self.stats)
        return result

    def _send_checked(self, send, attempt: int, model: str | None = None) -> httpx.Response:
        try:
            response = send(attempt)
        except httpx.TimeoutException:
            raise LLMError(f"Ollama не ответила за {self.timeout:g} с (таймаут).", retryable=True)
        except httpx.RequestError as e:
            raise LLMError(f"нет связи с Ollama по адресу {self.base_url}. Запущен ли сервер? ({e})",
                           retryable=True)
        if not response.is_success:
            raise self._http_error(response.status_code, _body(response), model)
        return response

    def _post(self, path: str, payload: dict) -> httpx.Response:
        return httpx.post(f"{self.base_url}{path}", json=payload, timeout=self.timeout,
                          headers={"User-Agent": USER_AGENT})

    def _http_error(self, code: int, detail: str, model: str | None) -> LLMError:
        """Ошибка Ollama по-русски: переполнение контекста, OOM, нет модели, сбой сервера."""
        detail = (detail or "").strip()
        lowered = detail.lower()
        memory = any(word in lowered for word in ("memory", "out of memory", "requires more system"))
        if code in (400, 413, 422) and is_context_overflow(detail):
            message = "запрос не помещается в num_ctx (переполнение контекста, truncate: false)."
        elif memory:
            message = "модели не хватило памяти: Ollama не смогла её загрузить или достроить."
        elif code == 404:
            message = f"модель «{model}» не найдена: сделайте ollama pull." if model else "не найдено."
        elif code == 400:
            message = "Ollama отклонила запрос."
        elif code >= 500:
            message = "сбой на стороне Ollama."
        else:
            message = "Ollama отклонила запрос."
        retryable = (code in (408, 409, 425, 429) or code >= 500) and not memory and not is_context_overflow(detail)
        return LLMError(f"HTTP {code}: {message} Ответ Ollama: {detail or '(пусто)'}",
                        status=code, detail=detail, retryable=retryable)


def _cancelled(cancel) -> bool:
    """Сработал ли сигнал отмены: функция без аргументов или threading.Event."""
    if cancel is None:
        return False
    if hasattr(cancel, "is_set"):
        return bool(cancel.is_set())
    if callable(cancel):
        return bool(cancel())
    return False


def _body(response: httpx.Response) -> str:
    try:
        return response.read().decode("utf-8", "replace")[:400]
    except (AttributeError, httpx.HTTPError):
        return response.text[:400]


def _json(response: httpx.Response, path: str) -> dict:
    try:
        data = response.json()
    except ValueError:
        raise LLMError(f"Ollama вернула не JSON на {path}: {response.text[:200]!r}")
    if isinstance(data, dict) and data.get("error"):
        raise LLMError(f"Ollama вернула ошибку на {path}: {data['error']}")
    return data
