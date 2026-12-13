"""Прокси облачного API Дня 30: ключ остаётся на серверной стороне.

Клиентское приложение (`local_llm/router.py`) обращается к облаку только через
этот сервер: `LLMClient` получает `base_url` прокси и ключ-заглушку, а прокси
подменяет `Authorization` настоящим ключом из `config.load_settings()`/`.env`.
В браузере и логах ключ не появляется: `/health` отдаёт только состояние.

Эндпоинты (OpenAI-совместимые, форвардятся в облачный `base_url`):
`POST /v1/chat/completions`, `POST /v1/embeddings`, `GET /health`. Тело и статус
ответа возвращаются как есть; при недоступности облака — 502 с понятным текстом.
Если задан `PROXY_TOKEN`, прокси требует заголовок `X-Proxy-Token`; без токена
работает учебный режим «доверяем локальному процессу». Недоступность прокси для
клиента означает офлайн (§8, п. 6 договора): сеть физически не отключается.

Запуск отдельным процессом:

    .\\.venv\\Scripts\\python.exe -m local_llm.proxy
    .\\.venv\\Scripts\\python.exe -m local_llm.proxy --host 127.0.0.1 --port 8080

`suvicorn` и `fastapi` — зависимости Дня 30 (`requirements.txt`). Модуль не
печатает в консоль (кроме сообщения о запуске в `main`).
"""
from __future__ import annotations

import argparse
from urllib.parse import urlparse

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from config import ConfigError, Settings, load_settings

FORWARD_PATHS = ("chat/completions", "embeddings")
USER_AGENT = "ai-challenge-local-proxy/1.0"
CLIENT_KEY = "proxy"  # заглушка клиента: настоящий ключ здесь не нужен


def create_app(settings: Settings | None = None) -> FastAPI:
    """Собрать приложение прокси; настройки можно передать для теста."""
    app = FastAPI(title="AI Challenge cloud proxy", docs_url=None, redoc_url=None)
    state: dict = {"settings": settings}

    def settings_now() -> Settings:
        """Настройки один раз: ключ читается на серверной стороне."""
        if state["settings"] is None:
            state["settings"] = load_settings()
        return state["settings"]

    @app.get("/health")
    async def health() -> dict:
        """Прокси жив; ключ и адрес облака наружу не отдаются."""
        return {"status": "ok", "proxy": True}

    async def forward(request: Request, path: str):
        """Переслать запрос в облако с серверным ключом, вернуть ответ как есть."""
        try:
            config = settings_now()
        except ConfigError as error:
            return JSONResponse({"error": {"message": str(error)}}, status_code=500)
        expected = str(getattr(config, "proxy_token", "") or "").strip()
        if expected and request.headers.get("x-proxy-token", "") != expected:
            return JSONResponse({"error": {"message": "прокси: неверный клиентский токен"}},
                                status_code=401)
        payload = await request.body()
        headers = {
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": request.headers.get("content-type", "application/json"),
            "User-Agent": USER_AGENT,
        }
        session = request.headers.get("x-opencode-session")
        if session:
            headers["x-opencode-session"] = session
        url = f"{config.base_url.rstrip('/')}/{path}"
        try:
            async with httpx.AsyncClient(timeout=config.timeout) as client:
                response = await client.post(url, content=payload, headers=headers)
        except httpx.TimeoutException:
            return JSONResponse({"error": {"message": "облако не ответило вовремя"}},
                                status_code=504)
        except httpx.HTTPError as error:
            return JSONResponse({"error": {"message": f"нет связи с облаком: {error}"}},
                                status_code=502)
        media = response.headers.get("content-type", "application/json")
        return Response(content=response.content, status_code=response.status_code,
                        media_type=media)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        """Основной путь: эскалация и судья оценки идут сюда."""
        return await forward(request, "chat/completions")

    @app.post("/chat/completions")
    async def chat_completions_plain(request: Request):
        """Тот же путь без `/v1` — на случай base_url без версии."""
        return await forward(request, "chat/completions")

    @app.post("/v1/embeddings")
    async def embeddings(request: Request):
        """Эмбеддинги через прокси: облачный retrieval при необходимости."""
        return await forward(request, "embeddings")

    return app


def proxy_address(proxy_url: str) -> tuple[str, int]:
    """Хост и порт прокси из `PROXY_URL` (по умолчанию 127.0.0.1:8080)."""
    parsed = urlparse(proxy_url or "")
    return parsed.hostname or "127.0.0.1", parsed.port or 8080


def main() -> int:
    """Запустить прокси отдельным процессом (uvicorn)."""
    defaults = load_settings()
    host, port = proxy_address(defaults.proxy_url)
    parser = argparse.ArgumentParser(description="Прокси облачного API для Дня 30.")
    parser.add_argument("--host", default=host, help="адрес прослушивания")
    parser.add_argument("--port", type=int, default=port, help="порт")
    args = parser.parse_args()
    print(f"Прокси облачного API: http://{args.host}:{args.port}/v1 "
          f"(ключ на серверной стороне, клиенту не нужен)")
    uvicorn.run(create_app(defaults), host=args.host, port=args.port,
                log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
