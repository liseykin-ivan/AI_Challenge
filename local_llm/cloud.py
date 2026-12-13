"""Доступ к облаку только через прокси (День 30): клиент без ключа и проверка связи.

Настоящий ключ живёт на серверной стороне `local_llm/proxy.py`; клиент получает
`base_url` прокси и ключ-заглушку. `/health` прокси решает, онлайн ли облако:
недоступность прокси = офлайн для клиента (§8, п. 6 договора), сеть физически
не отключается. Судья оценки тоже идёт через прокси — это измерение, а не часть
приложения. Модуль не печатает.
"""
from __future__ import annotations

import httpx

from llm_client import LLMClient

DEFAULT_CLOUD_MODEL = "deepseek-v4.1-flash"
JUDGE_MODEL = "glm-5.3-flash"
PROXY_HEALTH_TIMEOUT = 1.5


def cloud_available(proxy_url: str, timeout: float = PROXY_HEALTH_TIMEOUT) -> bool:
    """Отвечает ли прокси: недоступность = офлайн для клиента."""
    url = (proxy_url or "").rstrip("/")
    if not url:
        return False
    try:
        response = httpx.get(f"{url}/health", timeout=timeout)
    except httpx.HTTPError:
        return False
    return response.is_success


def proxy_cloud_client(settings, *, model: str | None = None) -> LLMClient:
    """Облачный клиент без ключа: `base_url` — прокси, ключ — заглушка."""
    base = f"{str(settings.proxy_url).rstrip('/')}/v1"
    headers = {}
    token = str(getattr(settings, "proxy_token", "") or "").strip()
    if token:
        headers["X-Proxy-Token"] = token
    return LLMClient(base, "proxy", model or settings.model,
                     timeout=settings.timeout, retries=settings.retries,
                     extra_headers=headers)


def judge_client(settings) -> LLMClient:
    """Судья оценки через прокси: измерение, а не часть приложения."""
    return proxy_cloud_client(settings, model=JUDGE_MODEL)
