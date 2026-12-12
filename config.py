"""Загрузка и проверка настроек из .env."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ENV_FILE = Path(__file__).with_name(".env")
DEFAULT_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash"
DEFAULT_TIMEOUT = 60.0
DEFAULT_RETRIES = 5
# Локальный блок (Дни 26–30). Поля аддитивные: облачные настройки и их поведение не меняются.
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_LOCAL_MODEL = "qwen2.5:7b-instruct-q4_K_M"
DEFAULT_LOCAL_EMBED_MODEL = "bge-m3"
DEFAULT_LOCAL_NUM_CTX = 4096
DEFAULT_PROXY_URL = "http://localhost:8080"


class ConfigError(Exception):
    """Ошибка настроек; текст сразу понятен пользователю."""


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    model: str
    timeout: float
    retries: int = DEFAULT_RETRIES  # повторов при таймауте, обрыве связи, 429 и 5xx
    # локальный блок (Дни 26–30)
    ollama_url: str = DEFAULT_OLLAMA_URL
    local_model: str = DEFAULT_LOCAL_MODEL
    local_embed_model: str = DEFAULT_LOCAL_EMBED_MODEL
    local_num_ctx: int = DEFAULT_LOCAL_NUM_CTX
    proxy_url: str = DEFAULT_PROXY_URL


def load_settings() -> Settings:
    load_dotenv(ENV_FILE)

    api_key = os.getenv("OPENCODE_API_KEY", "").strip()
    if not api_key or api_key == "your-key-here":
        raise ConfigError(
            "не задан OPENCODE_API_KEY. Скопируйте .env.example в .env и впишите ключ."
        )

    try:
        timeout = float(os.getenv("LLM_TIMEOUT") or DEFAULT_TIMEOUT)
    except ValueError:
        raise ConfigError("LLM_TIMEOUT в .env должен быть числом (секунды).")
    try:
        retries = int(os.getenv("LLM_RETRIES") or DEFAULT_RETRIES)
        if retries < 0:
            raise ValueError
    except ValueError:
        raise ConfigError("LLM_RETRIES в .env должен быть целым числом ≥ 0 (сколько раз повторять запрос).")

    try:
        local_num_ctx = int(os.getenv("LOCAL_NUM_CTX") or DEFAULT_LOCAL_NUM_CTX)
        if local_num_ctx <= 0:
            raise ValueError
    except ValueError:
        raise ConfigError("LOCAL_NUM_CTX в .env должен быть целым числом > 0 (токены контекста).")

    return Settings(
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL") or DEFAULT_BASE_URL,
        model=os.getenv("LLM_MODEL") or DEFAULT_MODEL,
        timeout=timeout,
        retries=retries,
        ollama_url=os.getenv("OLLAMA_URL") or DEFAULT_OLLAMA_URL,
        local_model=os.getenv("LOCAL_MODEL") or DEFAULT_LOCAL_MODEL,
        local_embed_model=os.getenv("LOCAL_EMBED_MODEL") or DEFAULT_LOCAL_EMBED_MODEL,
        local_num_ctx=local_num_ctx,
        proxy_url=os.getenv("PROXY_URL") or DEFAULT_PROXY_URL,
    )
