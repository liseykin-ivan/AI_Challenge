"""Схемы данных локального блока Дней 26–30: модель, ответ, железо, строка замеров.

Интерфейсы зафиксированы договором (`docs/days26-30_local_llm.md`, §3.4): поля меняются
только с записью в §9. Модуль ничего не печатает в консоль — вывод дело скриптов дней.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    """Запись лестницы моделей: тег Ollama, семейство, размер, квант и лимит контекста."""

    tag: str  # "qwen2.5:7b-instruct-q4_K_M"
    family: str  # "qwen2.5-instruct"
    params_b: float  # 7.0 — миллиардов параметров
    quant: str  # "Q4_K_M" | "Q8_0" | …
    ctx_max: int  # обученный лимит контекста в токенах
    role: str = ""  # base | ladder | embed
    file_bytes: int = 0  # размер блоба из /api/tags; 0 — модель не скачана

    @property
    def size_gb(self) -> float:
        """Размер файла модели в гигабайтах (ГБ = 1024³ байт)."""
        return self.file_bytes / 1024 ** 3


@dataclass
class LocalReply:
    """Ответ локальной модели с метриками Ollama: tok/s, TTFT, время загрузки."""

    text: str
    model: str
    usage: dict  # prompt_tokens, completion_tokens
    latency: float  # секунды, весь запрос
    ttft: float  # время до первого токена стрима, секунды
    load_s: float  # load_duration из метрик Ollama, секунды
    eval_tps: float  # eval_count / eval_duration
    prompt_tps: float  # prompt_eval_count / prompt_eval_duration
    finish_reason: str | None
    raw: dict  # полные метрики Ollama
    attempts: int = 1
    retry_errors: list[str] = field(default_factory=list)


@dataclass
class HardwareInfo:
    """Снимок железа: CPU, RAM, GPU/VRAM (по nvidia-smi) и свободный диск."""

    cpu: str
    cores: int  # физические ядра
    threads: int  # логические потоки
    ram_total_gb: float
    ram_free_gb: float
    gpu: str
    vram_total_gb: float
    vram_free_gb: float
    disk_free_gb: float


@dataclass
class MeasureRow:
    """Одна строка таблицы замеров Дня 26: что мерили, что вышло и упёрлось ли в предел."""

    model: str
    mode: str  # task | short | long | context | ladder | cold | warm
    num_ctx: int | None = None
    prompt_tokens: int = 0  # prompt_eval_count
    completion_tokens: int = 0  # eval_count
    eval_tps: float = 0.0  # токенов в секунду на генерации
    prompt_tps: float = 0.0  # токенов в секунду на чтении промпта
    ttft: float = 0.0  # секунды до первого токена
    load_s: float = 0.0  # load_duration, секунды
    latency: float = 0.0  # весь запрос, секунды
    ram_peak_gb: float = 0.0  # пик занятой RAM системы во время генерации
    proc_ram_peak_gb: float = 0.0  # пик RAM дерева процессов Ollama
    vram_gb: float = 0.0  # size_vram из /api/ps
    file_bytes: int = 0  # размер файла модели на диске
    ok: bool = True  # False — отказ (переполнение, OOM, ошибка сервера)
    error: str = ""  # текст отказа, если ok = False
    note: str = ""  # комментарий к строке (холодный старт, граница и т. п.)
    text: str = ""  # ответ модели: в отчёт идёт короткий фрагмент

    @property
    def size_gb(self) -> float:
        """Размер файла модели в гигабайтах."""
        return self.file_bytes / 1024 ** 3
