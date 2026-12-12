"""Замеры локальной модели Дня 26: запрос, лестница контекста, лестница моделей.

Все замеры идут стримом: только так виден TTFT, а `RamSampler` получает точку замера
на каждый токен (§5.2). Ошибка не обрывает лестницу — она становится строкой с
`ok=False`: так видно, где именно упёрлось железо (переполнение, OOM, нет модели).
"""
from __future__ import annotations

from typing import Callable

from .hardware import RamSampler
from .runtime import OllamaClient
from .models import context_sizes
from .schema import MeasureRow, ModelSpec

GB = 1024 ** 3


def measure_request(client: OllamaClient, spec: ModelSpec, prompt: str, *, num_ctx: int | None = None,
                    keep_alive: str | int | None = None, mode: str = "short",
                    num_predict: int = 128, temperature: float = 0.0,
                    seed: int = 42) -> MeasureRow:
    """Один стримовый запрос к модели с метриками Ollama и пиком RAM.

    `truncate: false` — промпт длиннее `num_ctx` даёт отказ 400, а не молчаливую обрезку.
    `num_predict` ограничивает генерацию, чтобы длинные промпты не жгли минуты.
    """
    options = {"num_predict": num_predict, "temperature": temperature, "seed": seed}
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    sampler = RamSampler().start()
    row = MeasureRow(model=spec.tag, mode=mode, num_ctx=num_ctx, file_bytes=spec.file_bytes)
    messages = [{"role": "user", "content": prompt}]
    try:
        reply = client.chat(messages, model=spec.tag, stream=True, options=options,
                            keep_alive=keep_alive, on_token=sampler.token_callback)
    except Exception as exc:  # отказ — это результат замера, а не падение лестницы
        row.ok, row.error = False, str(exc)
        row.ram_peak_gb = round(sampler.peak_system_gb, 2)
        row.proc_ram_peak_gb = round(sampler.peak_process_gb, 2)
        return row

    row.text = reply.text
    row.prompt_tokens = int(reply.usage.get("prompt_tokens") or 0)
    row.completion_tokens = int(reply.usage.get("completion_tokens") or 0)
    row.eval_tps = round(reply.eval_tps, 2)
    row.prompt_tps = round(reply.prompt_tps, 2)
    row.ttft = round(reply.ttft, 3)
    row.load_s = round(reply.load_s, 2)
    row.latency = round(reply.latency, 2)
    row.ram_peak_gb = round(sampler.peak_system_gb, 2)
    row.proc_ram_peak_gb = round(sampler.peak_process_gb, 2)
    row.vram_gb = vram_gb(client, spec.tag)
    return row


def context_ladder(client: OllamaClient, spec: ModelSpec, sizes: list[int] | None = None,
                   prompt: str = "", *, num_predict: int = 64,
                   on_row: Callable[[MeasureRow], None] | None = None) -> list[MeasureRow]:
    """Лестница контекста: 2k → 32k (до `ctx_max` модели).

    Смысл — найти, где контекст ещё работает и не тормозит заметно: на большом `num_ctx`
    KV-кэш растёт, часть слоёв уезжает в CPU, и tok/s падает. `on_row` — прогресс для скрипта.
    """
    rows: list[MeasureRow] = []
    for size in sizes or context_sizes(spec):
        row = measure_request(client, spec, prompt, num_ctx=size, mode="context",
                              num_predict=num_predict)
        rows.append(row)
        if on_row:
            on_row(row)
        if not row.ok and "num_ctx" in row.error and len(rows) == 1:
            break  # даже минимальный контекст не влез — дальше нет смысла
    return rows


def model_ladder(client: OllamaClient, specs: list[ModelSpec], prompt: str, *,
                 num_ctx: int | None = None, unload_previous: bool = True,
                 num_predict: int = 64,
                 on_row: Callable[[MeasureRow], None] | None = None) -> list[MeasureRow]:
    """Лестница моделей: 0.5B → 32B. Перед шагом предыдущая модель выгружается.

    `load_s` каждого шага — загрузка в память после выгрузки предыдущей (сравнима между
    шагами). Холодный старт сервера и файловый кэш Windows — отдельный замер (§5.2).
    `on_row` — прогресс для скрипта: строки идут по мере готовности.
    """
    rows: list[MeasureRow] = []
    previous: str | None = None
    for spec in specs:
        if unload_previous and previous:
            _safe_unload(client, previous)
        row = measure_request(client, spec, prompt, num_ctx=num_ctx, mode="ladder",
                              keep_alive=None, num_predict=num_predict)
        rows.append(row)
        if on_row:
            on_row(row)
        previous = spec.tag
    if unload_previous and previous:
        _safe_unload(client, previous)
    return rows


def startup_runs(client: OllamaClient, spec: ModelSpec, prompt: str, *, num_ctx: int | None = None,
                 num_predict: int = 32) -> tuple[MeasureRow, MeasureRow]:
    """Первый и повторный запуск: (холодный после unload, тёплый сразу за ним).

    Сравниваются `load_duration`: у холодного он большой, у тёплого — близкий к нулю.
    Файловый кэш Windows может сделать «холодный» быстрее настоящего первого старта
    сервера; это поясняется в отчёте (§5.2).
    """
    _safe_unload(client, spec.tag)
    cold = measure_request(client, spec, prompt, num_ctx=num_ctx, mode="cold", num_predict=num_predict)
    cold.note = "после unload"
    warm = measure_request(client, spec, prompt, num_ctx=num_ctx, mode="warm", num_predict=num_predict)
    warm.note = "модель уже в памяти"
    return cold, warm


def vram_gb(client: OllamaClient, tag: str) -> float:
    """Сколько VRAM занимает загруженная модель по `/api/ps`; 0 — не загружена."""
    try:
        for item in client.ps():
            if item.get("name") == tag or item.get("model") == tag:
                return round(int(item.get("size_vram") or 0) / GB, 2)
    except Exception:
        pass
    return 0.0


def _safe_unload(client: OllamaClient, tag: str) -> None:
    """Выгрузка перед шагом лестницы; ошибку выгрузки не считаем отказом замера."""
    try:
        client.unload(tag)
    except Exception:
        pass
