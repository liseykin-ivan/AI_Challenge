"""Отчёты локального блока: ячейки Markdown, таблицы, наборы и отчёт Дня 26.

Модуль общий для Дней 26–30 и ничего не печатает в консоль: скрипт дня собирает
payload (словарь), `build_markdown` превращает его в текст отчёта, а файлы пишет
сам скрипт. Числа в отчёте считаются только из payload, поэтому отчёт можно
пересобрать из `results/day26_*.json` без запуска модели (`--demo --only report`).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

GB = 1024 ** 3
STATUS_OK = "ок"
_TAG_SIZE = re.compile(r":(\d+(?:\.\d+)?)b", re.IGNORECASE)


def fmt(value, digits: int = 1) -> str:
    """Ячейка: целые с пробелами между разрядами, дробные — с запятой."""
    if value is None or value == "":
        return "—"
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, int):
        return f"{value:,}".replace(",", " ")
    if isinstance(value, float):
        return f"{value:.{digits}f}".replace(".", ",")
    return str(value)


def gb(value: float | int | None, digits: int = 1) -> str:
    """Гигабайты с запятой; None — прочерк."""
    if value is None:
        return "—"
    return fmt(float(value), digits)


def table(headers: list[str], rows: list[list], align: str | None = None) -> str:
    """Markdown-таблица; `align` — строка из `l` и `r` по числу колонок."""
    if align is None:
        align = "l" * len(headers)
    head = "| " + " | ".join(headers) + " |"
    line = "|" + "|".join("---:" if char == "r" else "---" for char in align) + "|"
    body = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join([head, line, *body])


def status(row: dict) -> str:
    """Ячейка состояния строки замера: «ок» или «отказ: …»."""
    if row.get("ok", True):
        return STATUS_OK
    return "отказ: " + ((row.get("error") or "").split("\n")[0][:160])


def load_entries(path: Path) -> list[dict]:
    """Записи набора `local_eval/prompts.json` (или любого файла той же формы)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(data.get("entries") or [])


def load_json(path: Path) -> dict:
    """Payload отчёта из `results/day26_*.json`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def latest_run(results_dir: Path, prefix: str = "day26_") -> Path | None:
    """Самый свежий JSON прогона по имени файла; None — прогонов нет."""
    files = sorted(Path(results_dir).glob(f"{prefix}*.json"))
    return files[-1] if files else None


def _row(row: dict) -> list:
    """Общие колонки строки замера: tok/s, TTFT, RAM, VRAM, загрузка, состояние."""
    return [fmt(row.get("eval_tps"), 1), fmt(row.get("ttft"), 1),
            gb(row.get("ram_peak_gb")), gb(row.get("vram_gb")),
            fmt(row.get("load_s"), 1), status(row)]


def build_markdown(payload: dict) -> str:
    """Полный Markdown-отчёт Дня 26 по payload; детерминирован для проверки."""
    stamp = payload.get("stamp") or payload.get("generated_at", "")
    runtime = payload.get("runtime") or {}
    out: list[str] = [
        f"# День 26 — запуск локальной LLM и бюджет железа — прогон {stamp}",
        "",
        f"Рантайм: Ollama {runtime.get('version') or '—'} по адресу `{runtime.get('url')}`; "
        f"базовая модель: `{payload.get('base_model')}`; `temperature=0`, `seed=42`, "
        f"`truncate: false` (переполнение — отказ 400, а не обрезка).",
        "",
        "## Железо",
        "",
    ]
    hw = payload.get("hardware") or {}
    out.append(table(
        ["Параметр", "Значение"],
        [["CPU", hw.get("cpu")],
         ["Ядра / потоки", f"{hw.get('cores')} / {hw.get('threads')}"],
         ["RAM", f"{gb(hw.get('ram_total_gb'))} ГБ всего, {gb(hw.get('ram_free_gb'))} ГБ свободно на старте"],
         ["GPU / VRAM", f"{hw.get('gpu') or '—'}, {gb(hw.get('vram_total_gb'), 2)} ГБ "
                        f"(свободно {gb(hw.get('vram_free_gb'), 2)} ГБ, nvidia-smi)"],
         ["Диск", f"{gb(hw.get('disk_free_gb'), 0)} ГБ свободно"],
         ["RAM перед шагами 14B/32B", f"{gb(hw.get('ram_free_gb_big'))} ГБ свободно (минимум)"]],
        align="lr"))

    models = payload.get("models") or []
    out += ["", "## Модели лестницы", ""]
    out.append(table(
        ["Модель", "Параметры, B", "Файл, ГБ", "Скачана"],
        [[f"`{item.get('tag')}`", fmt(item.get("params_b"), 1), gb(item.get("size_gb")),
          "да" if item.get("installed") else "нет"] for item in models],
        align="lrrl"))

    out += ["", "## Запросы разной сложности", ""]
    out.append(table(
        ["Запрос", "Сложность", "Знаков", "Промпт, ток.", "Ответ, ток.", "tok/s", "TTFT, с",
         "prompt tok/s", "RAM-пик, ГБ", "VRAM, ГБ", "Загрузка, с", "Статус"],
        [[f"`{item.get('id')}`", item.get("complexity"), fmt(item.get("chars")),
          fmt(item["row"].get("prompt_tokens")), fmt(item["row"].get("completion_tokens")),
          fmt(item["row"].get("eval_tps"), 1), fmt(item["row"].get("ttft"), 1),
          fmt(item["row"].get("prompt_tps"), 1), gb(item["row"].get("ram_peak_gb")),
          gb(item["row"].get("vram_gb")), fmt(item["row"].get("load_s"), 1), status(item["row"])]
         for item in payload.get("tasks") or []],
        align="llrrrrrrrrrl"))

    out += ["", "### Фрагменты ответов", ""]
    for item in payload.get("tasks") or []:
        answer = (item.get("answer") or "").strip().replace("\n", " ")
        out.append(f"- **{item.get('id')}.** {answer[:400] or '—'}")

    out += ["", "## Лестница контекста", ""]
    out.append(f"Модель `{payload.get('context', {}).get('model')}`, один и тот же промпт "
               f"({fmt(payload.get('context', {}).get('chars'))} знаков), генерация до 64 токенов.")
    out.append("")
    out.append(table(
        ["num_ctx", "Промпт, ток.", "Ответ, ток.", "tok/s", "TTFT, с", "prompt tok/s",
         "Загрузка, с", "RAM-пик, ГБ", "VRAM, ГБ", "Статус"],
        [[fmt(row.get("num_ctx")), fmt(row.get("prompt_tokens")), fmt(row.get("completion_tokens")),
          fmt(row.get("eval_tps"), 1), fmt(row.get("ttft"), 1), fmt(row.get("prompt_tps"), 1),
          fmt(row.get("load_s"), 1), gb(row.get("ram_peak_gb")), gb(row.get("vram_gb")),
          status(row)] for row in payload.get("context", {}).get("rows") or []],
        align="rrrrrrrrrl"))

    out += ["", "## Лестница моделей", ""]
    out.append(f"Один и тот же короткий промпт, `num_ctx={fmt(payload.get('ladder', {}).get('num_ctx'))}`; "
               "перед каждым шагом предыдущая модель выгружается (`keep_alive=0`).")
    out.append("")
    out.append(table(
        ["Модель", "Параметры, B", "Файл, ГБ", "RAM-пик, ГБ", "VRAM, ГБ", "tok/s", "TTFT, с",
         "prompt tok/s", "Загрузка, с", "Статус"],
        [[f"`{row.get('model')}`", fmt(_params(payload, row.get("model")), 1),
          gb(row.get("size_gb")), gb(row.get("ram_peak_gb")), gb(row.get("vram_gb")),
          fmt(row.get("eval_tps"), 1), fmt(row.get("ttft"), 1), fmt(row.get("prompt_tps"), 1),
          fmt(row.get("load_s"), 1), status(row)]
         for row in payload.get("ladder", {}).get("rows") or []],
        align="lrrrrrrrrl"))

    out += ["", "## Первый и повторный запуск", ""]
    out.append(table(
        ["Режим", "Загрузка, с", "TTFT, с", "tok/s", "RAM-пик, ГБ", "VRAM, ГБ", "Статус"],
        [[row.get("mode"), fmt(row.get("load_s"), 1), fmt(row.get("ttft"), 1),
          fmt(row.get("eval_tps"), 1), gb(row.get("ram_peak_gb")), gb(row.get("vram_gb")),
          status(row)] for row in (payload.get("startup") or {}).get("rows") or []],
        align="lrrrrrl"))

    out += ["", "## Короткий и длинный промпт", ""]
    out.append(table(
        ["Промпт", "Знаков", "Промпт, ток.", "prompt tok/s", "TTFT, с", "tok/s",
         "RAM-пик, ГБ", "Статус"],
        [[f"`{item.get('id')}` ({item.get('kind')})", fmt(item.get("chars")),
          fmt(item["row"].get("prompt_tokens")), fmt(item["row"].get("prompt_tps"), 1),
          fmt(item["row"].get("ttft"), 1), fmt(item["row"].get("eval_tps"), 1),
          gb(item["row"].get("ram_peak_gb")), status(item["row"])]
         for item in payload.get("speed") or []],
        align="lrrrrrrl"))

    out += ["", "## Контекст 32k на 14B и 32B", ""]
    out.append("Проверка аппаратной границы контекста: KV-кэш поверх весов вытесняет слои в CPU.")
    out.append("")
    out.append(table(
        ["Модель", "Свободно RAM до, ГБ", "RAM-пик, ГБ", "VRAM, ГБ", "tok/s", "TTFT, с",
         "Загрузка, с", "Статус"],
        [[f"`{item.get('model')}`", gb(item.get("ram_free_before_gb")),
          gb(item["row"].get("ram_peak_gb")), gb(item["row"].get("vram_gb")),
          fmt(item["row"].get("eval_tps"), 1), fmt(item["row"].get("ttft"), 1),
          fmt(item["row"].get("load_s"), 1), status(item["row"])]
         for item in payload.get("big_context") or []],
        align="lrrrrrrl"))

    out += ["", "## Границы", ""]
    out.append(table(
        ["Граница", "Значение", "Чем подтверждено"],
        [[item.get("name"), item.get("value"), item.get("basis")]
         for item in payload.get("boundaries") or []],
        align="lll"))

    out += ["", "## Итог", ""]
    for line in payload.get("summary") or []:
        out.append(f"- {line}")

    out += ["", "## Как мерили", ""]
    for note in payload.get("notes") or []:
        out.append(f"- {note}")
    out.append("")
    return "\n".join(out)


def _params(payload: dict, tag: str) -> float | None:
    """Параметры модели в миллиардах: реестр payload, иначе разбор тега."""
    for item in payload.get("models") or []:
        if item.get("tag") == tag:
            return item.get("params_b")
    match = _TAG_SIZE.search(tag or "")
    return float(match.group(1)) if match else None


def normalise(text: str) -> str:
    """Текст без хвостовых пробелов и лишних пустых строк — для сверки отчёта."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    return "\n".join(lines).strip()
