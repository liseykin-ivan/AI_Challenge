"""Отчёты локального блока: ячейки Markdown, таблицы, наборы и отчёты Дней 26–27.

Модуль общий для Дней 26–30 и ничего не печатает в консоль: скрипт дня собирает
payload (словарь), `build_markdown` / `build_lifecycle_markdown` превращают его
в текст отчёта, а файлы пишет сам скрипт. Числа в отчёте считаются только из
payload, поэтому отчёт можно пересобрать из `results/dayN_*.json` без запуска
модели (`--demo --only report`).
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


def events_text(events: list[dict]) -> str:
    """Подпись событий по запросам: token×N вместо повторов, очередь видна по handle."""
    order: list[int] = []
    sequences: dict[int, list] = {}
    for event in events:
        handle_id = int(event.get("handle") or 0)
        if handle_id not in sequences:
            sequences[handle_id] = []
            order.append(handle_id)
        kind = event.get("type") or "?"
        sequence = sequences[handle_id]
        if kind == "token" and sequence and isinstance(sequence[-1], list):
            sequence[-1][1] += 1
        elif kind == "token":
            sequence.append([kind, 1])
        else:
            sequence.append(kind)

    def render(sequence: list) -> str:
        return ", ".join(f"token×{item[1]}" if isinstance(item, list) else item
                         for item in sequence)

    if len(order) <= 1:
        return render(sequences[order[0]]) if order else "—"
    return "; ".join(f"запрос {handle_id}: {render(sequences[handle_id])}"
                     for handle_id in order)


def build_lifecycle_markdown(payload: dict) -> str:
    """Markdown-отчёт Дня 27 по payload: сценарии, метрики, отказы и вывод."""
    runtime = payload.get("runtime") or {}
    out: list[str] = [
        f"# День 27 — приложение поверх локальной модели — прогон "
        f"{payload.get('generated_at') or '—'}",
        "",
        f"Рантайм: Ollama {runtime.get('version') or '—'} по адресу "
        f"`{runtime.get('url')}`; модель `{payload.get('model')}`, "
        f"`num_ctx={fmt(payload.get('num_ctx'))}`. Реальные сценарии идут на модели, "
        f"отказы `oom`/`broken_stream`/`no_done` — контролируемая инжекция.",
        "",
        "## Сценарии",
        "",
    ]
    rows = []
    for item in payload.get("scenarios") or []:
        status_text = STATUS_OK if item.get("ok") else (
            "ошибка: " + "; ".join(item.get("problems") or [])[:180])
        rows.append([f"`{item.get('id')}`", item.get("title"),
                     "реальная" if item.get("source") == "real" else "инжекция",
                     item.get("message"), _scenario_metrics(item), status_text])
    out.append(table(["Сценарий", "Что проверяли", "Источник", "Поведение",
                      "Метрики", "Статус"], rows, align="llllll"))

    out += ["", "## Последовательность событий", ""]
    for item in payload.get("scenarios") or []:
        out.append(f"- `{item.get('id')}` — {item.get('events')}")

    out += ["", "## Частичный ответ при обрыве", ""]
    partials = [item for item in payload.get("scenarios") or []
                if (item.get("partial") or "").strip()]
    if partials:
        for item in partials:
            text = (item.get("partial") or "").strip().replace("\n", " ")
            out.append(f"- **{item.get('id')}** ({item.get('metrics', {}).get('partial_chars')} "
                       f"знаков): {text[:400]}")
    else:
        out.append("- обрывов с текстом не было")

    out += ["", "## Итог", ""]
    for line in payload.get("summary") or []:
        out.append(f"- {line}")

    out += ["", "## Как мерили", ""]
    for note in payload.get("notes") or []:
        out.append(f"- {note}")
    out.append("")
    return "\n".join(out)


def _scenario_metrics(item: dict) -> str:
    """Метрики сценария одной ячейкой: загрузка, TTFT, tok/s, очередь, отмена."""
    values = item.get("metrics") or {}
    parts: list[str] = []
    if values.get("load_s"):
        parts.append(f"загрузка {fmt(values.get('load_s'), 1)} с")
    if values.get("ttft"):
        parts.append(f"TTFT {fmt(values.get('ttft'), 2)} с")
    if values.get("eval_tps"):
        parts.append(f"{fmt(values.get('eval_tps'), 1)} tok/s")
    if values.get("completion_tokens"):
        parts.append(f"{fmt(values.get('completion_tokens'))} ток.")
    if values.get("queue_wait_s") is not None:
        parts.append(f"очередь {fmt(values.get('queue_wait_s'), 2)} с")
    if values.get("cancel_release_s") is not None:
        parts.append(f"отмена {fmt(values.get('cancel_release_s'), 3)} с")
    if values.get("server_release_s") is not None:
        parts.append(f"раннер освобождён за {fmt(values.get('server_release_s'), 3)} с")
    if values.get("partial_chars"):
        parts.append(f"частично {fmt(values.get('partial_chars'))} зн.")
    return "; ".join(parts) or "—"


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


def analyse(payload: dict) -> dict:
    """Ключевые цифры прогона из сценариев: без модели, для отчёта и проверки."""
    scenarios = payload.get("scenarios") or []
    real = [item for item in scenarios if item.get("source") == "real"]
    injected = [item for item in scenarios if item.get("source") == "injection"]

    def find(kind: str, source: str) -> dict:
        return next((item for item in scenarios
                     if item.get("kind") == kind and item.get("source") == source), {})

    slow = find("slow_load", "real").get("metrics") or {}
    stream = find("stream", "real").get("metrics") or {}
    concurrent = find("concurrent", "real").get("metrics") or {}
    cancel = find("cancel", "real").get("metrics") or {}
    failures = [find(kind, "injection") for kind in
                ("oom", "broken_stream", "no_done")]
    return {
        "real_ok": sum(1 for item in real if item.get("ok")),
        "real_total": len(real),
        "injected_ok": sum(1 for item in injected if item.get("ok")),
        "injected_total": len(injected),
        "load_s": slow.get("load_s"),
        "stream_ttft": stream.get("ttft"),
        "stream_tps": stream.get("eval_tps"),
        "queue_wait_s": concurrent.get("queue_wait_s"),
        "concurrent_tokens": [concurrent.get("completion_tokens"),
                              concurrent.get("second_tokens")],
        "cancel_release_s": cancel.get("cancel_release_s"),
        "server_release_s": cancel.get("server_release_s"),
        "failure_partials": {item.get("kind"): (item.get("metrics") or {}).get("partial_chars")
                             for item in failures},
        "failures_reported": sum(1 for item in failures if item.get("ok")),
    }


def build_summary(payload: dict) -> list[str]:
    """Короткий итог для консоли и отчёта: цифры и поведение приложения."""
    data = payload.get("analysis") or analyse(payload)
    tokens = data.get("concurrent_tokens") or [None, None]
    partials = data.get("failure_partials") or {}
    partial_text = ", ".join(f"{kind} — {fmt(value or 0)} зн."
                             for kind, value in partials.items())
    lines = [
        (f"Сценарии: реальная модель {data.get('real_ok')}/{data.get('real_total')}, "
         f"инжекции {data.get('injected_ok')}/{data.get('injected_total')}."),
        (f"Медленная загрузка: {fmt(data.get('load_s'), 1)} с до ready — "
         f"пользователь видел loading, затем поток."),
        (f"Стриминг: TTFT {fmt(data.get('stream_ttft'), 2)} с, "
         f"{fmt(data.get('stream_tps'), 1)} tok/s — ответ шёл по частям."),
        (f"Очередь: второй запрос ждал {fmt(data.get('queue_wait_s'), 2)} с, "
         f"запросы не пересекались (токенов: {fmt(tokens[0])} и "
         f"{fmt(tokens[1])})."),
        (f"Отмена: клиент отпустил стрим за {fmt(data.get('cancel_release_s'), 3)} с, "
         f"раннер освободился за {fmt(data.get('server_release_s'), 3)} с."),
        (f"Отказы (инжекция): понятные сообщения у {data.get('failures_reported')}/3; "
         f"частичный текст сохранён — {partial_text}"),
    ]
    return lines
