"""День 26 — запуск локальной LLM и бюджет железа.

Окно 26.1 — рантайм, модули и проверки без модели; окно 26.2 — полный прогон:
запросы разной сложности, лестница контекста, лестница моделей, первый/повторный
запуск, короткий и длинный промпт, контекст 32k на 14B/32B, границы железа.

    .\\.venv\\Scripts\\python.exe day26_local_llm.py --demo --only hardware
    .\\.venv\\Scripts\\python.exe day26_local_llm.py --demo --only connect
    .\\.venv\\Scripts\\python.exe day26_local_llm.py --demo --only prompts
    .\\.venv\\Scripts\\python.exe day26_local_llm.py --demo
    .\\.venv\\Scripts\\python.exe day26_local_llm.py --demo --only report

`--only hardware` — проба CPU/RAM/GPU/диска (VRAM по nvidia-smi, не WMI).
`--only connect` — health Ollama, скачанные модели, их размеры и загруженное сейчас.
`--only prompts` — проверка набора `local_eval/prompts.json` без модели.
`--only report` — пересборка Markdown из последнего `results/day26_*.json` без модели.
Полный `--demo` пишет `results/day26_<время>.md` и `.json`; проверки без модели
печатают только в консоль и файлов не пишут.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from config import Settings, load_settings
from local_llm import models, report
from local_llm.hardware import probe, ram_free_gb
from local_llm.measure import context_ladder, measure_request, model_ladder, startup_runs
from local_llm.runtime import OllamaClient

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PROMPTS_FILE = ROOT / "local_eval" / "prompts.json"

SPEED_PROMPT = "Напиши три предложения о пользе утренней прогулки."
NUM_PREDICT = {"easy": 128, "medium": 256, "hard": 512}
SPEED_TOKENS = 128
LADDER_TOKENS = 48
CONTEXT_TOKENS = 64
BIG_CONTEXT_TOKENS = 32
STARTUP_TOKENS = 24
SLOW_TTFT = 10.0
_TAG_SIZE = re.compile(r":(\d+(?:\.\d+)?)b", re.IGNORECASE)


def run_hardware() -> int:
    """Проба железа и короткая сводка: что за машина и сколько памяти под модели."""
    info = probe()
    print("Железо машины (проба из local_llm/hardware.py):")
    print(f"  CPU:      {info.cpu}")
    print(f"  ядра:     {info.cores} физических / {info.threads} логических")
    print(f"  RAM:      {info.ram_total_gb:.1f} ГБ, свободно {info.ram_free_gb:.1f} ГБ")
    if info.gpu:
        print(f"  GPU:      {info.gpu}")
        print(f"  VRAM:     {info.vram_total_gb:.2f} ГБ, свободно {info.vram_free_gb:.2f} ГБ "
              f"(nvidia-smi, не WMI)")
    else:
        print("  GPU:      nvidia-smi не найден — считаем, что только CPU")
    print(f"  диск:     {info.disk_free_gb:.0f} ГБ свободно")
    print()
    print("Базовые ориентиры Дня 26:")
    print(f"  базовая модель: {models.BASE_TAG} (~4,7 ГБ, VRAM целиком)")
    print("  лестница 0.5B → 32B: до 32B влезает в RAM и уезжает в CPU-offload")
    print("  лимит контекста qwen2.5: 32k обученных токенов, дальше Ollama клампит")
    if info.vram_total_gb and abs(info.vram_total_gb - 12.0) > 1.0:
        print(f"  внимание: VRAM {info.vram_total_gb:.2f} ГБ — сверьте с nvidia-smi")
    return 0


def run_connect(settings: Settings) -> int:
    """Связь с Ollama: health, /api/tags, /api/ps и размеры файлов моделей."""
    client = OllamaClient(settings.ollama_url)
    print(f"Ollama: {settings.ollama_url} (версия {client.version() or '—'})")
    if not client.health():
        print("  сервер не отвечает. Запустите Ollama (ollama serve или приложение).")
        return 1
    print("  health: отвечает")
    tags = client.tags()
    print(f"  скачано моделей: {len(tags)}")
    for spec in models.with_sizes(models.all_specs(), tags):
        present = models.is_installed(spec, tags)
        mark = "есть " if present else "нет  "
        size = f"{spec.size_gb:5.1f} ГБ" if present else "     —   "
        role = {"base": "база", "ladder": "лестница", "embed": "эмбеддинги"}.get(spec.role, spec.role)
        print(f"    {mark} {size}  {spec.tag:40s} {role}")
    extra = [item.get("name") or item.get("model") for item in tags
             if models.find(item.get("name") or "") is None]
    if extra:
        print(f"  вне реестра: {', '.join(str(name) for name in extra)}")
    loaded = client.ps()
    print(f"  загружено сейчас: {len(loaded)}")
    for item in loaded:
        name = item.get("name") or item.get("model")
        vram = int(item.get("size_vram") or 0) / report.GB
        total = int(item.get("size") or 0) / report.GB
        print(f"    {name}: {total:.1f} ГБ всего, {vram:.1f} ГБ в VRAM")
    missing = [spec.tag for spec in models.ladder() if not models.is_installed(spec, tags)]
    if missing:
        print("  не хватает для прогона лестницы: " + ", ".join(missing[:4])
              + (" …" if len(missing) > 4 else ""))
    return 0


def run_prompts() -> int:
    """Проверка набора `local_eval/prompts.json`: состав, длины и русский текст."""
    if not PROMPTS_FILE.exists():
        print(f"нет файла {PROMPTS_FILE.relative_to(ROOT)} — его пишет субагент (§6.2).")
        return 1
    data = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    entries = data.get("entries") or []
    problems: list[str] = []
    if len(entries) < 5:
        problems.append(f"записей {len(entries)}, нужно ≥ 5 (3 сложности + короткий и длинный)")
    complexities = {entry.get("complexity") for entry in entries}
    if not {"easy", "medium", "hard"} <= complexities:
        problems.append(f"нет всех сложностей easy/medium/hard: {sorted(complexities)}")
    speeds = [entry for entry in entries if entry.get("kind") == "speed"]
    shorts = [entry for entry in speeds if entry.get("length") == "short"]
    longs = [entry for entry in speeds if entry.get("length") == "long"]
    if not shorts or not longs:
        problems.append("нужны короткий и длинный промпт для замера скорости (kind=speed)")
    for entry in entries:
        text = (entry.get("text") or "").strip()
        if not text:
            problems.append(f"{entry.get('id')}: пустой текст")
        elif not any("а" <= char.lower() <= "я" or char.lower() == "ё" for char in text):
            problems.append(f"{entry.get('id')}: текст не похож на русский")
    if longs and len((longs[0].get("text") or "")) < 600:
        problems.append(f"длинный промпт короче 600 знаков ({len(longs[0].get('text') or '')})")
    print(f"Набор {PROMPTS_FILE.relative_to(ROOT)}: записей {len(entries)}")
    for entry in entries:
        text = (entry.get("text") or "").strip()
        print(f"  {entry.get('id', '?'):14s} {entry.get('complexity', '?'):6s} "
              f"{entry.get('kind', '?'):5s} {entry.get('length', '?'):5s} {len(text):5d} зн.")
    if problems:
        print("Ошибки набора:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("Набор корректен: 3 сложности, короткий и длинный промпт на месте.")
    return 0


def _row_dict(row) -> dict:
    """Строка замера в JSON: ответ обрезается до фрагмента для отчёта."""
    data = asdict(row)
    data["size_gb"] = round(row.size_gb, 2)
    data["text"] = (data.get("text") or "")[:600]
    return data


def _bounded(value) -> str:
    """Размер модели в миллиардах параметров; прочерк, если не измеряли."""
    if not value:
        return "—"
    text = f"{value:.1f}".rstrip("0").rstrip(".")
    return text.replace(".", ",") + "B"


def _params_of(payload: dict, tag: str) -> float | None:
    """Параметры модели по реестру payload, иначе — разбор тега (`:7b-…`)."""
    for item in payload.get("models") or []:
        if item.get("tag") == tag:
            return item.get("params_b")
    match = _TAG_SIZE.search(tag or "")
    return float(match.group(1)) if match else None


def _print_row(row) -> None:
    """Одна строка прогресса в консоль (модули сами не печатают)."""
    if row.ok:
        state = "ок"
    else:
        state = "отказ: " + (row.error.split("\n")[0][:110])
    ctx = f"{row.num_ctx:5d}" if row.num_ctx else "  —  "
    print(f"    {row.model:34s} ctx={ctx} tok/s={row.eval_tps:6.1f} ttft={row.ttft:5.1f} "
          f"RAM={row.ram_peak_gb:5.1f} VRAM={row.vram_gb:5.1f} load={row.load_s:5.1f} {state}",
          flush=True)


def _unload_all(client: OllamaClient) -> None:
    """Выгружает все модели из памяти перед этапом: замер не должен видеть соседей."""
    try:
        loaded = client.ps()
    except Exception:
        return
    for item in loaded:
        name = item.get("name") or item.get("model")
        if not name:
            continue
        try:
            client.unload(name)
        except Exception:
            pass


def _stage(payload: dict, title: str, action) -> None:
    """Этап прогона: заголовок, работа; сбой этапа не убивает отчёт."""
    print(f"\n>> {title}", flush=True)
    try:
        action()
    except Exception as exc:  # сбой этапа — заметка и отчёт с тем, что успели
        payload["notes"].append(f"Этап «{title}»: сбой — {exc}")
        print(f"    сбой этапа: {exc}", flush=True)


def analyse(payload: dict) -> dict:
    """Границы железа из строк payload: только цифры, без запуска модели.

    Вызывается и в прогоне, и в `--only report`: отчёт и выводы пересчитываются
    из JSON, поэтому проверить их можно без Ollama.
    """
    speed = {item.get("id"): item.get("row") or {} for item in payload.get("speed") or []}
    baseline = float((speed.get("speed_short") or {}).get("eval_tps") or 0.0)
    slow_tps = round(baseline / 2, 1) if baseline else 0.0

    ctx_rows = (payload.get("context") or {}).get("rows") or []
    fast_ctx = [row["num_ctx"] for row in ctx_rows
                if row.get("ok") and row.get("eval_tps", 0) >= slow_tps
                and row.get("ttft", 0) <= SLOW_TTFT]
    max_ctx_fast = max(fast_ctx) if fast_ctx else None
    ctx32 = next((row for row in ctx_rows if row.get("num_ctx") == models.CTX_QWEN), None)

    ladder_rows = (payload.get("ladder") or {}).get("rows") or []
    ok_rows = [row for row in ladder_rows if row.get("ok")]
    fast_rows = [row for row in ok_rows
                 if row.get("eval_tps", 0) >= slow_tps and row.get("ttft", 0) <= SLOW_TTFT]
    ok_sizes = [_params_of(payload, row.get("model")) for row in ok_rows]
    fast_sizes = [_params_of(payload, row.get("model")) for row in fast_rows]
    ok_sizes = [size for size in ok_sizes if size]
    fast_sizes = [size for size in fast_sizes if size]
    max_model_ok = max(ok_sizes) if ok_sizes else None
    max_model_fast = max(fast_sizes) if fast_sizes else None
    offload = next((row for row in ok_rows
                    if row.get("vram_gb", 0.0) + 0.1 < row.get("size_gb", 0.0)), None)
    big_rows = payload.get("big_context") or []
    ram_peak = max((row.get("ram_peak_gb", 0.0)
                    for row in [*ladder_rows, *ctx_rows, *[item.get("row") or {} for item in big_rows]]),
                   default=0.0)

    limits = {
        "baseline_tps": round(baseline, 1),
        "slow_tps": slow_tps,
        "slow_ttft": SLOW_TTFT,
        "max_ctx_fast": max_ctx_fast,
        "max_ctx_checked": max((row.get("num_ctx") or 0 for row in ctx_rows), default=None),
        "model_ctx_limit": models.CTX_QWEN,
        "max_model_ok_b": max_model_ok,
        "max_model_fast_b": max_model_fast,
        "ram_peak_gb": round(ram_peak, 1),
        "ctx32": ctx32,
        "big_context": big_rows,
    }
    boundaries = _boundaries(limits, offload)
    return {"limits": limits, "boundaries": boundaries}


def _boundaries(limits: dict, offload: dict | None) -> list[dict]:
    """Таблица «во что упирается модель» по посчитанным пределам."""
    baseline = limits["baseline_tps"]
    slow = limits["slow_tps"]
    rows = [
        {"name": "Базовый tok/s (7B Q4, короткий промпт)",
         "value": f"{report.fmt(baseline, 1)} tok/s",
         "basis": "speed_short, num_ctx=4096, temperature=0"},
        {"name": "«Заметно тормозит»",
         "value": f"ниже {report.fmt(slow, 1)} tok/s или TTFT > 10 с",
         "basis": "§5.3: половина базового tok/s или ожидание первого токена дольше 10 с"},
        {"name": "«Падает»",
         "value": "отказ 400 (переполнение), OOM, ошибка загрузки",
         "basis": "truncate: false, строки со статусом «отказ»"},
        {"name": "Лимит модели (обученный контекст)",
         "value": f"{report.fmt(limits['model_ctx_limit'])} токенов",
         "basis": "qwen2.5 обучен на 32 768; Ollama клампит num_ctx к обученному"},
    ]
    ctx32 = limits.get("ctx32")
    if ctx32 and ctx32.get("ok"):
        rows.append({
            "name": "Лимит железа по контексту (7B)",
            "value": ("не достигнут: 7B держит 32k"
                      if limits["max_ctx_fast"] == limits["model_ctx_limit"]
                      else f"{report.fmt(limits['max_ctx_fast'])} токенов"),
            "basis": f"32k: {report.fmt(ctx32.get('eval_tps'), 1)} tok/s, "
                     f"VRAM {report.gb(ctx32.get('vram_gb'))} ГБ",
        })
    for item in limits.get("big_context") or []:
        row = item.get("row") or {}
        if row.get("ok"):
            value = (f"{report.fmt(row.get('eval_tps'), 1)} tok/s, "
                     f"VRAM {report.gb(row.get('vram_gb'))} ГБ")
        else:
            value = report.status(row)
        rows.append({
            "name": f"Контекст 32k на {_bounded(item.get('params_b'))}",
            "value": value,
            "basis": "KV-кэш поверх весов; свободно RAM до шага — "
                     f"{report.gb(item.get('ram_free_before_gb'))} ГБ",
        })
    rows.append({
        "name": "Максимальная рабочая модель",
        "value": _bounded(limits["max_model_ok_b"]),
        "basis": "лестница моделей: загрузилась и ответила",
    })
    rows.append({
        "name": "Максимальная модель без заметного торможения",
        "value": _bounded(limits["max_model_fast_b"]),
        "basis": "≥ 50% базового tok/s и TTFT ≤ 10 с",
    })
    if offload:
        rows.append({
            "name": "Первая модель с offload в CPU",
            "value": f"{report.fmt(offload.get('model'))} "
                     f"({report.gb(offload.get('size_gb'))} ГБ весов, "
                     f"{report.gb(offload.get('vram_gb'))} ГБ в VRAM)",
            "basis": "size_vram < размер файла модели",
        })
    rows.append({
        "name": "RAM-пик за прогон",
        "value": f"{report.gb(limits['ram_peak_gb'])} ГБ",
        "basis": "пик занятой RAM системы во время генерации (по токенам)",
    })
    return rows


def build_summary(payload: dict) -> list[str]:
    """Короткий итог для консоли и отчёта: ключевые цифры прогона."""
    limits = payload.get("limits") or {}
    speed = {item.get("id"): item.get("row") or {} for item in payload.get("speed") or []}
    short = speed.get("speed_short") or {}
    long_row = speed.get("speed_long") or {}
    lines = [
        f"Базовая модель 7B Q4: {report.fmt(limits.get('baseline_tps'), 1)} tok/s, "
        f"TTFT {report.fmt(short.get('ttft'), 1)} с; порог «тормозит» — "
        f"{report.fmt(limits.get('slow_tps'), 1)} tok/s или TTFT > 10 с.",
        f"Длинный вход: {report.fmt(long_row.get('prompt_tokens'))} токенов промпта, "
        f"prompt tok/s {report.fmt(long_row.get('prompt_tps'), 1)}, "
        f"TTFT {report.fmt(long_row.get('ttft'), 1)} с, tok/s "
        f"{report.fmt(long_row.get('eval_tps'), 1)}.",
    ]
    ctx32 = limits.get("ctx32")
    if ctx32:
        state = ("работает" if ctx32.get("ok") else report.status(ctx32))
        lines.append(
            f"Контекст 32k на 7B: {state}, {report.fmt(ctx32.get('eval_tps'), 1)} tok/s, "
            f"VRAM {report.gb(ctx32.get('vram_gb'))} ГБ, RAM-пик "
            f"{report.gb(ctx32.get('ram_peak_gb'))} ГБ — лимит модели, не железа.")
    ladder = (payload.get("ladder") or {}).get("rows") or []
    if ladder:
        sizes = []
        for row in ladder:
            sizes.append(f"{_bounded(_params_of(payload, row.get('model')))}: "
                         f"{report.fmt(row.get('eval_tps'), 1)} tok/s")
        lines.append("Лестница моделей — " + "; ".join(sizes) + ".")
    lines.append(
        f"Максимальная рабочая модель — {_bounded(limits.get('max_model_ok_b'))}; "
        f"без заметного торможения — {_bounded(limits.get('max_model_fast_b'))}.")
    big = limits.get("big_context") or []
    if big:
        parts = []
        for item in big:
            row = item.get("row") or {}
            if row.get("ok"):
                parts.append(f"{report.fmt(item.get('params_b'), 0)}B — "
                             f"{report.fmt(row.get('eval_tps'), 1)} tok/s")
            else:
                parts.append(f"{report.fmt(item.get('params_b'), 0)}B — отказ")
        lines.append("Контекст 32k у больших моделей: " + "; ".join(parts) + ".")
    startup = (payload.get("startup") or {}).get("rows") or []
    if len(startup) == 2:
        lines.append(
            f"Загрузка: первый запуск {report.fmt(startup[0].get('load_s'), 1)} с, "
            f"повторный {report.fmt(startup[1].get('load_s'), 1)} с; "
            f"RAM-пик за прогон — {report.gb(limits.get('ram_peak_gb'))} ГБ.")
    return lines


def run_demo(settings: Settings) -> int:
    """Полный прогон Дня 26 с моделью: замеры, лестницы, границы, отчёт и JSON."""
    started = time.perf_counter()
    client = OllamaClient(settings.ollama_url, timeout=900.0)
    if not client.health():
        print(f"Ollama не отвечает по адресу {settings.ollama_url}. Запустите сервер.")
        return 1
    entries = report.load_entries(PROMPTS_FILE) if PROMPTS_FILE.exists() else []
    tasks = [entry for entry in entries if entry.get("kind") == "task"]
    speeds = [entry for entry in entries if entry.get("kind") == "speed"]
    if len(tasks) < 3 or len(speeds) < 2:
        print("Набор local_eval/prompts.json неполон: нужны 3 задачи и 2 промпта на скорость.")
        return 1

    tags = client.tags()
    specs = models.with_sizes(models.all_specs(), tags)
    base_spec = next(spec for spec in specs if spec.tag == models.BASE_TAG)
    if not models.is_installed(base_spec, tags):
        print(f"Нет базовой модели {base_spec.tag}: сделайте ollama pull {base_spec.tag}.")
        return 1
    ladder_specs = [spec for spec in models.with_sizes(models.ladder(), tags)
                    if models.is_installed(spec, tags)]
    missing = [spec.tag for spec in models.ladder() if not models.is_installed(spec, tags)]
    num_ctx = settings.local_num_ctx
    hw = probe()
    info = asdict(hw)

    payload: dict = {
        "day": 26,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "runtime": {"url": settings.ollama_url, "version": client.version()},
        "hardware": info,
        "base_model": base_spec.tag,
        "num_ctx": num_ctx,
        "models": [{"tag": spec.tag, "params_b": spec.params_b, "size_gb": round(spec.size_gb, 2),
                    "role": spec.role, "installed": models.is_installed(spec, tags)}
                   for spec in specs],
        "tasks": [], "speed": [], "context": {}, "ladder": {}, "startup": {},
        "big_context": [], "boundaries": [], "limits": {}, "summary": [], "notes": [],
    }
    payload["notes"].extend([
        "temperature=0, seed=42; num_predict ограничен, длинные ответы могли обрезаться.",
        "RAM-пик — по системе (psutil) на каждый токен стрима; RSS дерева Ollama — справочно: "
        "веса держатся mmap, поэтому RSS при offload мал.",
        "VRAM — size_vram из /api/ps сразу после ответа; сверена с nvidia-smi в окне 26.1.",
        "TTFT включает загрузку модели, если она была в этом запросе (см. столбец «Загрузка»): "
        "на прогретой 7B чистое ожидание первого токена — 0,4–0,5 с.",
        "«Первый запуск» — после keep_alive=0; файловый кэш Windows делает его быстрее "
        "настоящего холодного старта сервера.",
        "Переполнение контекста при truncate: false — HTTP 400, а не молчаливая обрезка.",
        "Клиент переводит localhost в 127.0.0.1: на Windows имя сначала резолвится в ::1, где "
        "Ollama не слушает, и отказ стоит ~2 с на каждый запрос (без этого TTFT на 2 с больше).",
        "Лестница скачана в ..\\LocalLLM\\models заранее, порядок — от меньшей модели к большей.",
    ])
    if missing:
        payload["notes"].append("Не скачаны и пропущены в лестнице: " + ", ".join(missing) + ".")

    def stage_tasks() -> None:
        for entry in tasks:
            text = entry.get("text") or ""
            row = measure_request(client, base_spec, text, num_ctx=num_ctx, mode="task",
                                  num_predict=NUM_PREDICT.get(entry.get("complexity"), 256))
            _print_row(row)
            payload["tasks"].append({"id": entry.get("id"), "complexity": entry.get("complexity"),
                                     "chars": len(text), "answer": row.text,
                                     "row": _row_dict(row)})

    def stage_speed() -> None:
        for entry in speeds:
            text = entry.get("text") or ""
            row = measure_request(client, base_spec, text, num_ctx=num_ctx,
                                  mode=entry.get("length") or "short",
                                  num_predict=SPEED_TOKENS)
            _print_row(row)
            payload["speed"].append({"id": entry.get("id"), "kind": entry.get("length"),
                                     "chars": len(text), "row": _row_dict(row)})

    def stage_context() -> None:
        long_text = next((entry.get("text") or "" for entry in speeds
                          if entry.get("length") == "long"), SPEED_PROMPT)
        rows = context_ladder(client, base_spec, prompt=long_text, num_predict=CONTEXT_TOKENS,
                              on_row=_print_row)
        payload["context"] = {"model": base_spec.tag, "chars": len(long_text),
                              "rows": [_row_dict(row) for row in rows]}

    def stage_startup() -> None:
        cold, warm = startup_runs(client, base_spec, SPEED_PROMPT, num_ctx=num_ctx,
                                  num_predict=STARTUP_TOKENS)
        _print_row(cold)
        _print_row(warm)
        payload["startup"] = {"rows": [_row_dict(cold), _row_dict(warm)]}

    def stage_ladder() -> None:
        if not ladder_specs:
            payload["notes"].append("Лестница моделей пропущена: нет скачанных моделей.")
            return
        _unload_all(client)
        rows = model_ladder(client, ladder_specs, SPEED_PROMPT, num_ctx=num_ctx,
                            num_predict=LADDER_TOKENS, on_row=_print_row)
        payload["ladder"] = {"num_ctx": num_ctx, "rows": [_row_dict(row) for row in rows]}

    def stage_big_context() -> None:
        big = [spec for spec in ladder_specs if spec.params_b >= 14.0]
        if not big:
            payload["notes"].append("14B/32B не скачаны: аппаратная граница контекста не измерена.")
            return
        payload["hardware"]["ram_free_gb_big"] = round(ram_free_gb(), 1)
        free_steps: list[float] = []
        for spec in big:
            _unload_all(client)
            free = round(ram_free_gb(), 1)
            free_steps.append(free)
            print(f"    свободно RAM перед {spec.params_b:g}B: {free:.1f} ГБ", flush=True)
            row = measure_request(client, spec, SPEED_PROMPT, num_ctx=spec.ctx_max,
                                  mode="context", num_predict=BIG_CONTEXT_TOKENS)
            _print_row(row)
            payload["big_context"].append({"model": spec.tag, "params_b": spec.params_b,
                                           "ram_free_before_gb": free, "row": _row_dict(row)})
        if free_steps:
            payload["hardware"]["ram_free_gb_big"] = min(free_steps)
        _unload_all(client)

    _stage(payload, "Запросы разной сложности (7B, три сложности)", stage_tasks)
    _stage(payload, "Короткий и длинный промпт (скорость)", stage_speed)
    _stage(payload, "Лестница контекста 2k → 32k на 7B", stage_context)
    _stage(payload, "Первый и повторный запуск (7B)", stage_startup)
    _stage(payload, "Лестница моделей 0.5B → 32B", stage_ladder)
    _stage(payload, "Контекст 32k на 14B/32B (граница железа)", stage_big_context)

    analysis = analyse(payload)
    payload["limits"] = analysis["limits"]
    payload["boundaries"] = analysis["boundaries"]
    payload["summary"] = build_summary(payload)
    payload["total_s"] = round(time.perf_counter() - started, 1)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload["stamp"] = stamp
    RESULTS.mkdir(exist_ok=True)
    md_path = RESULTS / f"day26_{stamp}.md"
    json_path = RESULTS / f"day26_{stamp}.json"
    md_path.write_text(report.build_markdown(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Итог ===")
    for line in payload["summary"]:
        print(f"  - {line}")
    print(f"  отчёт: {md_path.relative_to(ROOT)}")
    print(f"  JSON:  {json_path.relative_to(ROOT)}")
    return 0


def run_report_check(path: str | None) -> int:
    """Пересборка отчёта из JSON и сверка: цифры отчёта воспроизводятся без модели."""
    json_path = Path(path) if path else report.latest_run(RESULTS)
    if not json_path or not json_path.exists():
        print("Нет JSON прогона в results/: сначала выполните --demo.")
        return 1
    payload = report.load_json(json_path)
    md_path = json_path.with_suffix(".md")
    built = report.build_markdown(payload)
    analysis = analyse(payload)
    if analysis["boundaries"] != payload.get("boundaries"):
        print("Границы пересчитались из JSON иначе, чем в прогоне — проверьте data.")
        return 1
    if not md_path.exists():
        md_path.write_text(built, encoding="utf-8")
        print(f"Отчёт восстановлен из JSON: {md_path.relative_to(ROOT)}")
        return 0
    current = md_path.read_text(encoding="utf-8")
    if report.normalise(current) == report.normalise(built):
        print(f"Отчёт сходится с JSON: {md_path.name} ({len(built.splitlines())} строк).")
        for item in analysis["boundaries"]:
            print(f"  {item['name']}: {item['value']}")
        return 0
    print(f"Отчёт {md_path.name} расходится с JSON: пересоберите его заново из payload.")
    return 1


def build_parser() -> argparse.ArgumentParser:
    """Режимы Дня 26: проверки без модели, полный прогон и сверка отчёта."""
    parser = argparse.ArgumentParser(
        description="День 26: запуск локальной LLM и бюджет железа.")
    parser.add_argument("--demo", action="store_true",
                        help="демо-режим: проверки без файлов в results/ или полный прогон")
    parser.add_argument("--only", choices=("hardware", "connect", "prompts", "report"),
                        help="часть работы: hardware | connect | prompts | report")
    parser.add_argument("--from", dest="from_path",
                        help="JSON прогона для --only report (по умолчанию самый свежий)")
    return parser


def main() -> int:
    """Разбор аргументов: проверки без модели, полный прогон или сверка отчёта."""
    args = build_parser().parse_args()
    if not args.demo:
        print("Скрипт рассчитан на демо-режим: добавьте --demo.")
        return 2
    if args.only == "hardware":
        return run_hardware()
    if args.only == "prompts":
        return run_prompts()
    if args.only == "report":
        return run_report_check(args.from_path)
    settings = load_settings()
    if args.only == "connect":
        return run_connect(settings)
    return run_demo(settings)


if __name__ == "__main__":
    from run_timer import run_timed
    sys.exit(run_timed(main))
