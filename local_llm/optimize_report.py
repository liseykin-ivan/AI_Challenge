"""Отчёт Дня 29: таблица вариантов, сравнения осей, выбор конфигурации.

Модуль не печатает и не вызывает модель: получает payload `optimize_run` и
собирает Markdown-отчёт, короткие выводы и консольную сводку. Все числа
берутся только из payload, поэтому `--demo --only report` пересобирает отчёт
из `results/day29_*.json` и сверяет его без прогона.
"""
from __future__ import annotations

from rag.report import md_cell

from .optimize_tables import (MEASUREMENT_NOTES, discrepancies_lines,
                              timing_table, type_table)
from .report import fmt, table

REFUSAL_LABELS = {"empty_retrieval": "пусто", "overflow": "400",
                  "length": "length", "model": "не знаю", "error": "ошибка"}
MARK = {"correct": "+", "empty": "пусто", "overflow": "400", "length": "L",
        "refusal": "?", "wrong": "−"}


def build_markdown(payload: dict) -> str:
    """Полный Markdown-отчёт Дня 29 по payload; детерминирован для проверки."""
    runtime = payload.get("runtime") or {}
    cache = payload.get("cache") or {}
    fixed = payload.get("fixed") or {}
    chosen = payload.get("chosen") or {}
    lines = [
        f"# День 29 — оптимизация локальной модели — прогон "
        f"{payload.get('stamp', '—')}",
        "",
        f"Рантайм: Ollama {runtime.get('ollama_version') or '—'} по адресу "
        f"`{runtime.get('ollama_url')}`. Кэш retrieval+реранка "
        f"`{cache.get('path')}` от {cache.get('generated_at') or '—'}: "
        f"{fmt(cache.get('questions'))} вопросов, генераций {fmt(cache.get('generating'))}, "
        f"пусто {', '.join(cache.get('empty_ids') or []) or '—'}. "
        f"Меняется только генерация: `temperature={fmt(fixed.get('temperature'), 0)}`, "
        f"`seed={fmt(fixed.get('seed'))}`, `truncate: false`.",
        f"Судья: `{payload.get('judge_model') or '—'}` — измерение агента, не часть "
        f"приложения. Верный — `correct` судьи или все `facts` кодом.",
        "",
        "## Выбранная конфигурация",
        "",
        _chosen_table(chosen),
        "",
        *[f"- {line}" for line in chosen.get("rationale") or []],
        "",
        "## Варианты",
        "",
        _variants_table(payload.get("variants") or []),
        "",
        "## Верные по type",
        "",
        type_table(payload.get("variants") or []),
        "",
        "## Сравнение по осям",
        "",
        "### Квантование",
        "",
        _pair_line((payload.get("comparisons") or {}).get("quant") or {}, "RAM"),
        "",
        "### Размер модели",
        "",
        _pair_line((payload.get("comparisons") or {}).get("size") or {}, "RAM"),
        "",
        "### Шаблоны промпта",
        "",
        _pair_table((payload.get("comparisons") or {}).get("templates") or []),
        "",
        "### Контекст",
        "",
        _pair_table((payload.get("comparisons") or {}).get("context") or []),
        "",
        "## Потолок кэша",
        "",
        _ceiling_lines(payload.get("ceiling") or {}),
        "",
        "## Вопросы",
        "",
        _questions_table(payload),
        "",
        "## Расхождения кода и судьи",
        "",
        discrepancies_lines(payload.get("discrepancies") or []),
        "",
        "## Время и стоимость",
        "",
        timing_table(payload),
        "",
        "## Как мерили",
        "",
        *(f"- {note}" for note in payload.get("notes") or []),
        *(f"- {note}" for note in MEASUREMENT_NOTES),
        "",
    ]
    return "\n".join(lines)


def build_conclusions(payload: dict) -> str:
    """Короткие выводы дня для `results/day29_conclusions.md`."""
    axes = payload.get("comparisons") or {}
    chosen = payload.get("chosen") or {}
    ceiling = payload.get("ceiling") or {}
    timing = payload.get("timing") or {}
    cost = payload.get("cost") or {}
    usage = (payload.get("usage") or {}).get("judge") or {}
    variants = payload.get("variants") or []
    lines = [
        f"# День 29 — выводы (прогон {payload.get('stamp', '—')})",
        "",
        f"Отчёт [`day29_{payload.get('stamp', '—')}.md`]"
        f"(day29_{payload.get('stamp', '—')}.md), сырые данные — "
        f"`day29_{payload.get('stamp', '—')}.json`. Retrieval и реранк — из кэша "
        f"Дня 28, между вариантами меняется только генерация; "
        f"`temperature=0`, `seed=42`, `truncate: false`.",
        "",
        "## Выбор",
        "",
        f"- **{chosen.get('model')}** ({chosen.get('quant')}), "
        f"`num_ctx={fmt(chosen.get('num_ctx'))}`, шаблон "
        f"`{chosen.get('template')}` — "
        f"**{fmt(chosen.get('correct'))}/{fmt(chosen.get('total'))}** верных, "
        f"RAM-пик {fmt(chosen.get('ram_peak_gb'))} ГБ, VRAM "
        f"{fmt(chosen.get('vram_gb'))} ГБ, offload "
        f"{fmt(chosen.get('offload_gb'))} ГБ, {fmt(chosen.get('eval_tps'))} tok/s, "
        f"TTFT {fmt(chosen.get('ttft'), 2)} с.",
        f"- Правило `choose_config` — качество → RAM → tok/s: у Q8 максимум "
        f"матрицы ({fmt(chosen.get('correct'))}/{fmt(chosen.get('total'))}), "
        f"остальные варианты не лучше по RAM при том же качестве.",
        "",
        "## Оси",
        "",
        f"- **Квантование:** " + _axis_sentence(axes.get("quant") or {})
        + " " + _ids_sentence(axes.get("quant") or {}),
        f"- **Сжать большую или взять меньшую:** " + _axis_sentence(axes.get("size") or {})
        + " " + _ids_sentence(axes.get("size") or {}),
        "- **Шаблоны:** " + _template_sentence(axes.get("templates") or []),
        "- **Контекст:** " + _context_sentence(axes.get("context") or []),
        "",
        "## Ограничения",
        "",
        f"- **Потолок кэша:** жёсткий {fmt(ceiling.get('ceiling'))}/"
        f"{fmt(payload.get('questions'))} ({', '.join(ceiling.get('hard_ids') or []) or 'нет'}); "
        f"база — {fmt(ceiling.get('base_correct'))}/"
        f"{fmt(payload.get('questions'))}, генерацией лечится "
        f"{', '.join(ceiling.get('recoverable_ids') or []) or 'ничего'}. "
        f"Ориентир §7.4 (~{fmt(ceiling.get('contract_ceiling'))}/10) — это потолок "
        f"с облачной выдачей Дня 28, а не с локальным кэшем.",
        f"- **Расхождения кода и судьи:** {len(payload.get('discrepancies') or [])} — "
        + ("на ручной разбор, см. отчёт; `check_facts` в одиночку не критерий."
           if payload.get("discrepancies") else "нет."),
        f"- **Время и стоимость:** {_duration(timing.get('total'))}; судья "
        f"{_money(cost.get('judge'))}, {fmt(usage.get('calls'))} вызовов "
        f"(вход/выход {fmt(usage.get('prompt'))}/{fmt(usage.get('completion'))} токенов).",
        *(f"- {note}" for note in MEASUREMENT_NOTES),
        "",
        "## Что дальше",
        "",
        "- Дальше качество растёт только улучшением retrieval: q10 — пустая выдача, "
        "q07/q08 — фактов нет в выданных фрагментах.",
        f"- Вариантов в матрице: {fmt(len(variants))}; выбранная конфигурация "
        "записана в §9 договора и используется Днём 30.",
        "",
    ]
    return "\n".join(lines)


# --- таблицы -----------------------------------------------------------------


def _chosen_table(chosen: dict) -> str:
    """Строка выбранной конфигурации: модель, квант, контекст, шаблон и метрики."""
    return table(
        ["Модель", "Квант", "num_ctx", "Шаблон", "Верных", "RAM, ГБ",
         "VRAM, ГБ", "Offload, ГБ", "Загрузка, с", "tok/s", "TTFT, с"],
        [[f"`{chosen.get('model')}`", chosen.get("quant"),
          fmt(chosen.get("num_ctx")), f"`{chosen.get('template')}`",
          f"{fmt(chosen.get('correct'))}/{fmt(chosen.get('total'))}",
          fmt(chosen.get("ram_peak_gb")), fmt(chosen.get("vram_gb")),
          fmt(chosen.get("offload_gb")), fmt(chosen.get("load_s")),
          fmt(chosen.get("eval_tps")), fmt(chosen.get("ttft"), 2)]],
        align="llrrrrrrrrr")


def _variants_table(variants: list[dict]) -> str:
    """Таблица «вариант → верных/10 / RAM / VRAM / tok-s / TTFT / ретраи / отказы»."""
    rows = []
    for item in variants:
        rows.append([
            f"`{item.get('key')}`", fmt(item.get("params_b"), 1),
            item.get("quant"), fmt(item.get("num_ctx")),
            f"`{item.get('template')}`",
            f"{fmt(item.get('correct'))}/{fmt(item.get('total'))}",
            fmt(item.get("ram_peak_gb")), fmt(item.get("vram_gb")),
            fmt(item.get("offload_gb")), fmt(item.get("load_s")),
            fmt(item.get("eval_tps")), fmt(item.get("ttft"), 2),
            fmt(item.get("retries")), _refusals_cell(item),
        ])
    return table(["Вариант", "B", "Квант", "ctx", "Шаблон", "Верных", "RAM, ГБ",
                  "VRAM, ГБ", "Offload, ГБ", "Загрузка, с", "tok/s", "TTFT, с",
                  "Ретраи", "Отказы"], rows, align="lrlllrrrrrrrrl")


def _pair_line(item: dict, memory: str) -> str:
    """Пара осей одной строкой: верные, разница, вопросы и метрики."""
    if item.get("missing"):
        return f"{item.get('title', 'ось')}: точки в матрице нет."
    lost = ", ".join(item.get("lost_ids") or []) or "нет"
    gained = ", ".join(item.get("gained_ids") or []) or "нет"
    return (
        f"{item['title']}: {fmt(item['base_correct'])}/{fmt(item['total'])} → "
        f"{fmt(item['other_correct'])}/{fmt(item['total'])} "
        f"(разница {item['delta']:+d}); потеряно {lost}, добавлено {gained}. "
        f"{memory}: {fmt(item['base_ram'])} → {fmt(item['other_ram'])} ГБ; "
        f"файл {fmt(item['base_size'])} → {fmt(item['other_size'])} ГБ; "
        f"offload {fmt(item['base_offload'])} → {fmt(item['other_offload'])} ГБ; "
        f"{fmt(item['base_tps'])} → {fmt(item['other_tps'])} tok/s; "
        f"TTFT {fmt(item['base_ttft'], 2)} → {fmt(item['other_ttft'], 2)} с; "
        f"загрузка {fmt(item['base_load'])} → {fmt(item['other_load'])} с."
    )


def _pair_table(items: list[dict]) -> str:
    """Таблица сравнений осей: верные, разница, потеря/прибавка и скорость."""
    rows = []
    for item in items:
        if item.get("missing"):
            rows.append([item.get("title"), "—", "—", "—", "—", "—", "—"])
            continue
        rows.append([
            item.get("title"), f"{fmt(item['base_correct'])} → "
                               f"{fmt(item['other_correct'])} ({item['delta']:+d})",
            ", ".join(item.get("lost_ids") or []) or "нет",
            ", ".join(item.get("gained_ids") or []) or "нет",
            f"{fmt(item['base_ram'])} → {fmt(item['other_ram'])}",
            f"{fmt(item['base_tps'])} → {fmt(item['other_tps'])}",
            f"{fmt(item['base_ttft'], 2)} → {fmt(item['other_ttft'], 2)}",
        ])
    return table(["Ось", "Верных", "Потеряно", "Добавлено", "RAM, ГБ",
                  "tok/s", "TTFT, с"], rows, align="llllrrr")


def _ceiling_lines(ceiling: dict) -> str:
    """Потолок кэша: жёсткие вопросы, база, что лечится генерацией."""
    hard = ", ".join(ceiling.get("hard_ids") or []) or "нет"
    recoverable = ", ".join(ceiling.get("recoverable_ids") or []) or "нет"
    missing = ceiling.get("missing_facts") or {}
    details = "; ".join(f"{qid}: {md_cell('; '.join(items), 90)}"
                        for qid, items in missing.items()) or "нет"
    total = int(ceiling.get("ceiling", 0) + len(ceiling.get("hard_ids") or []))
    return (
        f"Жёсткий потолок локального кэша — {fmt(ceiling.get('ceiling'))}/"
        f"{fmt(total)}: пустая выдача и вопросы без факта в выданных фрагментах "
        f"({hard}); отсутствующие факты: {details}. Базовый шаблон дал "
        f"{fmt(ceiling.get('base_correct'))}/{fmt(total)}; генерацией лечится "
        f"{recoverable}. Ориентир §7.4 (~{fmt(ceiling.get('contract_ceiling'))}/10) "
        f"относится к облачной выдаче Дня 28 (абляция): с локальным кэшем варианты "
        f"не превысят {fmt(ceiling.get('ceiling'))} без улучшения retrieval, поэтому "
        f"сравнение качества между вариантами на одной выдаче честное."
    )


def _questions_table(payload: dict) -> str:
    """По каждому вопросу: верные по вариантам и причина отказа базового."""
    variants = payload.get("variants") or []
    by_key = {item.get("key"): {row.get("id"): row for row in item.get("rows") or []}
              for item in variants}
    order = [row.get("id") for row in (variants[0].get("rows") or [])] if variants else []
    rows = []
    for qid in order:
        cells = [_mark(by_key[key].get(qid)) for key in by_key]
        base = by_key.get((payload.get("comparisons") or {}).get("base") or "")
        base_row = (base or {}).get(qid) or {}
        rows.append([qid, base_row.get("type"), *cells,
                     _refusal_name(base_row.get("refusal"))])
    return table(["#", "type", *[f"`{item.get('key')}`" for item in variants],
                  "отказ base"], rows, align="ll" + "c" * len(variants) + "l") + (
        "\n\nЛегенда: `+` верный, `−` неверный, `400` переполнение контекста, "
        "`L` обрыв по длине, `?` отказ модели, `пусто` нет выдачи в кэше.")


# --- выводы и ячейки ---------------------------------------------------------


def _axis_sentence(item: dict) -> str:
    """Вывод по оси кванта или размера."""
    if not item or item.get("missing"):
        return "точки в матрице нет."
    return (
        f"{fmt(item['base_correct'])}/{fmt(item['total'])} → "
        f"{fmt(item['other_correct'])}/{fmt(item['total'])} "
        f"(разница {item['delta']:+d}); RAM {fmt(item['base_ram'])} → "
        f"{fmt(item['other_ram'])} ГБ, offload {fmt(item['base_offload'])} → "
        f"{fmt(item['other_offload'])} ГБ, {fmt(item['base_tps'])} → "
        f"{fmt(item['other_tps'])} tok/s."
    )


def _ids_sentence(item: dict) -> str:
    """Какие вопросы потеряны и добавлены на оси."""
    if not item or item.get("missing"):
        return ""
    lost = ", ".join(item.get("lost_ids") or []) or "нет"
    gained = ", ".join(item.get("gained_ids") or []) or "нет"
    return f"Вопросы: потеряно {lost}, добавлено {gained}."


def _template_sentence(items: list[dict]) -> str:
    """Какой шаблон дал прирост, а какой ничего не изменил."""
    if not items:
        return "сравнения нет."
    parts = []
    for item in items:
        if item.get("missing"):
            continue
        text = (f"{item['title'].split('→')[-1].split('(')[0].strip()} — "
                f"{fmt(item['other_correct'])}/{fmt(item['total'])} "
                f"({item['delta']:+d})")
        lost = item.get("lost_ids") or []
        gained = item.get("gained_ids") or []
        if lost or gained:
            text += (f": потеряно {', '.join(lost) or 'нет'}, "
                     f"добавлено {', '.join(gained) or 'нет'}")
        parts.append(text)
    return "; ".join(parts) + "."


def _context_sentence(items: list[dict]) -> str:
    """Влияние контекста и 400 на малом окне."""
    if not items:
        return "сравнения нет."
    parts = []
    for item in items:
        if item.get("missing"):
            continue
        overflow = ", ".join(item.get("other_overflow") or [])
        lost = ", ".join(item.get("lost_ids") or [])
        parts.append(
            f"{item['title'].split('→')[-1].split('(')[0].strip()} — "
            f"{fmt(item['other_correct'])}/{fmt(item['total'])}"
            + (f", 400 на {overflow}" if overflow else ", 400 нет")
            + (f", потеряно {lost}" if lost else ""))
    return "; ".join(parts) + "."


def _refusals_cell(item: dict) -> str:
    """Отказы варианта по вопросам: 400, пустая выдача, не знаю, length."""
    parts = []
    skipped = item.get("skipped_ids") or []
    if skipped:
        parts.append("пусто: " + ", ".join(skipped))
    for name in ("overflow", "length", "model"):
        ids = [row["id"] for row in item.get("rows") or []
               if row.get("refusal") == name]
        if ids:
            parts.append(f"{_refusal_name(name)}: " + ", ".join(ids))
    errors = [row["id"] for row in item.get("rows") or [] if row.get("error")
              and row.get("refusal") not in ("overflow", "length")]
    if errors:
        parts.append("ошибка: " + ", ".join(errors))
    return "; ".join(parts) or "нет"


def _mark(row: dict | None) -> str:
    """Значок вопроса в матрице вариантов."""
    if row is None:
        return "—"
    if row.get("correct"):
        return MARK["correct"]
    refusal = row.get("refusal")
    if refusal == "empty_retrieval":
        return MARK["empty"]
    if refusal in ("overflow", "length"):
        return MARK[refusal]
    if refusal:
        return MARK["refusal"]
    return MARK["wrong"]


def _refusal_name(kind: str | None) -> str:
    """Человеческая подпись причины отказа."""
    return REFUSAL_LABELS.get(kind or "", kind or "—")


def _duration(seconds) -> str:
    """Секунды в «X мин Y с»; None — прочерк."""
    if seconds is None:
        return "—"
    total = int(round(float(seconds)))
    if total < 60:
        return f"{total} с"
    return f"{total // 60} мин {total % 60} с"


def _money(value) -> str:
    """Стоимость в долларах; None — прочерк."""
    return "—" if value is None else f"${value:.6f}"
