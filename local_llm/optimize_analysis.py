"""Сравнения осей матрицы Дня 29: квант, размер, шаблон, контекст.

Модуль не печатает и не вызывает модель: получает `VariantResult` прогона
или payload отчёта и считает пары «опорный → изменённый»: сколько верных,
какие вопросы потеряны и добавлены, как изменились RAM, VRAM/offload,
tok/s, TTFT и загрузка. Этим пользуются `optimize_run` (payload) и
`optimize_report` (Markdown и выводы). Числа только из уже снятых замеров,
поэтому `--only report` пересобирает отчёт без модели.
"""
from __future__ import annotations

from .optimize import VariantResult
from .report import fmt


def pick(variants: list[VariantResult], *, params_b: float, quant: str,
         num_ctx: int, template: str) -> VariantResult | None:
    """Вариант по осям; None — такой точки в матрице нет."""
    for item in variants:
        if (float(item.params_b) == float(params_b) and item.quant == quant
                and int(item.num_ctx) == int(num_ctx) and item.template == template):
            return item
    return None


def pair(base: VariantResult | None, other: VariantResult | None,
         title: str) -> dict:
    """Пара «опорный → изменённый»: верные, потерянные/добавленные вопросы и метрики."""
    if base is None or other is None:
        return {"title": title, "missing": True}
    lost = [qid for qid in base.correct_ids if qid not in other.correct_ids]
    gained = [qid for qid in other.correct_ids if qid not in base.correct_ids]
    return {
        "title": title, "missing": False,
        "base": base.key, "other": other.key,
        "base_correct": base.correct, "other_correct": other.correct,
        "total": other.total, "delta": other.correct - base.correct,
        "lost_ids": lost, "gained_ids": gained,
        "base_ram": base.ram_peak_gb, "other_ram": other.ram_peak_gb,
        "base_vram": base.vram_gb, "other_vram": other.vram_gb,
        "base_offload": base.offload_gb, "other_offload": other.offload_gb,
        "base_tps": base.eval_tps, "other_tps": other.eval_tps,
        "base_ttft": base.ttft, "other_ttft": other.ttft,
        "base_load": base.load_s, "other_load": other.load_s,
        "base_size": base.size_gb, "other_size": other.size_gb,
        "base_overflow": list(base.overflow_ids),
        "other_overflow": list(other.overflow_ids),
    }


def compare(variants: list[VariantResult]) -> dict:
    """Все оси §7.4: квант 7B Q4/Q8, размер 7B/3B, шаблоны, контекст 2k/4k/8k."""
    base = pick(variants, params_b=7.0, quant="Q4_K_M", num_ctx=4096,
                template="base")
    quant = pair(base, pick(variants, params_b=7.0, quant="Q8_0",
                            num_ctx=4096, template="base"),
                 "квант: 7B Q4_K_M → 7B Q8_0 (4k, base)")
    size = pair(base, pick(variants, params_b=3.0, quant="Q4_K_M",
                           num_ctx=4096, template="base"),
                "размер: 7B Q4_K_M → 3B Q4_K_M (4k, base)")
    templates = []
    for template in ("structured", "role", "concise"):
        templates.append(pair(
            base, pick(variants, params_b=7.0, quant="Q4_K_M", num_ctx=4096,
                       template=template),
            f"шаблон: base → {template} (7B Q4, 4k)"))
    context = []
    for num_ctx in (2048, 8192):
        context.append(pair(
            base, pick(variants, params_b=7.0, quant="Q4_K_M", num_ctx=num_ctx,
                       template="base"),
            f"контекст: 4k → {num_ctx // 1024}k (7B Q4, base)"))
    return {"quant": quant, "size": size, "templates": templates,
            "context": context, "base": base.key if base else ""}


def discrepancies(variants: list[VariantResult]) -> list[dict]:
    """Расхождения кода (`facts`) и судьи: ручной разбор, как в §7 RAG-договора."""
    found: list[dict] = []
    for result in variants:
        for row in result.rows:
            verdict = row.get("judge")
            if verdict is None:  # прогон без судьи: сверять нечего
                continue
            facts_ok = bool((row.get("facts") or {}).get("correct"))
            judge_ok = verdict == "correct"
            if facts_ok == judge_ok:
                continue
            found.append({
                "variant": result.key, "id": row["id"],
                "facts_correct": facts_ok, "judge": verdict,
                "why": row.get("judge_why") or row.get("error") or "",
            })
    return found


def ceiling_note(coverage: dict, base: VariantResult | None) -> dict:
    """Потолок кэша retrieval: жёсткий, база и что лечится генерацией.

    Жёсткий потолок — вопросы без фактов в выдаче и пустая выдача; его
    варианты не превысят без улучшения retrieval. `recoverable_ids` — отказы
    базового шаблона при найденной улике: их может вернуть шаблон или квант.
    Ориентир §7.4 (~8/10) относится к облачной выдаче Дня 28, а не к кэшу.
    """
    hard_ids = list(coverage.get("hard_ids") or [])
    base_refusals = list(base.refusal_ids) if base else []
    skipped = list(base.skipped_ids) if base else []
    recoverable = [qid for qid in base_refusals
                   if qid not in hard_ids and qid not in skipped]
    return {
        "hard_ids": hard_ids,
        "empty_ids": list(coverage.get("empty_ids") or []),
        "missing_facts": dict(coverage.get("missing_facts") or {}),
        "ceiling": int(coverage.get("ceiling") or 0),
        "base_correct": base.correct if base else 0,
        "recoverable_ids": recoverable,
        "contract_ceiling": 8,
    }


def chosen_block(chosen: VariantResult, axes: dict) -> dict:
    """Выбранная конфигурация с обоснованием цифрами по осям."""
    quant = axes.get("quant") or {}
    size = axes.get("size") or {}
    template_gain = [item for item in axes.get("templates") or []
                     if not item.get("missing") and item.get("delta", 0) > 0]
    context_loss = [item for item in axes.get("context") or []
                    if not item.get("missing") and item.get("delta", 0) < 0]
    lines = [
        f"Верных {fmt(chosen.correct)}/{fmt(chosen.total)} — главный критерий §7.4; "
        f"RAM-пик {fmt(chosen.ram_peak_gb)} ГБ, {fmt(chosen.eval_tps)} tok/s, "
        f"TTFT {fmt(chosen.ttft, 2)} с.",
    ]
    if quant and not quant.get("missing"):
        lines.append(
            f"Квант: Q8 дал {fmt(quant['other_correct'])}/{fmt(quant['total'])} против "
            f"{fmt(quant['base_correct'])}/{fmt(quant['total'])} у Q4 "
            f"(разница {quant['delta']:+d}); Q8 занимает "
            f"{fmt(quant['other_size'])} ГБ против {fmt(quant['base_size'])} ГБ и "
            f"offload {fmt(quant['other_offload'])} ГБ против "
            f"{fmt(quant['base_offload'])} ГБ.")
    if size and not size.get("missing"):
        lines.append(
            f"Размер: 3B дал {fmt(size['other_correct'])}/{fmt(size['total'])} против "
            f"{fmt(size['base_correct'])}/{fmt(size['total'])} у 7B (разница "
            f"{size['delta']:+d}), RAM {fmt(size['other_ram'])} против "
            f"{fmt(size['base_ram'])} ГБ, {fmt(size['other_tps'])} против "
            f"{fmt(size['base_tps'])} tok/s.")
    if template_gain:
        lines.append("Прирост шаблона: " + "; ".join(
            f"{item['title']}: {fmt(item['base_correct'])} → "
            f"{fmt(item['other_correct'])}"
            for item in template_gain) + ".")
    else:
        lines.append("Ни один шаблон не прибавил верных против base.")
    if context_loss:
        lines.append("Потеря на контексте: " + "; ".join(
            f"{item['title']}: {fmt(item['base_correct'])} → "
            f"{fmt(item['other_correct'])}"
            for item in context_loss) + ".")
    return {
        "key": chosen.key, "model": chosen.model, "quant": chosen.quant,
        "params_b": chosen.params_b, "num_ctx": chosen.num_ctx,
        "template": chosen.template, "correct": chosen.correct,
        "total": chosen.total, "ram_peak_gb": chosen.ram_peak_gb,
        "vram_gb": chosen.vram_gb, "offload_gb": chosen.offload_gb,
        "eval_tps": chosen.eval_tps, "ttft": chosen.ttft,
        "load_s": chosen.load_s, "rationale": lines,
    }
