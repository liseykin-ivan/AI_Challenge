"""День 29 — оптимизация локальной модели: матрица вариантов, прогон и отчёт.

План дробной матрицы, оценка бюджета и проверки без модели:
    .\\.venv\\Scripts\\python.exe day29_local_optimize.py --demo --only matrix

Тот же план полного произведения 2×2×3×4 (48 вариантов):
    .\\.venv\\Scripts\\python.exe day29_local_optimize.py --demo --only matrix --full

`--only matrix` не вызывает модель: читает `/api/tags` (наличие и размеры
моделей), кэш retrieval+реранка Дня 28 и локальный индекс (только для сверки
`chunk_id`), планирует варианты и оценивает время прогона. Дополнительно
прогоняет `run_matrix` и `choose_config` на фейковом клиенте: переполнение
2k-варианта (400) должно стать отказом по вопросу, а не падением.

Полный прогон 8 вариантов с моделью и облачным судьёй, отчёт в `results/`:
    .\\.venv\\Scripts\\python.exe day29_local_optimize.py --demo

Пересборка Markdown и выводов из последнего JSON и сверка без модели:
    .\\.venv\\Scripts\\python.exe day29_local_optimize.py --demo --only report

Проверки печатают в консоль и файлов в `results/` не пишут.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from config import Settings, load_settings
from llm_client import LLMError
from local_llm import models, optimize, optimize_report, optimize_run, optimize_summary
from local_llm.optimize import Variant, VariantResult
from local_llm.report import latest_run, load_json, normalise
from local_llm.runtime import OllamaClient
from local_llm.schema import LocalReply, ModelSpec
from rag.report import duration, load_list
from rag.store import IndexStore

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
QUESTIONS_PATH = ROOT / "rag_eval" / "questions.json"
INDEX_PATH = ROOT / "memory" / "local" / "index_local.sqlite"
JUDGE_MODEL = "glm-5.3-flash"

TAG_7B_Q4 = "qwen2.5:7b-instruct-q4_K_M"
TAG_7B_Q8 = "qwen2.5:7b-instruct-q8_0"
TAG_3B_Q4 = "qwen2.5:3b-instruct-q4_K_M"


def _gb(value: float | None) -> str:
    """Гигабайты с запятой; None — прочерк."""
    return "—" if value is None else f"{value:.2f} ГБ".replace(".", ",")


def _seconds(value: float) -> str:
    """Секунды с запятой; минуты и часы — через `rag.report.duration`."""
    if value < 60:
        return f"{value:.1f} с".replace(".", ",")
    return duration(value)


def _resolved_specs(tags: list[dict] | None = None) -> dict[str, ModelSpec]:
    """Четыре модели матрицы с фактическими размерами из `/api/tags`."""
    specs = list(optimize.ALL_SPECS)
    if tags is not None:
        specs = models.with_sizes(specs, tags)
    return {spec.tag: spec for spec in specs}


def plan_variants(full: bool = False, tags: list[dict] | None = None) -> list[Variant]:
    """План дробной матрицы (по умолчанию) или полного произведения 2×2×3×4.

    Дробная матрица покрывает каждую ось опорными точками и сгруппирована по
    модели, чтобы не перезагружать веса между вариантами. Полный режим —
    все сочетания кванта, размера, контекста и шаблона (48 вариантов).
    """
    specs = _resolved_specs(tags)

    def variant(spec: ModelSpec, num_ctx: int, template: str, axis: str) -> Variant:
        key = f"{spec.params_b:g}b-{spec.quant.lower()}-{num_ctx // 1024}k-{template}"
        return Variant(key, spec, num_ctx, template, axis)

    if full:
        plan: list[Variant] = []
        for spec in specs.values():
            for num_ctx in optimize.CONTEXT_SIZES:
                for template in optimize.TEMPLATES:
                    marks = ["контекст"] if num_ctx != 4096 else []
                    if template != "base":
                        marks.append("шаблон")
                    plan.append(variant(spec, num_ctx, template,
                                        "+".join(marks) or "опорная"))
        return plan

    s7q4, s7q8, s3q4 = specs[TAG_7B_Q4], specs[TAG_7B_Q8], specs[TAG_3B_Q4]
    return [
        variant(s7q4, 4096, "base", "опорная"),
        variant(s7q4, 2048, "base", "контекст"),
        variant(s7q4, 8192, "base", "контекст"),
        variant(s7q4, 4096, "structured", "шаблон"),
        variant(s7q4, 4096, "role", "шаблон"),
        variant(s7q4, 4096, "concise", "шаблон"),
        variant(s7q8, 4096, "base", "квант"),
        variant(s3q4, 4096, "base", "размер"),
    ]


def estimate(variants: list[Variant], *, generations: int = 10,
             judged: bool = False) -> dict:
    """Оценка бюджета прогона: генерации × латентность 28.2 + загрузки моделей.

    `generations` — сколько вопросов реально дойдёт до генерации (в кэше Дня 28
    их 9: q10 — пустая выдача). Судья считается отдельно: это сеть, а не
    локальная скорость, и в `--only matrix` он не вызывается.
    """
    tags = [spec.tag for spec in optimize.unique_specs(variants)]
    total = len(variants) * max(0, int(generations))
    gen_seconds = total * optimize.GEN_LATENCY_S
    load_seconds = sum(optimize.LOAD_SECONDS.get(tag, optimize.LOAD_FALLBACK_S)
                       for tag in tags)
    judge_seconds = total * optimize.JUDGE_LATENCY_S if judged else 0.0
    return {"variants": len(variants), "generations_per_variant": generations,
            "generations": total, "model_loads": len(tags), "models": tags,
            "generation_seconds": round(gen_seconds, 1),
            "load_seconds": round(load_seconds, 1),
            "judge_calls": total if judged else 0,
            "local_seconds": round(gen_seconds + load_seconds, 1),
            "total_seconds": round(gen_seconds + load_seconds + judge_seconds, 1)}


def cache_profile(cache: dict) -> dict:
    """Что в кэше: сколько вопросов, у скольких есть выдача, какие пустые.

    `generating` — вопросы, которые дойдут до генерации; `empty_ids` — пустая
    выдача (q10), её ни один вариант не преодолеет: это потолок retrieval.
    """
    questions = cache.get("questions") or {}
    order = list(cache.get("order") or questions)
    counts = {qid: len((questions.get(qid) or {}).get("hits") or []) for qid in order}
    return {"path": str(optimize.RETRIEVAL_CACHE.relative_to(ROOT)),
            "generated_at": cache.get("generated_at", ""),
            "questions": len(order),
            "generating": sum(1 for qid in order if counts.get(qid)),
            "empty_ids": [qid for qid in order if not counts.get(qid)],
            "fragment_counts": counts}


def run_plan(settings: Settings, *, full: bool = False) -> int:
    """План вариантов, наличие моделей и кэша, оценка времени без модели."""
    print("День 29 · матрица вариантов оптимизации локальной модели (без модели)")
    client = OllamaClient(settings.ollama_url, timeout=900.0)
    tags = client.tags() if client.health() else []
    if not tags:
        print(f"Ollama не отвечает по адресу {settings.ollama_url}: проверка моделей невозможна.")
        return 1

    variants = plan_variants(full, tags)
    specs = optimize.unique_specs(variants)
    print(f"План: {'полное произведение 2×2×3×4' if full else 'дробная матрица'} — "
          f"{len(variants)} вариантов, {len(specs)} модели, шаблоны: "
          f"{', '.join(optimize.TEMPLATES)}")
    print("Модели:")
    missing: list[str] = []
    for spec in specs:
        installed = models.is_installed(spec, tags)
        if not installed:
            missing.append(spec.tag)
        print(f"  {spec.tag:32s} {_gb(spec.size_gb):>10s}  "
              f"{'есть' if installed else 'НЕТ — ollama pull ' + spec.tag}")
    problems = [f"нет моделей: {', '.join(missing)}"] if missing else []

    cache = optimize.load_retrieval()
    profile = cache_profile(cache)
    if not profile["questions"]:
        problems.append(f"нет кэша retrieval+реранка {profile['path']}")
        print(f"Кэш retrieval: {profile['path']} — НЕТ. "
              f"Сначала `day28_local_rag.py --demo`.")
    else:
        print(f"Кэш retrieval: {profile['path']} ({profile['generated_at']}), "
              f"{profile['questions']} вопросов, с генерацией {profile['generating']}; "
              f"пусто: {', '.join(profile['empty_ids']) or '—'}")
        print("  фрагменты по вопросам: " + ", ".join(
            f"{qid} {count}" for qid, count in profile["fragment_counts"].items()))

    store = None
    coverage = None
    if INDEX_PATH.is_file() and profile["questions"]:
        store = IndexStore.open(INDEX_PATH)
        known = {chunk.chunk_id for chunk in store.chunks}
        lost = [row.get("chunk_id") for item in (cache.get("questions") or {}).values()
                for row in item.get("hits") or []
                if row.get("chunk_id") and row.get("chunk_id") not in known]
        if lost:
            problems.append(f"{len(lost)} chunk_id кэша нет в локальном индексе")
        else:
            print(f"Индекс: {INDEX_PATH.relative_to(ROOT)}, {len(store.chunks)} фрагментов; "
                  f"все chunk_id кэша на месте.")
            coverage = optimize_run.cache_coverage(
                cache, store, load_list(QUESTIONS_PATH, "questions"))
    elif profile["questions"]:
        problems.append(f"нет локального индекса {INDEX_PATH.relative_to(ROOT)}")

    print()
    _print_variants(variants, full=full)
    print()
    local = estimate(variants, generations=profile["generating"] or 0)
    latency = f"{optimize.GEN_LATENCY_S:.2f}".replace(".", ",")
    print(f"Оценка времени: {local['variants']} вариантов × "
          f"{local['generations_per_variant']} генераций = {local['generations']} генерации × "
          f"{latency} с + загрузки моделей {_seconds(local['load_seconds'])} ≈ "
          f"{_seconds(local['local_seconds'])} без судьи")
    with_judge = estimate(variants, generations=profile["generating"] or 0, judged=True)
    print(f"  с облачным судьёй (+{with_judge['judge_calls']} × "
          f"{_seconds(optimize.JUDGE_LATENCY_S)}) ≈ {_seconds(with_judge['total_seconds'])}")
    if not full:
        full_plan = estimate(plan_variants(True, tags),
                             generations=profile["generating"] or 0, judged=True)
        print(f"Полный режим (--full): {full_plan['variants']} вариантов × "
              f"{full_plan['generations_per_variant']} = {full_plan['generations']} "
              f"генераций + {full_plan['model_loads']} загрузки ≈ "
              f"{_seconds(full_plan['local_seconds'])} без судьи; с судьёй ≈ "
              f"{_seconds(full_plan['total_seconds'])}")
    if coverage:
        print(f"Потолок кэша: жёсткий {coverage['ceiling']}/"
              f"{profile['questions']} — {', '.join(coverage['hard_ids'])} "
              f"(пустая выдача и вопросы без фактов в выдаче); q09 — отказ "
              f"генерации при найденной улике. Ориентир §7.4 (~8/10) — с облачной "
              f"выдачей Дня 28. 2k даст 400 на q03/q05 (промпты 2 641/2 639 "
              f"токенов) — это отказ по вопросу, а не падение.")
    else:
        print("Потолок кэша: q10 — пустая выдача, q07/q08 — нет фактов в выдаче, "
              "q09 — отказ генерации; 2k даст 400 на q03/q05 — это отказ по "
              "вопросу, а не падение.")

    checks = _self_check(store, cache) if store is not None else []
    if checks:
        print()
        for name, ok, note in checks:
            print(f"  {'ок  ' if ok else 'ОШИБКА'} {name}" + (f" — {note}" if note else ""))
        passed = sum(1 for _, ok, _ in checks if ok)
        print(f"Проверки без модели: {passed}/{len(checks)}.")
        if passed != len(checks):
            problems.append(f"самопроверки: {passed}/{len(checks)}")

    if problems:
        print("\nНе готово к прогону:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("Готово: план валиден, модели и кэш на месте, шаблоны определены.")
    return 0


def _print_variants(variants: list[Variant], *, full: bool) -> None:
    """Короткий список вариантов: дробный — построчно, полный — по осям."""
    print("Варианты:")
    if full:
        for spec in optimize.unique_specs(variants):
            count = sum(1 for variant in variants if variant.spec.tag == spec.tag)
            print(f"  {spec.tag:32s} {_gb(spec.size_gb):>10s}  {count} вариантов")
        print("  контексты: " + ", ".join(
            f"{size // 1024}k — {sum(1 for v in variants if v.num_ctx == size)}"
            for size in optimize.CONTEXT_SIZES))
        return
    for number, variant in enumerate(variants, 1):
        template = optimize.TEMPLATES[variant.template]
        print(f"  {number}. {variant.key:24s} {_gb(variant.spec.size_gb):>10s}  "
              f"ctx {variant.num_ctx:5d}  {variant.template:10s} "
              f"({variant.axis}; {template.title})")


def _self_check(store: IndexStore, cache: dict) -> list[tuple[str, bool, str]]:
    """Проверить `run_matrix`, отказ 2k (400) и `choose_config` на фейках."""
    checks: list[tuple[str, bool, str]] = []
    questions = load_list(QUESTIONS_PATH, "questions")[:2]

    def check(name: str, ok: bool, note: str = "") -> None:
        checks.append((name, ok, note))

    variants = plan_variants()
    fake = _MatrixFake(variants)
    try:
        results = optimize.run_matrix(fake, variants, questions,
                                      retrieval=cache, store=store)
    except Exception as error:  # самопроверка должна сообщить, а не упасть
        check("run_matrix на фейковом клиенте", False, f"{type(error).__name__}: {error}")
        results = []
    if results:
        check("run_matrix на фейковом клиенте: все варианты",
              all(isinstance(result, VariantResult) for result in results)
              and [result.key for result in results] == [v.key for v in variants],
              f"вариантов: {len(results)}")
        tight = [result for result in results if result.num_ctx == 2048]
        expected = [question["id"] for question in questions]
        check("2k: 400 — отказ по вопросу, не падение",
              len(tight) == 1 and tight[0].overflow_ids == expected,
              f"overflow: {', '.join(tight[0].overflow_ids) if tight else '—'}")
        others = [result for result in results if result.num_ctx != 2048]
        check("4k/8k: переполнения нет",
              all(not result.overflow_ids for result in others),
              f"отказов 400: {sum(len(r.overflow_ids) for r in others)}")

    synthetic = [
        VariantResult("a", "m", "Q4", 7.0, 4096, "base", correct=5, total=10,
                      ram_peak_gb=5.0, eval_tps=80.0),
        VariantResult("b", "m", "Q4", 7.0, 4096, "base", correct=5, total=10,
                      ram_peak_gb=4.5, eval_tps=70.0),
        VariantResult("c", "m", "Q4", 7.0, 4096, "base", correct=5, total=10,
                      ram_peak_gb=4.5, eval_tps=90.0),
        VariantResult("d", "m", "Q4", 7.0, 4096, "base", correct=6, total=10,
                      ram_peak_gb=9.0, eval_tps=10.0),
    ]
    check("choose_config: качество важнее RAM и скорости",
          optimize.choose_config(synthetic).key == "d", "выбран вариант с 6/10")
    check("choose_config: при равенстве — RAM, затем tok/s",
          optimize.choose_config(synthetic[:3]).key == "c", "выбран дешёвый и быстрый")

    hits = optimize.hits_from_cache(cache, store, questions[0]["id"])
    check("кэш → Hit с текстом индекса",
          bool(hits) and all(hit.chunk.text for hit in hits),
          f"{questions[0]['id']}: {len(hits)} фрагментов")
    return checks


class _MatrixFake:
    """Фейковый Ollama: валидный JSON, 400 при переполнении 2k, как настоящий сервер."""

    def __init__(self, variants: list[Variant]):
        self.specs = {variant.spec.tag: variant.spec for variant in variants}
        self.loaded: dict[str, int] = {}
        self.calls = 0

    def tags(self) -> list[dict]:
        return [{"name": spec.tag, "model": spec.tag, "size": spec.file_bytes}
                for spec in self.specs.values()]

    def ps(self) -> list[dict]:
        return [{"name": tag, "model": tag, "size_vram": vram}
                for tag, vram in self.loaded.items()]

    def load(self, model: str, *, keep_alive=None) -> None:
        spec = self.specs.get(model)
        self.loaded.setdefault(model, spec.file_bytes if spec else 0)

    def unload(self, model: str) -> None:
        self.loaded.pop(model, None)

    def chat(self, messages, *, model: str, stream: bool = False, options=None,
             format=None, keep_alive=None, on_token=None, cancel=None,
             truncate: bool = False, on_retry=None) -> LocalReply:
        self.calls += 1
        options = dict(options or {})
        if int(options.get("num_ctx") or 0) == 2048:
            raise LLMError("400 Bad Request: the input length exceeds the available "
                           "context size", status=400)
        text = json.dumps({"known": True, "answer": "Тестовый ответ",
                           "sources": [], "quotes": []}, ensure_ascii=False)
        if on_token:
            on_token(text)
        return LocalReply(text=text, model=model,
                          usage={"prompt_tokens": 100, "completion_tokens": 10},
                          latency=0.01, ttft=0.0, load_s=0.0, eval_tps=100.0,
                          prompt_tps=0.0, finish_reason="stop", raw={})


def run_demo(settings: Settings, *, full: bool = False) -> int:
    """Полный прогон матрицы с моделью и судьёй; отчёт и выводы в `results/`."""
    print("День 29 · оптимизация локальной модели: матрица вариантов")
    client = OllamaClient(settings.ollama_url, timeout=900.0)
    if not client.health():
        print(f"Ollama не отвечает по адресу {settings.ollama_url}.")
        return 1
    tags = client.tags()
    variants = plan_variants(full, tags)
    print(f"План: {'полное произведение 48 вариантов' if full else 'дробная матрица'}, "
          f"{len(variants)} вариантов; судья `{JUDGE_MODEL}`.")
    try:
        payload = optimize_run.run(settings, variants, progress=print)
    except Exception as error:  # понятная причина вместо трассы на весь экран
        print(f"Прогон не выполнен: {type(error).__name__}: {error}")
        return 1

    RESULTS_DIR.mkdir(exist_ok=True)
    json_path = RESULTS_DIR / f"day29_{payload['stamp']}.json"
    md_path = json_path.with_suffix(".md")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    md_path.write_text(optimize_report.build_markdown(payload), encoding="utf-8")
    conclusions_path = RESULTS_DIR / "day29_conclusions.md"
    conclusions_path.write_text(optimize_report.build_conclusions(payload),
                                encoding="utf-8")
    print()
    for line in optimize_summary.summary_lines(payload):
        print(line)
    problems = optimize_summary.validate(payload)
    print(f"\nСверка: {'сходится' if not problems else 'расхождения'}; "
          f"файлов: {md_path.name}, {json_path.name}, {conclusions_path.name}.")
    for problem in problems:
        print(f"  - {problem}")
    print(f"Итог: {duration(payload['timing']['total'])}, отчёт "
          f"{md_path.relative_to(ROOT)}.")
    return 0 if not problems else 1


def run_report() -> int:
    """Пересобрать Markdown и выводы из последнего JSON и сверить без модели."""
    json_path = latest_run(RESULTS_DIR, "day29_")
    if json_path is None:
        print("Нет JSON прогона Дня 29 в results/: сначала выполните --demo.")
        return 1
    payload = load_json(json_path)
    markdown = optimize_report.build_markdown(payload)
    md_path = json_path.with_suffix(".md")
    old = md_path.read_text(encoding="utf-8") if md_path.is_file() else ""
    same = normalise(old) == normalise(markdown)
    if not same:
        md_path.write_text(markdown, encoding="utf-8")
    conclusions_path = RESULTS_DIR / "day29_conclusions.md"
    conclusions_path.write_text(optimize_report.build_conclusions(payload),
                                encoding="utf-8")

    print("День 29 · пересборка отчёта без модели")
    print(f"JSON: {json_path.relative_to(ROOT)}")
    for line in optimize_summary.summary_lines(payload):
        print(line)
    problems = optimize_summary.validate(payload)
    if problems:
        print("Сверка не прошла:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"Сверка: {'Markdown сходится с JSON' if same else 'Markdown пересобран'}; "
          f"все {len(payload.get('variants') or [])} вариантов покрыты, средние "
          f"tok/s/TTFT — только по генерациям.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Режимы Дня 29: план без модели, полный прогон и отчёт из JSON."""
    parser = argparse.ArgumentParser(description="День 29: оптимизация локальной LLM.")
    parser.add_argument("--demo", action="store_true", help="демо-режим проверки")
    parser.add_argument("--only", choices=("matrix", "report"),
                        help="часть работы: matrix — план без модели, report — отчёт из JSON")
    parser.add_argument("--full", action="store_true",
                        help="полное произведение 2×2×3×4 (48 вариантов, нужно согласие)")
    return parser


def main() -> int:
    """Выполнить выбранную часть; без `--only` — полный прогон с моделью."""
    args = build_parser().parse_args()
    if not args.demo:
        print("Скрипт рассчитан на демо-режим: добавьте --demo.")
        return 2
    if args.only == "matrix":
        return run_plan(load_settings(), full=args.full)
    if args.only == "report":
        return run_report()
    return run_demo(load_settings(), full=args.full)


if __name__ == "__main__":
    from run_timer import run_timed
    sys.exit(run_timed(main))
