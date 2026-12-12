"""Матрица вариантов оптимизации локальной модели (День 29).

Retrieval и реранк берутся из кэша Дня 28: меняется только генерация (квант,
размер, `num_ctx`, шаблон), поэтому 10 вопросов сравнены на одной выдаче.
Шаблоны: `base` (промпт Дня 24 словами), `structured` (json-schema),
`role` (манера Бай Шу), `concise` (краткий ответ). Везде `temperature=0`,
`seed=42`, `truncate: false`: 400 на 2k — отказ по вопросу. Верных — судья или
`facts`; `choose_config` — качество → RAM-пик → tok/s.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from day12_personalization import PRESETS
from rag.evaluate import judge
from rag.facts import check_facts
from rag.report import usage_add, usage_total
from rag.schema import Hit
from rag.store import IndexStore

from . import models
from .hardware import RamSampler
from .rag_local import LocalRagAgent
from .schema import ModelSpec

ROOT = Path(__file__).resolve().parent.parent
LOCAL_DIR = ROOT / "memory" / "local"
INDEX_PATH = LOCAL_DIR / "index_local.sqlite"
RETRIEVAL_CACHE = LOCAL_DIR / "retrieval_cache.json"

GB = 1024 ** 3
CONTEXT_SIZES = (2048, 4096, 8192)
# Латентность одной генерации 28.2 (полный конфиг, 7B Q4) и загрузки после
# выгрузки (День 26: 4,9 с у 7B, 3B быстрее) — для оценки времени в 29.1.
GEN_LATENCY_S = 3.41
JUDGE_LATENCY_S = 3.9
LOAD_SECONDS = {
    "qwen2.5:7b-instruct-q4_K_M": 4.9,
    "qwen2.5:7b-instruct-q8_0": 5.6,
    "qwen2.5:3b-instruct-q4_K_M": 2.4,
    "qwen2.5:3b-instruct-q8_0": 2.8,
}
LOAD_FALLBACK_S = 5.0


@dataclass(frozen=True)
class Template:
    """Шаблон промпта: что дописать к системному тексту и как ограничить ответ."""

    key: str
    title: str
    suffix: str = ""  # дополнение к системному промпту Дня 24
    schema: bool = True  # передавать ли json-schema ANSWER_SCHEMA в Ollama
    max_tokens: int = 1024  # num_predict: краткому шаблону хватает меньше

    def as_dict(self) -> dict:
        """Короткая запись шаблона для отчёта."""
        return {"key": self.key, "title": self.title, "schema": self.schema,
                "max_tokens": self.max_tokens}


def _role_suffix() -> str:
    """Дописать манеру Бай Шу из карточки Дня 12, не трогая правила фактов."""
    preset = PRESETS["bai"]
    about = preset.about
    values = [pref.value for pref in preset.prefs
              if pref.id in ("length", "address", "call", "quote", "tone")]
    return (f"Дополнительно к правилам ответа: держись манеры «{about.get('имя', 'Бай Шу')}» "
            f"({about.get('роль', 'учёный-стратег Павильона Тысячи Свитков')}): "
            + "; ".join(values) + ". Ссылку на трактат или мудреца древности приводи "
            "в тексте answer, а quotes оставляй дословными цитатами фрагментов.")


CONCISE_SUFFIX = (
    "Дополнительно к правилам ответа: отвечай предельно кратко — одно-два "
    "предложения, только суть, без повтора вопроса; цитаты — не длиннее "
    "одного предложения. JSON-поля прежние."
)

TEMPLATES: dict[str, Template] = {
    "base": Template("base", "промпт Дня 24, JSON словами (без схемы)", schema=False),
    "structured": Template("structured", "json-schema ANSWER_SCHEMA"),
    "role": Template("role", "манера Бай Шу", suffix=_role_suffix()),
    "concise": Template("concise", "краткий ответ", suffix=CONCISE_SUFFIX,
                        max_tokens=512),
}

# 3B Q8_0 нужен только полному произведению 2×2×3×4; в реестр Дня 26 не входит.
ALL_SPECS = (
    models.base(),
    models.find("qwen2.5:7b-instruct-q8_0") or ModelSpec(
        "qwen2.5:7b-instruct-q8_0", models.FAMILY, 7.0, "Q8_0", models.CTX_QWEN,
        "ladder", int(8.5 * GB)),
    models.find("qwen2.5:3b-instruct-q4_K_M") or ModelSpec(
        "qwen2.5:3b-instruct-q4_K_M", models.FAMILY, 3.0, "Q4_K_M", models.CTX_QWEN,
        "ladder", int(1.9 * GB)),
    ModelSpec("qwen2.5:3b-instruct-q8_0", models.FAMILY, 3.0, "Q8_0",
              models.CTX_QWEN, "ladder", int(3.3 * GB)),
)


@dataclass(frozen=True)
class Variant:
    """Один вариант матрицы: модель, контекст и шаблон; `axis` — какую ось меняет."""

    key: str
    spec: ModelSpec
    num_ctx: int
    template: str
    axis: str = ""


@dataclass
class VariantResult:
    """Итог варианта: верных/10, RAM, VRAM/offload, tok/s, TTFT, ретраи и отказы."""

    key: str
    model: str
    quant: str
    params_b: float
    num_ctx: int
    template: str
    axis: str = ""
    total: int = 0
    correct: int = 0
    correct_ids: list[str] = field(default_factory=list)
    skipped_ids: list[str] = field(default_factory=list)  # нет выдачи в кэше
    refusal_ids: list[str] = field(default_factory=list)  # отказ или «не знаю»
    overflow_ids: list[str] = field(default_factory=list)  # 400: контекст мал
    length_ids: list[str] = field(default_factory=list)  # finish_reason=length
    retries: int = 0
    ram_peak_gb: float = 0.0
    vram_gb: float = 0.0
    size_gb: float = 0.0
    offload_gb: float = 0.0  # часть весов в CPU: max(0, размер файла − size_vram)
    load_s: float = 0.0  # load_duration первой генерации после смены модели
    elapsed: float = 0.0  # всё время варианта, включая загрузку и отказы
    eval_tps: float = 0.0  # среднее только по генерациям (ревизия 28)
    ttft: float = 0.0  # среднее только по генерациям
    latency: float = 0.0  # среднее по всем вопросам, включая отказы
    prompt_tokens: int = 0
    completion_tokens: int = 0
    judge_calls: int = 0
    judge_usage: dict = field(default_factory=dict)
    rows: list[dict] = field(default_factory=list)
    note: str = ""

    @property
    def quality(self) -> float:
        """Доля верных от всех вопросов матрицы (10)."""
        return self.correct / self.total if self.total else 0.0

    def as_dict(self, *, with_rows: bool = False) -> dict:
        """Запись варианта для JSON/отчёта; `rows` — по требованию."""
        data = {name: getattr(self, name) for name in (
            "key", "model", "quant", "params_b", "num_ctx", "template", "axis",
            "correct", "total", "correct_ids", "skipped_ids", "refusal_ids",
            "overflow_ids", "length_ids", "retries", "prompt_tokens",
            "completion_tokens", "judge_calls", "judge_usage", "note")}
        data.update(quality=round(self.quality, 3),
                    ram_peak_gb=round(self.ram_peak_gb, 2),
                    vram_gb=round(self.vram_gb, 2), size_gb=round(self.size_gb, 2),
                    offload_gb=round(self.offload_gb, 2),
                    load_s=round(self.load_s, 2), elapsed=round(self.elapsed, 1),
                    eval_tps=round(self.eval_tps, 1), ttft=round(self.ttft, 2),
                    latency=round(self.latency, 2))
        if with_rows:
            data["rows"] = list(self.rows)
        return data


def load_retrieval(path: Path | None = None) -> dict:
    """Кэш retrieval+реранка Дня 28; пустой словарь, если файла нет или он битый."""
    try:
        return json.loads(Path(path or RETRIEVAL_CACHE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def hits_from_cache(cache: dict, store: IndexStore, question_id: str) -> list[Hit]:
    """Восстановить `Hit` вопроса из кэша и текстов локального индекса."""
    item = (cache.get("questions") or {}).get(question_id) or {}
    hits: list[Hit] = []
    for rank, row in enumerate(item.get("hits") or [], 1):
        try:
            chunk = store.get(str(row.get("chunk_id") or ""))
        except KeyError:
            continue
        hits.append(Hit(chunk=chunk, score=float(row.get("score") or 0.0),
                        rank=rank, via="rerank"))
    return hits


def unique_specs(variants: Iterable[Variant]) -> list[ModelSpec]:
    """Модели плана в порядке первого появления (для проверки наличия)."""
    seen: dict[str, ModelSpec] = {}
    for variant in variants:
        seen.setdefault(variant.spec.tag, variant.spec)
    return list(seen.values())



def run_matrix(client, variants: list[Variant], questions: list[dict], *,
               retrieval: dict | None = None, store: IndexStore | None = None,
               judge_client=None, progress=None) -> list[VariantResult]:
    """Прогнать варианты на готовой выдаче кэша: меняется только генерация.

    `client` — `OllamaClient` (или фейк с тем же интерфейсом), `judge_client` —
    облачный клиент судьи (без него верность считается только по `facts`).
    Исключение генерации не роняет матрицу: оно пишется в отказ варианта,
    переполнение контекста (400) отдельно попадает в `overflow_ids`.
    """
    cache = retrieval if retrieval is not None else load_retrieval()
    if not (cache.get("questions") or {}):
        raise ValueError(f"нет кэша retrieval+реранка {RETRIEVAL_CACHE.relative_to(ROOT)}: "
                         "сначала выполните `day28_local_rag.py --demo`.")
    store = store or IndexStore.open(INDEX_PATH)
    say = progress or (lambda line: None)
    hits_by_question = {question["id"]: hits_from_cache(cache, store, question["id"])
                        for question in questions}

    results: list[VariantResult] = []
    for index, variant in enumerate(variants):
        template = TEMPLATES[variant.template]
        agent = LocalRagAgent(
            client, variant.spec, index_path=INDEX_PATH, strategy="fixed",
            num_ctx=variant.num_ctx, budget=0, max_tokens=template.max_tokens,
            schema_retries=2, schema=template.schema)
        sampler = RamSampler().start()
        result = VariantResult(
            key=variant.key, model=variant.spec.tag, quant=variant.spec.quant,
            params_b=variant.spec.params_b, num_ctx=variant.num_ctx,
            template=variant.template, axis=variant.axis,
            total=len(questions), size_gb=variant.spec.size_gb)
        say(f"[{index + 1}/{len(variants)}] {variant.key} "
            f"({variant.spec.size_gb:.1f} ГБ, num_ctx={variant.num_ctx})")
        variant_started = time.perf_counter()
        try:
            for question in questions:
                result.rows.append(_run_question(
                    agent, variant, template, question,
                    hits_by_question.get(question["id"]) or [], sampler, judge_client))
        finally:
            result.elapsed = round(time.perf_counter() - variant_started, 1)
            agent.close(unload=False)
            result.ram_peak_gb = float(sampler.peak_system_gb)
            result.vram_gb, result.offload_gb = _vram(client, variant)
            _summarise(result)
            results.append(result)
            say(f"    {result.correct}/{result.total} верных, "
                f"RAM {result.ram_peak_gb:.1f} ГБ, VRAM {result.vram_gb:.1f} ГБ, "
                f"{result.eval_tps:.1f} tok/s, отказы: "
                f"{', '.join(result.refusal_ids + result.skipped_ids) or 'нет'}")
            next_tag = (variants[index + 1].spec.tag
                        if index + 1 < len(variants) else None)
            if variant.spec.tag != next_tag:
                try:
                    client.unload(variant.spec.tag)
                except Exception:  # выгрузка не должна валить матрицу
                    pass
    return results


def _run_question(agent: LocalRagAgent, variant: Variant, template: Template,
                  question: dict, hits: list[Hit], sampler: RamSampler,
                  judge_client) -> dict:
    """Один вопрос варианта: отказ, генерация, факты и судья."""
    row = {"id": question["id"], "type": question.get("type", ""), "correct": False,
           "known": False, "text": "", "facts": {}, "judge": None, "refusal": None,
           "error": "", "finish_reason": None, "generation_attempts": 0,
           "generation_retries": 0, "stream_retries": 0, "prompt_tokens": 0,
           "completion_tokens": 0, "eval_tps": 0.0, "ttft": 0.0, "latency": 0.0,
           "load_s": 0.0, "judge_usage": {}, "judge_why": "", "judge_latency": 0.0,
           "judge_model": ""}
    if not hits:
        row["refusal"] = "empty_retrieval"
        return row

    started = time.perf_counter()
    load_holder = {"s": 0.0}

    def on_event(event: dict) -> None:
        if event.get("type") == "token":
            sampler.sample()
        elif event.get("type") == "ready":
            load_holder["s"] = float(event.get("load_s") or 0.0)

    try:
        answer = agent.answer_hits(
            question["question"], hits, budget=0, num_ctx=variant.num_ctx,
            system_suffix=template.suffix, max_tokens=template.max_tokens,
            on_event=on_event)
        error = None
    except Exception as failure:  # отказ одной генерации не должен ронять матрицу
        answer, error = None, failure
    trace = dict(getattr(agent, "last_trace", {}) or {})
    row.update(
        generation_attempts=int(trace.get("generation_attempts") or 0),
        generation_retries=int(trace.get("generation_retries") or 0),
        stream_retries=int(trace.get("stream_retries") or 0),
        prompt_tokens=int(trace.get("prompt_tokens") or 0),
        completion_tokens=int(trace.get("completion_tokens") or 0),
        eval_tps=float(trace.get("eval_tps") or 0.0),
        ttft=float(trace.get("ttft") or 0.0),
        load_s=max(float(trace.get("gen_load_s") or 0.0), load_holder["s"]),
        finish_reason=trace.get("finish_reason"))
    if error is not None:
        row["refusal"] = _error_kind(error)
        row["error"] = f"{type(error).__name__}: {error}"[:300]
        row["latency"] = round(time.perf_counter() - started, 2)
        return row

    facts = check_facts(answer.text, question.get("facts") or [])
    judge_result = None
    if judge_client is not None:
        try:
            judge_result = judge(judge_client, question, answer.text, answer.quotes)
        except Exception as failure:  # судья — измерение; его сбой не отказ модели
            judge_result = {"verdict": "error", "grounded": "no",
                            "why": f"судья не ответил: {failure}", "usage": {}}
    verdict = (judge_result or {}).get("verdict")
    row.update(known=bool(answer.known), text=answer.text[:300], facts=facts,
               judge=verdict, latency=round(float(answer.latency), 2),
               judge_usage=dict((judge_result or {}).get("usage") or {}),
               judge_why=str((judge_result or {}).get("why") or "")[:300],
               judge_latency=float((judge_result or {}).get("latency") or 0.0),
               judge_model=str((judge_result or {}).get("model") or ""),
               correct=bool(verdict == "correct" or facts.get("correct")))
    if not answer.known:
        row["refusal"] = "model"
    if row["finish_reason"] == "length":
        row["refusal"] = "length"
    return row


def _summarise(result: VariantResult) -> None:
    """Досчитать сводку варианта по строкам: верные, отказы, скорость, ретраи."""
    result.correct_ids = [row["id"] for row in result.rows if row["correct"]]
    result.correct = len(result.correct_ids)
    result.skipped_ids = [row["id"] for row in result.rows
                          if row["refusal"] == "empty_retrieval"]
    result.refusal_ids = [row["id"] for row in result.rows
                          if row["refusal"] and row["refusal"] != "empty_retrieval"]
    result.overflow_ids = [row["id"] for row in result.rows
                           if row["refusal"] == "overflow"]
    result.length_ids = [row["id"] for row in result.rows
                         if row["refusal"] == "length"]
    result.retries = sum(row["generation_retries"] + row["stream_retries"]
                         for row in result.rows)
    result.prompt_tokens = sum(row["prompt_tokens"] for row in result.rows)
    result.completion_tokens = sum(row["completion_tokens"] for row in result.rows)
    result.load_s = max((row.get("load_s") or 0.0 for row in result.rows), default=0.0)
    result.judge_calls = sum(1 for row in result.rows
                             if row.get("judge_usage") or row.get("judge_why"))
    result.judge_usage = usage_total()
    for row in result.rows:
        if row.get("judge_usage"):
            usage_add(result.judge_usage, row["judge_usage"])
    generated = [row for row in result.rows if row["completion_tokens"]]
    for name, key in (("eval_tps", "eval_tps"), ("ttft", "ttft")):
        values = [row[key] for row in generated if row[key]]
        setattr(result, name, sum(values) / len(values) if values else 0.0)
    result.latency = (sum(row["latency"] for row in result.rows) / len(result.rows)
                      if result.rows else 0.0)


def _error_kind(error: Exception) -> str:
    """Вид отказа генерации: переполнение контекста (400) отдельно от прочих."""
    kind = str(getattr(error, "kind", "") or "")
    text = str(error).lower()
    if kind == "context" or "exceeds" in text or "400" in text or "не помещается" in text:
        return "overflow"
    return kind or "error"


def _vram(client, variant: Variant) -> tuple[float, float]:
    """`size_vram` загруженной модели и offload весов в CPU по `/api/ps`."""
    try:
        loaded = client.ps()
    except Exception:
        return 0.0, 0.0
    for item in loaded:
        name = (item.get("name") or item.get("model") or "").removesuffix(":latest")
        if name and name == variant.spec.tag.removesuffix(":latest"):
            vram = float(item.get("size_vram") or 0) / GB
            if not vram:
                return 0.0, 0.0
            return round(vram, 2), round(max(0.0, variant.spec.size_gb - vram), 2)
    return 0.0, 0.0


def choose_config(results: list[VariantResult]) -> VariantResult:
    """Выбрать вариант: верных больше → RAM-пик меньше → tok/s больше.

    Правило из §7.4 договора: качество главное, при равенстве выигрывает
    экономный по памяти, затем быстрый. Возвращается сам `VariantResult`.
    """
    if not results:
        raise ValueError("нет результатов матрицы: нечего выбирать")
    return sorted(results, key=lambda item: (-item.correct, item.ram_peak_gb,
                                             -item.eval_tps))[0]
