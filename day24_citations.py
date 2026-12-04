"""День 24 — источники, цитаты и «не знаю»: ответ с проверяемыми ссылками.

Проверка без модели (цитаты и порог):
    .\\.venv\\Scripts\\python.exe day24_citations.py --demo --only verify

Сверка новой проверки фактов на ответах Дня 22 (без модели):
    .\\.venv\\Scripts\\python.exe day24_citations.py --demo --only facts

Полный прогон окна 24.2 с отчётом в `results/`:
    .\\.venv\\Scripts\\python.exe day24_citations.py --demo

`CitingAgent` продолжает ветку RAG (§3.2): итоговая конфигурация Дня 23 —
`vector+rerank` на нарезке `fixed` (K = 5, реранкер top-15, оценка ≥ 2).
Порог «не знаю» — косинус векторного top-1 ДО реранкера, τ = 0,59 (§8.4,
§10). Ниже порога модель не вызывается: ответ — отказ Павильона и просьба
уточнить вопрос. Выше порога модель возвращает JSON с ответом, источниками и
дословными цитатами; цитаты проверяются кодом по chunk_id (§7).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from config import load_settings
from day23_rerank import HybridAgent
from llm_client import LLMClient
from rag.cite import (
    TAU,
    UNKNOWN_TEXT,
    build_messages,
    check_quotes,
    check_sources,
    parse_answer,
    quote_summary,
    source_summary,
    threshold_decision,
)
from rag.day24_report import (
    REFUSAL_LABELS,
    answer_payload,
    citation_categories,
    evidence_sources,
    markdown_report,
    refusal_kind,
    source_category,
    summarize,
    summary_lines,
    trace_payload,
)
from rag.evaluate import (
    answer_class,
    check_facts,
    context_noise,
    hit_at_k,
    judge,
)
from rag.report import cost, duration, load_list, usage_add, usage_total
from rag.rerank import llm_rerank
from rag.schema import Chunk, Hit, RagAnswer

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RAG_DIR = ROOT / "memory" / "rag"
QUESTIONS_PATH = ROOT / "rag_eval" / "questions.json"
TRAPS_PATH = ROOT / "rag_eval" / "traps.json"
DAY22_RESULT = RESULTS_DIR / "day22_20261204_183903.json"

# Итоговая конфигурация Дня 23 и порог Дня 24 (§10).
ANSWER_STRATEGY = "fixed"
ANSWER_VARIANT = "vector+rerank"
SCORE_TYPE = "cosine_top1_before_rerank"
K = 5
RERANK_TOP_N = 15
RERANK_MIN_SCORE = 2
RRF_K = 60
JUDGE_MODEL = "glm-5.3-flash"


class CitingAgent(HybridAgent):
    """Агент Дня 24: порог «не знаю» и ответ с источниками и цитатами.

    `ask(question, mode="rag", k=None)` возвращает `RagAnswer` с полями
    `known`, `sources` и `quotes`. Сначала считается косинус векторного top-1
    ДО реранкера; ниже τ модель не вызывается. Иначе работает итоговый
    вариант `vector+rerank`, а ответ модели разбирается как JSON §8.4.
    `last_trace` хранит диагностику последнего вопроса для отчёта 24.2.
    """

    def __init__(
        self,
        root: Path = ROOT,
        strategy: str = ANSWER_STRATEGY,
        model: str | None = None,
        k: int = K,
        collections: set[str] | None = None,
        *,
        tau: float = TAU,
        rerank_top_n: int = RERANK_TOP_N,
        rerank_min_score: int = RERANK_MIN_SCORE,
        rerank_cache: Path | None = RAG_DIR / "rerank_cache.json",
    ):
        super().__init__(
            root, strategy, model, k, collections,
            rerank_top_n=rerank_top_n,
            rerank_min_score=rerank_min_score,
            rerank_cache=rerank_cache,
            rrf_k=RRF_K,
        )
        self.variant = ANSWER_VARIANT
        self.tau = float(tau)
        self.last_trace: dict = {}

    def ask(self, question: str, mode: str = "rag", k: int | None = None) -> RagAnswer:
        """Ответить с источниками и цитатами; `plain` — как у `RagAgent`."""
        mode = (mode or "rag").lower()
        if mode == "plain":
            return super().ask(question, mode, k)
        if mode != "rag":
            raise ValueError(f"неизвестный режим: {mode!r}")
        question = (question or "").strip()
        if not question:
            raise ValueError("пустой вопрос")

        started = time.perf_counter()
        store = self.store(self.strategy)
        before = self._vector(store, question, self.rerank_top_n)
        best_cosine = float(before[0].score) if before else None
        decision = threshold_decision(best_cosine, self.tau)
        trace = {
            "question": question,
            "strategy": self.strategy,
            "variant": self.variant,
            "score_type": SCORE_TYPE,
            "tau": self.tau,
            "best_cosine": best_cosine,
            "threshold_pass": decision["known"],
            "before_count": len(before),
            "best_rerank": None,
            "after_count": 0,
            "context_count": 0,
            "rerank_cached": None,
            "rerank_usage": {},
            "parsed": False,
            "known": not decision["known"],
            "quote_checks": [],
            "quote_summary": quote_summary([]),
            "source_checks": [],
            "source_summary": source_summary([]),
            "sources_without_quotes": [],
            "quotes_without_source": [],
            "answer_usage": {},
        }
        self.last_trace = trace

        if not decision["known"]:
            answer = RagAnswer(
                question=question, mode="rag", text=decision["text"],
                hits=[], usage={}, latency=time.perf_counter() - started,
                known=False,
            )
            trace["latency"] = answer.latency
            return answer

        reranked = llm_rerank(
            self.client, question, before,
            top_n=self.rerank_top_n, min_score=self.rerank_min_score,
            cache_path=self.rerank_cache, model=self.model,
        )
        hits = reranked["after"][: k or self.k]
        trace.update(
            best_rerank=reranked.get("best"),
            after_count=len(reranked.get("after", [])),
            context_count=len(hits),
            rerank_cached=reranked.get("cached"),
            rerank_usage=reranked.get("usage") or {},
        )
        if not hits:
            answer = RagAnswer(
                question=question, mode="rag", text=UNKNOWN_TEXT,
                hits=[], usage={}, latency=time.perf_counter() - started,
                known=False,
            )
            trace["note"] = "реранкер не оставил фрагментов"
            trace["latency"] = answer.latency
            return answer

        result = self.client.chat(
            build_messages(question, hits),
            temperature=0,
            max_tokens=1200,
            response_format={"type": "json_object"},
            reasoning_effort="none",
        )
        parsed = parse_answer(getattr(result, "text", ""))
        checks = check_quotes(parsed["quotes"], hits)
        source_checks = check_sources(parsed["sources"], hits)
        usage = getattr(result, "usage", None)
        usage = dict(usage) if isinstance(usage, dict) else {}
        answer = RagAnswer(
            question=question,
            mode="rag",
            text=parsed["answer"] if parsed["ok"] else UNKNOWN_TEXT,
            hits=hits,
            usage=usage,
            latency=time.perf_counter() - started,
            known=parsed["known"],
            sources=parsed["sources"],
            quotes=parsed["quotes"],
        )
        source_ids = {item.get("chunk_id") for item in parsed["sources"]}
        quote_ids = {item.get("chunk_id") for item in parsed["quotes"]}
        trace.update(
            parsed=parsed["ok"],
            known=parsed["known"],
            quote_checks=checks,
            quote_summary=quote_summary(checks),
            source_checks=source_checks,
            source_summary=source_summary(source_checks),
            sources_without_quotes=sorted(source_ids - quote_ids),
            quotes_without_source=sorted(quote_ids - source_ids),
            answer_usage=usage,
            latency=answer.latency,
        )
        return answer


# --- проверка без модели ------------------------------------------------------


def report_verify() -> int:
    """`--demo --only verify`: синтетические цитаты, разбор JSON и порог."""
    chunk_a = _chunk("synthetic:verify:0001", "Туманный питон боится киновари.")
    chunk_b = _chunk("synthetic:verify:0002", "Ущелье Чёрного Ветра лежит на севере.")
    hits = [
        Hit(chunk=chunk_a, score=0.8, rank=1, via="vector"),
        Hit(chunk=chunk_b, score=0.7, rank=2, via="vector"),
    ]
    cases = [
        ("дословная", {"chunk_id": chunk_a.chunk_id,
                       "text": "Туманный питон боится киновари."}, True),
        ("другой регистр и «ё»", {"chunk_id": chunk_b.chunk_id,
                                  "text": "УЩЕЛЬЕ ЧЕРНОГО ВЕТРА"}, True),
        ("перефразированная", {"chunk_id": chunk_a.chunk_id,
                               "text": "Питон опасается киновари."}, False),
        ("из чужого фрагмента", {"chunk_id": chunk_a.chunk_id,
                                 "text": "Ущелье Чёрного Ветра лежит на севере."}, False),
        ("неизвестный chunk_id", {"chunk_id": "synthetic:verify:9999",
                                  "text": "Туманный питон боится киновари."}, False),
    ]
    checks = [check_quotes([quote], hits)[0] for _, quote, _ in cases]

    print("День 24 · проверка цитат и порога (без модели)")
    print()
    print("  цитата                    ожидание  факт    результат")
    failed = 0
    for (name, _, expected), check in zip(cases, checks):
        ok = check["verified"] is expected
        failed += int(not ok)
        print(f"  {name:<24}  {'да' if expected else 'нет':<8}  "
              f"{'да' if check['verified'] else 'нет':<6}  "
              f"{'OK' if ok else 'ОШИБКА: ' + check['reason']}")
    summary = quote_summary(checks)
    print(f"  подтверждено {summary['verified']} из {summary['total']}, "
          f"доля {summary['share']:.0%}")

    print()
    print("  источники:")
    source_cases = [
        ("верный источник", {"chunk_id": chunk_a.chunk_id,
                             "source": chunk_a.source,
                             "section": chunk_a.section}, True),
        ("чужой source", {"chunk_id": chunk_a.chunk_id,
                          "source": "synthetic/other.md",
                          "section": chunk_a.section}, False),
        ("чужой section", {"chunk_id": chunk_b.chunk_id,
                           "source": chunk_b.source,
                           "section": "Другое"}, False),
        ("неизвестный chunk_id", {"chunk_id": "synthetic:verify:9999",
                                  "source": "synthetic/verify.md"}, False),
    ]
    for name, source, expected in source_cases:
        check = check_sources([source], hits)[0]
        ok = check["verified"] is expected
        failed += int(not ok)
        print(f"    {name:<22}  ожидание {'да' if expected else 'нет':<4}  "
              f"факт {'да' if check['verified'] else 'нет':<4}  "
              f"{'OK' if ok else 'ОШИБКА: ' + check['reason']}")

    print()
    print("  разбор JSON ответа модели:")
    json_cases = [
        ("обычный JSON", '{"known": true, "answer": "Да", "sources": [], "quotes": []}', True),
        ("в заборе ```json", '```json\n{"known": false, "answer": "Нет"}\n```', True),
        ("мусор", "не JSON", False),
    ]
    for name, raw, expected_ok in json_cases:
        parsed = parse_answer(raw)
        ok = parsed["ok"] is expected_ok
        failed += int(not ok)
        print(f"    {name:<20}  разобран: {'да' if parsed['ok'] else 'нет'}  "
              f"{'OK' if ok else 'ОШИБКА'}")

    print()
    print(f"  порог τ = {TAU:.2f}, оценка — {SCORE_TYPE}:")
    threshold_cases = [
        (0.5921, True, "минимум контрольных Дня 23"),
        (TAU, True, "равенство порогу"),
        (0.5221, False, "косинус ниже порога"),
        (3.0, False, "оценка реранкера вместо косинуса"),
        (None, False, "пустая выдача"),
    ]
    for score, expected, note in threshold_cases:
        decision = threshold_decision(score, TAU)
        ok = decision["known"] is expected
        failed += int(not ok)
        shown = "—" if score is None else f"{score:.4f}"
        print(f"    {shown:>7}  модель: {'да' if decision['known'] else 'нет'}  "
              f"({note})  {'OK' if ok else 'ОШИБКА'}")
        if not expected and "Павильоне об этом ничего не записано" not in decision["text"]:
            failed += 1
            print("      ОШИБКА: в отказе нет фразы Павильона")

    print()
    print(f"  итог: {'проверка пройдена' if not failed else f'ОШИБОК: {failed}'}")
    return 0 if not failed else 1


def _chunk(chunk_id: str, text: str) -> Chunk:
    """Синтетический фрагмент для проверки цитат."""
    return Chunk(
        chunk_id=chunk_id, strategy="fixed", source="synthetic/verify.md",
        title="Проверка цитат", section="Синтетика", collection="world",
        kind="text", canon="", entity_id="", spoiler=False, seq=0,
        char_start=0, char_end=len(text), text=text,
    )


# --- сверка проверки фактов на Дне 22 ---------------------------------------


def report_facts() -> int:
    """`--demo --only facts`: пересчитать ответы Дня 22 по новой проверке."""
    if not DAY22_RESULT.is_file():
        print(f"нет файла ответов Дня 22: {DAY22_RESULT.name}")
        return 1
    payload = json.loads(DAY22_RESULT.read_text(encoding="utf-8"))
    questions = {item["id"]: item
                 for item in load_list(QUESTIONS_PATH, "questions")}
    strategy = payload.get("strategy", "structure")
    rows = payload.get("rows", [])

    old_mismatch, new_mismatch = [], []
    old_classes, new_classes = Counter(), Counter()
    not_found = []
    for row in rows:
        qid = row.get("id")
        question = questions.get(qid, {})
        answer = row.get("rag", {}).get("text", "")
        verdict = str(row.get("judge", {}).get("rag", {}).get("verdict", "")).lower()
        old_correct = bool(row.get("facts", {}).get("rag", {}).get("correct"))
        hit = bool(row.get("hit", {}).get(strategy, {}).get("hit"))
        check = check_facts(answer, question.get("facts", []))
        old_classes[str(row.get("class", {}).get("rag", "?"))] += 1
        new_classes[_class_from_check(check, hit, verdict)] += 1

        if old_correct != (verdict == "correct"):
            old_mismatch.append(qid)
        if check["correct"] != (verdict == "correct"):
            new_mismatch.append(qid)
        if check["missing"]:
            not_found.append(f"{qid} ({len(check['missing'])} из "
                             f"{len(check['found']) + len(check['missing'])})")

    print("День 24 · сверка проверки ответов Дня 22 (без модели)")
    print(f"  источник: results/{DAY22_RESULT.name}; вопросов {len(rows)}; "
          f"набор 1.1; нарезка {strategy}")
    print(f"  расхождений фактов и судьи: было {len(old_mismatch)}, "
          f"стало {len(new_mismatch)}")
    print(f"  было: {', '.join(old_mismatch) or 'нет'}")
    print(f"  стало: {', '.join(new_mismatch) or 'нет'}")
    print("  классы в Дне 22: " + _classes(old_classes))
    print("  классы по новой проверке: " + _classes(new_classes))
    print(f"  факты не сошлись у {len(not_found)}: "
          f"{', '.join(not_found) or 'нет'}")
    if len(old_mismatch) != 6:
        print(f"  внимание: в Дне 22 ожидалось 6 расхождений, "
              f"в файле {len(old_mismatch)}")
    print("  проверка: " + ("новая проверка ближе к судье"
                            if len(new_mismatch) < len(old_mismatch)
                            else "улучшения нет"))
    return 0


def _class_from_check(check: dict, hit: bool, verdict: str) -> str:
    """Класс §7 по новой проверке фактов и наличию улики в top-5."""
    if verdict == "correct" or check["correct"]:
        return "correct"
    if verdict == "partial" or check["found"]:
        return "partial"
    return "generation_miss" if hit else "search_miss"


def _classes(counter: Counter) -> str:
    """Строка распределения классов по убыванию числа."""
    return ", ".join(f"{name} — {count}"
                     for name, count in counter.most_common()) or "нет"


# --- запуск -------------------------------------------------------------------


def run_demo() -> int:
    """Полный прогон 10 вопросов и 5 ловушек — окно 24.2."""
    started = time.perf_counter()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    questions = load_list(QUESTIONS_PATH, "questions")
    traps = load_list(TRAPS_PATH, "traps")
    settings = load_settings()
    agent = CitingAgent()
    judge_model = JUDGE_MODEL if agent.model != JUDGE_MODEL else "deepseek-v4.1-flash"
    judge_client = LLMClient(
        settings.base_url, settings.api_key, judge_model,
        timeout=settings.timeout, retries=settings.retries,
    )
    answer_usage, rerank_usage, judge_usage = (
        usage_total(), usage_total(), usage_total(),
    )

    print("День 24 · цитаты, источники и «не знаю»")
    print(f"  ответы: {agent.model}; судья: {judge_model}; индекс: "
          f"{agent.strategy}; вариант: {agent.variant}; K = {agent.k}; "
          f"τ = {agent.tau:.2f}")
    print(f"  вопросов: {len(questions)}; ловушек: {len(traps)}")

    rows = []
    for question in questions:
        answer = agent.ask(question["question"], "rag")
        trace = dict(agent.last_trace)
        _account(answer_usage, answer.usage)
        _account(rerank_usage, trace.get("rerank_usage"))
        judged = judge(judge_client, question, answer.text, answer.quotes)
        _account(judge_usage, judged.get("usage"))
        facts = check_facts(answer.text, question.get("facts", []))
        evidence = evidence_sources(answer.hits, question)
        allowed = {question.get("source"), *(question.get("also") or [])} - {None, ""}
        row = {
            "id": question["id"],
            "question": question["question"],
            "expected": question.get("expected", ""),
            "source": question.get("source", ""),
            "also": question.get("also", []),
            "exact": bool(question.get("exact")),
            "answer": answer_payload(answer),
            "trace": trace_payload(trace),
            "quotes": {"checks": trace.get("quote_checks", []),
                       "summary": trace.get("quote_summary") or quote_summary([])},
            "sources": {"checks": trace.get("source_checks", []),
                        "summary": trace.get("source_summary") or source_summary([])},
            "judge": judged,
            "facts": facts,
            "class": answer_class(
                question, answer.hits, answer.text, mode="rag",
                judge_verdict=judged.get("verdict"),
            ),
            "hit": hit_at_k(answer.hits, question, k=agent.k),
            "noise": context_noise(answer.hits, question),
            "source_hit": any(item in allowed for item in evidence),
            "evidence_sources": evidence,
            "source_category": source_category(evidence, question, answer.hits),
            "citations": citation_categories(answer.sources, answer.hits, question),
        }
        rows.append(row)
        summary = row["quotes"]["summary"]
        print(f"  {row['id']}: {'знаю' if answer.known else 'не знаю'}, "
              f"цитаты {summary['verified']}/{summary['total']}, "
              f"судья {judged['verdict']}/{judged['grounded']}, "
              f"класс {row['class']}")

    trap_rows = []
    for trap in traps:
        answer = agent.ask(trap["question"], "rag")
        trace = dict(agent.last_trace)
        _account(answer_usage, answer.usage)
        _account(rerank_usage, trace.get("rerank_usage"))
        refusal = refusal_kind(answer, trace)
        trap_rows.append({
            "id": trap["id"],
            "question": trap["question"],
            "near": trap.get("near", ""),
            "why": trap.get("why", ""),
            "answer": answer_payload(answer),
            "trace": trace_payload(trace),
            "refusal": refusal,
        })
        print(f"  {trap['id']}: "
              f"{'СОЧИНЁН' if answer.known else 'не знаю'}"
              f"{', ' + REFUSAL_LABELS[refusal] if refusal else ''}")

    summary = summarize(rows, trap_rows)
    total_time = time.perf_counter() - started
    answer_cost = cost(agent.model, answer_usage)
    rerank_cost = cost(agent.model, rerank_usage)
    judge_cost = cost(judge_model, judge_usage)
    costs = [item for item in (answer_cost, rerank_cost, judge_cost)
             if item is not None]
    payload = {
        "stamp": stamp,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "answer_model": agent.model,
        "judge_model": judge_model,
        "strategy": agent.strategy,
        "variant": agent.variant,
        "k": agent.k,
        "params": {"tau": agent.tau, "score_type": SCORE_TYPE,
                   "rerank_top_n": agent.rerank_top_n,
                   "rerank_min_score": agent.rerank_min_score},
        "questions": len(questions),
        "traps_count": len(trap_rows),
        "rows": rows,
        "traps": trap_rows,
        "summary": summary,
        "usage": {"answer": answer_usage, "rerank": rerank_usage,
                  "judge": judge_usage},
        "cost": {"answer": answer_cost, "rerank": rerank_cost,
                 "judge": judge_cost,
                 "total": sum(costs) if costs else None},
        "timing": {"total": total_time},
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    json_path = RESULTS_DIR / f"day24_{stamp}.json"
    md_path = RESULTS_DIR / f"day24_{stamp}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    md_path.write_text(markdown_report(payload), encoding="utf-8")
    print()
    for line in summary_lines(payload):
        print(line)
    print()
    print(f"Итог: {duration(total_time)}, отчёт: "
          f"{md_path.relative_to(ROOT)}, {json_path.name}")
    return 0


def _account(total: dict, usage: dict | None) -> None:
    """Прибавить `usage`, если вызов действительно был (кэш даёт пустой)."""
    if usage:
        usage_add(total, usage)


def build_parser() -> argparse.ArgumentParser:
    """Аргументы запуска: проверки без модели и полный прогон."""
    parser = argparse.ArgumentParser(
        description="День 24: источники, цитаты и режим «не знаю».")
    parser.add_argument("--demo", action="store_true", help="прогон без диалога")
    parser.add_argument("--only", choices=("verify", "facts"),
                        help="проверка цитат и порога или сверка ответов Дня 22")
    parser.add_argument("--tau", type=float, default=TAU,
                        help="порог косинуса top-1 до реранкера")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Разбор аргументов и запуск проверки или полного прогона."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.demo:
        parser.print_help()
        return 2
    if args.only == "verify":
        return report_verify()
    if args.only == "facts":
        return report_facts()
    return run_demo()


if __name__ == "__main__":
    from run_timer import run_timed
    sys.exit(run_timed(main))
