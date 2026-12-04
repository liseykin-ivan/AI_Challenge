"""День 23 — реранкинг и фильтрация: гибридный поиск, порог и переформулировка.

Проверки без модели:
    .\\.venv\\Scripts\\python.exe day23_rerank.py --demo --only lexical
    .\\.venv\\Scripts\\python.exe day23_rerank.py --demo --only search

Полный прогон окна 23.2 с отчётом в `results/`:
    .\\.venv\\Scripts\\python.exe day23_rerank.py --demo

`HybridAgent` продолжает ветку RAG (§3.2): варианты `vector`, `vector+filter`,
`vector+rerank`, `hybrid`, `rewrite`, `combo` из §8.3. Поиск идёт по обоим
индексам Дня 21; `--only lexical` показывает BM25 без модели, `--only search`
считает hit@5 и мусор без LLM (реранкер и переформулировка — только из кэша).
Полный `--demo` вызывает модель, пишет `results/day23_<время>.json` и `.md`,
полная матрица остаётся в JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from day8_tokens import money
from day22_rag import RagAgent
from rag.day23_report import (
    account_usage, best_index, best_variant, hit_payload, index_totals,
    markdown_report, overall_index, share, shares, source_hit,
    summary_from_rows, threshold_summary,
)
from rag.evaluate import context_noise, hit_at_k, search_summary
from rag.lexical import bm25_search, ensure_fts, rrf
from rag.rerank import CacheMiss as RerankCacheMiss, cosine_filter, llm_rerank
from rag.report import cost, duration, load_list, num, usage_add, usage_total
from rag.rewrite import CacheMiss as RewriteCacheMiss, rewrite_query
from rag.search import vector_search

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RAG_DIR = ROOT / "memory" / "rag"
INDEX_PATHS = {
    "fixed": RAG_DIR / "index_fixed.sqlite",
    "structure": RAG_DIR / "index_structure.sqlite",
}
QUESTIONS_PATH = ROOT / "rag_eval" / "questions.json"
RERANK_CACHE = RAG_DIR / "rerank_cache.json"
REWRITE_CACHE = RAG_DIR / "rewrite_cache.json"

ANSWER_STRATEGY = "structure"

K = 5                 # сколько фрагментов в итоговом контексте
HYBRID_N = 15         # сколько кандидатов берём из каждого канала до RRF
RERANK_TOP_N = 15     # сколько кандидатов оценивает реранкер (§8.3)
RERANK_MIN_SCORE = 2  # оценки 0–3, остаются >= 2
FILTER_THRESHOLD = 0.6  # порог косинуса для vector+filter, подбирается в 23.2
RRF_K = 60            # константа слияния RRF (§8.3)

VARIANTS = ("vector", "vector+filter", "vector+rerank", "hybrid", "rewrite", "combo")


class HybridAgent(RagAgent):
    """Агент Дня 23: варианты поиска §8.3 поверх `RagAgent`.

    `retrieve(question, variant, index)` — замороженный интерфейс §3.2:
    возвращает итоговые `Hit`. Для отчёта `explain` отдаёт ту же выдачу и
    диагностику: запрос после переформулировки, список до/после фильтра,
    оценку реранкера и признак кэша.
    """

    def __init__(
        self,
        root: Path = ROOT,
        strategy: str = ANSWER_STRATEGY,
        model: str | None = None,
        k: int = K,
        collections: set[str] | None = None,
        *,
        hybrid_n: int = HYBRID_N,
        rerank_top_n: int = RERANK_TOP_N,
        rerank_min_score: int = RERANK_MIN_SCORE,
        filter_threshold: float = FILTER_THRESHOLD,
        rrf_k: int = RRF_K,
        rerank_cache: Path | None = RERANK_CACHE,
        rewrite_cache: Path | None = REWRITE_CACHE,
    ):
        super().__init__(root, strategy, model, k, collections)
        self.hybrid_n = max(int(hybrid_n), int(k))
        self.rerank_top_n = max(int(rerank_top_n), int(k))
        self.rerank_min_score = int(rerank_min_score)
        self.filter_threshold = float(filter_threshold)
        self.rrf_k = int(rrf_k)
        self.rerank_cache = Path(rerank_cache) if rerank_cache else None
        self.rewrite_cache = Path(rewrite_cache) if rewrite_cache else None
        self._fts_ready: set[str] = set()

    def _store_fts(self, index: str):
        """Открыть индекс и один раз за сеанс собрать FTS-таблицу."""
        if index not in INDEX_PATHS:
            raise ValueError(f"неизвестная нарезка: {index!r}")
        store = self.store(index)
        if index not in self._fts_ready:
            ensure_fts(store)
            self._fts_ready.add(index)
        return store

    def _vector(self, store, query: str, k: int | None = None) -> list:
        """Векторная выдача с фильтром коллекций агента."""
        return vector_search(store, self.embedder, query, k=k or self.k,
                             collections=self.collections)

    def _hybrid(self, store, query: str) -> list:
        """Вектор + BM25 и слияние RRF без ограничения выдачи."""
        vec = self._vector(store, query, self.hybrid_n)
        lex = bm25_search(store, query, k=self.hybrid_n, collections=self.collections)
        return rrf([vec, lex], k=self.rrf_k)

    def retrieve(self, question: str, variant: str, index: str) -> list:
        """Итоговые top-K фрагменты варианта §8.3 (интерфейс §3.2)."""
        return self.explain(question, variant, index)["hits"]

    def explain(self, question: str, variant: str, index: str, *,
                client=None, cache_only: bool = False) -> dict:
        """Выдача варианта и диагностика до/после фильтра.

        `client=None` вместе с `cache_only=True` разрешает только кэш:
        реранкер и переформулировка при промахе поднимают `CacheMiss`.
        """
        variant = (variant or "").strip().lower()
        if variant not in VARIANTS:
            raise ValueError(f"неизвестный вариант: {variant!r}")
        store = self._store_fts(index)
        query = (question or "").strip()
        if not query:
            raise ValueError("пустой вопрос")
        llm = client if client is not None else (None if cache_only else self.client)
        result = {
            "question": query, "variant": variant, "index": index,
            "query": query, "query_source": "original", "hits": [],
            "before": [], "after": [], "best": None, "scores": {},
            "cached": None, "usage": {}, "latency": 0.0, "note": "",
        }

        if variant == "vector":
            hits = self._vector(store, query)
            result.update(hits=hits, before=hits, after=hits)
        elif variant == "vector+filter":
            before = self._vector(store, query)
            filtered = cosine_filter(before, self.filter_threshold)
            result.update(hits=filtered["after"], before=before,
                          after=filtered["after"], best=filtered["best"])
        elif variant == "vector+rerank":
            before = self._vector(store, query, self.rerank_top_n)
            reranked = llm_rerank(
                llm, query, before, top_n=self.rerank_top_n,
                min_score=self.rerank_min_score,
                cache_path=self.rerank_cache, model=self.model,
            )
            result.update(hits=reranked["after"][: self.k], before=before,
                          after=reranked["after"], best=reranked["best"],
                          scores=reranked["scores"], cached=reranked["cached"],
                          usage=reranked["usage"], latency=reranked["latency"])
            result["note"] = "реранкер из кэша" if reranked["cached"] else ""
        elif variant == "hybrid":
            merged = self._hybrid(store, query)
            result.update(hits=merged[: self.k], before=merged, after=merged)
        else:
            rewritten = rewrite_query(
                llm, query, cache_path=self.rewrite_cache, model=self.model,
            )
            result.update(
                query=rewritten["query"], query_source="rewrite",
                cached=rewritten["cached"], usage=rewritten["usage"],
                latency=rewritten["latency"],
                note="переформулировка из кэша" if rewritten["cached"] else "",
            )
            if variant == "rewrite":
                hits = self._vector(store, rewritten["query"])
                result.update(hits=hits, before=hits, after=hits)
            else:
                merged = self._hybrid(store, rewritten["query"])
                reranked = llm_rerank(
                    llm, rewritten["query"], merged, top_n=self.rerank_top_n,
                    min_score=self.rerank_min_score,
                    cache_path=self.rerank_cache, model=self.model,
                )
                result.update(
                    hits=reranked["after"][: self.k], before=merged,
                    after=reranked["after"], best=reranked["best"],
                    scores=reranked["scores"],
                    usage=_merge_usage(result["usage"], reranked["usage"]),
                    latency=result["latency"] + reranked["latency"],
                )
                if reranked["cached"]:
                    result["note"] = (result["note"] + "; реранкер из кэша").strip("; ")
        return result


class Day23:
    """Проверки и прогон Дня 23: лексика, поиск без LLM и полный отчёт."""

    def __init__(self, root: Path = ROOT, k: int = K, *,
                 hybrid_n: int = HYBRID_N, rerank_top_n: int = RERANK_TOP_N,
                 rerank_min_score: int = RERANK_MIN_SCORE,
                 filter_threshold: float = FILTER_THRESHOLD, rrf_k: int = RRF_K):
        self.root = Path(root)
        self.k = k
        self.params = {
            "k": k, "hybrid_n": hybrid_n, "rerank_top_n": rerank_top_n,
            "rerank_min_score": rerank_min_score,
            "filter_threshold": filter_threshold, "rrf_k": rrf_k,
        }
        self._stores = None

    # --- данные -----------------------------------------------------------

    def questions(self) -> list[dict]:
        """10 контрольных вопросов §6.1."""
        return load_list(QUESTIONS_PATH, "questions")

    def stores(self) -> dict:
        """Оба индекса; отсутствие файла — понятная ошибка."""
        if self._stores is None:
            missing = [name for name, path in INDEX_PATHS.items() if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    "нет индексов: " + ", ".join(missing)
                    + ". Соберите их: .\\.venv\\Scripts\\python.exe day21_indexing.py --demo"
                )
            from rag.store import IndexStore

            self._stores = {name: IndexStore.open(path) for name, path in INDEX_PATHS.items()}
        return self._stores

    def agent(self) -> HybridAgent:
        """Агент с параметрами окна."""
        return HybridAgent(self.root, k=self.k, **{
            key: self.params[key] for key in (
                "hybrid_n", "rerank_top_n", "rerank_min_score",
                "filter_threshold", "rrf_k",
            )
        })

    # --- проверка lexical -------------------------------------------------

    def report_lexical(self) -> int:
        """`--demo --only lexical`: BM25 по обоим индексам, без модели."""
        questions = self.questions()
        stores = self.stores()
        hits = {name: {} for name in stores}
        built = []
        for name, store in stores.items():
            if ensure_fts(store):
                built.append(name)
            for question in questions:
                hits[name][question["id"]] = bm25_search(
                    store, question["question"], k=self.k
                )

        print("День 23 · лексический поиск BM25 (без модели)")
        print("  FTS5: " + (", ".join(f"{name} — собрана" for name in built)
                            or "обе таблицы уже были"))
        print()
        print("  вопрос  exact  fixed                    structure")
        summaries = {name: search_summary(questions, hits[name], k=self.k) for name in stores}
        for question in questions:
            qid = question["id"]
            cells = []
            for name in ("fixed", "structure"):
                row = next(row for row in summaries[name]["rows"] if row["id"] == qid)
                cells.append(_rank_cell(row))
            print(f"  {qid:<6}  {'да' if question.get('exact') else '—':<4}  "
                  f"{cells[0]:<22}  {cells[1]}")
        print()
        for name in ("fixed", "structure"):
            summary = summaries[name]
            exact = summary["exact"]
            meta, short_share = shares(hits[name])
            print(f"  {name}: hit@{self.k} {summary['hit']}/{summary['total']}; "
                  f"exact {exact['hit']}/{exact['total']}; "
                  f"промахи: {', '.join(summary['misses']) or 'нет'}")
            print(f"    meta в top-{self.k}: {meta:.0%}; "
                  f"фрагментов короче 200 знаков: {short_share:.0%}")

        # Главная проверка лексики (§8.3): закрыть промахи вектора Дня 22
        # (q04, q09, q10 — `results/day22_conclusions.md`).
        vector_misses = ("q04", "q09", "q10")
        missing = []
        print()
        for qid in vector_misses:
            ranks = []
            for name in ("fixed", "structure"):
                row = next(row for row in summaries[name]["rows"] if row["id"] == qid)
                ranks.append(f"{name} — {row['rank'] if row['hit'] else 'мимо'}")
            if all("мимо" in rank for rank in ranks):
                missing.append(qid)
                print(f"  {qid}: НЕ закрыт ({', '.join(ranks)})")
            else:
                print(f"  {qid}: закрыт ({', '.join(ranks)})")
        if missing:
            print(f"  проверка «BM25 закрывает промахи вектора»: НЕ выполнена для "
                  f"{', '.join(missing)}")
            return 1
        print("  проверка «BM25 закрывает промахи вектора»: выполнена")
        return 0

    # --- поиск без LLM ----------------------------------------------------

    def report_search(self) -> int:
        """`--demo --only search`: vector, vector+filter, hybrid; кэши — если есть."""
        questions = self.questions()
        agent = self.agent()
        stores = self.stores()
        print("День 23 · варианты поиска без LLM (только эмбеддинги запросов)")
        print(f"  K = {self.k}; N = {self.params['hybrid_n']}; "
              f"порог = {self.params['filter_threshold']:.2f}; "
              f"RRF k = {self.params['rrf_k']}")
        print()
        for name in ("fixed", "structure"):
            print(f"  {name}")
            print("    вариант         hit@5  exact  мусор  источник  meta  <200")
            for variant in VARIANTS:
                cache_only = variant in ("vector+rerank", "rewrite", "combo")
                hits, skipped = self._collect(agent, questions, variant, name,
                                              cache_only=cache_only)
                if skipped:
                    print(f"    {variant:<14}  пропущено: нет кэша для "
                          f"{', '.join(skipped)}")
                    continue
                summary = search_summary(questions, hits, k=self.k)
                noise = sum(len(context_noise(hits[q["id"]], q)) for q in questions)
                source = sum(1 for q in questions if source_hit(hits[q["id"]], q))
                meta, short_share = shares(hits)
                print(f"    {variant:<14}  {summary['hit']:>2}/{summary['total']:<2}  "
                      f"{summary['exact']['hit']}/{summary['exact']['total']}   "
                      f"{noise:>4}    {source:>2}/{len(questions)}     "
                      f"{meta:>3.0%}  {short_share:>3.0%}")
            print()
        print("  `rerank` и `rewrite` без кэша не считаются: их вызывает только "
              "`--demo` с моделью.")
        return 0

    def _collect(self, agent, questions, variant, index, *, cache_only=False):
        """Собрать выдачу варианта; вернуть hits и пропуски кэша."""
        hits, skipped = {}, []
        for question in questions:
            qid = question["id"]
            try:
                hits[qid] = agent.explain(
                    question["question"], variant, index, cache_only=cache_only
                )["hits"]
            except (RerankCacheMiss, RewriteCacheMiss):
                skipped.append(qid)
        return hits, skipped

    # --- полный прогон окна 23.2 -----------------------------------------

    def run_demo(self) -> int:
        """6 вариантов × оба индекса × 10 вопросов; отчёт в `results/`."""
        started = time.perf_counter()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        questions = self.questions()
        stores = self.stores()
        agent = self.agent()
        usage = usage_total()
        matrix = {variant: {name: {} for name in stores} for variant in VARIANTS}
        diagnostics = {name: {} for name in stores}

        print("День 23 · реранкинг и фильтрация")
        print(f"  модель: {agent.model}; K = {self.k}; N = {self.params['hybrid_n']}; "
              f"реранкер: top-{self.params['rerank_top_n']}, "
              f"оценка >= {self.params['rerank_min_score']}")
        for name, store in stores.items():
            ensure_fts(store)
            vector_top1, rerank_top1 = {}, {}
            for question in questions:
                qid = question["id"]
                top = vector_search(store, agent.embedder, question["question"],
                                    k=1, collections=agent.collections)
                vector_top1[qid] = round(top[0].score, 4) if top else None
                for variant in VARIANTS:
                    explained = agent.explain(question["question"], variant, name)
                    account_usage(usage, explained.get("usage"))
                    hit = hit_at_k(explained["hits"], question, k=self.k)
                    before_limit = (self.params["rerank_top_n"]
                                    if variant in ("vector+rerank", "combo")
                                    else max(len(explained["before"]), 1))
                    before = hit_at_k(explained["before"], question, k=before_limit)
                    matrix[variant][name][qid] = {
                        "question": question["question"],
                        "hits": [hit_payload(item) for item in explained["hits"]],
                        "hit": hit,
                        "noise": context_noise(explained["hits"], question),
                        "source_hit": source_hit(explained["hits"], question),
                        "meta": share(explained["hits"],
                                      lambda h: h.chunk.collection == "meta"),
                        "short": share(explained["hits"],
                                       lambda h: len(h.chunk.text) < 200),
                        "before_count": len(explained["before"]),
                        "after_count": len(explained["after"]),
                        "context_count": len(explained["hits"]),
                        "before_rank": before["rank"],
                        "best": explained.get("best"),
                        "query": explained.get("query", ""),
                        "query_source": explained.get("query_source", "original"),
                        "cached": explained.get("cached"),
                    }
                    if variant == "vector+rerank":
                        rerank_top1[qid] = explained.get("best")
                print(f"  {name} {qid}: " + ", ".join(
                    f"{variant} {'да' if matrix[variant][name][qid]['hit']['hit'] else 'нет'}"
                    for variant in VARIANTS))
            diagnostics[name] = {"vector_top1": vector_top1,
                                 "rerank_top1": rerank_top1}

        lexical = {}
        for name, store in stores.items():
            lexical[name] = {}
            for question in questions:
                rows = bm25_search(store, question["question"], k=self.k,
                                   collections=agent.collections)
                lexical[name][question["id"]] = {
                    "hit": hit_at_k(rows, question, k=self.k),
                    "noise": context_noise(rows, question),
                    "meta": share(rows, lambda h: h.chunk.collection == "meta"),
                    "short": share(rows, lambda h: len(h.chunk.text) < 200),
                    "hits": [hit_payload(item) for item in rows],
                }

        summary = {variant: {name: summary_from_rows(questions, matrix[variant][name],
                                                     self.k)
                             for name in stores}
                   for variant in VARIANTS}
        payload = {
            "stamp": stamp,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "model": agent.model,
            "params": self.params,
            "variants": list(VARIANTS),
            "questions": len(questions),
            "questions_data": [
                {"id": q["id"], "question": q["question"],
                 "exact": bool(q.get("exact"))}
                for q in questions
            ],
            "summary": summary,
            "best_variant": None,
            "diagnostics": {
                "by_index": diagnostics,
                "lexical": lexical,
                "source_hits": {
                    variant: {name: sum(
                        1 for q in questions
                        if matrix[variant][name][q["id"]]["source_hit"])
                        for name in stores}
                    for variant in VARIANTS
                },
                "noise": {
                    variant: {name: sum(
                        len(matrix[variant][name][q["id"]]["noise"])
                        for q in questions)
                        for name in stores}
                    for variant in VARIANTS
                },
                "before_rerank": {
                    variant: {name: {
                        q["id"]: matrix[variant][name][q["id"]]["before_rank"]
                        for q in questions}
                        for name in stores}
                    for variant in ("vector+rerank", "combo")
                },
            },
            "matrix": matrix,
            "lexical": lexical,
            "usage": usage,
            "cost": cost(agent.model, usage),
            "timing": {"total": time.perf_counter() - started},
        }
        payload["index_totals"] = index_totals(payload)
        payload["best_variant"] = best_variant(payload)
        payload["best_index"] = best_index(payload)
        payload["overall_index"] = overall_index(payload)
        payload["thresholds"] = threshold_summary(payload)
        RESULTS_DIR.mkdir(exist_ok=True)
        json_path = RESULTS_DIR / f"day23_{stamp}.json"
        md_path = RESULTS_DIR / f"day23_{stamp}.md"
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        md_path.write_text(markdown_report(payload), encoding="utf-8")
        self._print_summary(payload)
        print()
        print(f"Итог: {duration(payload['timing']['total'])}, отчёт: "
              f"{md_path.relative_to(self.root)}, {json_path.name}")
        return 0

    def run(self, only: str | None = None) -> int:
        """Демо: `lexical`, `search` или полный прогон с отчётом."""
        if only == "lexical":
            return self.report_lexical()
        if only == "search":
            return self.report_search()
        return self.run_demo()

    # --- отчёт ------------------------------------------------------------

    @staticmethod
    def _print_summary(payload: dict) -> None:
        """Короткая сводка полного прогона (до ~40 строк)."""
        print()
        print(f"  лучший вариант: {payload['best_variant']}; "
              f"нарезка: {payload['best_index']} "
              f"(по сумме — {payload['overall_index']})")
        for name in ("fixed", "structure"):
            print(f"  {name}: " + "; ".join(
                f"{variant} {payload['summary'][variant][name]['hit']}/"
                f"{payload['summary'][variant][name]['total']}"
                for variant in VARIANTS))
        print(f"  токены: {num(payload['usage']['prompt'])} вход / "
              f"{num(payload['usage']['completion'])} выход; "
              f"стоимость: {money(payload['cost'])}")

    def _markdown(self, payload: dict) -> str:
        """Отчёт полного прогона — сборка в `rag.day23_report`."""
        return markdown_report(payload)


# --- вспомогательные функции отчёта ---------------------------------------


def _rank_cell(row: dict) -> str:
    """Ячейка выдачи: ранг и chunk_id или «мимо»."""
    return f"{row['rank']}: {row['chunk_id']}" if row.get("hit") else "мимо"


def _merge_usage(*usages: dict) -> dict:
    """Сложить несколько `usage` в один накопитель."""
    total = usage_total()
    for usage in usages:
        if usage:
            usage_add(total, usage)
    return total


def build_parser() -> argparse.ArgumentParser:
    """Аргументы запуска: проверки и полный прогон."""
    parser = argparse.ArgumentParser(
        description="День 23: реранкинг, фильтрация и гибридный поиск.")
    parser.add_argument("--demo", action="store_true", help="прогон без диалога")
    parser.add_argument("--only", choices=("lexical", "search"),
                        help="часть прогона: BM25 или варианты поиска без LLM")
    parser.add_argument("--k", type=int, default=K,
                        help="фрагментов в итоговом контексте")
    parser.add_argument("--hybrid-n", type=int, default=HYBRID_N,
                        help="кандидатов из каждого канала до RRF")
    parser.add_argument("--rerank-top-n", type=int, default=RERANK_TOP_N,
                        help="сколько кандидатов оценивает реранкер")
    parser.add_argument("--rerank-min-score", type=int, default=RERANK_MIN_SCORE,
                        help="минимальная оценка реранкера (0–3)")
    parser.add_argument("--threshold", type=float, default=FILTER_THRESHOLD,
                        help="порог косинуса для vector+filter")
    parser.add_argument("--rrf-k", type=int, default=RRF_K, help="константа RRF")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Разбор аргументов и запуск проверки или полного прогона."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.demo:
        parser.print_help()
        return 2
    return Day23(
        ROOT, k=args.k, hybrid_n=args.hybrid_n, rerank_top_n=args.rerank_top_n,
        rerank_min_score=args.rerank_min_score,
        filter_threshold=args.threshold, rrf_k=args.rrf_k,
    ).run(args.only)


if __name__ == "__main__":
    from run_timer import run_timed
    sys.exit(run_timed(main))
