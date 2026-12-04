"""День 22 — первый RAG-запрос: поиск, ответы `plain`/`rag` и набор оценки.

Вопрос из командной строки (оба режима):
    .\\.venv\\Scripts\\python.exe day22_rag.py "Что такое Павильон Тысячи Свитков?"

Проверка набора без модели:
    .\\.venv\\Scripts\\python.exe day22_rag.py --demo --only evidence

Поиск по обоим индексам (только эмбеддинги запросов):
    .\\.venv\\Scripts\\python.exe day22_rag.py --demo --only search

Полный прогон окна 22.2 с отчётом в `results/`:
    .\\.venv\\Scripts\\python.exe day22_rag.py --demo

`RagAgent` — первый агент ветки RAG (§3.2): `ask(question, mode, k)` ищет
top-K в индексе `structure` и отвечает по найденным фрагментам. Режим `plain`
идёт без поиска и служит базой сравнения. Проверки `evidence` и `search`
печатают сводку в консоль и файлов не пишут (§8.2, §9).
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
from day8_tokens import Usage, money, price_for
from llm_client import LLMClient
from rag.answer import build_messages
from rag.corpus import load_corpus
from rag.embeddings import Embedder
from rag.evaluate import (
    answer_class,
    check_evidence,
    check_facts,
    context_noise,
    find_absent_terms,
    hit_at_k,
    judge,
    normalize,
    search_summary,
)
from rag.schema import RagAnswer
from rag.search import vector_search
from rag.store import IndexStore

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RAG_DIR = ROOT / "memory" / "rag"
CACHE_PATH = RAG_DIR / "embed_cache.sqlite"
INDEX_PATHS = {
    "fixed": RAG_DIR / "index_fixed.sqlite",
    "structure": RAG_DIR / "index_structure.sqlite",
}
QUESTIONS_PATH = ROOT / "rag_eval" / "questions.json"
TRAPS_PATH = ROOT / "rag_eval" / "traps.json"
DIALOGS_PATH = ROOT / "rag_eval" / "dialogs.json"

EMBED_MODEL = "qwen3-embedding-8b"
EMBED_DIMS = 1024
EMBED_PRICE = 0.01  # $ за 1 млн токенов, §4.1
ANSWER_STRATEGY = "structure"
JUDGE_MODEL = "glm-5.3-flash"
K = 5

# Ожидаемый состав набора §6.1 и порог exact-вопросов.
TYPE_COMPOSITION = {"world": 2, "canon": 3, "design": 2, "data": 2, "table": 1}
EXACT_MIN = 3


def _short(text: str, limit: int = 300) -> str:
    """Одна строка без лишних пробелов, не длиннее limit знаков."""
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _md_cell(text: str, limit: int = 300) -> str:
    """Короткая ячейка Markdown: без переводов строк и с экранированным `|`."""
    return _short(text, limit).replace("|", "\\|")


def _duration(seconds: float) -> str:
    """Время в секундах или минутах с секундами."""
    if seconds < 60:
        return f"{seconds:.1f} с"
    return f"{int(seconds // 60)} мин {seconds % 60:.0f} с"


def _num(value: float) -> str:
    """Целое с пробелами между тысячами: 12 345."""
    return f"{int(round(value)):,}".replace(",", " ")


def _load_list(path: Path, preferred_key: str) -> list[dict]:
    """Прочитать JSON-массив или объект с массивом под ожидаемым ключом.

    Формат набора — массив (§6), но допускаем и обёртку `{"questions": [...]}`:
    так файл удобнее править вручную, не меняя проверки.
    """
    if not path.is_file():
        raise FileNotFoundError(f"файл набора не найден: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = data.get(preferred_key)
        if items is None:
            for value in data.values():
                if isinstance(value, list):
                    items = value
                    break
    else:
        items = None
    if not isinstance(items, list):
        raise ValueError(f"{path.name}: ожидался массив объектов")
    if not all(isinstance(item, dict) for item in items):
        raise ValueError(f"{path.name}: элементы должны быть объектами")
    return items


def _usage_total() -> dict:
    """Накопитель токенов и стоимости по usage ответов API."""
    return {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0,
            "calls": 0, "list_cost": 0.0}


def _usage_add(total: dict, usage: dict | None) -> None:
    """Прибавить один ответ `usage` к накопителю."""
    parsed = Usage.parse(usage or {})
    total["prompt"] += parsed.prompt
    total["completion"] += parsed.completion
    total["cached"] += parsed.cached
    total["reasoning"] += parsed.reasoning
    total["calls"] += 1
    provider = (usage or {}).get("opencode") or {}
    try:
        total["list_cost"] += float(provider.get("list_cost") or 0)
    except (TypeError, ValueError):
        pass


def _usage_from_total(usage: dict) -> Usage:
    """Накопитель в формате `Usage`: у сумм ключи `prompt`/`completion`, а не `*_tokens`."""
    if "prompt" in usage and "prompt_tokens" not in usage:
        return Usage(
            prompt=int(usage.get("prompt") or 0),
            completion=int(usage.get("completion") or 0),
            cached=int(usage.get("cached") or 0),
            reasoning=int(usage.get("reasoning") or 0),
        )
    return Usage.parse(usage)


def _cost(model: str, usage: dict) -> float | None:
    """Стоимость по прайсу `day8_tokens`, иначе — `list_cost` провайдера."""
    if not usage.get("calls"):
        return None
    found = price_for(model)
    if found:
        price, _ = found
        parsed = _usage_from_total(usage)
        paid_input = max(parsed.prompt - parsed.cached, 0)
        return (
            paid_input * price.input
            + parsed.cached * price.cached
            + parsed.completion * price.output
        ) / 1_000_000
    provider_cost = float(usage.get("list_cost") or 0)
    return provider_cost if provider_cost > 0 else None


class RagAgent:
    """Агент Дня 22: векторный поиск top-K и ответ в режимах `plain`/`rag`.

    `collections` — необязательный фильтр §2.3: `None` — все коллекции,
    пустое множество — ничего не искать (роль без доступных коллекций).
    Индексы открываются лениво: ручной вопрос в режиме `plain` не читает
    матрицу векторов без необходимости.
    """

    def __init__(
        self,
        root: Path = ROOT,
        strategy: str = ANSWER_STRATEGY,
        model: str | None = None,
        k: int = K,
        collections: set[str] | None = None,
    ):
        if strategy not in INDEX_PATHS:
            raise ValueError(f"неизвестная нарезка: {strategy!r}")
        self.root = Path(root)
        self.strategy = strategy
        self.k = k
        self.collections = set(collections) if collections is not None else None
        settings = load_settings()
        self.model = model or settings.model
        self.client = LLMClient(
            settings.base_url,
            settings.api_key,
            self.model,
            timeout=settings.timeout,
            retries=settings.retries,
        )
        self.embedder = Embedder(
            self.client,
            self.root / "memory" / "rag" / "embed_cache.sqlite",
            model=EMBED_MODEL,
            dims=EMBED_DIMS,
        )
        self._stores: dict[str, IndexStore] = {}

    def store(self, strategy: str | None = None) -> IndexStore:
        """Открыть индекс нарезки (по умолчанию — выбранной в конструкторе)."""
        name = strategy or self.strategy
        if name not in self._stores:
            self._stores[name] = IndexStore.open(self.root / "memory" / "rag" / f"index_{name}.sqlite")
        return self._stores[name]

    def ask(self, question: str, mode: str = "rag", k: int | None = None) -> RagAnswer:
        """Ответить на вопрос: `plain` — без поиска, `rag` — по top-K фрагментам."""
        mode = (mode or "rag").lower()
        if mode not in ("plain", "rag"):
            raise ValueError(f"неизвестный режим: {mode!r}")
        question = (question or "").strip()
        if not question:
            raise ValueError("пустой вопрос")
        started = time.perf_counter()
        hits = []
        if mode == "rag":
            hits = vector_search(
                self.store(),
                self.embedder,
                question,
                k=k or self.k,
                collections=self.collections,
            )
        result = self.client.chat(
            build_messages(question, hits, mode),
            temperature=0.2,
            max_tokens=800,
        )
        return RagAnswer(
            question=question,
            mode=mode,
            text=(result.text or "").strip(),
            hits=hits,
            usage=dict(result.usage or {}),
            latency=time.perf_counter() - started,
        )


class Day22:
    """Проверки Дня 22: набор оценки, поиск и полный прогон `--demo`."""

    def __init__(self, root: Path = ROOT, strategy: str = ANSWER_STRATEGY, k: int = K):
        self.root = Path(root)
        self.strategy = strategy
        self.k = k

    # --- загрузка данных --------------------------------------------------

    def questions(self) -> list[dict]:
        """10 контрольных вопросов §6.1."""
        return _load_list(QUESTIONS_PATH, "questions")

    def traps(self) -> list[dict]:
        """5 ловушек §6.2."""
        return _load_list(TRAPS_PATH, "traps")

    def dialogs(self) -> list[dict]:
        """2 сценария §6.3; отсутствие файла — не ошибка для Дня 22."""
        if not DIALOGS_PATH.is_file():
            return []
        return _load_list(DIALOGS_PATH, "dialogs")

    def stores(self) -> dict[str, IndexStore]:
        """Оба индекса; отсутствие файла — понятная ошибка."""
        missing = [name for name, path in INDEX_PATHS.items() if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "нет индексов: " + ", ".join(missing)
                + ". Соберите их: .\\.venv\\Scripts\\python.exe day21_indexing.py --demo"
            )
        return {name: IndexStore.open(path) for name, path in INDEX_PATHS.items()}

    # --- проверка набора §6.4 --------------------------------------------

    @staticmethod
    def _check_composition(questions: list[dict], traps: list[dict]) -> list[str]:
        """Проверки состава набора: 10 вопросов, 5 ловушек, типы, exact."""
        problems = []
        if len(questions) != 10:
            problems.append(f"вопросов {len(questions)}, ожидалось 10")
        counts = Counter(question.get("type", "") for question in questions)
        for kind, expected in TYPE_COMPOSITION.items():
            if counts.get(kind, 0) != expected:
                problems.append(f"тип {kind}: {counts.get(kind, 0)}, ожидалось {expected}")
        unknown = sorted(set(counts) - set(TYPE_COMPOSITION))
        if unknown:
            problems.append("неизвестные типы: " + ", ".join(unknown))
        exact = sum(1 for question in questions if question.get("exact") is True)
        if exact < EXACT_MIN:
            problems.append(f"exact-вопросов {exact}, нужно не меньше {EXACT_MIN}")
        ids = [question.get("id") for question in questions]
        if len(ids) != len(set(ids)):
            problems.append("повторяются id вопросов")
        for question in questions:
            for field in ("id", "question", "expected", "source"):
                if not question.get(field):
                    problems.append(f"вопрос {question.get('id', '?')}: пустое поле {field}")
            if not question.get("evidence"):
                problems.append(f"вопрос {question.get('id', '?')}: нет улик")
        if len(traps) != 5:
            problems.append(f"ловушек {len(traps)}, ожидалось 5")
        trap_ids = [trap.get("id") for trap in traps]
        if len(trap_ids) != len(set(trap_ids)):
            problems.append("повторяются id ловушек")
        for trap in traps:
            if not trap.get("absent_terms"):
                problems.append(f"ловушка {trap.get('id', '?')}: нет absent_terms")
        return problems

    @staticmethod
    def _cell(found: list[str], cut: bool) -> str:
        """Ячейка таблицы улик: найденные chunk_id или пометка разреза."""
        if not found:
            return "⚠ разрез" if cut else "—"
        first = found[0]
        return first if len(found) == 1 else f"{first} +{len(found) - 1}"

    def report_evidence(self) -> int:
        """`--demo --only evidence`: проверка улик и состава, без модели."""
        questions = self.questions()
        traps = self.traps()
        dialogs = self.dialogs()
        docs = load_corpus(self.root)
        by_source = {doc.source: doc for doc in docs}
        chunks_by_strategy = {
            name: store.chunks for name, store in self.stores().items()
        }
        problems = self._check_composition(questions, traps)
        if not DIALOGS_PATH.is_file():
            problems.append("нет rag_eval/dialogs.json")

        print("День 22 · проверка набора оценки (без модели)")
        print()
        print(f"  вопросов {len(questions)}, ловушек {len(traps)}, диалогов {len(dialogs)}")
        print(f"  состав: " + ", ".join(
            f"{kind} — {sum(1 for q in questions if q.get('type') == kind)}"
            for kind in TYPE_COMPOSITION
        ) + f"; exact — {sum(1 for q in questions if q.get('exact') is True)}")
        print()
        print("  вопрос  источник                    fixed                          structure")
        cuts = 0
        for question in questions:
            qid = question.get("id", "?")
            source = question.get("source", "")
            doc = by_source.get(source)
            if doc is None:
                problems.append(f"{qid}: источника нет в корпусе: {source}")
                source_text = ""
            else:
                source_text = doc.text
            info = check_evidence(question, source_text, chunks_by_strategy)
            if not info.get("source"):
                missing = ", ".join(info.get("missing_in_source", [])) or "все"
                problems.append(f"{qid}: улики не найдены в источнике: {missing}")
            fixed_found = info.get("found", {}).get("fixed", [])
            structure_found = info.get("found", {}).get("structure", [])
            fixed_cut = bool(info.get("cut", {}).get("fixed"))
            structure_cut = bool(info.get("cut", {}).get("structure"))
            cuts += int(fixed_cut) + int(structure_cut)
            if not fixed_found and not fixed_cut:
                problems.append(f"{qid}: улика не найдена во фрагментах fixed")
            if not structure_found and not structure_cut:
                problems.append(f"{qid}: улика не найдена во фрагментах structure")
            print(f"  {qid:<6}  {Path(source).name:<24}  "
                  f"{self._cell(fixed_found, fixed_cut):<29}  "
                  f"{self._cell(structure_found, structure_cut)}")

        print()
        print("  ловушки: absent_terms по корпусу")
        found_terms = find_absent_terms(
            [term for trap in traps for term in trap.get("absent_terms", [])],
            docs,
        )
        for trap in traps:
            tid = trap.get("id", "?")
            own = [term for term in trap.get("absent_terms", []) if term in found_terms]
            if own:
                where = "; ".join(f"«{term}» — {', '.join(found_terms[term][:3])}" for term in own)
                problems.append(f"{tid}: термины нашлись в корпусе: {where}")
                print(f"  {tid}  ОШИБКА: {_short(where, 140)}")
            else:
                print(f"  {tid}  OK")

        if DIALOGS_PATH.is_file():
            print()
            dialog_problems = self._check_dialogs(dialogs, docs)
            problems.extend(dialog_problems)
            print(f"  диалоги: {len(dialogs)} сценария, проверка реплик и улик — "
                  + ("OK" if not dialog_problems else "есть ошибки"))
            for problem in dialog_problems:
                print(f"    ОШИБКА: {problem}")

        print()
        print(f"  улик разрезано нарезкой: {cuts}")
        if problems:
            print(f"  ОШИБОК: {len(problems)}")
            for problem in problems[:20]:
                print(f"    - {problem}")
            return 1
        print("  набор проверен: все улики в источниках и обоих индексах, absent_terms отсутствуют")
        return 0

    @staticmethod
    def _check_dialogs(dialogs: list[dict], documents) -> list[str]:
        """Проверки §6.3: два сценария, 12–15 реплик, ≥5 неполных, память в конце."""
        problems = []
        if len(dialogs) != 2:
            problems.append(f"диалогов {len(dialogs)}, ожидалось 2")
        for dialog in dialogs:
            did = dialog.get("id", "?")
            turns = dialog.get("turns") or []
            if not 12 <= len(turns) <= 15:
                problems.append(f"{did}: реплик {len(turns)}, ожидалось 12–15")
            incomplete = sum(1 for turn in turns if turn.get("standalone"))
            if incomplete < 5:
                problems.append(f"{did}: неполных реплик {incomplete}, нужно не меньше 5")
            if turns and (turns[-1].get("standalone") or turns[-1].get("evidence")):
                problems.append(f"{did}: последняя реплика должна быть веткой памяти")
            for number, turn in enumerate(turns, 1):
                if not (turn.get("user") or "").strip():
                    problems.append(f"{did}: пустая реплика {number}")
                for phrase in turn.get("evidence") or []:
                    if not any(normalize(phrase) in normalize(doc.text) for doc in documents):
                        problems.append(f"{did}, реплика {number}: улика не найдена в корпусе: «{phrase}»")
        return problems

    # --- поиск ------------------------------------------------------------

    def report_search(self) -> int:
        """`--demo --only search`: hit@5 по обоим индексам, только эмбеддинги."""
        questions = self.questions()
        settings = load_settings()
        client = LLMClient(
            settings.base_url,
            settings.api_key,
            settings.model,
            timeout=settings.timeout,
            retries=settings.retries,
        )
        embedder = Embedder(client, CACHE_PATH, model=EMBED_MODEL, dims=EMBED_DIMS)
        stores = self.stores()
        hits: dict[str, dict[str, list]] = {}
        for question in questions:
            qid = question.get("id", "?")
            hits[qid] = {
                name: vector_search(store, embedder, question["question"], k=self.k)
                for name, store in stores.items()
            }

        print("День 22 · поиск по контрольным вопросам (только эмбеддинги)")
        print()
        print("  вопрос  exact  fixed                    structure")
        summaries = {}
        for name in ("fixed", "structure"):
            summaries[name] = search_summary(
                questions, {qid: rows[name] for qid, rows in hits.items()}, k=self.k
            )
        for question in questions:
            qid = question.get("id", "?")
            rows = {row["id"]: row for row in summaries["fixed"]["rows"]}
            rows_structure = {row["id"]: row for row in summaries["structure"]["rows"]}
            fixed = rows[qid]
            structure = rows_structure[qid]
            print(f"  {qid:<6}  {'да' if question.get('exact') else '—':<4}  "
                  f"{self._rank_cell(fixed):<22}  {self._rank_cell(structure)}")

        print()
        for name in ("fixed", "structure"):
            summary = summaries[name]
            exact = summary.get("exact", {})
            misses = ", ".join(summary.get("misses", [])) or "нет"
            exact_misses = ", ".join(exact.get("misses", [])) or "нет"
            print(f"  {name}: hit@{self.k} {summary['hit']}/{summary['total']}; "
                  f"exact {exact.get('hit', 0)}/{exact.get('total', 0)}; "
                  f"промахи: {misses}; exact-промахи: {exact_misses}")
        exact_misses = {name: len(summaries[name].get("exact", {}).get("misses", []))
                        for name in ("fixed", "structure")}
        enough = any(count >= 2 for count in exact_misses.values())
        print()
        print("  §6.1: exact-промахов " + ", ".join(
            f"{name} — {count}" for name, count in exact_misses.items())
              + "; требование «≥ 2 хотя бы в одном индексе» — "
              + ("выполнено" if enough else "НЕ выполнено"))
        print()
        stats = embedder.stats
        cost = stats["tokens"] * EMBED_PRICE / 1_000_000
        print(f"  эмбеддинги: запросов {stats['requests']}, текстов {stats['texts']}, "
              f"из кэша {stats['cached']}, токенов {_num(stats['tokens'])}, "
              f"стоимость {money(cost)}; время {_duration(stats['latency'])}")
        return 0

    @staticmethod
    def _rank_cell(row: dict) -> str:
        """Ячейка выдачи: ранг и chunk_id или «мимо»."""
        if not row.get("hit"):
            return "мимо"
        return f"{row['rank']}: {row['chunk_id']}"

    # --- полный прогон окна 22.2 -----------------------------------------

    def run(self, only: str | None = None) -> int:
        """Демо: `evidence`, `search` или полный прогон с отчётом."""
        if only == "evidence":
            return self.report_evidence()
        if only == "search":
            return self.report_search()
        return self.run_demo()

    def run_demo(self) -> int:
        """10 вопросов × `plain`/`rag`, hit@5 по обоим индексам, судья, отчёт."""
        started = time.perf_counter()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        questions = self.questions()
        settings = load_settings()
        agent = RagAgent(self.root, strategy=self.strategy, k=self.k)
        judge_model = JUDGE_MODEL if agent.model != JUDGE_MODEL else "deepseek-v4.1-flash"
        judge_client = LLMClient(
            settings.base_url,
            settings.api_key,
            judge_model,
            timeout=settings.timeout,
            retries=settings.retries,
        )
        stores = self.stores()

        print("День 22 · ответы с RAG и без RAG")
        print(f"  ответы: {agent.model}; судья: {judge_model}; индекс: {self.strategy}")
        answer_usage, judge_usage = _usage_total(), _usage_total()
        rows = []
        all_hits: dict[str, dict[str, list]] = {name: {} for name in stores}
        for number, question in enumerate(questions, 1):
            qid = question.get("id", f"q{number:02d}")
            query = question["question"]
            hits = {
                name: vector_search(store, agent.embedder, query, k=self.k)
                for name, store in stores.items()
            }
            for name in stores:
                all_hits[name][qid] = hits[name]
            plain = agent.ask(query, "plain")
            rag = agent.ask(query, "rag")
            _usage_add(answer_usage, plain.usage)
            _usage_add(answer_usage, rag.usage)
            plain_judge = judge(judge_client, question, plain.text)
            rag_judge = judge(judge_client, question, rag.text)
            _usage_add(judge_usage, plain_judge.get("usage"))
            _usage_add(judge_usage, rag_judge.get("usage"))
            facts_plain = check_facts(plain.text, question.get("facts", []))
            facts_rag = check_facts(rag.text, question.get("facts", []))
            classes = {
                "plain": answer_class(
                    question, [], plain.text, mode="plain",
                    judge_verdict=plain_judge.get("verdict"),
                ),
                "rag": answer_class(
                    question, hits[self.strategy], rag.text, mode="rag",
                    judge_verdict=rag_judge.get("verdict"),
                ),
            }
            hit = {name: hit_at_k(hits[name], question, k=self.k) for name in hits}
            rows.append({
                "id": qid,
                "question": query,
                "expected": question.get("expected", ""),
                "source": question.get("source", ""),
                "exact": bool(question.get("exact")),
                "plain": plain,
                "rag": rag,
                "judge": {"plain": plain_judge, "rag": rag_judge},
                "facts": {"plain": facts_plain, "rag": facts_rag},
                "class": classes,
                "hit": hit,
                "noise": context_noise(rag.hits, question),
            })
            print(f"  {qid}: plain — {classes['plain']}, rag — {classes['rag']}"
                  f"{', мусор ' + str(len(rows[-1]['noise'])) if rows[-1]['noise'] else ''}")

        summaries = {
            name: search_summary(questions, all_hits[name], k=self.k)
            for name in stores
        }
        both_miss = [
            row["id"] for row in rows
            if not row["hit"]["fixed"]["hit"] and not row["hit"]["structure"]["hit"]
        ]
        discrepancies = []
        for row in rows:
            facts = row["facts"]["rag"]
            verdict = row["judge"]["rag"].get("verdict", "")
            if facts["correct"] and verdict != "correct":
                kind = "факты кодом сошлись, судья не поставил correct"
            elif not facts["correct"] and verdict == "correct":
                kind = "судья поставил correct, факты кодом сошлись не все"
            else:
                continue
            discrepancies.append({
                "id": row["id"],
                "kind": kind,
                "facts": facts,
                "verdict": verdict,
                "why": row["judge"]["rag"].get("why", ""),
            })

        rag_correct = sum(1 for row in rows if row["class"]["rag"] == "correct")
        plain_correct = sum(1 for row in rows if row["class"]["plain"] == "correct")
        total_time = time.perf_counter() - started
        answer_cost = _cost(agent.model, answer_usage)
        judge_cost = _cost(judge_model, judge_usage)
        known_costs = [cost for cost in (answer_cost, judge_cost) if cost is not None]
        total_cost = sum(known_costs) if known_costs else None
        payload = {
            "stamp": stamp,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "answer_model": agent.model,
            "judge_model": judge_model,
            "strategy": self.strategy,
            "k": self.k,
            "questions": len(questions),
            "rows": [
                {
                    **{key: row[key] for key in ("id", "question", "expected", "source", "exact", "class", "hit", "noise")},
                    "plain": {"text": row["plain"].text, "usage": row["plain"].usage,
                              "latency": row["plain"].latency},
                    "rag": {
                        "text": row["rag"].text,
                        "usage": row["rag"].usage,
                        "latency": row["rag"].latency,
                        "sources": [
                            {"chunk_id": hit.chunk.chunk_id, "source": hit.chunk.source,
                             "section": hit.chunk.section}
                            for hit in row["rag"].hits
                        ],
                    },
                    "judge": row["judge"],
                    "facts": row["facts"],
                }
                for row in rows
            ],
            "summary": {
                "rag_correct": rag_correct,
                "plain_correct": plain_correct,
                "search": summaries,
                "both_miss": both_miss,
                "classes_rag": dict(Counter(row["class"]["rag"] for row in rows)),
                "classes_plain": dict(Counter(row["class"]["plain"] for row in rows)),
                "discrepancies": discrepancies,
            },
            "usage": {"answer": answer_usage, "judge": judge_usage},
            "cost": {"answer": answer_cost, "judge": judge_cost, "total": total_cost},
            "timing": {"total": total_time},
        }
        RESULTS_DIR.mkdir(exist_ok=True)
        json_path = RESULTS_DIR / f"day22_{stamp}.json"
        md_path = RESULTS_DIR / f"day22_{stamp}.md"
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path.write_text(self._markdown(payload), encoding="utf-8")
        self._print_demo_summary(payload)
        print()
        print(f"Итог: {_duration(total_time)}, отчёт: {md_path.relative_to(self.root)}, {json_path.name}")
        return 0

    @staticmethod
    def _print_demo_summary(payload: dict) -> None:
        """Короткая сводка полного прогона (до ~40 строк)."""
        summary = payload["summary"]
        print()
        print(f"  с RAG верно: {summary['rag_correct']}/{payload['questions']}; "
              f"без RAG: {summary['plain_correct']}/{payload['questions']}")
        for name, search in summary["search"].items():
            exact = search.get("exact", {})
            print(f"  hit@5 {name}: {search['hit']}/{search['total']}; "
                  f"exact {exact.get('hit', 0)}/{exact.get('total', 0)}; "
                  f"промахи: {', '.join(search.get('misses', [])) or 'нет'}")
        print("  классы RAG: " + ", ".join(
            f"{name} — {count}" for name, count in sorted(summary["classes_rag"].items())))
        print(f"  улика не найдена ни в одном индексе: {len(summary.get('both_miss', []))} "
              f"({', '.join(summary.get('both_miss', [])) or 'нет'}); "
              f"расхождений кода и судьи: {len(summary.get('discrepancies', []))}")
        usage = payload["usage"]
        print(f"  токены ответов: {_num(usage['answer']['prompt'])} вход / "
              f"{_num(usage['answer']['completion'])} выход; "
              f"судья: {_num(usage['judge']['prompt'])} / {_num(usage['judge']['completion'])}")
        if payload["cost"]["answer"] is not None:
            print(f"  стоимость ответов: {money(payload['cost']['answer'])}")
        if payload["cost"]["judge"] is not None:
            print(f"  стоимость судьи: {money(payload['cost']['judge'])}")
        if payload["cost"].get("total") is not None:
            print(f"  стоимость всего: {money(payload['cost']['total'])}")

    def _markdown(self, payload: dict) -> str:
        """Отчёт полного прогона в Markdown."""
        summary = payload["summary"]
        misses = {
            name: search.get("misses", []) for name, search in summary["search"].items()
        }
        lines = [
            f"# День 22 · Первый RAG-запрос — прогон {payload['stamp']}",
            "",
            f"Ответы: `{payload['answer_model']}`; судья: `{payload['judge_model']}`; "
            f"индекс ответа: `{payload['strategy']}`; K = {payload['k']}.",
            "",
            "## Итог",
            "",
            f"- С RAG верно: **{summary['rag_correct']} из {payload['questions']}**.",
            f"- Без RAG верно: **{summary['plain_correct']} из {payload['questions']}**.",
        ]
        for name, search in summary["search"].items():
            exact = search.get("exact", {})
            lines.append(
                f"- hit@{payload['k']} `{name}`: {search['hit']}/{search['total']}; "
                f"exact {exact.get('hit', 0)}/{exact.get('total', 0)}; "
                f"промахи: {', '.join(search.get('misses', [])) or 'нет'}."
            )
        both_miss = summary.get("both_miss", [])
        lines += [
            f"- Улика не попала в top-{payload['k']}: `fixed` — "
            f"{len(misses.get('fixed', []))} ({', '.join(misses.get('fixed', [])) or 'нет'}), "
            f"`structure` — {len(misses.get('structure', []))} "
            f"({', '.join(misses.get('structure', [])) or 'нет'}); "
            f"ни в одном индексе — {len(both_miss)} ({', '.join(both_miss) or 'нет'}).",
            "- Классы RAG: " + ", ".join(
                f"{name} — {count}" for name, count in sorted(summary["classes_rag"].items())
            ) + ".",
            "",
            "## Вопросы",
            "",
            "| # | Вопрос | Ожидание | Источник | Без RAG | С RAG | Верно? plain / rag | Улика в top-5 fixed / structure | Класс RAG |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for row in payload["rows"]:
            fixed = row["hit"]["fixed"]
            structure = row["hit"]["structure"]
            hit_cell = (
                f"{fixed['rank'] if fixed['hit'] else '—'} / "
                f"{structure['rank'] if structure['hit'] else '—'}"
            )
            lines.append(
                f"| {row['id']} | {_md_cell(row['question'], 80)} | "
                f"{_md_cell(row['expected'], 160)} | {row['source']} | "
                f"{_md_cell(row['plain']['text'], 300)} | {_md_cell(row['rag']['text'], 300)} | "
                f"{'да' if row['class']['plain'] == 'correct' else 'нет'} / "
                f"{'да' if row['class']['rag'] == 'correct' else 'нет'} | "
                f"{hit_cell} | {row['class']['rag']} |"
            )

        lines += ["", "## Разбор ошибок", ""]
        errors = [row for row in payload["rows"] if row["class"]["rag"] != "correct"]
        if not errors:
            lines.append("Ошибок RAG нет.")
        for row in errors:
            fixed = row["hit"]["fixed"]
            structure = row["hit"]["structure"]
            context = (
                "улика в контексте есть" if structure["hit"]
                else "в контексте ответа улики нет"
            )
            lines += [
                f"- **{row['id']} — {row['class']['rag']}.** Улика в top-5: `structure` — "
                f"{'да, ранг ' + str(structure['rank']) if structure['hit'] else 'нет'}, "
                f"`fixed` — {'да, ранг ' + str(fixed['rank']) if fixed['hit'] else 'нет'}; "
                f"{context}. Ответ: «{_short(row['rag']['text'], 300)}».",
                f"  Ожидание: {_short(row['expected'], 300)}; судья: «{_short(row['judge']['rag'].get('why', ''), 300)}»; "
                f"мусор: {', '.join(row['noise']) or 'нет'}.",
            ]

        lines += ["", "## Расхождения фактов и судьи", ""]
        discrepancies = summary.get("discrepancies", [])
        if not discrepancies:
            lines.append("Расхождений нет: код и судья совпали по всем ответам RAG.")
        for item in discrepancies:
            found = ", ".join(item["facts"].get("found", [])) or "—"
            missing = ", ".join(item["facts"].get("missing", [])) or "—"
            lines += [
                f"- **{item['id']}** — {item['kind']}. Факты найдены: {_short(found, 300)}; "
                f"не найдены: {_short(missing, 300)}. Судья: `{item['verdict']}`, "
                f"«{_short(item['why'], 300)}».",
            ]

        judge_cost = (
            money(payload["cost"]["judge"]) if payload["cost"]["judge"] is not None
            else "— (цены модели-судьи нет в `day8_tokens`)"
        )
        total_cost = (
            money(payload["cost"]["total"]) if payload["cost"].get("total") is not None
            else "—"
        )
        lines += [
            "",
            "## Токены и стоимость",
            "",
            f"- Ответы: {_num(payload['usage']['answer']['prompt'])} вход, "
            f"{_num(payload['usage']['answer']['completion'])} выход; "
            f"стоимость: {money(payload['cost']['answer'])}.",
            f"- Судья: {_num(payload['usage']['judge']['prompt'])} вход, "
            f"{_num(payload['usage']['judge']['completion'])} выход; "
            f"стоимость: {judge_cost}.",
            f"- Итого: {total_cost}.",
            "",
            f"Время прогона: {_duration(payload['timing']['total'])}.",
            "",
        ]
        return "\n".join(lines)


def run_question(question: str, strategy: str, k: int) -> int:
    """Ручной вопрос: ответить в обоих режимах и показать источники RAG."""
    agent = RagAgent(ROOT, strategy=strategy, k=k)
    print(f"Вопрос: {question}")
    print(f"Модель: {agent.model}; индекс: {strategy}; K = {k}")
    for mode in ("plain", "rag"):
        print()
        print(f"=== Режим {mode} ===")
        answer = agent.ask(question, mode)
        print(answer.text or "(пустой ответ)")
        if mode == "rag":
            print()
            print("Источники:")
            for hit in answer.hits:
                chunk = hit.chunk
                print(f"  [{hit.rank}] {hit.score:.4f}  {chunk.chunk_id}  "
                      f"{chunk.source} · {chunk.section}")
        parsed = Usage.parse(answer.usage)
        print(f"\nТокены: {parsed.prompt} вход, {parsed.completion} выход; "
              f"время {answer.latency:.2f} с")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Аргументы запуска: вопрос, демо и части проверки."""
    parser = argparse.ArgumentParser(description="День 22: RAG-запрос по базе знаний.")
    parser.add_argument("question", nargs="?", help="вопрос для ответа в режимах plain и rag")
    parser.add_argument("--demo", action="store_true", help="прогон без диалога")
    parser.add_argument("--only", choices=("evidence", "search"),
                        help="часть прогона: проверка набора или поиск")
    parser.add_argument("--strategy", choices=("fixed", "structure"), default=ANSWER_STRATEGY,
                        help="нарезка для ответа (по умолчанию structure)")
    parser.add_argument("--k", type=int, default=K, help="сколько фрагментов брать в контекст")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Разбор аргументов и запуск вопроса или проверки."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.question:
        return run_question(args.question, args.strategy, args.k)
    if not args.demo:
        parser.print_help()
        return 2
    return Day22(ROOT, strategy=args.strategy, k=args.k).run(args.only)


if __name__ == "__main__":
    from run_timer import run_timed
    sys.exit(run_timed(main))
