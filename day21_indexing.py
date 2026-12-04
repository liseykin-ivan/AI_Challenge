"""День 21 — индексация корпуса: две нарезки, эмбеддинги и два индекса.

Полный прогон с моделью эмбеддингов:
    .\\.venv\\Scripts\\python.exe day21_indexing.py --demo

Проверка нарезки без модели и без файлов в results/:
    .\\.venv\\Scripts\\python.exe day21_indexing.py --demo --only chunks

Пайплайн: корпус §2.2 → обе нарезки §5 → метрики §5.3 → эмбеддинги §4.1 →
индексы `memory/rag/index_fixed.sqlite` и `index_structure.sqlite` §4.3 →
отчёт `results/day21_<время>.md/.json`. Повторный прогон не тратит токены:
векторы берутся из `memory/rag/embed_cache.sqlite`.
"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from config import load_settings
from day8_tokens import money
from llm_client import LLMClient
from rag.chunking import FixedChunker, StructureChunker
from rag.corpus import load_corpus
from rag.embeddings import Embedder
from rag.quality import chunk_issues, chunk_report
from rag.store import IndexStore

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RAG_DIR = ROOT / "memory" / "rag"
CACHE_PATH = RAG_DIR / "embed_cache.sqlite"
INDEX_PATHS = {"fixed": RAG_DIR / "index_fixed.sqlite", "structure": RAG_DIR / "index_structure.sqlite"}
COLLECTION_ORDER = ("world", "genre", "put", "design", "data", "play", "meta")
COLLECTION_TITLES = {"world": "мир Девяти Рек", "genre": "жанр уся/сянься", "put": "канон «Пути»",
                     "design": "игровой дизайн", "data": "JSON-данные", "play": "настольная игра",
                     "meta": "мета и сверка"}
EXCLUDED_MARKERS = ("knowledge/04_agents/", "knowledge/06_data/manifest.json",
                    "knowledge/07_playable/map_prompt.md")
FIXED_SIZE, FIXED_OVERLAP = 800, 150
STRUCTURE_MIN, STRUCTURE_MAX = 650, 1500
PARAMS = {"fixed": {"size": FIXED_SIZE, "overlap": FIXED_OVERLAP},
          "structure": {"min_chars": STRUCTURE_MIN, "max_chars": STRUCTURE_MAX}}
EMBED_MODEL = "qwen3-embedding-8b"
EMBED_DIMS = 1024
EMBED_PRICE = 0.01  # $ за 1 млн токенов, §4.1 договора
EMBED_BATCH = 32
CHECK_QUESTION = "Что такое Павильон Тысячи Свитков?"


def _num(value: float) -> str:
    """Целое с пробелами между тысячами: 417 000."""
    return f"{int(round(value)):,}".replace(",", " ")


def _duration(seconds: float) -> str:
    """Время в секундах или минутах с секундами."""
    if seconds < 60:
        return f"{seconds:.1f} с"
    return f"{int(seconds // 60)} мин {seconds % 60:.0f} с"


def _short(text: str, limit: int = 300) -> str:
    """Одна строка без лишних пробелов, не длиннее limit знаков."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _window(text: str, pos: int, side: int = 120) -> str:
    """Цитата вокруг границы: side знаков слева, маркер и side знаков справа."""
    left = " ".join(text[max(0, pos - side):pos].split())
    right = " ".join(text[pos:pos + side].split())
    return f"…{left} ⟦граница⟧ {right}…"


class Indexer:
    """Пайплайн Дня 21: корпус → нарезки → метрики → эмбеддинги → индексы → отчёт."""

    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self.docs = []
        self.chunks: dict[str, list] = {}

    def load(self) -> list:
        """Читает корпус по §2.2 договора."""
        self.docs = load_corpus(self.root)
        return self.docs

    def split(self) -> dict[str, list]:
        """Режет корпус двумя стратегиями §5.1–5.2.

        Параметры подобраны в окне 21.1: средние размеры fixed и structure
        расходятся меньше чем на 30% (решение — §10 договора).
        """
        self.chunks = {"fixed": [], "structure": []}
        fixed = FixedChunker(size=FIXED_SIZE, overlap=FIXED_OVERLAP)
        structure = StructureChunker(min_chars=STRUCTURE_MIN, max_chars=STRUCTURE_MAX)
        for doc in self.docs:
            self.chunks["fixed"].extend(fixed.split(doc))
            self.chunks["structure"].extend(structure.split(doc))
        return self.chunks

    def chunk_reports(self) -> dict[str, dict]:
        """Метрики §5.3 по каждой стратегии."""
        return {name: chunk_report(self.docs, chunks) for name, chunks in self.chunks.items()}

    # --- проверки каркаса -------------------------------------------------

    @staticmethod
    def _check_chunks(docs, chunks_by_strategy) -> list[str]:
        """Проверки каркаса: состав корпуса, поля фрагментов, уникальность chunk_id."""
        problems = []
        sources = {doc.source for doc in docs}
        if any(marker in source for source in sources for marker in EXCLUDED_MARKERS):
            problems.append("в корпус попали исключённые файлы §2.2")
        for strategy, chunks in chunks_by_strategy.items():
            ids = [chunk.chunk_id for chunk in chunks]
            if len(ids) != len(set(ids)):
                problems.append(f"{strategy}: повторяются chunk_id")
            required = ("source", "title", "section", "chunk_id", "collection")
            empty = sum(1 for chunk in chunks if any(not getattr(chunk, field) for field in required))
            if empty:
                problems.append(f"{strategy}: пустые обязательные поля у {empty} фрагментов")
            if any(chunk.strategy != strategy for chunk in chunks):
                problems.append(f"{strategy}: чужой strategy во фрагментах")
        return problems

    def _check_indexes(self, indexes: dict, top3: dict) -> list[str]:
        """Проверки индексов: размеры, нормировка, доступность топ-3."""
        problems = []
        for strategy, info in indexes.items():
            store, chunks = info["store"], self.chunks[strategy]
            if len(store.chunks) != len(chunks) or store.matrix.shape != (len(chunks), EMBED_DIMS):
                problems.append(f"{strategy}: размер индекса не совпал с нарезкой")
                continue
            norms = np.linalg.norm(store.matrix, axis=1)
            if np.any(np.abs(norms - 1.0) > 1e-3):
                problems.append(f"{strategy}: векторы не нормированы")
            if len(top3.get(strategy, [])) != 3:
                problems.append(f"{strategy}: проверочный вопрос не дал топ-3")
        return problems

    # --- корпус и таблицы -------------------------------------------------

    def _corpus_info(self) -> dict:
        """Объём корпуса по коллекциям и видам файлов."""
        by_collection: dict[str, list] = {}
        for doc in self.docs:
            by_collection.setdefault(doc.collection, []).append(doc)
        kinds = Counter(Path(doc.source).suffix.lstrip(".").lower() or "без расширения"
                        for doc in self.docs)
        total_chars = sum(len(doc.text) for doc in self.docs)
        return {
            "documents": len(self.docs),
            "chars": total_chars,
            "pages": round(total_chars / 1800),
            "kinds": dict(sorted(kinds.items())),
            "by_collection": {
                collection: {
                    "title": COLLECTION_TITLES.get(collection, collection),
                    "docs": len(docs),
                    "chars": sum(len(doc.text) for doc in docs),
                    "chunks": {name: sum(1 for chunk in self.chunks.get(name, [])
                                         if chunk.collection == collection)
                               for name in ("fixed", "structure")},
                }
                for collection, docs in sorted(
                    by_collection.items(),
                    key=lambda item: COLLECTION_ORDER.index(item[0])
                    if item[0] in COLLECTION_ORDER else len(COLLECTION_ORDER),
                )
            },
            "composition": ("README и статьи — Markdown, игровые данные — JSON "
                            "(эквивалент кода: глоссарий, ступени, фракции, таблицы), PDF нет"),
            "excluded": list(EXCLUDED_MARKERS),
            "books_indexed": False,
        }

    def _print_corpus(self) -> None:
        """Объём корпуса по коллекциям и видам файлов."""
        info = self._corpus_info()
        print("Корпус")
        print(f"  документов: {info['documents']}, знаков: {_num(info['chars'])} "
              f"(~{info['pages']} стр. по 1 800)")
        print("  файлы: " + ", ".join(f"{kind} — {count}" for kind, count in info["kinds"].items()))
        print("  коллекция                 файлов   знаков")
        for collection, row in info["by_collection"].items():
            print(f"  {collection:<8} {row['title']:<17} {row['docs']:>6}  {_num(row['chars']):>8}")

    def _print_sizes(self, reports: dict[str, dict]) -> None:
        """Таблица размеров фрагментов."""
        print("Размеры фрагментов, знаков")
        print("  стратегия   всего    мин  медиана    p90    макс  средний  <200  >1500")
        for strategy in ("fixed", "structure"):
            report = reports[strategy]
            print(f"  {strategy:<10} {report['n_chunks']:>6} {report['min']:>7} "
                  f"{report['median']:>8.0f} {report['p90']:>7} {report['max']:>7} "
                  f"{report['mean']:>8.0f} {report['short_200']:>5} {report['long_1500']:>6}")

    def _print_breaks(self, reports: dict[str, dict]) -> None:
        """Таблица разрывов и фрагментов без контекста."""
        print("Разрывы блоков (фрагментов с разрывом)")
        print("  стратегия   предл.  список  таблица    код   JSON  заголовок  без контекста")
        for strategy in ("fixed", "structure"):
            report = reports[strategy]
            breaks = report["breaks"]
            print(f"  {strategy:<10} {breaks['sentence']:>7} {breaks['list']:>7} "
                  f"{breaks['table']:>8} {breaks['code']:>6} {breaks['json']:>5} "
                  f"{breaks['heading']:>10} {report['no_context']:>13}")

    def _print_checks(self, reports: dict[str, dict]) -> None:
        """Сводка проверок и сопоставимость средних размеров."""
        problems = self._check_chunks(self.docs, self.chunks)
        fixed_mean = reports["fixed"]["mean"]
        structure_mean = reports["structure"]["mean"]
        base = max(fixed_mean, structure_mean, 1.0)
        diff = abs(fixed_mean - structure_mean) / base * 100
        coverage = {name: len({chunk.source for chunk in chunks})
                    for name, chunks in self.chunks.items()}
        print("Проверки")
        print(f"  документов с фрагментами: fixed — {coverage['fixed']}, "
              f"structure — {coverage['structure']} из {len(self.docs)}")
        print(f"  средний размер: fixed {fixed_mean:.0f}, structure {structure_mean:.0f}, "
              f"разница {diff:.1f}% (порог ~30%)")
        if diff > 30:
            problems.append(f"средние размеры различаются на {diff:.1f}% (> 30%)")
        if problems:
            for problem in problems:
                print(f"  ОШИБКА: {problem}")
        else:
            print("  обязательные поля заполнены, chunk_id уникальны, исключённых файлов нет")

    # --- эмбеддинги и индексы --------------------------------------------

    def _corpus_sha(self) -> str:
        """Отпечаток содержимого корпуса: пути и тексты файлов."""
        digest = hashlib.sha256()
        for doc in self.docs:
            digest.update(doc.source.encode("utf-8") + b"\0")
            digest.update(hashlib.sha256(doc.text.encode("utf-8")).digest())
        return digest.hexdigest()[:16]

    def embed_and_build(self) -> tuple[dict, Embedder]:
        """Эмбеддинги обеих нарезок и сборка двух SQLite-индексов."""
        settings = load_settings()
        client = LLMClient(settings.base_url, settings.api_key, settings.model,
                           timeout=settings.timeout, retries=settings.retries)
        embedder = Embedder(client, CACHE_PATH, model=EMBED_MODEL, dims=EMBED_DIMS)
        corpus_sha = self._corpus_sha()
        indexes = {}
        for strategy in ("fixed", "structure"):
            chunks = self.chunks[strategy]
            before = dict(embedder.stats)
            started = time.perf_counter()
            vectors = embedder.docs([chunk.text for chunk in chunks])
            embed_time = time.perf_counter() - started
            delta = {key: embedder.stats[key] - before[key] for key in before}
            meta = {
                "strategy": strategy,
                "params": PARAMS[strategy],
                "embed_model": EMBED_MODEL,
                "dims": EMBED_DIMS,
                "corpus_sha": corpus_sha,
                "built_at": datetime.now().isoformat(timespec="seconds"),
                "n_chunks": len(chunks),
            }
            started = time.perf_counter()
            store = IndexStore.build(INDEX_PATHS[strategy], chunks, vectors, meta)
            build_time = time.perf_counter() - started
            indexes[strategy] = {
                "store": store,
                "meta": meta,
                "path": INDEX_PATHS[strategy],
                "size_bytes": INDEX_PATHS[strategy].stat().st_size,
                "embed_time": embed_time,
                "build_time": build_time,
                "delta": delta,
            }
            print(f"  {strategy}: {len(chunks)} фрагментов, {_num(delta['tokens'])} токенов "
                  f"(из кэша {_num(delta['cached'])}), {_duration(embed_time)}")
        return indexes, embedder

    @staticmethod
    def top3(store: IndexStore, embedder: Embedder, question: str = CHECK_QUESTION) -> list[dict]:
        """Top-3 векторного поиска: проверка, что индекс работает (§8.1)."""
        if not store.matrix.size:
            return []
        scores = store.matrix @ embedder.query(question)
        order = np.argsort(-scores)[:3]
        rows = []
        for rank, position in enumerate(order, 1):
            chunk = store.chunks[int(position)]
            rows.append({
                "rank": rank,
                "score": round(float(scores[position]), 4),
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "section": chunk.section,
                "snippet": _short(chunk.text, 180),
            })
        return rows

    # --- примеры для отчёта ----------------------------------------------

    def _examples(self) -> dict:
        """2–3 примера разрывов и фрагментов без контекста для `fixed`."""
        docs = {doc.source: doc for doc in self.docs}
        issues = chunk_issues(self.docs, self.chunks["fixed"])
        breaks, used_sources = [], set()
        # По одному примеру на группу: код/JSON, таблица, список или предложение.
        for group in ({"code", "json"}, {"table"}, {"list", "sentence", "heading"}):
            for issue in issues:
                chunk = issue["chunk"]
                sides = [side for side in ("start", "end") if set(issue[side]) & group]
                if not sides or chunk.source in used_sources:
                    continue
                side = max(sides, key=lambda name: (len(set(issue[name]) & group), len(issue[name])))
                doc = docs.get(chunk.source)
                text = doc.text if doc else chunk.text
                position = chunk.char_end if side == "end" else chunk.char_start
                breaks.append({
                    "chunk_id": chunk.chunk_id,
                    "kinds": sorted(issue[side]),
                    "boundary": "в конце" if side == "end" else "в начале",
                    "quote": _window(text, position),
                })
                used_sources.add(chunk.source)
                break
        no_context, used_sources = [], set()
        for issue in issues:
            chunk = issue["chunk"]
            if not issue["no_context"] or chunk.source in used_sources:
                continue
            used_sources.add(chunk.source)
            no_context.append({
                "chunk_id": chunk.chunk_id,
                "section": chunk.section or "(нет)",
                "source": chunk.source,
                "quote": _short(chunk.text, 300),
            })
            if len(no_context) == 3:
                break
        return {"breaks": breaks, "no_context": no_context}

    # --- отчёты -----------------------------------------------------------

    def report_chunks(self) -> int:
        """Режим `--demo --only chunks`: сводка без модели и без файлов."""
        if not self.docs:
            self.load()
        if not self.chunks:
            self.split()
        reports = self.chunk_reports()
        print("День 21 · нарезка корпуса (без модели)")
        print()
        self._print_corpus()
        print()
        self._print_sizes(reports)
        print()
        self._print_breaks(reports)
        print()
        self._print_checks(reports)
        return 0 if not self._check_chunks(self.docs, self.chunks) else 1

    def run(self, only: str | None = None) -> int:
        """Полный прогон `--demo`: эмбеддинги, индексы и отчёт в results/."""
        if only == "chunks":
            return self.report_chunks()
        started = time.perf_counter()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.load()
        self.split()
        reports = self.chunk_reports()
        print("День 21 · индексация корпуса")
        print()
        self._print_corpus()
        print()
        self._print_sizes(reports)
        print()
        self._print_breaks(reports)
        print()
        self._print_checks(reports)
        print()
        print(f"Эмбеддинги: {EMBED_MODEL}, {EMBED_DIMS} измерений, пакет до {EMBED_BATCH} текстов")
        indexes, embedder = self.embed_and_build()
        print()
        top3 = {strategy: self.top3(info["store"], embedder) for strategy, info in indexes.items()}
        problems = self._check_chunks(self.docs, self.chunks)
        problems += self._check_indexes(indexes, top3)
        if problems:
            for problem in problems:
                print(f"  ОШИБКА: {problem}")
        else:
            print("  проверки индексов: размеры совпали, векторы нормированы, топ-3 есть у обоих")
        for strategy, rows in top3.items():
            print(f"  {strategy}: " + " · ".join(
                f"{row['score']:.3f} {row['chunk_id']}" for row in rows))
        total_time = time.perf_counter() - started
        payload = {
            "stamp": stamp,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "embed_model": EMBED_MODEL,
            "dims": EMBED_DIMS,
            "batch": EMBED_BATCH,
            "price_per_mtok": EMBED_PRICE,
            "question": CHECK_QUESTION,
            "corpus": self._corpus_info(),
            "chunking": reports,
            "examples": self._examples(),
            "longest_structure": max(
                ({"chunk_id": chunk.chunk_id, "kind": chunk.kind, "chars": len(chunk.text)}
                 for chunk in self.chunks["structure"]),
                key=lambda row: row["chars"],
                default={},
            ),
            "indexes": {
                strategy: {
                    **{key: (str(value) if key == "path" else value)
                       for key, value in info.items() if key not in ("store", "delta")},
                    "tokens": info["delta"]["tokens"],
                    "cached": info["delta"]["cached"],
                    "texts": info["delta"]["texts"],
                    "requests": info["delta"]["requests"],
                    "renormalized": info["delta"]["renormalized"],
                    "cost": info["delta"]["tokens"] * EMBED_PRICE / 1_000_000,
                }
                for strategy, info in indexes.items()
            },
            "top3": top3,
            "checks": problems,
            "timing": {"total": total_time,
                       "embed": sum(info["embed_time"] for info in indexes.values()),
                       "build": sum(info["build_time"] for info in indexes.values())},
        }
        RESULTS_DIR.mkdir(exist_ok=True)
        json_path = RESULTS_DIR / f"day21_{stamp}.json"
        md_path = RESULTS_DIR / f"day21_{stamp}.md"
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path.write_text(self._markdown(payload), encoding="utf-8")
        print()
        print(f"Итог: {total_time:.1f} с, отчёт: {md_path.relative_to(ROOT)}, {json_path.name}")
        return 0 if not problems else 1

    def _markdown(self, payload: dict) -> str:
        """Отчёт прогона в Markdown."""
        stamp = payload["stamp"]
        corpus = payload["corpus"]
        lines = [
            f"# День 21 · Индексация документов — прогон {stamp}",
            "",
            f"Модель эмбеддингов: `{payload['embed_model']}` ({payload['dims']} измерений), "
            f"ключ и `base_url` — OpenCode Go.",
            "",
            "## Корпус",
            "",
            f"{corpus['documents']} документов, {_num(corpus['chars'])} знаков "
            f"(~{corpus['pages']} страниц по 1 800 знаков; минимум задания — 20–30). "
            f"{corpus['composition']}.",
            "",
            "| Коллекция | Что внутри | Файлов | Знаков | fixed | structure |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for collection, row in corpus["by_collection"].items():
            lines.append(f"| `{collection}` | {row['title']} | {row['docs']} | "
                         f"{_num(row['chars'])} | {row['chunks']['fixed']} | "
                         f"{row['chunks']['structure']} |")
        lines += [
            "",
            "Книги цикла «Путь» (`Xianxia/`) не индексируются: в корпусе только анализ из `knowledge/`, "
            "свитки `archive/` и слухи `rumors/`.",
            "",
            "## Сравнение нарезок",
            "",
            "| Метрика | `fixed` | `structure` |",
            "|---|---:|---:|",
        ]
        metr = [
            ("Фрагментов", "n_chunks"),
            ("Знаков: мин", "min"),
            ("Медиана", "median"),
            ("p90", "p90"),
            ("Максимум", "max"),
            ("Средний размер", "mean"),
            ("Короче 200 знаков", "short_200"),
            ("Длиннее 1 500 знаков", "long_1500"),
        ]
        fixed, structure = payload["chunking"]["fixed"], payload["chunking"]["structure"]
        longest = payload["longest_structure"]
        for title, key in metr:
            lines.append(f"| {title} | {fixed[key]:.0f} | {structure[key]:.0f} |")
        for title, key in (("Разрыв предложения", "sentence"), ("Разрыв списка", "list"),
                           ("Разрыв таблицы", "table"), ("Разрыв кода", "code"),
                           ("Разрыв JSON", "json"), ("Оторванный заголовок", "heading")):
            lines.append(f"| {title} | {fixed['breaks'][key]} | {structure['breaks'][key]} |")
        lines += [
            f"| Без контекста | {fixed['no_context']} | {structure['no_context']} |",
            "",
            f"**Вывод.** `fixed` режет текст окнами по {FIXED_SIZE} знаков с перекрытием "
            f"{FIXED_OVERLAP}: средний размер {fixed['mean']:.0f} знаков, но {fixed['breaks']['sentence']} "
            f"фрагментов рвут предложение, {fixed['breaks']['list']} — список, "
            f"{fixed['breaks']['table']} — таблицу, {fixed['breaks']['code'] + fixed['breaks']['json']} — "
            f"код или JSON, {fixed['no_context']} начинаются посреди раздела без заголовка или «хлебных крошек». "
            f"`structure` режет по разделам и блокам: разрывов нет, потому что первая строка — «хлебные крошки», "
            f"а таблицы, списки и JSON-сущности остаются целиком. Плата — {structure['short_200']} фрагментов "
            f"короче 200 знаков и {structure['long_1500']} длиннее 1 500: короткие разделы и неделимые блоки "
            f"(самый длинный — `{longest['chunk_id']}` вида `{longest['kind']}`, {longest['chars']} знаков). "
            f"Средние размеры сопоставимы "
            f"(разница {abs(fixed['mean'] - structure['mean']) / max(fixed['mean'], structure['mean']) * 100:.1f}%), "
            f"поэтому сравнение честное.",
            "",
            "## Примеры разрывов (`fixed`)",
            "",
        ]
        for index, example in enumerate(payload["examples"]["breaks"], 1):
            kinds = ", ".join(example["kinds"])
            lines += [
                f"{index}. `{example['chunk_id']}` — {kinds}; граница {example['boundary']} фрагмента:",
                "",
                f"   > {example['quote']}",
                "",
            ]
        lines += ["", "## Фрагменты без контекста (`fixed`)", ""]
        for index, example in enumerate(payload["examples"]["no_context"], 1):
            lines += [
                f"{index}. `{example['chunk_id']}` · {example['source']} · раздел «{example['section']}» — "
                "заголовка и «хлебных крошек» нет:",
                "",
                f"   > {example['quote']}",
                "",
            ]
        lines += [
            "## Параметры индексов",
            "",
            "| Параметр | `fixed` | `structure` |",
            "|---|---|---|",
        ]
        idx = payload["indexes"]
        rows = [
            ("Файл", lambda info: f"`{Path(info['path']).name}`"),
            ("Фрагментов", lambda info: str(info["meta"]["n_chunks"])),
            ("Модель", lambda info: f"`{info['meta']['embed_model']}`"),
            ("Размерность", lambda info: str(info["meta"]["dims"])),
            ("Токенов в этом прогоне", lambda info: _num(info["tokens"])),
            ("Взято из кэша", lambda info: _num(info["cached"])),
            ("Стоимость", lambda info: money(info["cost"])),
            ("Время эмбеддингов", lambda info: _duration(info["embed_time"])),
            ("Время сборки индекса", lambda info: _duration(info["build_time"])),
            ("Размер файла", lambda info: f"{info['size_bytes'] / 1024 / 1024:.1f} МБ"),
            ("corpus_sha", lambda info: f"`{info['meta']['corpus_sha']}`"),
        ]
        for title, value in rows:
            lines.append(f"| {title} | {value(idx['fixed'])} | {value(idx['structure'])} |")
        lines += [
            "",
            f"Цена эмбеддингов — ${payload['price_per_mtok']} за 1 млн токенов (§4.1). "
            "Повторный прогон берёт векторы из `memory/rag/embed_cache.sqlite` и токенов не тратит.",
            "",
            "## Проверка индекса",
            "",
            f"Вопрос: «{payload['question']}»",
            "",
        ]
        for strategy in ("fixed", "structure"):
            lines += [f"### `{strategy}`", "", "| # | Косинус | Фрагмент | Источник · раздел | Начало текста |",
                      "|---:|---:|---|---|---|"]
            for row in payload["top3"][strategy]:
                snippet = row["snippet"].replace("|", "\\|")
                lines.append(f"| {row['rank']} | {row['score']:.4f} | `{row['chunk_id']}` | "
                             f"{row['source']} · {row['section']} | {snippet} |")
            lines.append("")
        lines += [
            "## Проверки",
            "",
        ]
        if payload["checks"]:
            lines += [f"- ❌ {problem}" for problem in payload["checks"]]
        else:
            lines += [
                "- ✅ обязательные поля фрагментов заполнены, `chunk_id` уникальны;",
                "- ✅ исключённых файлов §2.2 в корпусе нет;",
                "- ✅ размеры индексов совпали с нарезками, векторы нормированы;",
                "- ✅ проверочный вопрос дал топ-3 в обоих индексах.",
            ]
        lines += [
            "",
            f"Время прогона: {_duration(payload['timing']['total'])}.",
            "",
        ]
        return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Аргументы запуска: демо и части прогона."""
    parser = argparse.ArgumentParser(description="День 21: индексация корпуса базы знаний.")
    parser.add_argument("--demo", action="store_true", help="прогон без диалога")
    parser.add_argument("--only", choices=("chunks",),
                        help="часть прогона: только нарезка и метрики, без модели")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Разбор аргументов и запуск пайплайна."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.demo:
        parser.print_help()
        return 2
    return Indexer(ROOT).run(args.only)


if __name__ == "__main__":
    from run_timer import run_timed
    sys.exit(run_timed(main))
