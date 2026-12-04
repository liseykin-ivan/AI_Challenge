"""Лексический поиск по индексу RAG: FTS5 по основам и по тексту без стемминга.

День 23 (§8.3): BM25 дополняет векторный поиск на точных терминах и ID. В файле
индекса (`store.path`) создаётся виртуальная таблица FTS5 `chunks_fts` с двумя
колонками: `stem_text` — нормализованный текст, разбитый на слова и прогнанный
через русский стеммер Snowball, и `plain_text` — тот же текст без стемминга.
Тексты нормализуются как улики (§6.4): нижний регистр, `ё` → `е`, без разметки,
пробелы схлопнуты. `remove_diacritics` в FTS5 действует только на латиницу,
поэтому нормализацию делаем сами.

Интерфейс заморожен договором:

    has_fts(store) -> bool
    ensure_fts(store) -> bool                  # True — создана/пересобрана
    bm25_search(store, question, k=5, collections=None) -> list[Hit]
    rrf(lists, k=60) -> list[Hit]

`bm25_search` возвращает `Hit` с `via="bm25"`, оценкой `-bm25(...)` (FTS5 считает
меньше — лучше, а в `Hit` больше — ближе) и рангом 1…k. `rrf` сливает несколько
ранжированных списков по `chunk_id` с вкладом `1/(k + rank)`; `k` — константа
RRF, а не размер выдачи, поэтому ограничение выдачи делает вызывающий.

Модуль не печатает, не вызывает модель и не знает о корпусе: только чтение
готовых фрагментов из `IndexStore`.
"""
from __future__ import annotations

import re
import sqlite3

import snowballstemmer

from .evaluate import normalize
from .schema import Hit

# Слова — последовательности букв и цифр; подчёркивание словом не считается.
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
# Стеммер Snowball для русского языка; создаётся один раз на импорт модуля.
_STEMMER = snowballstemmer.stemmer("russian")

# Схема FTS-таблицы §4.3: одна строка на фрагмент `chunks`.
_CREATE_FTS = """
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    chunk_id UNINDEXED,
    stem_text,
    plain_text,
    tokenize='unicode61 remove_diacritics 0'
)
"""
_INSERT_FTS = "INSERT INTO chunks_fts(chunk_id, stem_text, plain_text) VALUES (?, ?, ?)"


def _require_path(store):
    """Путь к файлу индекса; без него FTS создать нельзя."""
    if store.path is None:
        raise ValueError(
            "у индекса нет файла (store.path is None): FTS5 хранится в SQLite-файле индекса"
        )
    return store.path


def _words(text: str) -> list[str]:
    """Слова нормализованного текста в порядке появления."""
    return _WORD_RE.findall(normalize(text))


def _stem_text(text: str) -> str:
    """Основы слов нормализованного текста, соединённые пробелами."""
    return " ".join(_STEMMER.stemWord(word) for word in _words(text))


def _table_exists(conn: sqlite3.Connection) -> bool:
    """Есть ли в файле виртуальная таблица `chunks_fts`."""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chunks_fts'"
    ).fetchone()
    return row is not None


def has_fts(store) -> bool:
    """Есть ли в файле индекса таблица FTS5 `chunks_fts`."""
    path = _require_path(store)
    if not path.is_file():
        return False
    conn = sqlite3.connect(path)
    try:
        return _table_exists(conn)
    finally:
        conn.close()


def ensure_fts(store) -> bool:
    """Создать или пересобрать FTS-таблицу по фрагментам `store.chunks`.

    Возвращает `True`, если таблица создана или пересобрана, и `False`, если
    она уже есть и число её строк совпадает с числом фрагментов. Пересборка
    (DROP + CREATE) нужна, когда таблицы нет или она устарела после изменения
    индекса. Соединение и транзакция — внутри функции.
    """
    path = _require_path(store)
    if not path.is_file():
        raise FileNotFoundError(f"файл индекса не найден: {path}")

    conn = sqlite3.connect(path)
    try:
        if _table_exists(conn):
            count = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
            if count == len(store.chunks):
                return False
        with conn:
            conn.execute("DROP TABLE IF EXISTS chunks_fts")
            conn.execute(_CREATE_FTS)
            conn.executemany(
                _INSERT_FTS,
                [
                    (chunk.chunk_id, _stem_text(chunk.text), normalize(chunk.text))
                    for chunk in store.chunks
                ],
            )
        return True
    finally:
        conn.close()


def _match_query(question: str) -> str:
    """Безопасный MATCH-запрос по основам и по исходным словам вопроса."""
    words = _words(question)
    if not words:
        return ""
    # Повторы в вопросе не влияют на выдачу, поэтому убираем их, сохраняя порядок.
    unique = list(dict.fromkeys(words))
    stems = list(dict.fromkeys(_STEMMER.stemWord(word) for word in unique))
    # Кавычки внутри слова экранируются удвоением (в наших словах их не бывает,
    # но запрос строится из внешнего текста).
    stem_terms = " OR ".join('"{}"'.format(stem.replace('"', '""')) for stem in stems)
    word_terms = " OR ".join('"{}"'.format(word.replace('"', '""')) for word in unique)
    return f'(stem_text : ({stem_terms})) OR (plain_text : ({word_terms}))'


def bm25_search(
    store,
    question: str,
    k: int = 5,
    collections: set[str] | None = None,
) -> list[Hit]:
    """Top-K фрагментов по BM25 (FTS5); `collections` — фильтр коллекций §2.3.

    Запрос ищет и по основам слов (`stem_text`), и по тексту без стемминга
    (`plain_text`), поэтому находит и словоформы, и точные термины или ID.
    Пустой вопрос и пустое множество коллекций дают `[]`. Если FTS-таблицы
    нет — `RuntimeError`: сначала нужно вызвать `ensure_fts`.
    """
    path = _require_path(store)
    if k <= 0 or not question or not question.strip():
        return []
    if not path.is_file():
        raise FileNotFoundError(f"файл индекса не найден: {path}")

    match = _match_query(question)
    if not match:
        return []

    allowed: set[str] | None = None
    if collections is not None:
        allowed = {str(name) for name in collections}
        if not allowed:
            return []

    conn = sqlite3.connect(path)
    try:
        if not _table_exists(conn):
            raise RuntimeError("FTS-таблицы нет: сначала вызовите ensure_fts(store)")

        sql = (
            "SELECT chunks_fts.chunk_id, bm25(chunks_fts) "
            "FROM chunks_fts JOIN chunks AS c ON c.chunk_id = chunks_fts.chunk_id "
            "WHERE chunks_fts MATCH ?"
        )
        params: list[object] = [match]
        if allowed is not None:
            placeholders = ", ".join("?" for _ in allowed)
            sql += f" AND c.collection IN ({placeholders})"
            params.extend(sorted(allowed))
        sql += " ORDER BY bm25(chunks_fts), c.rowid LIMIT ?"
        params.append(int(k))

        try:
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            # Некорректный MATCH (например, пустой после разбора) — это не ошибка
            # индекса: считаем, что совпадений нет. Прочие ошибки SQL не глотаем.
            message = str(exc).lower()
            if "fts5" in message or "match" in message:
                return []
            raise
    finally:
        conn.close()

    return [
        Hit(
            chunk=store.get(chunk_id),
            score=-float(score),
            rank=rank,
            via="bm25",
        )
        for rank, (chunk_id, score) in enumerate(rows, 1)
    ]


def rrf(lists, k: int = 60) -> list[Hit]:
    """Слить ранжированные списки `Hit` через Reciprocal Rank Fusion.

    Вклад находки — `1/(k + rank)`, где `rank` берётся из `Hit.rank`, а если
    его нет — из позиции в списке. Одинаковые `chunk_id` суммируют вклады и
    дедуплицируются; результат отсортирован по убыванию суммы, при равенстве —
    по лучшему исходному рангу, затем по первому появлению. Все находки
    получают `via="hybrid"` и сквозной ранг 1…N. `k` — константа RRF, размер
    выдачи не ограничивается.
    """
    merged: dict[str, dict] = {}
    for hits in lists:
        for position, hit in enumerate(hits, 1):
            rank = hit.rank if hit.rank else position
            entry = merged.get(hit.chunk.chunk_id)
            if entry is None:
                merged[hit.chunk.chunk_id] = {
                    "chunk": hit.chunk,
                    "score": 1.0 / (k + rank),
                    "best_rank": rank,
                    "first": len(merged),
                }
            else:
                entry["score"] += 1.0 / (k + rank)
                entry["best_rank"] = min(entry["best_rank"], rank)

    ordered = sorted(
        merged.values(),
        key=lambda entry: (-entry["score"], entry["best_rank"], entry["first"]),
    )
    return [
        Hit(
            chunk=entry["chunk"],
            score=entry["score"],
            rank=rank,
            via="hybrid",
        )
        for rank, entry in enumerate(ordered, 1)
    ]
