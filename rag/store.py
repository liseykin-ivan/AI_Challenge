"""Индекс RAG в SQLite: метаданные, фрагменты и векторы в одном файле.

Схема файла заморожена договором (`docs/days21-25_rag.md`, §4.3): таблицы
`meta`, `chunks` и `vectors`. FTS-таблицу `chunks_fts` в тот же файл добавляет
`rag/lexical.py` (День 23); сам `IndexStore` её не создаёт и не читает.
Модуль не печатает, не вызывает модель и не знает о корпусе: он только
сохраняет готовые `Chunk` и матрицу векторов и читает их обратно.

Порядок фрагментов — это порядок строк матрицы. При сборке `chunks` и `vectors`
вставляются в одном порядке, а при открытии читаются одним запросом с
`ORDER BY rowid`, поэтому `store.chunks[i]` всегда соответствует
`store.matrix[i]`; сортировать фрагменты по `seq` или `chunk_id` нельзя.

Значения `meta` хранятся как JSON (`json.dumps` / `json.loads`): строки
возвращаются строками, числа — числами, `true`/`false` — `bool`, вложенные
словари и списки — как были. Поэтому `meta` должен состоять из JSON-типов:
`str`, `int`, `float`, `bool`, `None`, `dict` и `list` (кортеж станет списком).
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from pathlib import Path

import numpy as np

from .schema import Chunk

# Схема §4.3: порядок и имена колонок фиксированы договором.
_SCHEMA = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE chunks(chunk_id TEXT PRIMARY KEY, strategy TEXT, source TEXT,
                    title TEXT, section TEXT, collection TEXT, kind TEXT,
                    canon TEXT, entity_id TEXT, spoiler INTEGER, seq INTEGER,
                    char_start INTEGER, char_end INTEGER, text TEXT);
CREATE TABLE vectors(chunk_id TEXT PRIMARY KEY, vec BLOB);
"""

# Чанки и их векторы читаются вместе: LEFT JOIN сохраняет фрагмент даже без
# вектора, чтобы открытие могло отличить пустой индекс от повреждённого.
# Порядок — rowid вставки, а не seq: строки матрицы обязаны идти так же.
_SELECT_ALL = """
SELECT c.chunk_id, c.strategy, c.source, c.title, c.section, c.collection,
       c.kind, c.canon, c.entity_id, c.spoiler, c.seq, c.char_start,
       c.char_end, c.text, v.vec
FROM chunks AS c
LEFT JOIN vectors AS v ON v.chunk_id = c.chunk_id
ORDER BY c.rowid
"""


def _meta_dims(meta: dict) -> int:
    """Размерность векторов из `meta['dims']`; 0 — если ключа нет."""
    raw = meta.get("dims")
    if raw is None:
        return 0
    try:
        dims = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"meta['dims'] должен быть целым числом, получено: {raw!r}") from exc
    if dims < 0:
        raise ValueError(f"meta['dims'] не может быть отрицательным: {dims}")
    return dims


def _prepare_vectors(vectors: np.ndarray, n_chunks: int, meta: dict) -> np.ndarray:
    """Проверить матрицу и привести её к float32 little-endian."""
    matrix = np.asarray(vectors, dtype="<f4")
    dims = _meta_dims(meta)
    if matrix.size == 0:
        # Пустой индекс принимаем и как массив (0,), и как (0, dims).
        matrix = matrix.reshape(0, dims)
    if matrix.ndim != 2:
        raise ValueError("векторы должны быть двумерной матрицей (n_chunks, dims)")
    if matrix.shape[0] != n_chunks:
        raise ValueError(
            f"число векторов ({matrix.shape[0]}) не совпадает "
            f"с числом фрагментов ({n_chunks})"
        )
    if dims and matrix.shape[1] != dims:
        raise ValueError(
            f"размерность векторов ({matrix.shape[1]}) "
            f"не совпадает с meta['dims'] ({dims})"
        )
    return matrix


def _chunk_from_row(row: tuple) -> Chunk:
    """Собрать `Chunk` из строки запроса (14 колонок, spoiler — INTEGER)."""
    return Chunk(
        chunk_id=row[0],
        strategy=row[1],
        source=row[2],
        title=row[3],
        section=row[4],
        collection=row[5],
        kind=row[6],
        canon=row[7],
        entity_id=row[8],
        spoiler=bool(row[9]),
        seq=row[10],
        char_start=row[11],
        char_end=row[12],
        text=row[13],
    )


class IndexStore:
    """Готовый индекс: метаданные, фрагменты и матрица векторов.

    Создаётся через `build` (сборка файла) или `open` (чтение файла); напрямую
    конструктор не вызывают. Атрибуты `meta`, `chunks` и `matrix` доступны
    только для чтения по смыслу, но не защищены от изменения.
    """

    def __init__(self, meta: dict, chunks: list[Chunk], matrix: np.ndarray,
                 path: Path | None = None):
        self.meta = meta
        self.chunks = chunks
        self.matrix = matrix
        self.path = Path(path) if path is not None else None
        self._by_id = {chunk.chunk_id: chunk for chunk in chunks}

    @classmethod
    def build(
        cls,
        path: Path,
        chunks: list[Chunk],
        vectors: np.ndarray,
        meta: dict,
    ) -> IndexStore:
        """Собрать индекс в `path` и вернуть открытый `IndexStore`.

        Файл пишется во временный файл рядом с целевым и атомарно заменяет его
        через `os.replace`: прерванная сборка не оставит битый индекс, а старый
        файл (если был) останется целым. Число векторов должно совпадать с
        числом фрагментов, а `chunk_id` — быть уникальными; иначе `ValueError`.
        """
        if not isinstance(meta, dict):
            raise TypeError("meta должен быть словарём")
        path = Path(path)
        matrix = _prepare_vectors(vectors, len(chunks), meta)

        seen: set[str] = set()
        for chunk in chunks:
            if chunk.chunk_id in seen:
                raise ValueError(f"повторяющийся chunk_id: {chunk.chunk_id}")
            seen.add(chunk.chunk_id)
        for key in meta:
            if not isinstance(key, str):
                raise ValueError(f"ключ meta должен быть строкой: {key!r}")

        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            connection = sqlite3.connect(tmp_path)
            try:
                with connection:
                    connection.executescript(_SCHEMA)
                    connection.executemany(
                        "INSERT INTO meta(key, value) VALUES (?, ?)",
                        [
                            (key, json.dumps(value, ensure_ascii=False))
                            for key, value in meta.items()
                        ],
                    )
                    connection.executemany(
                        "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [
                            (
                                chunk.chunk_id,
                                chunk.strategy,
                                chunk.source,
                                chunk.title,
                                chunk.section,
                                chunk.collection,
                                chunk.kind,
                                chunk.canon,
                                chunk.entity_id,
                                int(bool(chunk.spoiler)),
                                chunk.seq,
                                chunk.char_start,
                                chunk.char_end,
                                chunk.text,
                            )
                            for chunk in chunks
                        ],
                    )
                    connection.executemany(
                        "INSERT INTO vectors(chunk_id, vec) VALUES (?, ?)",
                        [
                            (chunk.chunk_id, matrix[index].tobytes())
                            for index, chunk in enumerate(chunks)
                        ],
                    )
            finally:
                connection.close()
            os.replace(tmp_path, path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return cls.open(path)

    @classmethod
    def open(cls, path: Path) -> IndexStore:
        """Открыть существующий индекс; если файла нет — `FileNotFoundError`."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"файл индекса не найден: {path}")

        connection = sqlite3.connect(path)
        try:
            meta = {
                key: json.loads(value)
                for key, value in connection.execute(
                    "SELECT key, value FROM meta ORDER BY key"
                )
            }
            rows = connection.execute(_SELECT_ALL).fetchall()
        finally:
            connection.close()

        chunks = [_chunk_from_row(row) for row in rows]
        dims = _meta_dims(meta)
        blobs = [row[14] for row in rows]
        present = sum(blob is not None for blob in blobs)
        if present == 0:
            matrix = np.empty((0, dims), dtype="<f4")
        elif present != len(rows):
            raise ValueError("индекс повреждён: векторы есть не у всех фрагментов")
        else:
            arrays = []
            for index, blob in enumerate(blobs):
                vector = np.frombuffer(blob, dtype="<f4")
                if dims == 0:
                    dims = vector.shape[0]
                elif vector.shape[0] != dims:
                    raise ValueError(
                        f"индекс повреждён: вектор {chunks[index].chunk_id} "
                        f"имеет размерность {vector.shape[0]}, а meta['dims'] — {dims}"
                    )
                arrays.append(vector)
            matrix = np.vstack(arrays).astype("<f4", copy=False)

        if matrix.shape[0] != len(chunks):
            raise ValueError("индекс повреждён: число векторов не совпадает с фрагментами")
        return cls(meta, chunks, matrix, path)

    def get(self, chunk_id: str) -> Chunk:
        """Фрагмент по `chunk_id`; если такого нет — `KeyError`."""
        try:
            return self._by_id[chunk_id]
        except KeyError:
            raise KeyError(f"фрагмент не найден: {chunk_id}") from None
