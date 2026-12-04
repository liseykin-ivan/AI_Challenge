"""Эмбеддинги корпуса и запросов: пакеты, кэш и инструкция §4.1.

`Embedder` — тонкая обёртка над `LLMClient.embed`: режет тексты на пакеты
до 32 штук, схлопывает дубликаты, кэширует векторы в SQLite
(`memory/rag/embed_cache.sqlite`) и проверяет, что векторы нормированы.
Ключ кэша — sha256 от `модель|размерность|doc или query|инструкция|текст`,
поэтому смена модели, размерности или инструкции старые векторы не вернёт.

Модуль ничего не печатает и не держит соединение с кэшем между вызовами:
счётчики для отчёта Дня 21 копятся в `Embedder.stats`.
"""
from __future__ import annotations

import hashlib
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import numpy as np

if TYPE_CHECKING:  # импорт только для аннотаций: модуль не тянет httpx сам по себе
    from llm_client import LLMClient

# Максимум текстов в одном запросе embeddings (§4.1).
BATCH = 32

# Инструкция запроса из §4.1 договора; к тексту вопроса добавляется дословно.
QUERY_INSTRUCTION = (
    "Instruct: Given a question about a wuxia RPG world and its game design, "
    "retrieve passages that answer it\nQuery: "
)

# Допуск проверки нормы: |norm - 1| больше него — вектор нормируем сами.
NORM_TOLERANCE = 1e-3


class Embedder:
    """Векторы документов и запросов с общим кэшем и счётчиками для отчёта."""

    def __init__(
        self,
        client: LLMClient,
        cache_path: Path,
        model: str = "qwen3-embedding-8b",
        dims: int = 1024,
    ):
        self.client = client
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.dims = dims
        # Счётчики накапливаются по всем вызовам этого объекта (День 21, отчёт).
        self.stats = {
            "requests": 0,  # успешных HTTP-запросов embeddings
            "texts": 0,  # текстов реально отправлено (без кэша и дублей)
            "cached": 0,  # текстов взято из кэша
            "tokens": 0,  # сумма usage["prompt_tokens"] (или total_tokens)
            "latency": 0.0,  # сумма времени ответов, секунды
            "renormalized": 0,  # векторов пришлось нормировать
        }

    # --- публичный интерфейс §3.4 -------------------------------------------------

    def docs(self, texts: list[str]) -> np.ndarray:
        """Векторы документов: (n, dims), float32, нормированы, в исходном порядке.

        Дубликаты внутри вызова схлопываются: на уникальный текст — один запрос
        и одна запись кэша. Пакеты уходят по `BATCH` текстов, найденные векторы
        сразу пишутся в кэш.
        """
        result = np.zeros((len(texts), self.dims), dtype=np.float32)
        if not texts:
            return result

        unique = list(dict.fromkeys(texts))  # порядок первых вхождений
        keys = {text: self._key("doc", "", text) for text in unique}
        vectors: dict[str, np.ndarray] = {}

        with self._connect() as conn:
            for start in range(0, len(unique), BATCH):
                batch = unique[start:start + BATCH]
                cached = self._fetch(conn, [keys[text] for text in batch])

                missing: list[str] = []
                for text in batch:
                    blob = cached.get(keys[text])
                    if blob is None:
                        missing.append(text)
                    else:
                        vectors[text] = self._prepare(blob, "документ")
                self.stats["cached"] += len(batch) - len(missing)

                if not missing:
                    continue
                response = self.client.embed(
                    missing, model=self.model, dimensions=self.dims
                )
                if len(response.vectors) != len(missing):
                    raise ValueError(
                        f"модель вернула {len(response.vectors)} векторов "
                        f"вместо {len(missing)}."
                    )
                self._account(response, len(missing))

                rows: list[tuple[str, bytes]] = []
                for text, raw in zip(missing, response.vectors):
                    vector = self._prepare(raw, "документ")
                    vectors[text] = vector
                    rows.append((keys[text], vector.tobytes()))
                self._store(conn, rows)

        for row, text in enumerate(texts):
            result[row] = vectors[text]
        return result

    def query(self, text: str) -> np.ndarray:
        """Вектор вопроса (dims,), float32: текст уходит с инструкцией §4.1."""
        key = self._key("query", QUERY_INSTRUCTION, text)
        with self._connect() as conn:
            cached = self._fetch(conn, [key])
            blob = cached.get(key)
            if blob is not None:
                self.stats["cached"] += 1
                return self._prepare(blob, "запрос")

            response = self.client.embed(
                [QUERY_INSTRUCTION + text], model=self.model, dimensions=self.dims
            )
            if len(response.vectors) != 1:
                raise ValueError(
                    f"модель вернула {len(response.vectors)} векторов вместо 1."
                )
            self._account(response, 1)
            vector = self._prepare(response.vectors[0], "запрос")
            self._store(conn, [(key, vector.tobytes())])
            return vector

    # --- кэш ----------------------------------------------------------------------

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Короткоживущее соединение с кэшем; таблица создаётся при первом входе."""
        conn = sqlite3.connect(self.cache_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, vec BLOB)"
            )
            yield conn
        finally:
            conn.close()

    def _key(self, kind: str, instruction: str, text: str) -> str:
        """sha256 от `модель|размерность|doc или query|инструкция|текст` (§4.3)."""
        raw = f"{self.model}|{self.dims}|{kind}|{instruction}|{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _fetch(
        conn: sqlite3.Connection, keys: list[str]
    ) -> dict[str, bytes]:
        """Найденные в кэше векторы по их ключам (не больше одного пакета)."""
        if not keys:
            return {}
        marks = ",".join("?" * len(keys))
        rows = conn.execute(
            f"SELECT key, vec FROM cache WHERE key IN ({marks})", keys
        ).fetchall()
        return {key: bytes(blob) for key, blob in rows}

    @staticmethod
    def _store(conn: sqlite3.Connection, rows: list[tuple[str, bytes]]) -> None:
        """Запись векторов пакета и фиксация транзакции сразу после него."""
        if not rows:
            return
        conn.executemany(
            "INSERT OR REPLACE INTO cache (key, vec) VALUES (?, ?)", rows
        )
        conn.commit()

    # --- векторы и счётчики -------------------------------------------------------

    def _prepare(self, raw, where: str) -> np.ndarray:
        """Вектор float32 нужной размерности, при отклонении нормы — нормирован.

        `raw` — список чисел от модели или BLOB кэша (float32 little-endian).
        """
        if isinstance(raw, (bytes, bytearray, memoryview)):
            vector = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        else:
            vector = np.asarray(raw, dtype=np.float32).reshape(-1)
        if vector.size != self.dims:
            raise ValueError(
                f"{where}: вектор размерности {vector.size}, ожидалось {self.dims}."
            )

        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError(f"{where}: пустой или нечисловой вектор.")
        if abs(norm - 1.0) > NORM_TOLERANCE:
            vector = vector / norm
            self.stats["renormalized"] += 1
        return vector

    def _account(self, response, count: int) -> None:
        """Учёт успешного ответа embeddings: запрос, тексты, токены, время."""
        self.stats["requests"] += 1
        self.stats["texts"] += count
        usage = response.usage or {}
        tokens = usage.get("prompt_tokens", usage.get("total_tokens", 0))
        self.stats["tokens"] += int(tokens or 0)
        self.stats["latency"] += float(response.latency or 0.0)
