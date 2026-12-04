"""Векторный поиск по индексу RAG: косинус и фильтр коллекций.

Модуль не печатает и не знает о корпусе: он получает открытый `IndexStore`,
`Embedder` и вопрос, считает косинус запроса с матрицей фрагментов и
возвращает `Hit` в порядке убывания близости. Векторы индекса и запроса
нормированы (§4.1), поэтому скалярное произведение равно косинусу.

Фильтр коллекций (§2.3) нужен ролям: `pavilion` ищет только в `world` и
`genre`, `master` — во всех. Пустое множество коллекций означает «ничего не
искать» и возвращает пустой список, а не весь индекс.
"""
from __future__ import annotations

import numpy as np

from .schema import Hit


def vector_search(
    store,
    embedder,
    question: str,
    k: int = 5,
    collections: set[str] | None = None,
) -> list[Hit]:
    """Top-K фрагментов по косинусу; `collections` — фильтр коллекций §2.3.

    `store` — открытый `IndexStore`, `embedder` — `Embedder` с `query`.
    Фрагменты с одинаковой оценкой идут в порядке индекса (стабильная
    сортировка), поэтому выдача воспроизводима. Если K больше числа
    доступных фрагментов, возвращаются все доступные.
    """
    if k <= 0 or not question or not question.strip():
        return []
    if store.matrix.size == 0 or not store.chunks:
        return []

    query = embedder.query(question)
    scores = np.asarray(store.matrix @ query, dtype=np.float32)

    if collections is None:
        positions = np.arange(len(store.chunks), dtype=np.intp)
    else:
        allowed = {str(name) for name in collections}
        positions = np.array(
            [index for index, chunk in enumerate(store.chunks) if chunk.collection in allowed],
            dtype=np.intp,
        )
        if positions.size == 0:
            return []

    subset = scores[positions]
    limit = min(int(k), subset.size)
    # Стабильная сортировка: при равных косинусах порядок — как в индексе.
    order = np.argsort(-subset, kind="stable")[:limit]
    return [
        Hit(
            chunk=store.chunks[int(positions[int(index)])],
            score=float(subset[int(index)]),
            rank=rank,
            via="vector",
        )
        for rank, index in enumerate(order, 1)
    ]
