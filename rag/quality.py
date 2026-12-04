"""Метрики нарезки корпуса: размеры фрагментов и разрывы блоков (§5.3).

`chunk_report` считает статистику одной стратегии (`fixed` или `structure`) по
готовым `Document` и `Chunk`. Модуль не открывает файлы корпуса, не вызывает
модель и ничего не печатает: это делает скрипт дня.

Разрывы определяются по карте блоков документа (`Document.blocks`):
фрагмент «разрывает» блок, если его начало или конец попадает строго внутрь
блока, а не на границу. Для границы между пунктами списка или строками таблицы
дополнительно проверяется, есть ли в правой части контекст — заголовок раздела,
«хлебные крошки» или шапка таблицы.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from statistics import median

from .schema import Block, Chunk, Document

# Пунктуация, которой может заканчиваться предложение.
_TERMINAL = ".!?…"

# Сокращения: после них точка не считается концом предложения (§5.3).
_ABBREV_RE = re.compile(
    r"(?<![0-9a-zа-яё])(?:т\.\s*[де]\.|др\.|напр\.|см\.|рис\.|стр\.|г\.)$",
    re.IGNORECASE,
)
# Markdown-заголовок: до шести решёток, пробел и текст.
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}[ \t]+\S")

# Начало пункта списка: маркер и текст после него.
_LIST_ITEM_RE = re.compile(r"[ \t]*(?:[-*+]|\d+[.)])[ \t]+\S")

# Строка таблицы и её разделитель (шапка).
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:|-]*-[\s:|-]*\|?\s*$")

# Поля JSON-сущности: рендер `id: …` и сырой JSON `"id": …`.
_JSON_ID_RE = re.compile(r'"?\bid"?\s*:')
_JSON_NAME_RE = re.compile(r'"?\bname"?\s*:')


def _p90(sizes: list[int]) -> int:
    """Ближайший ранг 90-го процентиля по отсортированным размерам."""
    if not sizes:
        return 0
    ordered = sorted(sizes)
    rank = max(1, min(len(ordered), -(-9 * len(ordered) // 10)))
    return ordered[rank - 1]


class _DocIndex:
    """Быстрый поиск блока, содержащего позицию в тексте документа."""

    def __init__(self, doc: Document):
        self.doc = doc
        self.blocks: list[Block] = sorted(doc.blocks, key=lambda block: block.start)
        self.starts = [block.start for block in self.blocks]

    def block_at(self, pos: int) -> Block | None:
        """Блок, внутри которого лежит позиция (строго между start и end)."""
        if not self.blocks or pos <= 0 or pos >= len(self.doc.text):
            return None
        index = bisect_right(self.starts, pos) - 1
        # Блоки обычно не перекрываются; на всякий случай проверяем назад.
        while index >= 0 and self.blocks[index].end > pos:
            block = self.blocks[index]
            if block.start < pos < block.end:
                return block
            index -= 1
        return None


def _at_line_start(text: str, pos: int) -> bool:
    """Позиция стоит в начале строки (допускается отступ из пробелов)."""
    if pos <= 0:
        return True
    index = pos - 1
    while index >= 0 and text[index] in " \t":
        index -= 1
    return index < 0 or text[index] == "\n"


def _is_abbreviation(left: str) -> bool:
    """Строка слева оканчивается сокращением, а не концом предложения."""
    return bool(_ABBREV_RE.search(left))


def _ends_sentence(text: str, pos: int, right: str) -> bool:
    """Граница pos стоит после конца предложения (а не посреди него)."""
    left = text[:pos].rstrip()
    if not left:
        return False
    last = left[-1]
    if last not in _TERMINAL:
        return False
    if last == ".":
        if _is_abbreviation(left):
            return False
        # Точка внутри числа: «1.» + «2» или «v1.» + «0». Если после точки
        # были пробелы («2024. 5»), это уже конец предложения.
        gap = text[len(left):pos]
        if (
            len(left) >= 2
            and left[-2].isdigit()
            and right[:1].isdigit()
            and not gap
        ):
            return False
    return True


def _starts_list_item(text: str, pos: int) -> bool:
    """С позиции pos начинается новый пункт списка."""
    line_end = text.find("\n", pos)
    if line_end == -1:
        line_end = len(text)
    return bool(_LIST_ITEM_RE.match(text, pos, line_end))


def _first_line(text: str) -> str:
    """Первая непустая строка текста."""
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def _has_breadcrumbs(text: str, title: str = "") -> bool:
    """Первая непустая строка — «хлебные крошки» вида «Название › Раздел»."""
    first = _first_line(text)
    if not first or first.startswith("#"):
        return False
    return "›" in first or (bool(title) and first == title.strip())


def _starts_with_context(text: str, title: str = "") -> bool:
    """Правая часть начинается с заголовка раздела или «хлебных крошек»."""
    first = _first_line(text)
    if not first:
        return False
    return "›" in first or bool(_HEADING_RE.match(first)) or (
        bool(title) and first == title.strip()
    )


def _has_heading(text: str) -> bool:
    """В тексте есть хотя бы одна строка Markdown-заголовка."""
    return any(_HEADING_RE.match(line) for line in text.splitlines())


def _ends_with_heading(text: str) -> bool:
    """Последняя непустая строка фрагмента — заголовок без текста после него."""
    for line in reversed(text.splitlines()):
        if line.strip():
            return bool(_HEADING_RE.match(line))
    return False


def _has_table_header(text: str) -> bool:
    """В правой части есть шапка: строка таблицы и сразу за ней разделитель."""
    lines = text.splitlines()
    for index in range(len(lines) - 1):
        if _TABLE_ROW_RE.match(lines[index]):
            separator = lines[index + 1]
            if "|" in separator and _TABLE_SEP_RE.match(separator):
                return True
    return False


def _has_json_signature(text: str) -> bool:
    """Кусок JSON-сущности содержит id или name — аналог сигнатуры."""
    return bool(_JSON_ID_RE.search(text) or _JSON_NAME_RE.search(text))


def _right_part(doc: Document | None, next_chunk: Chunk | None, pos: int) -> str:
    """Текст справа от границы: следующий фрагмент или остаток документа.

    У `fixed` фрагменты перекрываются, поэтому у следующего фрагмента
    отбрасывается уже пройденная часть до позиции границы.
    """
    if next_chunk is not None:
        offset = pos - next_chunk.char_start
        if offset == 0:
            return next_chunk.text
        if 0 < offset < len(next_chunk.text):
            return next_chunk.text[offset:]
    if doc is not None and 0 <= pos < len(doc.text):
        return doc.text[pos:]
    return ""


def _breaks_at(index: _DocIndex, chunk: Chunk, pos: int, right: str) -> set[str]:
    """Типы разрывов на одной границе фрагмента (pos, текст справа right)."""
    found: set[str] = set()
    doc = index.doc
    text = doc.text
    block = index.block_at(pos)
    if block is None:
        return found
    if block.kind in ("paragraph", "list"):
        # Начало нового пункта — граница пункта, а не разрыв предложения.
        item_start = block.kind == "list" and _starts_list_item(text, pos)
        if not item_start and not _ends_sentence(text, pos, right):
            found.add("sentence")
    if block.kind == "list":
        if not _at_line_start(text, pos) or not _starts_with_context(right, doc.title):
            found.add("list")
    elif block.kind == "table":
        if not _at_line_start(text, pos) or not _has_table_header(right):
            found.add("table")
    elif block.kind == "code":
        found.add("code")
    elif block.kind == "json":
        found.add("json")
    return found


def _breaks_for_chunk(
    chunk: Chunk, index: _DocIndex | None, next_chunk: Chunk | None
) -> set[str]:
    """Типы разрывов одного фрагмента (каждый тип — не больше одного раза)."""
    found: set[str] = set()
    if index is None:
        return found
    doc = index.doc
    right_after_end = _right_part(doc, next_chunk, chunk.char_end)

    found |= _breaks_at(index, chunk, chunk.char_start, chunk.text)
    found |= _breaks_at(index, chunk, chunk.char_end, right_after_end)
    if _ends_with_heading(chunk.text):
        found.add("heading")
    return found


def _no_context(chunk: Chunk, index: _DocIndex | None) -> bool:
    """Фрагмент начинается посреди раздела и не несёт контекста (§5.3)."""
    if chunk.char_start == 0:
        return False
    title = index.doc.title if index is not None else ""
    if _has_breadcrumbs(chunk.text, title):
        return False
    start_block = index.block_at(chunk.char_start) if index is not None else None
    is_json = chunk.kind == "json" or (start_block is not None and start_block.kind == "json")
    if is_json:
        return not _has_json_signature(chunk.text)
    if _has_heading(chunk.text):
        return False
    return True


def _empty_report(docs: list[Document]) -> dict:
    """Пустая стратегия: нули, но объём корпуса и число документов известны."""
    return {
        "strategy": "",
        "n_docs": len(docs),
        "n_chunks": 0,
        "total_chars": sum(len(doc.text) for doc in docs),
        "mean": 0.0,
        "min": 0,
        "median": 0.0,
        "p90": 0,
        "max": 0,
        "short_200": 0,
        "short_200_share": 0.0,
        "long_1500": 0,
        "long_1500_share": 0.0,
        "breaks": {
            "sentence": 0,
            "list": 0,
            "table": 0,
            "code": 0,
            "json": 0,
            "heading": 0,
        },
        "no_context": 0,
        "by_collection": {},
    }


def _index_maps(docs: list[Document], chunks: list[Chunk]) -> tuple[dict, list[Chunk], dict]:
    """Индексы документов, фрагменты по (source, seq) и следующий фрагмент того же файла."""
    indexes = {doc.source: _DocIndex(doc) for doc in docs}
    ordered = sorted(chunks, key=lambda item: (item.source, item.seq))
    next_chunk: dict[int, Chunk | None] = {}
    for index, chunk in enumerate(ordered):
        following = ordered[index + 1] if index + 1 < len(ordered) else None
        next_chunk[id(chunk)] = following if following and following.source == chunk.source else None
    return indexes, ordered, next_chunk


def chunk_report(docs: list[Document], chunks: list[Chunk]) -> dict:
    """Метрики §5.3 одной стратегии нарезки.

    Все фрагменты должны принадлежать одной стратегии (`fixed` или
    `structure`); при пустом списке возвращаются нули. `p90` — ближайший ранг.
    В `by_collection` считаются фрагменты коллекции: `docs` — уникальные
    `source`, `chunks` — число фрагментов, `chars` — сумма len(chunk.text).
    """
    if not chunks:
        return _empty_report(docs)

    sizes = [len(chunk.text) for chunk in chunks]
    count = len(sizes)

    indexes, ordered, next_chunk = _index_maps(docs, chunks)
    breaks = {"sentence": 0, "list": 0, "table": 0, "code": 0, "json": 0, "heading": 0}
    no_context = 0
    by_collection: dict[str, dict] = {}

    for chunk in chunks:
        index = indexes.get(chunk.source)
        for kind in _breaks_for_chunk(chunk, index, next_chunk[id(chunk)]):
            breaks[kind] += 1
        if _no_context(chunk, index):
            no_context += 1

        record = by_collection.setdefault(
            chunk.collection, {"docs": set(), "chunks": 0, "chars": 0}
        )
        record["docs"].add(chunk.source)
        record["chunks"] += 1
        record["chars"] += len(chunk.text)

    short_200 = sum(1 for size in sizes if size < 200)
    long_1500 = sum(1 for size in sizes if size > 1500)

    return {
        "strategy": chunks[0].strategy,
        "n_docs": len({chunk.source for chunk in chunks}),
        "n_chunks": count,
        "total_chars": sum(len(doc.text) for doc in docs),
        "mean": sum(sizes) / count,
        "min": min(sizes),
        "median": float(median(sizes)),
        "p90": _p90(sizes),
        "max": max(sizes),
        "short_200": short_200,
        "short_200_share": short_200 / count,
        "long_1500": long_1500,
        "long_1500_share": long_1500 / count,
        "breaks": breaks,
        "no_context": no_context,
        "by_collection": {
            collection: {
                "docs": len(record["docs"]),
                "chunks": record["chunks"],
                "chars": record["chars"],
            }
            for collection, record in by_collection.items()
        },
    }


def chunk_issues(docs: list[Document], chunks: list[Chunk]) -> list[dict]:
    """Проблемные фрагменты одной стратегии — для примеров в отчёте (§5.3).

    `chunk_report` даёт только счётчики, а отчёту нужны сами фрагменты.
    Возвращает список по порядку (source, seq): `{"chunk", "start", "end",
    "no_context"}`, где `start` и `end` — типы разрывов на соответствующей
    границе, `heading` попадает в `end`. Пустой список — проблем нет.
    """
    if not chunks:
        return []
    indexes, ordered, next_chunk = _index_maps(docs, chunks)
    issues = []
    for chunk in ordered:
        index = indexes.get(chunk.source)
        if index is None:
            continue
        right = _right_part(index.doc, next_chunk[id(chunk)], chunk.char_end)
        start = _breaks_at(index, chunk, chunk.char_start, chunk.text)
        end = _breaks_at(index, chunk, chunk.char_end, right)
        if _ends_with_heading(chunk.text):
            end.add("heading")
        issues.append({
            "chunk": chunk,
            "start": sorted(start),
            "end": sorted(end),
            "no_context": _no_context(chunk, index),
        })
    return issues
