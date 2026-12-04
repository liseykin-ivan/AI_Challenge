"""Сбор корпуса RAG: файлы §2.2, Markdown-блоки и канонизированный JSON.

Модуль ничего не печатает: сводки делает скрипт дня. Markdown читается как
есть (только переводы строк приводятся к ``\\n``), JSON — по §5.2 договора:
каждая сущность становится отдельным блоком ``kind="json"``, чтобы
структурная нарезка брала её целиком. Блоки — полуинтервалы [start, end)
в `Document.text`; пустые строки между блоками в блоки не входят.
Карта коллекций и правила разбора — `docs/days21-25_rag.md`, §2.2 и §5.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .schema import Block, Document

# Коллекции и их файлы (шаблоны от корня проекта).
_COLLECTIONS = (
    ("world", "archive/*.md", frozenset()),
    ("world", "rumors/*.md", frozenset()),
    ("genre", "knowledge/01_genre/*.md", frozenset()),
    ("put", "knowledge/02_put_ignatov/*.md", frozenset()),
    ("design", "knowledge/03_game_design/*.md", frozenset()),
    ("design", "knowledge/05_examples/*.md", frozenset()),
    ("data", "knowledge/06_data/*.json", frozenset({"manifest.json"})),
    ("play", "knowledge/07_playable/*.md", frozenset({"map_prompt.md"})),
)

# Служебные файлы пакета знаний — ровно этот список.
_META_FILES = (
    "knowledge/00_AGENT_QUICKSTART.md",
    "knowledge/README.md",
    "knowledge/CHANGELOG.md",
    "knowledge/SOURCES.md",
    "knowledge/VERIFICATION.md",
)

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*$")
_TABLE_RE = re.compile(r"^[ \t]*\|")
_LIST_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+")
_CANON_RE = re.compile(r"\[([A-E])\]")
# Метки в заголовках бывают в скобках и обратных кавычках: «Термины (`[A]`)».
_CANON_WRAPPED_RE = re.compile(
    r"\s*(?:\(\s*`?\s*\[[A-E]\]\s*`?\s*\)|`\s*\[[A-E]\]\s*`|\[[A-E]\])\s*"
)


def _read_text(path: Path) -> str:
    """UTF-8 без BOM, переводы строк — ``\\n``."""
    return path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")


def _strip_canon_marks(text: str) -> str:
    """Убирает метки канона из заголовка, оставляя остальной текст."""
    cleaned = _CANON_WRAPPED_RE.sub(" ", text)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)  # опустевшие скобки
    cleaned = re.sub(r"\s+([)\],.;:])", r"\1", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _find_canon(text: str) -> str:
    """Первая метка ``[A]``–``[E]`` в тексте или пустая строка."""
    match = _CANON_RE.search(text)
    return match.group(1) if match else ""


def _line_starts(lines: list[str]) -> list[int]:
    """Начальные смещения строк в тексте, склеенном через ``\\n``."""
    starts = [0]
    for line in lines[:-1]:
        starts.append(starts[-1] + len(line) + 1)
    return starts


def _markdown_blocks(text: str) -> tuple[list[Block], str]:
    """Разбирает Markdown по §5: код → заголовок → таблица → список → абзац.

    H2–H6 образуют путь потомков, H1 — только название документа. Метка
    канона берётся из текста блока, иначе из ближайшего заголовка и его предков.
    """
    lines = text.split("\n")
    starts = _line_starts(lines)
    blocks: list[Block] = []
    stack: list[tuple[int, str, str]] = []  # (уровень, чистый текст, канон)
    title = ""

    def add(kind, first, last, *, level=0, path=(), canon=""):
        blocks.append(Block(kind=kind, start=starts[first],
                            end=starts[last] + len(lines[last]),
                            level=level, path=path, canon=canon))

    def path_now() -> tuple[str, ...]:
        return tuple(clean for lvl, clean, _ in stack if lvl >= 2 and clean)

    def canon_now(own_text: str) -> str:
        own = _find_canon(own_text)
        return own or next((label for _, _, label in reversed(stack) if label), "")

    i, total = 0, len(lines)
    while i < total:
        line = lines[i]
        if not line.strip():  # пустые строки между блоками
            i += 1
            continue
        fence = _FENCE_RE.match(line)
        if fence:
            marker = fence.group(1)
            j = i + 1
            while j < total:
                close = _FENCE_RE.match(lines[j])
                if (close and close.group(1)[0] == marker[0]
                        and len(close.group(1)) >= len(marker)):
                    break
                j += 1
            block_text = "\n".join(lines[i:j + 1] if j < total else lines[i:])
            if j >= total:  # незакрытый блок — до конца файла
                blocks.append(Block(
                    kind="code", start=starts[i], end=len(text.rstrip("\n")),
                    path=path_now(), canon=canon_now(block_text),
                ))
                break
            add("code", i, j, path=path_now(), canon=canon_now(block_text))
            i = j + 1
            continue
        heading = _HEADING_RE.match(line)
        if heading:
            level = len(heading.group(1))
            raw = re.sub(r"\s+#+\s*$", "", heading.group(2)).strip()
            clean = _strip_canon_marks(raw)
            while stack and stack[-1][0] >= level:
                stack.pop()
            # Для самого заголовка путь — только его предки.
            add("heading", i, i, level=level, path=path_now(),
                canon=canon_now(raw))
            if level == 1 and not title:
                title = clean
            stack.append((level, clean, _find_canon(raw)))
            i += 1
            continue
        if _TABLE_RE.match(line):
            j = i
            while (j + 1 < total and lines[j + 1].strip()
                   and _TABLE_RE.match(lines[j + 1])):
                j += 1
            block_text = "\n".join(lines[i:j + 1])
            add("table", i, j, path=path_now(), canon=canon_now(block_text))
            i = j + 1
            continue
        if _LIST_RE.match(line):
            j = i
            while j + 1 < total:
                nxt = lines[j + 1]
                if not nxt.strip():  # пустая строка завершает список
                    break
                if _LIST_RE.match(nxt) or nxt[:1] in " \t":
                    j += 1
                    continue
                break
            block_text = "\n".join(lines[i:j + 1])
            add("list", i, j, path=path_now(), canon=canon_now(block_text))
            i = j + 1
            continue
        # Абзац: непустые строки, не начинающие другой вид блока.
        j = i
        while j + 1 < total:
            nxt = lines[j + 1]
            if not nxt.strip() or any((
                _FENCE_RE.match(nxt), _HEADING_RE.match(nxt),
                _TABLE_RE.match(nxt), _LIST_RE.match(nxt),
            )):
                break
            j += 1
        block_text = "\n".join(lines[i:j + 1])
        add("paragraph", i, j, path=path_now(), canon=canon_now(block_text))
        i = j + 1

    return blocks, title


def _is_empty(value: object) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _scalar(value: object) -> str:
    """Скаляр в стиле JSON: bool — строчными, остальное через ``str``."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _inline(value: object) -> str:
    """Вложенный список/словарь одной строкой: поля — ``,``, элементы — ``; ``."""
    if isinstance(value, dict):
        return ", ".join(
            f"{key}: {_inline(val)}" for key, val in value.items()
            if not _is_empty(val)
        )
    if isinstance(value, list):
        return "; ".join(_inline(item) for item in value if not _is_empty(item))
    return _scalar(value)


def _entity_id(entity: dict, key: str, index: int) -> str:
    for name in ("id", "name", "title", "index", "key"):
        value = entity.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return f"{key}[{index}]"


def _entity_lines(entity: dict) -> str:
    """Строки сущности: ``id`` и ``name``/``title`` — первыми."""
    keys = [name for name in ("id", "name", "title") if name in entity]
    keys += [name for name in entity if name not in keys]
    return "\n".join(f"{key}: {_inline(entity[key])}" for key in keys if not _is_empty(entity[key]))


def _entity_canon(entity: dict, text: str) -> str:
    level = entity.get("canon_level")
    if isinstance(level, str):
        match = re.match(r"^\s*([A-E])", level)
        if match:
            return match.group(1)
    return _find_canon(text)


class _JsonBuilder:
    """Канонизированный текст и блоки с точными позициями."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.blocks: list[Block] = []
        self.pos = 0

    def add(self, text: str, *, path=(), entity_id="", canon="") -> None:
        if not text.strip():
            return
        start = self.pos
        end = start + len(text)
        self.parts.append(text)
        self.blocks.append(Block(kind="json", start=start, end=end, path=path,
                                 entity_id=entity_id, canon=canon))
        self.pos = end + 2  # разделитель «\n\n» между сущностями

    def text(self) -> str:
        return "\n\n".join(self.parts)


def _emit_list(builder: _JsonBuilder, key: str, items: list, path=()) -> None:
    """Список верхнего уровня: объекты — по одному блоку, скаляры — строкой."""
    if not items:
        return
    scalars = [item for item in items if not isinstance(item, (dict, list))]
    objects = [item for item in items if isinstance(item, dict)]
    if len(scalars) == len(items):
        text = f"{key}: " + "; ".join(_scalar(i) for i in scalars if not _is_empty(i))
        builder.add(text, path=path + (key,), entity_id=key,
                    canon=_find_canon(text))
    elif len(objects) == len(items):
        for index, entity in enumerate(items):
            text = _entity_lines(entity)
            if text:
                builder.add(
                    text, path=path + (key,),
                    entity_id=_entity_id(entity, key, index),
                    canon=_entity_canon(entity, text),
                )
    else:  # смешанный список в данных не встречается, сохраняем одним блоком
        text = f"{key}: {_inline(items)}"
        builder.add(text, path=path + (key,), entity_id=key,
                    canon=_find_canon(text))


def _emit_dict(builder: _JsonBuilder, key: str, mapping: dict, path=()) -> None:
    """Словарь верхнего уровня: скаляры — карточкой, подключи — блоками."""
    entries = [(n, v) for n, v in mapping.items() if not _is_empty(v)]
    if not entries:
        return
    if all(not isinstance(v, (dict, list)) for _, v in entries):
        text = "\n".join(f"{n}: {_scalar(v)}" for n, v in entries)
        builder.add(text, path=path + (key,), entity_id=key,
                    canon=_find_canon(text))
        return

    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            text = "\n".join(buffer)
            builder.add(text, path=path + (key,), entity_id=key,
                        canon=_find_canon(text))
            buffer.clear()

    for name, value in entries:
        if not isinstance(value, (dict, list)):
            buffer.append(f"{name}: {_scalar(value)}")
            continue
        flush()
        text = _entity_lines(value) if isinstance(value, dict) else \
            f"{name}: {_inline(value)}"
        if text.strip():
            builder.add(
                text, path=path + (key,), entity_id=name,
                canon=_entity_canon(value, text) if isinstance(value, dict)
                else _find_canon(text),
            )
    flush()


def _json_document(path: Path, source: str, collection: str) -> Document:
    data = json.loads(_read_text(path))
    builder = _JsonBuilder()
    title = ""

    if isinstance(data, dict):
        raw_title = data.get("title")
        if isinstance(raw_title, str) and raw_title.strip():
            title = raw_title.strip()
        elif path.name == "books.json" and isinstance(data.get("series"), dict):
            series_title = data["series"].get("title")
            if isinstance(series_title, str):
                title = series_title.strip()

        # Скалярные поля верхнего уровня — одна карточка файла.
        card = [f"{key}: {_scalar(value)}" for key, value in data.items()
                if not isinstance(value, (dict, list)) and not _is_empty(value)]
        if card:
            text = "\n".join(card)
            builder.add(text, canon=_find_canon(text))

        for key, value in data.items():
            if isinstance(value, list):
                _emit_list(builder, key, value)
            elif isinstance(value, dict):
                _emit_dict(builder, key, value)
    elif isinstance(data, list):
        title = path.stem
        scalars = [item for item in data if not isinstance(item, (dict, list))]
        if len(scalars) == len(data):
            text = "; ".join(_scalar(item) for item in data)
            builder.add(text, entity_id=path.stem, canon=_find_canon(text))
        else:
            for index, entity in enumerate(data):
                if isinstance(entity, dict):
                    text = _entity_lines(entity)
                    if text:
                        builder.add(
                            text,
                            entity_id=_entity_id(entity, path.stem, index),
                            canon=_entity_canon(entity, text),
                        )
    else:
        title = path.stem
        text = _scalar(data)
        builder.add(text, canon=_find_canon(text))

    return Document(
        source=source, title=title or path.stem, collection=collection,
        text=builder.text(), blocks=builder.blocks,
    )


def _sources(root: Path) -> list[tuple[Path, str]]:
    """Файлы корпуса по карте §2.2, без служебных и лишних форматов."""
    found: list[tuple[Path, str]] = []
    for collection, pattern, excluded in _COLLECTIONS:
        for path in root.glob(pattern):
            if path.is_file() and path.name not in excluded:
                found.append((path, collection))
    for name in _META_FILES:
        path = root / name
        if path.is_file():
            found.append((path, "meta"))
    return found


def load_corpus(root: Path) -> list[Document]:
    """Загружает корпус проекта и разбирает каждый файл на блоки.

    ``root`` — корень проекта (папка с ``knowledge/``, ``archive/`` и
    ``rumors/``). Документы упорядочены по ``source``; JSON канонизируется.
    """
    root = Path(root)
    documents: list[Document] = []
    for path, collection in _sources(root):
        source = path.relative_to(root).as_posix()
        if path.suffix.lower() == ".json":
            documents.append(_json_document(path, source, collection))
        else:
            text = _read_text(path)
            blocks, title = _markdown_blocks(text)
            documents.append(Document(
                source=source, title=title or path.stem,
                collection=collection, text=text, blocks=blocks,
            ))
    documents.sort(key=lambda doc: doc.source)
    return documents
