"""Единицы структурной нарезки: разделы, абзацы, пункты списков и строки таблиц.

Вспомогательный модуль `StructureChunker`: строит куски раздела по карте блоков
`Document`, укладывает их в лимит и переносит «висячие» заголовки. Ничего не
печатает и не открывает файлы; правила — `docs/days21-25_rag.md`, §5.2.
"""
import re
from dataclasses import dataclass

from .schema import Document


def dedupe(parts) -> list[str]:
    """Убрать пустые строки и повторы, сохранив порядок."""
    result = []
    for part in parts:
        part = (part or "").strip()
        if part and part not in result:
            result.append(part)
    return result


def heading_text(raw: str) -> str:
    """Текст заголовка без решёток и служебной разметки."""
    line = raw.strip().lstrip("#").strip()
    return re.sub(r"\s*#+\s*$", "", line).strip()


@dataclass
class Unit:
    """Кусок раздела: границы в тексте и, при необходимости, свой текст."""

    kind: str
    start: int
    end: int
    override: str | None = None


@dataclass
class Section:
    """Раздел Markdown до нарезки на фрагменты."""

    start: int
    end: int
    path: tuple[str, ...]
    own: str | None
    crumbs: tuple[str, ...]
    parent: tuple[str, ...]


def unit_text(unit: Unit, text: str) -> str:
    """Текст единицы: срез документа или готовый текст с повтором шапки."""
    return unit.override if unit.override is not None else text[unit.start:unit.end]


def line_ranges(text: str, start: int, end: int):
    """Строки диапазона [start, end) с абсолютными границами."""
    pos = start
    while pos < end:
        stop = text.find("\n", pos, end) + 1 or end
        yield pos, stop, text[pos:stop]
        pos = stop


def sentence_segments(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Границы предложений; короткие сокращения вроде «т.» не считаем."""
    raw, cuts = text[start:end], [0]
    for match in re.finditer(r"[.!?…]+[»\"')\]]*\s+", raw):
        if match.group(0).startswith("."):
            word = re.search(r"([А-Яа-яЁёA-Za-z]+)$", raw[: match.start()])
            if word and len(word.group(1)) <= 3:
                continue
        cut = match.end()
        if 0 < cut < len(raw):
            cuts.append(cut)
    cuts.append(len(raw))
    return [(start + a, start + b) for a, b in zip(cuts, cuts[1:]) if b > a]


def pack(ranges, budget: int, kind: str) -> list[Unit]:
    """Уложить диапазоны в куски не длиннее budget; длинный кусок — по знакам."""
    units, first, last = [], None, None
    for left, right in ranges:
        if right - left > budget:
            if first is not None:
                units.append(Unit(kind, first, last))
                first = last = None
            units.extend(Unit(kind, pos, min(pos + budget, right))
                         for pos in range(left, right, budget))
        elif first is None:
            first, last = left, right
        elif right - first <= budget:
            last = right
        else:
            units.append(Unit(kind, first, last))
            first, last = left, right
    if first is not None:
        units.append(Unit(kind, first, last))
    return units


def text_units(text, start, end, budget, kind) -> list[Unit]:
    """Поделить абзац: по предложениям, длинное предложение — по словам."""
    if end - start <= budget:
        return [Unit(kind, start, end)]
    ranges = []
    for left, right in sentence_segments(text, start, end):
        if right - left <= budget:
            ranges.append((left, right))
        else:
            ranges.extend((left + m.start(), left + m.end())
                          for m in re.finditer(r"\S+", text[left:right]))
    return pack(ranges, budget, kind)


def list_units(text: str, start: int, end: int, budget: int) -> list[Unit]:
    """Пункты списка как единицы; слишком длинный пункт делится дальше."""
    lines = list(line_ranges(text, start, end))
    if not lines:
        return [Unit("list", start, end)]
    marker = re.compile(r"\s*([-*+]|\d+[.)])\s+")
    starts = [i for i, (_, _, line) in enumerate(lines) if marker.match(line)]
    if not starts:
        return text_units(text, start, end, budget, "list")
    units = []
    if starts[0] > 0:  # текст перед списком
        units.extend(text_units(text, start, lines[starts[0] - 1][1], budget, "list"))
    for index, first_line in enumerate(starts):
        last_line = starts[index + 1] - 1 if index + 1 < len(starts) else len(lines) - 1
        item_start, item_end = lines[first_line][0], lines[last_line][1]
        if item_end - item_start <= budget:
            units.append(Unit("list", item_start, item_end))
        else:
            units.extend(text_units(text, item_start, item_end, budget, "list"))
    return units


def table_units(text: str, start: int, end: int, budget: int) -> list[Unit]:
    """Группы строк таблицы; шапка (первые две строки) повторяется в каждой."""
    lines = list(line_ranges(text, start, end))
    header_count = 1
    if len(lines) > 1:
        second = lines[1][2].strip()
        if re.fullmatch(r"\|?[\s:|-]+\|?", second) and "-" in second:
            header_count = 2
    header = "\n".join(line[2].rstrip("\n") for line in lines[:header_count])
    rows = [line for line in lines[header_count:] if line[2].strip()]
    if not lines or not rows or end - start <= budget:
        return [Unit("table", start, end)]
    available = max(budget - len(header) - 1, 50)
    groups, current, current_len = [], [], 0
    for row in rows:
        if current and current_len + len(row[2]) > available:
            groups.append(current)
            current, current_len = [], 0
        current.append(row)
        current_len += len(row[2])
    if current:
        groups.append(current)
    return [Unit("table", group[0][0], group[-1][1],
                 header + "\n" + "\n".join(line[2].rstrip("\n") for line in group))
            for group in groups]


def make_units(doc: Document, start: int, end: int, budget: int) -> list[Unit]:
    """Построить единицы нарезки по блокам внутри раздела."""
    blocks = sorted((b for b in doc.blocks if b.start < end and b.end > start),
                    key=lambda b: (b.start, b.end))
    units, last_end = [], start
    for block in blocks:
        left, right = max(block.start, start, last_end), min(block.end, end)
        if right <= left:
            continue
        if block.kind == "heading":
            units.append(Unit("heading", left, right))
        elif block.kind in ("code", "json"):
            units.append(Unit(block.kind, left, right))
        elif block.kind == "list":
            units.extend(list_units(doc.text, left, right, budget))
        elif block.kind == "table":
            units.extend(table_units(doc.text, left, right, budget))
        else:
            units.extend(text_units(doc.text, left, right, budget, "paragraph"))
        last_end = right
    return units


def units_text(text: str, units: list[Unit]) -> str:
    """Склеить единицы: непрерывный срез документа либо через перевод строки."""
    contiguous = all(u.override is None for u in units) and all(
        a.end == b.start for a, b in zip(units, units[1:]))
    if contiguous:
        return text[units[0].start:units[-1].end]
    return "\n".join(unit_text(unit, text).rstrip("\n") for unit in units)


def split_units(units: list[Unit], budget: int, text: str) -> list[list[Unit]]:
    """Уложить единицы в части по лимиту, не оставляя заголовок без текста."""

    def size(group):
        return sum(len(unit_text(u, text)) for u in group) + len(group) - 1

    parts, current = [], []
    for unit in units:
        if not current:
            current = [unit]
        elif size(current) + 1 + len(unit_text(unit, text)) > budget:
            carried = []
            while current and current[-1].kind == "heading":
                carried.insert(0, current.pop())
            if current:
                parts.append(current)
            current = carried + [unit]
        else:
            current.append(unit)
    if current:
        if parts and all(u.kind == "heading" for u in current):
            parts[-1].extend(current)
        else:
            parts.append(current)
    index = 0
    while index < len(parts) - 1:
        while parts[index] and parts[index][-1].kind == "heading":
            parts[index + 1].insert(0, parts[index].pop())
        if not parts[index]:
            parts.pop(index)
            continue
        index += 1
    if len(parts) > 1 and all(u.kind == "heading" for u in parts[-1]):
        parts[-2].extend(parts.pop())
    return parts


def crumbs_at(doc: Document, section: Section, pos: int) -> tuple[str, ...]:
    """Крошки по ближайшему заголовку H2/H3 не позже позиции."""
    nearest = None
    for block in doc.blocks:
        if (block.kind == "heading" and 2 <= block.level <= 3
                and section.start <= block.start <= pos):
            if nearest is None or block.start >= nearest.start:
                nearest = block
    if nearest is None:
        return section.crumbs
    path = dedupe(nearest.path)
    own = heading_text(doc.text[nearest.start:nearest.end])
    return tuple(dedupe([doc.title, *path, own]))
