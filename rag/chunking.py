"""Две стратегии нарезки корпуса RAG: по размеру и по структуре.
Модуль работает только с разобранным документом (`Document` и его `Block`):
файлы не открывает, корпус не читает, ничего не печатает. Правила фрагмента и
нарезки — `docs/days21-25_rag.md`, §4.2, §5.1 и §5.2.

`FixedChunker` режет `Document.text` окнами фиксированного размера, сдвигая
границы к пробелам. `StructureChunker` для Markdown идёт по разделам H2/H3,
склеивает короткие разделы и делит длинные по границам блоков; в JSON каждая
сущность — отдельный фрагмент. Позиции `char_start`/`char_end` всегда указывают
на `Document.text`; «хлебные крошки» входят в текст фрагмента, но не в позиции.
"""
from .chunk_units import (Section as _Section, Unit as _Unit, crumbs_at as _crumbs_at,
                          dedupe as _dedupe, heading_text as _heading_text,
                          make_units as _make_units, split_units as _split_units,
                          units_text as _units_text)
from .schema import Block, Chunk, Document
SPOILER = "⚠️ SPOILER"
_TEXT_KINDS = {"heading", "paragraph"}  # при подсчёте kind это просто текст

# --- общие помощники -------------------------------------------------------

def _stem(source: str) -> str:
    """Путь источника без префикса `knowledge/` и без расширения."""
    path = source.replace("\\", "/")
    if path.startswith("knowledge/"):
        path = path[len("knowledge/"):]
    head, sep, tail = path.rpartition("/")
    if "." in tail:
        tail = tail.rsplit(".", 1)[0]
    return f"{head}/{tail}" if sep else tail
def _is_json_doc(doc: Document) -> bool:
    return doc.source.endswith(".json") or any(b.kind == "json" for b in doc.blocks)
def _overlapping(blocks: list[Block], start: int, end: int) -> list[Block]:
    return [b for b in blocks if b.start < end and b.end > start]
def _kind_of(blocks: list[Block]) -> str:
    """Вид фрагмента по блокам внутри; заголовок и абзац — это текст."""
    kinds = []
    for block in blocks:
        kind = "text" if block.kind in _TEXT_KINDS else block.kind
        if kind and kind not in kinds:
            kinds.append(kind)
    if not kinds:
        return "text"
    return kinds[0] if len(kinds) == 1 else "mixed"
def _canon_of(blocks: list[Block]) -> str:
    return next((b.canon for b in blocks if b.canon), "")
def _entity_of(blocks: list[Block]) -> str:
    """id сущности, если все блоки относятся к одной и той же сущности."""
    ids = {b.entity_id for b in blocks}
    return next(iter(ids)) if len(ids) == 1 and next(iter(ids)) else ""
def _make_chunk(strategy, doc, seq, section, kind, canon, entity_id,
                char_start, char_end, text) -> Chunk:
    """Собрать фрагмент с общими для обеих стратегий полями."""
    return Chunk(
        chunk_id=f"{strategy}:{_stem(doc.source)}:{seq:04d}", strategy=strategy,
        source=doc.source, title=doc.title, section=section,
        collection=doc.collection, kind=kind, canon=canon,
        entity_id=entity_id, spoiler=SPOILER in text or SPOILER in section,
        seq=seq, char_start=char_start, char_end=char_end, text=text)
def _space(text: str, lo: int, hi: int, step: int) -> int | None:
    """Индекс ближайшего пробельного символа в [lo, hi) при шаге ±1."""
    return next((i for i in range(lo, hi, step) if text[i].isspace()), None)

# --- fixed: окно фиксированного размера ------------------------------------

class FixedChunker:
    """Нарезка окнами `size` знаков с перекрытием `overlap`.
    Границы окон сдвигаются к пробелам, слова не режутся. Текст фрагмента —
    срез `Document.text` как есть, без «хлебных крошек».
    """
    strategy = "fixed"

    def __init__(self, size: int = 1000, overlap: int = 150) -> None:
        if size <= 0:
            raise ValueError("size должен быть больше нуля")
        if overlap < 0 or overlap >= size:
            raise ValueError("overlap должен быть в диапазоне [0, size)")
        self.size, self.overlap = size, overlap

    def split(self, doc: Document) -> list[Chunk]:
        """Разбить документ на фрагменты фиксированного размера."""
        if not doc.text.strip():
            return []
        windows = self._merge_tail(self._windows(doc.text))
        blocks = sorted(doc.blocks, key=lambda b: (b.start, b.end))
        is_json = _is_json_doc(doc)
        chunks = []
        for seq, (start, end) in enumerate(windows):
            inside = _overlapping(blocks, start, end)
            chunks.append(_make_chunk(
                self.strategy, doc, seq, self._section(doc, blocks, start, is_json),
                _kind_of(inside), _canon_of(inside), _entity_of(inside),
                start, end, doc.text[start:end]))
        return chunks

    def _windows(self, text: str) -> list[tuple[int, int]]:
        total, windows, start = len(text), [], 0
        while start < total:
            end = min(start + self.size, total)
            if end < total:
                end = self._align_end(text, start, end)
            windows.append((start, end))
            if end >= total:
                break
            start = self._next_start(text, start, end)
        return windows

    def _align_end(self, text: str, start: int, end: int) -> int:
        """Сдвинуть конец окна к ближайшему пробелу, не обрезая слово."""
        cut = _space(text, end - 1, start, -1)
        if cut is not None and cut - start >= self.size // 2:
            return cut
        forward = _space(text, end, len(text), 1)
        if forward is not None and forward - start <= self.size + 200:
            return forward
        return end

    def _next_start(self, text: str, start: int, end: int) -> int:
        raw = max(end - self.overlap, start + 1)
        space = _space(text, raw - 1, start - 1, -1)
        next_start = space + 1 if space is not None else raw
        while next_start < len(text) and text[next_start].isspace():
            next_start += 1
        return next_start if next_start > start else end

    def _merge_tail(self, windows: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Короткий хвост (<200) присоединить к предыдущему окну, если лимит терпит."""
        if len(windows) >= 2:
            start, end = windows[-1]
            prev_start = windows[-2][0]
            if end - start < 200 and end - prev_start <= int(self.size * 1.3):
                windows[-2] = (prev_start, end)
                windows.pop()
        return windows

    def _section(self, doc, blocks, pos, is_json) -> str:
        """Раздел, в котором начинается фрагмент, по карте блоков."""
        block = next((b for b in blocks if b.start <= pos < b.end), None)
        inside = block is not None
        if block is None:
            previous = [b for b in blocks if b.end <= pos]
            block = previous[-1] if previous else (blocks[0] if blocks else None)
        if block is None:
            return "карточка файла" if is_json else doc.title
        path = _dedupe(block.path)
        if is_json:
            parts = path + ([block.entity_id] if block.entity_id and block.entity_id not in path else [])
            return " › ".join(parts) or "карточка файла"
        if inside and block.kind == "heading":
            heading = _heading_text(doc.text[block.start:block.end])
            return " › ".join(_dedupe(path + [heading])) or doc.title
        return " › ".join(path) or doc.title

# --- structure: Markdown и JSON --------------------------------------------

class StructureChunker:
    """Нарезка по структуре: разделы Markdown и сущности JSON.
    Markdown режется по заголовкам H2/H3, короткие разделы склеиваются с
    соседом того же родителя, длинные делятся по границам блоков. Первая
    строка фрагмента — «хлебные крошки», она входит в текст, но не в позиции.
    """
    strategy = "structure"

    def __init__(self, min_chars: int = 300, max_chars: int = 1500) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars должен быть больше нуля")
        if min_chars < 0 or min_chars > max_chars:
            raise ValueError("min_chars должен быть в диапазоне [0, max_chars]")
        self.min_chars, self.max_chars = min_chars, max_chars

    def split(self, doc: Document) -> list[Chunk]:
        """Разбить документ по структуре разделов или JSON-сущностей."""
        if not doc.text.strip():
            return []
        if _is_json_doc(doc):
            return self._split_json(doc)
        chunks = []
        for section in self._merge_short(self._sections(doc), doc.text):
            crumbs = " › ".join(section.crumbs)
            budget = max(self.max_chars - len(crumbs) - 1, int(self.max_chars * 0.6))
            units = _make_units(doc, section.start, section.end, budget)
            if not units:
                units = [_Unit("heading", section.start, section.end)]
            for part in _split_units(units, budget, doc.text):
                left, right = part[0].start, part[-1].end
                body = _units_text(doc.text, part)
                part_crumbs = _crumbs_at(doc, section, left)
                crumb_line = " › ".join(part_crumbs)
                text = f"{crumb_line}\n{body}" if body else crumb_line
                inside = _overlapping(doc.blocks, left, right)
                chunks.append(_make_chunk(
                    self.strategy, doc, len(chunks),
                    " › ".join(part_crumbs[1:]) or doc.title,
                    _kind_of(inside), _canon_of(inside), _entity_of(inside),
                    left, right, text))
        return chunks

    def _sections(self, doc: Document) -> list[_Section]:
        """Разделы Markdown: вступление и заголовки H2/H3."""
        total = len(doc.text)
        cuts = [b for b in sorted(doc.blocks, key=lambda b: b.start)
                if b.kind == "heading" and 2 <= b.level <= 3]
        if not cuts:
            return [_Section(0, total, (), None, (doc.title,), (doc.title,))]
        sections = []
        if cuts[0].start > 0:  # текст до первого H2
            sections.append(_Section(0, cuts[0].start, (), None,
                                     (doc.title,), (doc.title,)))
        for index, block in enumerate(cuts):
            end = cuts[index + 1].start if index + 1 < len(cuts) else total
            if end <= block.start:
                continue
            own = _heading_text(doc.text[block.start:block.end])
            path = tuple(_dedupe(block.path))
            crumbs = tuple(_dedupe([doc.title, *path, own]))
            sections.append(_Section(block.start, end, path, own, crumbs,
                                     tuple(crumbs[:-1]) or (doc.title,)))
        return sections

    @staticmethod
    def _heading_only(section: _Section, text: str) -> bool:
        """Раздел без текста: только заголовок (и, возможно, разделитель)."""
        if not section.own:
            return False
        for line in text[section.start:section.end].splitlines():
            stripped = line.strip()
            if stripped and stripped != "---" and not stripped.startswith("#"):
                return False
        return True

    @staticmethod
    def _ends_with_heading(section: _Section, text: str) -> bool:
        """Последняя непустая строка раздела — заголовок без текста после него."""
        lines = [line for line in text[section.start:section.end].splitlines() if line.strip()]
        return bool(lines) and lines[-1].lstrip().startswith("#")

    def _merge_short(self, sections: list[_Section], text: str) -> list[_Section]:
        """Склеить короткие разделы с соседом того же родителя.

        Заголовок без текста (H2 перед своими H3) и раздел, кончающийся
        заголовком, отдаются следующему разделу: иначе получался бы фрагмент
        из одной строки «хлебных крошек» или с оторванным заголовком.
        Склейка не выходит за 90% `max_chars`: иначе раздел всё равно делился
        бы, а части получали бы заголовок чужого раздела.
        """
        merged, index = list(sections), 0
        while index < len(merged):
            section = merged[index]
            if len(merged) > 1 and (self._heading_only(section, text)
                                    or self._ends_with_heading(section, text)):
                section.end = merged[index + 1].end
                merged.pop(index + 1)
                continue
            if section.end - section.start >= self.min_chars or len(merged) == 1:
                index += 1
                continue
            if index > 0 and merged[index - 1].parent == section.parent:
                previous = merged[index - 1]
                if section.end - previous.start <= self.max_chars * 0.9:
                    previous.end = section.end
                    merged.pop(index)
                    index = max(index - 1, 0)
                    continue
            if index + 1 < len(merged) and merged[index + 1].parent == section.parent:
                following = merged[index + 1]
                if following.end - section.start <= self.max_chars * 0.9:
                    section.end = following.end
                    merged.pop(index + 1)
                    continue
            index += 1
        return merged

    def _split_json(self, doc: Document) -> list[Chunk]:
        """Каждая JSON-сущность — отдельный фрагмент; иначе карточка файла."""
        blocks = [b for b in doc.blocks if b.kind == "json"]
        if not blocks:
            return [_make_chunk(
                self.strategy, doc, 0, "карточка файла", "json", "", "", 0,
                len(doc.text), f"{doc.title} › карточка файла\n{doc.text}")]
        chunks = []
        for block in sorted(blocks, key=lambda b: b.start):
            path = _dedupe(block.path)
            parts = path + ([block.entity_id] if block.entity_id and block.entity_id not in path else [])
            section = " › ".join(parts) or "карточка файла"
            chunks.append(_make_chunk(
                self.strategy, doc, len(chunks), section, "json", block.canon,
                block.entity_id, block.start, block.end,
                f"{doc.title} › {section}\n{doc.text[block.start:block.end]}"))
        return chunks
