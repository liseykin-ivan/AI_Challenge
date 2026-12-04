"""Схемы данных RAG: блоки документа, документы, фрагменты, находки и ответ.

Интерфейсы заморожены договором (`docs/days21-25_rag.md`, §3.4): менять поля можно
только с записью в §10. Поля `Block.start` и `Block.end` — полуинтервал [start, end)
в `Document.text`; `Chunk.char_start` и `Chunk.char_end` — тот же текст документа.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Block:
    """Часть структуры документа: [start, end) в Document.text."""

    kind: str  # heading | paragraph | list | table | code | json
    start: int
    end: int
    level: int = 0  # уровень заголовка 1–6; 0 — не заголовок
    path: tuple[str, ...] = ()  # заголовки раздела, в котором лежит блок
    entity_id: str = ""  # json: id сущности (или её ключ, если id нет)
    canon: str = ""  # A–E, если блок помечен


@dataclass
class Document:
    """Документ корпуса: путь, заголовок, коллекция и текст с картой блоков."""

    source: str  # путь от корня проекта через «/»: knowledge/02_put_ignatov/05_characters.md
    title: str  # H1 файла, title JSON или имя файла
    collection: str  # §2.2
    text: str  # текст файла как есть
    blocks: list[Block] = field(default_factory=list)


@dataclass
class Chunk:
    """Фрагмент нарезки; правила полей — §4.2 договора."""

    chunk_id: str
    strategy: str
    source: str
    title: str
    section: str
    collection: str
    kind: str
    canon: str
    entity_id: str
    spoiler: bool
    seq: int
    char_start: int
    char_end: int
    text: str


@dataclass
class Hit:
    """Найденный фрагмент: оценка, место в выдаче и канал поиска."""

    chunk: Chunk
    score: float  # больше — ближе
    rank: int  # 1…K в итоговой выдаче
    via: str  # vector | bm25 | hybrid | rerank


@dataclass
class RagAnswer:
    """Ответ агента: текст, найденные фрагменты и (с Дня 24) источники с цитатами."""

    question: str
    mode: str  # plain | rag | memory (День 25: ответ из памяти задачи)
    text: str
    hits: list[Hit]
    usage: dict
    latency: float
    known: bool = True  # День 24: False — «не знаю»
    sources: list[dict] = field(default_factory=list)  # День 24: {chunk_id, source, section}
    quotes: list[dict] = field(default_factory=list)  # День 24: {chunk_id, text}
    standalone: str = ""  # День 25: восстановленный вопрос
