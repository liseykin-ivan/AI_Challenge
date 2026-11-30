"""День 19. Композиция MCP-инструментов: сервер «Павильон Тысячи Свитков» — три шага одной цепочки.

Инструменты сервера образуют пайплайн «поиск → сжатие → запись», и каждый шаг получает результат предыдущего:
    search       — шаг 1, получает данные: ищет фрагменты свитков по запросу. scope: archive — Павильон (папка
                   archive/), scrolls — записи героя (папка свитков героя), all — оба;
    summarize    — шаг 2, обрабатывает: сжимает фрагменты в справку — сначала первое предложение каждого фрагмента,
                   потом второе;
    save_to_file — шаг 3, сохраняет результат: пишет справку в свиток героя — файл NNN_<название>.md.

Каждый инструмент отвечает полем `status`: ok — шаг выполнен; empty — результат пуст (искать нечего, сжимать
нечего, записывать нечего). Пустой результат — не ошибка сервера: сервер работает, а цепочка на нём останавливается.
Ошибка (исключение) приходит как ошибка инструмента. Отпечатки `input_sha` и `text_sha` — хэши полученных данных:
приложение сверяет их со своими, чтобы убедиться, что шаг получил ровно то, что ему передали.

Сервер говорит по stdio. Его запускает клиент (`day19_mcp_pipeline.py`), вручную запускать не нужно.
Сбой для проверок задаётся запуском: --break search|summarize|save_to_file — этот инструмент отвечает ошибкой.
"""
import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

SERVER_NAME = "archive"
ROOT = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = ROOT / "archive"
DEFAULT_SCROLLS = ROOT / "memory" / "day19" / "default" / "heroes" / "luchen" / "scrolls"
SEARCH, SUMMARIZE, SAVE = "search", "summarize", "save_to_file"
TOOLS = (SEARCH, SUMMARIZE, SAVE)
SCOPE_TITLES = {"archive": "Павильон Тысячи Свитков", "scrolls": "записи героя", "all": "Павильон и записи героя"}
MAX_HITS = 5
MAX_SENTENCES = 10
STOP_WORDS = {"что", "как", "где", "про", "для", "все", "всё", "мне", "мой", "моя", "моё", "или", "это", "при",
              "над", "под", "без", "есть", "там", "тут", "какой", "какая", "какие", "когда"}
archive_dir = DEFAULT_ARCHIVE  # задаётся при запуске аргументом --archive
scrolls_dir = DEFAULT_SCROLLS  # задаётся при запуске аргументом --scrolls
broken: set[str] = set()  # инструменты, которые отвечают ошибкой (--break)


class Hit(BaseModel):
    """Фрагмент свитка: id — файл и номер абзаца, title — название свитка, text — сам абзац."""
    id: str
    title: str
    text: str


class SearchResult(BaseModel):
    """Ответ шага 1: status ok — фрагменты есть, empty — подходящих нет."""
    status: str
    query: str
    scope: str
    total: int
    hits: list[Hit]
    reason: str = ""


class SummaryResult(BaseModel):
    """Ответ шага 2: summary — справка, sources — откуда взяты предложения, input_sha — отпечаток полученных фрагментов."""
    status: str
    summary: str = ""
    sources: list[str] = []
    input_sha: str = ""
    reason: str = ""


class SaveResult(BaseModel):
    """Ответ шага 3: номер и название свитка, файл на диске и отпечаток полученного текста."""
    status: str
    title: str = ""
    number: int = 0
    file: str = ""
    path: str = ""
    bytes: int = 0
    text_sha: str = ""
    reason: str = ""


def digest(value) -> str:
    """Отпечаток данных: хэш от текста или от JSON. Одинаковые данные дают одинаковый отпечаток у сервера и у приложения."""
    raw = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def norm(text: str) -> str:
    return text.lower().replace("ё", "е")


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def fault(tool: str) -> None:
    if tool in broken:
        raise RuntimeError("имитация сбоя: шаг не отвечает (сервер запущен с --break)")


def stems(query: str) -> list[str]:
    """Основы слов запроса: окончание отбрасываем, поэтому «Нефритового» находит «нефритовый»."""
    found: list[str] = []
    for word in re.findall(r"[а-яa-z0-9]+", norm(query)):
        if len(word) < 3 or word in STOP_WORDS:
            continue
        stem = word[: max(4, len(word) - 2)]
        if stem not in found:
            found.append(stem)
    return found


def passages(folder: Path, prefix: str) -> list[Hit]:
    """Абзацы свитков папки: каждый абзац — фрагмент. Название файла — строка «# …» в начале."""
    hits: list[Hit] = []
    if not folder.is_dir():
        return hits
    for path in sorted(folder.glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        title = next((line[2:].strip() for line in lines if line.startswith("# ")), path.stem)
        body = "\n".join(line for line in lines if not line.startswith("#"))
        paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", body)]
        for number, text in enumerate((p for p in paragraphs if len(p) >= 12), start=1):
            hits.append(Hit(id=f"{prefix}/{path.stem}#{number}", title=title, text=text))
    return hits


def pick_sentences(hits: list[Hit], limit: int) -> list[tuple[Hit, str]]:
    """Предложения по кругу: первое из каждого фрагмента, затем второе — пока не наберётся предел."""
    split = [re.split(r"(?<=[.!?])\s+", hit.text) for hit in hits]
    picked: list[tuple[Hit, str]] = []
    for depth in range(max(len(s) for s in split)):
        for hit, sentences in zip(hits, split):
            if depth < len(sentences) and len(picked) < limit:
                picked.append((hit, sentences[depth]))
    return picked


mcp = FastMCP(SERVER_NAME)


@mcp.tool()
def search(
    query: Annotated[str, Field(description="Что искать в свитках: место, школа, зверь, предмет или техника, например "
                                            "«Долина Нефритового Лотоса» или «Чёрный ветряной волк».")],
    scope: Annotated[Literal["archive", "scrolls", "all"],
                     Field(description="Где искать: archive — Павильон Тысячи Свитков, scrolls — записи героя, "
                                       "all — и то и другое. По умолчанию archive.")] = "archive",
    limit: Annotated[int, Field(ge=1, le=MAX_HITS,
                                description="Сколько фрагментов вернуть, от 1 до 5. По умолчанию 3.")] = 3,
) -> SearchResult:
    """Шаг 1 цепочки: ищет фрагменты свитков по запросу. Раньше идут фрагменты с большим числом совпавших слов.
    Пустой результат (status empty) значит, что в свитках ничего нет: цепочка останавливается, справку не пишут.
    Найденные фрагменты передаются дальше как есть."""
    fault(SEARCH)
    words = stems(query)
    if not words:
        raise ValueError("запрос без значащих слов: укажи название места, школы, зверя, предмета или техники")
    pool: list[Hit] = []
    if scope in ("archive", "all"):
        pool += passages(archive_dir, "archive")
    if scope in ("scrolls", "all"):
        pool += passages(scrolls_dir, "scrolls")
    scored = [(sum(s in norm(hit.title + " " + hit.text) for s in words), hit) for hit in pool]
    ranked = [(score, hit) for score, hit in scored if score]
    ranked.sort(key=lambda pair: -pair[0])  # при равенстве остаётся порядок файлов
    if not ranked:
        return SearchResult(status="empty", query=query, scope=scope, total=0, hits=[],
                            reason=f"в свитках ({SCOPE_TITLES[scope]}) нет ничего по запросу «{query.strip()}»")
    return SearchResult(status="ok", query=query, scope=scope, total=len(ranked),
                        hits=[hit for _, hit in ranked[:limit]])


@mcp.tool()
def summarize(
    hits: Annotated[list[Hit], Field(description="Фрагменты шага 1. Их передаёт приложение, копировать не нужно.")],
    max_sentences: Annotated[int, Field(ge=1, le=MAX_SENTENCES,
                                        description="Сколько предложений в справке, от 1 до 10. По умолчанию 3.")] = 3,
) -> SummaryResult:
    """Шаг 2 цепочки: сжимает найденные фрагменты в справку — сначала первое предложение каждого фрагмента, потом
    второе, и так до предела. Справка составлена только из текста фрагментов. Пустой список (status empty) значит,
    что сжимать нечего: цепочка останавливается."""
    fault(SUMMARIZE)
    sha = digest([hit.model_dump() for hit in hits])
    if not hits:
        return SummaryResult(status="empty", input_sha=sha, reason="шаг 1 не дал фрагментов: сжимать нечего")
    picked = pick_sentences(hits, max_sentences)
    return SummaryResult(status="ok", summary="\n".join(f"- {hit.title}: {sentence}" for hit, sentence in picked),
                         sources=list(dict.fromkeys(hit.id for hit, _ in picked)), input_sha=sha)


@mcp.tool()
def save_to_file(
    title: Annotated[str, Field(description="Название свитка героя, например «Долина Нефритового Лотоса». "
                                             "Оно пойдёт в название файла.")],
    text: Annotated[str, Field(description="Текст свитка — справка шага 2. Его передаёт приложение, копировать не нужно.")],
) -> SaveResult:
    """Шаг 3 цепочки: записывает справку в свиток героя — файл NNN_<название>.md в папке свитков героя. Номер файла
    растёт от записи к записи. Пустой текст (status empty) ничего не записывает."""
    fault(SAVE)
    sha = digest(text)
    if not text.strip():
        return SaveResult(status="empty", text_sha=sha, reason="нечего записывать: текст свитка пуст")
    slug = re.sub(r"[^\w\s-]", "", title).strip().replace(" ", "_")[:60]
    if not slug:
        raise ValueError("название свитка пустое или без букв и цифр")
    scrolls_dir.mkdir(parents=True, exist_ok=True)
    number = 1 + max((int(p.name[:3]) for p in scrolls_dir.glob("*.md") if p.name[:3].isdigit()), default=0)
    path = scrolls_dir / f"{number:03d}_{slug}.md"
    body = (f"# {title.strip()}\n\n{text.strip()}\n\n---\n"
            f"Записано: {now()}. Справка сжата из фрагментов Павильона (шаги 1–2 цепочки).\n")
    path.write_text(body, encoding="utf-8")
    return SaveResult(status="ok", title=title.strip(), number=number, file=path.name, path=str(path),
                      bytes=len(body.encode("utf-8")), text_sha=sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MCP-сервер «Павильон Тысячи Свитков»: цепочка поиска, сжатия и записи.")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE, help="папка свитков Павильона (*.md)")
    parser.add_argument("--scrolls", type=Path, default=DEFAULT_SCROLLS, help="папка записей героя (*.md)")
    parser.add_argument("--break", dest="broken", action="append", choices=TOOLS, default=[],
                        help="сделать инструмент сбойным: он отвечает ошибкой (для проверок и демонстрации)")
    args = parser.parse_args()
    archive_dir, scrolls_dir, broken = args.archive, args.scrolls, set(args.broken)
    mcp.run()
