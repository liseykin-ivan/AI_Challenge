"""День 18. MCP-сервер «Хроника Девяти Рек»: сбор состояния мира, накопление запусков и сводка за период.

Планировщик (`day18_mcp_scheduler.py`) по расписанию вызывает инструменты этого сервера — и без участия игрока:

    collect_world  — получить данные: доска заявок Зала заданий (SQLite мира, её ведёт `guild_server.py` Дня 17),
                     опубликованное состояние героя (`hero_state.json`), напоминания о сроках и перемены
                     с прошлого запуска;
    save_run       — сохранить запуск в JSON (`chronicle/runs/run_000001.json`) и в SQLite (таблица `runs`);
    read_period    — прочитать накопленное за период и получить агрегат по всем запускам диапазона;
    save_report    — сохранить сводку за период (SQLite + `chronicle/reports/report_001.md`);
    latest_report  — последняя сводка: её читает Мастер игры, чтобы знать, что случилось в мире, пока герой отдыхал.

Сервер привязан к миру (`--world`). В папке мира лежат доска заявок (`board.sqlite`), состояние героя
(`hero_state.json`) и хранилище хроники (`chronicle/`). Ничего не выдумывает: изменения считаются по двум
снимкам, напоминания — по срокам заявок и по тому, сколько запусков заявка висит на доске.

Сервер говорит по stdio. Его запускает клиент (`day18_mcp_scheduler.py`), вручную запускать не нужно.
"""
import argparse
import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

SERVER_NAME = "chronicle"
DEFAULT_WORLD = Path(__file__).resolve().parent / "memory" / "day18" / "default"
MAX_LIMIT = 500  # сколько запусков отдавать за один read_period
DEADLINE_SOON = 3  # срок заявки в днях, с которого дозорный напоминает
STALE_RUNS = 3  # сколько запусков подряд заявка висит на доске, чтобы о ней напомнить
DEADLINE_RE = re.compile(r"(\d+)\s*дн", re.I)  # «5 дней», «2 дня», «до полнолуния, через 5 дней»

world_dir = DEFAULT_WORLD  # задаётся при запуске аргументом --world


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def short_time(stamp: str) -> str:
    """«2026-11-30T01:22:57+03:00» → «30.11 01:22:57»: в сводке время нужно коротким."""
    try:
        return datetime.fromisoformat(stamp).strftime("%d.%m %H:%M:%S")
    except (TypeError, ValueError):
        return stamp


# ---------------------------------------------------------------- модели ответов


class IssueBrief(BaseModel):
    """Заявка в снимке: то, что меняется и о чём дозорный напоминает."""
    key: str
    summary: str
    status: str  # open | taken | done
    holder: str = ""
    danger: int = 0
    deadline: str = ""


class BoardBrief(BaseModel):
    """Доска заявок целиком: сколько в каком статусе и сами заявки."""
    open: int
    taken: int
    done: int
    issues: list[IssueBrief] = []


class HeroBrief(BaseModel):
    """Опубликованное состояние героя: круг, ци, формы, задание и его этап, счётчики памяти."""
    hero: str
    name: str = ""  # как героя зовут в игре (Лу Чэнь); id героя — для папок и заявок
    circle: str = ""
    qi: int = 0
    forms: int = 0
    need_qi: int = 0
    need_forms: int = 0
    mission: str = ""
    stage: str = ""
    turns: int = 0
    facts: int = 0
    updated_at: str = ""


class Change(BaseModel):
    """Перемена между двумя запусками: kind — mission, hero или board; text — готово к печати."""
    kind: str
    text: str


class Reminder(BaseModel):
    """Напоминание: kind — deadline (срок истекает) или stale (заявка висит на доске)."""
    kind: str
    key: str
    text: str


class WorldSnapshot(BaseModel):
    """Снимок мира на момент запуска: доска, герой, перемены с прошлого запуска и напоминания."""
    at: str
    run: int
    board: BoardBrief
    hero: HeroBrief | None = None
    changes: list[Change] = []
    reminders: list[Reminder] = []
    previous_at: str = ""


class RunSaved(BaseModel):
    """Результат сохранения запуска: номер, счётчики и куда легли данные."""
    run: int
    at: str
    total: int
    json_path: str
    sqlite_row: int


class PeriodReport(BaseModel):
    """Накопленное за период: сами запуски не отдаются целиком, только агрегат по всем."""
    from_run: int
    to_run: int
    runs: int
    first_at: str
    last_at: str
    board_first: BoardBrief | None = None
    board_last: BoardBrief | None = None
    hero_first: HeroBrief | None = None
    hero_last: HeroBrief | None = None
    changes: list[Change] = []
    reminders: list[Reminder] = []
    timeline: list[str] = []


class ReportSaved(BaseModel):
    """Сохранённая сводка: номер, период, сколько запусков и файл."""
    id: int
    at: str
    from_run: int
    to_run: int
    runs: int
    path: str


class LatestReport(BaseModel):
    """Последняя сводка: текст и её период; found=False — дозорный ещё ничего не собрал."""
    found: bool
    id: int = 0
    at: str = ""
    from_run: int = 0
    to_run: int = 0
    runs: int = 0
    text: str = ""


# ---------------------------------------------------------------- хранилище


def chronicle_dir() -> Path:
    return world_dir / "chronicle"


def db_path() -> Path:
    return chronicle_dir() / "chronicle.sqlite"


def open_db() -> sqlite3.Connection:
    """Хранилище хроники: создаётся при первом запуске. Соединение в автокоммите, транзакции явные."""
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10, isolation_level=None)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute("CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, "
                   "hero TEXT NOT NULL, payload TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS reports (id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, "
                   "from_run INTEGER NOT NULL, to_run INTEGER NOT NULL, runs INTEGER NOT NULL, source TEXT NOT NULL, "
                   "model TEXT NOT NULL, text TEXT NOT NULL)")
        db.execute("COMMIT")
    except Exception:
        db.execute("ROLLBACK")
        db.close()
        raise
    return db


def last_run(db: sqlite3.Connection) -> dict | None:
    row = db.execute("SELECT id, at, payload FROM runs ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        return None
    run_id, at, payload = row
    return dict(json.loads(payload), run=run_id, at=at)


def run_file(run: int) -> Path:
    return chronicle_dir() / "runs" / f"run_{run:06d}.json"


# ---------------------------------------------------------------- сбор данных


def read_board() -> BoardBrief:
    """Доска заявок из базы мира (её ведёт сервер Дня 17). Нет базы — пустая доска, а не падение."""
    path = world_dir / "board.sqlite"
    if not path.exists():
        return BoardBrief(open=0, taken=0, done=0)
    try:
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error:
        return BoardBrief(open=0, taken=0, done=0)
    try:
        rows = db.execute("SELECT key, status, holder, payload FROM issues").fetchall()
    except sqlite3.Error:
        rows = []
    finally:
        db.close()
    issues = []
    for key, status, holder, payload in rows:
        data = json.loads(payload) if payload else {}
        issues.append(IssueBrief(key=key, summary=str(data.get("summary") or ""), status=status, holder=holder or "",
                                 danger=int(data.get("danger") or 0), deadline=str(data.get("deadline") or "")))
    issues.sort(key=lambda i: int(i.key.split("-")[-1]) if i.key.split("-")[-1].isdigit() else 0)
    return BoardBrief(open=sum(i.status == "open" for i in issues), taken=sum(i.status == "taken" for i in issues),
                      done=sum(i.status == "done" for i in issues), issues=issues)


def read_hero() -> HeroBrief | None:
    """Состояние героя, которое игра публикует в hero_state.json. Файла ещё нет — None."""
    path = world_dir / "hero_state.json"
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # игра писала файл в этот момент: пропуск лучше падения
    circle, mission = raw.get("circle") or {}, raw.get("mission") or {}
    return HeroBrief(hero=str(raw.get("hero") or ""), name=str(raw.get("name") or ""),
                     circle=str(circle.get("title") or ""), qi=int(circle.get("qi") or 0),
                     forms=int(circle.get("forms") or 0), need_qi=int(circle.get("need_qi") or 0),
                     need_forms=int(circle.get("need_forms") or 0), mission=str(mission.get("title") or ""),
                     stage=str(mission.get("stage") or ""), turns=int(raw.get("turns") or 0),
                     facts=int(raw.get("facts") or 0), updated_at=str(raw.get("updated_at") or ""))


def board_changes(previous: dict | None, board: BoardBrief) -> list[Change]:
    """Что случилось с заявками с прошлого запуска: взяли, сдали, вернули, появились новые."""
    before = {i["key"]: i for i in ((previous or {}).get("board") or {}).get("issues") or []}
    out = []
    for issue in board.issues:
        old = before.get(issue.key)
        if old is None:
            out.append(Change(kind="mission", text=f"новая заявка {issue.key} «{issue.summary}»"))
        elif old.get("status") != issue.status:
            if issue.status == "taken":
                out.append(Change(kind="mission", text=f"заявка {issue.key} «{issue.summary}» взята"
                                                     + (f" — держатель {issue.holder}" if issue.holder else "")))
            elif issue.status == "done":
                out.append(Change(kind="mission", text=f"заявка {issue.key} «{issue.summary}» сдана"))
            elif issue.status == "open":
                out.append(Change(kind="mission", text=f"заявка {issue.key} «{issue.summary}» вернулась на доску"))
    old_counts = ((previous or {}).get("board") or {})
    if previous and any(old_counts.get(k) != getattr(board, k) for k in ("open", "taken", "done")):
        out.append(Change(kind="board", text=f"доска: открыто {old_counts.get('open', 0)} → {board.open}, "
                                             f"взято {old_counts.get('taken', 0)} → {board.taken}, "
                                             f"сдано {old_counts.get('done', 0)} → {board.done}"))
    return out


def hero_changes(previous: dict | None, hero: HeroBrief | None) -> list[Change]:
    """Что изменилось у героя: ци, формы, задание, этап, счётчики. Числа — только при росте или падении."""
    old = (previous or {}).get("hero")
    if not old or hero is None:
        return []
    out = []
    if old.get("qi") != hero.qi:
        delta = hero.qi - int(old.get("qi") or 0)
        out.append(Change(kind="hero", text=f"герой: ци {old.get('qi', 0)} → {hero.qi} ({delta:+d})"))
    if old.get("forms") != hero.forms:
        out.append(Change(kind="hero", text=f"герой: форм {old.get('forms', 0)} → {hero.forms}"))
    if old.get("mission") != hero.mission:
        out.append(Change(kind="hero", text=f"герой: задание «{hero.mission or 'нет'}»" +
                                            (f", этап {hero.stage}" if hero.stage else "")))
    elif old.get("stage") != hero.stage:
        out.append(Change(kind="hero", text=f"герой: этап {old.get('stage') or '—'} → {hero.stage or '—'}"))
    if old.get("turns") != hero.turns:
        turns = hero.turns - int(old.get("turns") or 0)
        out.append(Change(kind="hero", text=f"герой: ходов {old.get('turns', 0)} → {hero.turns} ({turns:+d})"))
    if old.get("facts") != hero.facts:
        out.append(Change(kind="hero", text=f"герой: записей фактов {old.get('facts', 0)} → {hero.facts}"))
    return out


def open_runs(db: sqlite3.Connection, key: str, limit: int = STALE_RUNS) -> int:
    """Сколько последних запусков подряд заявка была открыта (без сохранения текущего)."""
    rows = db.execute("SELECT payload FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    count = 0
    for (payload,) in rows:
        issues = {i["key"]: i for i in ((json.loads(payload).get("board") or {}).get("issues") or [])}
        if issues.get(key, {}).get("status") != "open":
            break
        count += 1
    return count


def make_reminders(db: sqlite3.Connection, board: BoardBrief) -> list[Reminder]:
    """Напоминания: у открытой заявки скоро срок или она давно висит на доске. Считается по накопленному."""
    out = []
    for issue in board.issues:
        if issue.status != "open":
            continue
        match = DEADLINE_RE.search(issue.deadline)
        days = int(match.group(1)) if match else 0
        if days and days <= DEADLINE_SOON:
            out.append(Reminder(kind="deadline", key=issue.key,
                                text=f"{issue.key} «{issue.summary}»: срок «{issue.deadline}» — истекает"))
        sittings = open_runs(db, issue.key)
        if sittings + 1 >= STALE_RUNS:
            out.append(Reminder(kind="stale", key=issue.key,
                                text=f"{issue.key} «{issue.summary}»: висит на доске {sittings + 1} запуска подряд"))
    return out


# ---------------------------------------------------------------- агрегат за период


def load_runs(db: sqlite3.Connection, from_run: int, to_run: int, limit: int) -> list[dict]:
    last = db.execute("SELECT COALESCE(MAX(id), 0) FROM runs").fetchone()[0]
    to_run = to_run or last
    rows = db.execute("SELECT id, at, payload FROM runs WHERE id >= ? AND id <= ? ORDER BY id",
                      (max(from_run, 1), to_run)).fetchall()
    runs = [dict(json.loads(payload), run=run_id, at=at) for run_id, at, payload in rows]
    return runs[-limit:]


def aggregate(runs: list[dict]) -> PeriodReport:
    """Агрегат по всем запускам диапазона: доска до и после, перемены всех запусков, напоминания, лента."""
    if not runs:
        return PeriodReport(from_run=0, to_run=0, runs=0, first_at="", last_at="")
    first, last = runs[0], runs[-1]
    changes = [Change(kind=c["kind"], text=f"№{r['run']}: {c['text']}")
               for r in runs for c in r.get("changes") or []]
    seen: dict[tuple[str, str], Reminder] = {}
    for r in runs:
        for item in r.get("reminders") or []:
            seen[(item["kind"], item["key"])] = Reminder(**item)
    timeline = [f"№{r['run']}: " + ("; ".join(c["text"] for c in r.get("changes") or []) or "без перемен")
                for r in runs]
    return PeriodReport(from_run=first["run"], to_run=last["run"], runs=len(runs), first_at=first["at"],
                        last_at=last["at"], board_first=first.get("board"), board_last=last.get("board"),
                        hero_first=first.get("hero"), hero_last=last.get("hero"), changes=changes,
                        reminders=list(seen.values()), timeline=timeline)


# ---------------------------------------------------------------- инструменты MCP


def snapshot_world(hero: str = "") -> WorldSnapshot:
    """Снимок мира: доска заявок, состояние героя и перемены с прошлого запуска. Ничего не сохраняет."""
    db = open_db()
    try:
        previous = last_run(db)
        board = read_board()
        state = read_hero()
        if hero and state is not None and state.hero and state.hero != hero:
            raise ValueError(f"игра опубликовала состояние другого героя: «{state.hero}», а дозорный смотрит "
                             f"за «{hero}»")
        reminders = make_reminders(db, board)
        changes = (board_changes(previous, board) + hero_changes(previous, state)) if previous else [
            Change(kind="board", text=f"первый запуск дозорного: открыто {board.open}, взято {board.taken}, "
                                      f"сдано {board.done}")]
    finally:
        db.close()
    return WorldSnapshot(at=now(), run=(previous or {}).get("run", 0) + 1, board=board, hero=state,
                         changes=changes, reminders=reminders, previous_at=(previous or {}).get("at", ""))


def store_run(snapshot: WorldSnapshot) -> RunSaved:
    """Сохраняет запуск: строка в SQLite и файл JSON с тем же снимком."""
    db = open_db()
    try:
        db.execute("BEGIN IMMEDIATE")
        try:
            cursor = db.execute("INSERT INTO runs (at, hero, payload) VALUES (?, ?, ?)",
                                (snapshot.at, (snapshot.hero.hero if snapshot.hero else ""),
                                 json.dumps(snapshot.model_dump(), ensure_ascii=False)))
            run_id = int(cursor.lastrowid)
            total = db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            db.execute("COMMIT")
        except Exception:
            db.execute("ROLLBACK")
            raise
    finally:
        db.close()
    path = run_file(run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(snapshot.model_dump(), run=run_id), ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return RunSaved(run=run_id, at=snapshot.at, total=total, json_path=str(path), sqlite_row=run_id)


def period(from_run: int = 1, to_run: int = 0, limit: int = MAX_LIMIT) -> PeriodReport:
    """Читает накопленное за период (по номерам запусков) и отдаёт агрегат по всем запускам диапазона."""
    limit = min(max(limit, 1), MAX_LIMIT)
    db = open_db()
    try:
        return aggregate(load_runs(db, from_run, to_run, limit))
    finally:
        db.close()


def store_report(text: str, from_run: int, to_run: int, runs: int = 0, source: str = "код",
                 model: str = "") -> ReportSaved:
    """Сохраняет сводку за период в SQLite и в reports/report_NNN.md."""
    text = (text or "").strip()
    if not text:
        raise ValueError("сводка пустая")
    db = open_db()
    try:
        db.execute("BEGIN IMMEDIATE")
        try:
            at = now()
            cursor = db.execute("INSERT INTO reports (at, from_run, to_run, runs, source, model, text) "
                                "VALUES (?, ?, ?, ?, ?, ?, ?)", (at, from_run, to_run, runs, source, model, text))
            report_id = int(cursor.lastrowid)
            db.execute("COMMIT")
        except Exception:
            db.execute("ROLLBACK")
            raise
    finally:
        db.close()
    path = chronicle_dir() / "reports" / f"report_{report_id:03d}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    head = (f"# Сводка дозорного · {world_dir.name} · запуски {from_run}–{to_run}\n\n"
            f"Записей: {runs}; источник: {source}" + (f" ({model})" if model else "") + f"; время: {at}\n\n")
    path.write_text(head + text + "\n", encoding="utf-8")
    return ReportSaved(id=report_id, at=at, from_run=from_run, to_run=to_run, runs=runs, path=str(path))


def read_latest() -> LatestReport:
    """Последняя сводка дозорного: что случилось в мире за период."""
    db = open_db()
    try:
        row = db.execute("SELECT id, at, from_run, to_run, runs, text FROM reports ORDER BY id DESC LIMIT 1").fetchone()
    finally:
        db.close()
    if row is None:
        return LatestReport(found=False)
    report_id, at, from_run, to_run, runs, text = row
    return LatestReport(found=True, id=report_id, at=at, from_run=from_run, to_run=to_run, runs=runs, text=text)


mcp = FastMCP(SERVER_NAME)


@mcp.tool()
def collect_world(
    hero: Annotated[str, Field(description="Имя героя, за которым смотрит дозорный, например luchen. Если игра "
                                          "опубликовала состояние другого героя — ошибка. Пусто — любой.")] = "",
) -> WorldSnapshot:
    """Снимок мира на момент запуска: доска заявок (открытые, взятые, сданные), состояние героя (круг, ци, формы,
    задание, этап), перемены с прошлого запуска и напоминания о сроках. Вызывается по расписанию, ничего не
    сохраняет: сохранение — отдельный инструмент save_run."""
    return snapshot_world(hero)


@mcp.tool()
def save_run(
    snapshot: Annotated[WorldSnapshot, Field(description="Снимок, который вернул collect_world. Сохраняется как есть: "
                                                        "строка runs в SQLite и файл runs/run_NNNNNN.json.")],
) -> RunSaved:
    """Сохраняет результат запуска дозорного: строку в SQLite и файл JSON. Возвращает номер запуска, сколько всего
    накоплено и где лежат данные."""
    return store_run(snapshot)


@mcp.tool()
def read_period(
    from_run: Annotated[int, Field(ge=1, description="С какого запуска читать, по умолчанию с первого.")] = 1,
    to_run: Annotated[int, Field(ge=0, description="По какой запуск включительно; 0 — до последнего.")] = 0,
    limit: Annotated[int, Field(ge=1, le=MAX_LIMIT,
                                description=f"Сколько последних запусков периода взять, 1–{MAX_LIMIT}.")] = MAX_LIMIT,
) -> PeriodReport:
    """Накопленное за период: сколько запусков, доска до и после, перемены всех запусков, напоминания и лента
    по запускам. Агрегат считается по всем запускам диапазона, а не по последнему."""
    return period(from_run, to_run, limit)


@mcp.tool()
def save_report(
    text: Annotated[str, Field(description="Текст сводки: черновик дозорного или рассказ Мастера по нему.")],
    from_run: Annotated[int, Field(ge=0, description="Первый запуск периода.")],
    to_run: Annotated[int, Field(ge=0, description="Последний запуск периода.")],
    runs: Annotated[int, Field(ge=0, description="Сколько запусков вошло в сводку.")] = 0,
    source: Annotated[str, Field(description="Кто составил: «код» — черновик дозорного, «модель» — рассказ Мастера.")] = "код",
    model: Annotated[str, Field(description="Какая модель составила сводку; пусто — код.")] = "",
) -> ReportSaved:
    """Сохраняет сводку за период в SQLite и в файл reports/report_NNN.md. Сводку читает игра: по ней Мастер знает,
    что случилось в мире, пока герой отдыхал."""
    return store_report(text, from_run, to_run, runs, source, model)


@mcp.tool()
def latest_report() -> LatestReport:
    """Последняя сводка дозорного: что случилось в мире за последний период — заявки, перемены, напоминания.
    Вызывай, когда игрок спрашивает, что нового в мире или что случилось, пока герой отдыхал. Подробности сводки
    называй как в ответе, а не придумывай свои."""
    return read_latest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MCP-сервер «Хроника Девяти Рек»: дозорный собирает состояние мира, "
                                                 "накапливает запуски и сводки за период.")
    parser.add_argument("--world", type=Path, default=DEFAULT_WORLD, help="папка мира (доска, состояние героя, хроника)")
    world_dir = parser.parse_args().world
    mcp.run()
