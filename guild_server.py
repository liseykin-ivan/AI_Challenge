"""День 17. Первый инструмент MCP: свой сервер вокруг mock API «Зал заданий».

Зал заданий Секты Лазурного Облака ведёт заявки, как трекер ведёт задачи: у каждой заявки есть ключ (ЗАЛ-1),
очередь (город), статус (open — открыта, taken — взята, done — сдана) и поля заказчика, цели, места, срока,
награды и опасности. Заявки лежат в базе SQLite мира (`--db`): её видят все герои мира, и статусы в ней всегда
актуальны. Инструмент `find_missions` читает заявки, `set_mission_status` меняет статус: взять, вернуть на доску
или сдать. Меняет статус только приложение игры, Мастер — нет. Переход атомарный: если два героя берут одну заявку
одновременно, выигрывает один, у второго отказ.

У каждой награды есть `value` (ценность в лянах серебра, предметы — по ценам лавок Дня 16) и список предметов
с `kind`: qi — пилюли собирания ци, breakthrough — пилюля прорыва, form — недостающая форма техники,
technique — свиток техники, gear — доспех, stone — духовный камень, ingredient — ингредиент. По `kind` игра
решает, что в награде нужно герою сейчас.

Ключи записаны по-русски: Мастер не может писать латиницу (правило «Язык» Дня 14). Латинская запись ZAL-5
на входе тоже принимается и приводится к ЗАЛ-5.

Сервер говорит по stdio. Его запускает клиент (`day17_mcp_tool.py`), вручную запускать не нужно.
"""
import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

SERVER_NAME = "guild"
QUEUE = "ЗАЛ"
STATUSES = ("open", "taken", "done")
STATUS_TITLES = {"open": "открыта", "taken": "взята", "done": "сдана"}
MAX_DANGER = 10
MAX_LIMIT = 20
DEFAULT_DB = Path(__file__).resolve().parent / "memory" / "day17" / "board.sqlite"
db_path = DEFAULT_DB  # задаётся при запуске аргументом --db

# Заказчики и места — из Дней 11–16 (Лу Чэнь, Мо Шуй, управляющий Ван, Фан Жоу, Ло Ган, Бай Шу, Хун Лин, Ши Ган,
# Мэй Сюэ). «Пропавший караван» и «Охрана лекарки» совпадают с заданиями Дня 11: для них работает страж исхода Дня 13.
ISSUES = [
    {"key": "ЗАЛ-1", "summary": "Пропавший караван", "status": "open", "town": "Речная Переправа",
     "customer": "управляющий Ван", "goal": "найти караван с лекарственными травами и вернуть груз",
     "place": "Ущелье Тысячи Ветров", "deadline": "до полнолуния, через 5 дней",
     "reward": "2 пилюли собирания ци и 30 лянов серебра", "reward_silver": 30,
     "reward_items": [{"name": "2 пилюли собирания ци", "kind": "qi"}], "value": 46, "danger": 6},
    {"key": "ЗАЛ-2", "summary": "Охрана лекарки", "status": "open", "town": "Долина Нефритового Лотоса",
     "customer": "лекарка Фан Жоу", "goal": "довести её с сундуком лекарств до деревни Каменный Ручей",
     "place": "горная тропа к деревне Каменный Ручей", "deadline": "3 дня",
     "reward": "20 лянов серебра", "reward_silver": 20, "reward_items": [], "value": 20, "danger": 3},
    {"key": "ЗАЛ-3", "summary": "Разбойники у храма Серого Журавля", "status": "open", "town": "Железная Гора",
     "customer": "старейшина Ло Ган", "goal": "выбить разбойников из заброшенного храма и выяснить, кому они служат",
     "place": "храм Серого Журавля", "deadline": "7 дней",
     "reward": "45 лянов серебра и доля добычи", "reward_silver": 45, "reward_items": [], "value": 45, "danger": 7},
    {"key": "ЗАЛ-4", "summary": "Нефритовый женьшень для Павильона", "status": "open",
     "town": "Павильон над Рекой Туманов", "customer": "учёный Бай Шу",
     "goal": "принести 3 корня нефритового женьшеня из Леса Девяти Лун", "place": "Лес Девяти Лун",
     "deadline": "14 дней", "reward": "свиток трактата о ветре и 15 лянов серебра", "reward_silver": 15,
     "reward_items": [{"name": "свиток трактата о ветре", "kind": "technique"}], "value": 35, "danger": 4},
    {"key": "ЗАЛ-5", "summary": "Письмо на Железную Гору", "status": "open", "town": "Речная Переправа",
     "customer": "мечница Хун Лин", "goal": "передать письмо мастеру Ши Гану в Железной Горе, не вскрывая его",
     "place": "тракт от Речной Переправы до Железной Горы", "deadline": "5 дней",
     "reward": "10 лянов серебра", "reward_silver": 10, "reward_items": [], "value": 10, "danger": 2},
    {"key": "ЗАЛ-6", "summary": "Чёрная лодка у переправы", "status": "taken", "town": "Речная Переправа",
     "customer": "управляющий Ван", "goal": "выследить, кто ночами спускает на воду чёрную лодку",
     "place": "излучина Речной Переправы", "deadline": "2 дня",
     "reward": "8 лянов серебра", "reward_silver": 8, "reward_items": [], "value": 8, "danger": 5},
    {"key": "ЗАЛ-7", "summary": "Пилюли для лекарки Мэй Сюэ", "status": "done", "town": "Долина Нефритового Лотоса",
     "customer": "лекарка Мэй Сюэ", "goal": "доставить ей 3 пилюли собирания ци",
     "place": "тракт от Речной Переправы до Долины Нефритового Лотоса", "deadline": "7 дней",
     "reward": "5 лянов серебра", "reward_silver": 5, "reward_items": [], "value": 5, "danger": 1},
    {"key": "ЗАЛ-8", "summary": "Ночной дозор у ворот Железной Горы", "status": "open", "town": "Железная Гора",
     "customer": "старейшина Ло Ган", "goal": "сменить ночной дозор у ворот и не пропустить чужаков с красной меткой",
     "place": "ворота Железной Горы", "deadline": "2 дня",
     "reward": "рубаха железной нити и 5 лянов серебра", "reward_silver": 5,
     "reward_items": [{"name": "рубаха железной нити", "kind": "gear"}], "value": 50, "danger": 2},
    {"key": "ЗАЛ-9", "summary": "Свиток с шестой формой", "status": "open", "town": "Павильон над Рекой Туманов",
     "customer": "учёный Бай Шу",
     "goal": "найти в развалинах башни у реки свиток с шестой формой «Девять порывов ветра»",
     "place": "развалины башни у реки", "deadline": "10 дней",
     "reward": "свиток с шестой формой техники «Девять порывов ветра»", "reward_silver": 0,
     "reward_items": [{"name": "свиток с шестой формой техники «Девять порывов ветра»", "kind": "form"}],
     "value": 40, "danger": 5},
    {"key": "ЗАЛ-10", "summary": "Пилюля для прорыва", "status": "open", "town": "Пик Лазурного Облака",
     "customer": "старейшина Мо Шуй", "goal": "отнести письмо учёному Бай Шу в Павильон и привезти ответ",
     "place": "тропа от Пика Лазурного Облака до Павильона над Рекой Туманов", "deadline": "6 дней",
     "reward": "1 пилюля Лазурного Прорыва", "reward_silver": 0,
     "reward_items": [{"name": "1 пилюля Лазурного Прорыва", "kind": "breakthrough"}], "value": 75, "danger": 2},
    {"key": "ЗАЛ-11", "summary": "Беглец из Секты Кровавой Луны", "status": "open", "town": "Железная Гора",
     "customer": "мастер Ши Ган",
     "goal": "поймать беглого ученика Секты Кровавой Луны живым и привести к старейшине Ло Гану",
     "place": "горная деревня Белый Камень", "deadline": "10 дней",
     "reward": "60 лянов серебра", "reward_silver": 60, "reward_items": [], "value": 60, "danger": 8},
    {"key": "ЗАЛ-12", "summary": "Перо кровавого ворона", "status": "open", "town": "Долина Нефритового Лотоса",
     "customer": "лекарка Мэй Сюэ", "goal": "добыть перо кровавого ворона в Лесу Девяти Лун и принести его целым",
     "place": "Лес Девяти Лун", "deadline": "4 дня",
     "reward": "12 лянов серебра и перо кровавого ворона", "reward_silver": 12,
     "reward_items": [{"name": "перо кровавого ворона", "kind": "ingredient"}], "value": 14, "danger": 5},
    {"key": "ЗАЛ-13", "summary": "Духовный камень из пещеры", "status": "open", "town": "Железная Гора",
     "customer": "мастер Ши Ган",
     "goal": "принести духовный камень из пещеры у водопада: без него кузня не выкует клинок",
     "place": "пещера у водопада в Ущелье Тысячи Ветров", "deadline": "7 дней",
     "reward": "1 духовный камень и 8 лянов серебра", "reward_silver": 8,
     "reward_items": [{"name": "1 духовный камень", "kind": "stone"}], "value": 33, "danger": 4},
    {"key": "ЗАЛ-14", "summary": "Торговый обоз", "status": "open", "town": "Речная Переправа",
     "customer": "управляющий Ван",
     "goal": "проводить торговый обоз до Долины Нефритового Лотоса и не потерять ни одной повозки",
     "place": "тракт от Речной Переправы до Долины Нефритового Лотоса", "deadline": "3 дня",
     "reward": "15 лянов серебра", "reward_silver": 15, "reward_items": [], "value": 15, "danger": 3},
    {"key": "ЗАЛ-15", "summary": "Сундук с лекарствами", "status": "taken", "town": "Долина Нефритового Лотоса",
     "customer": "лекарка Фан Жоу", "goal": "довезти сундук с лекарствами до деревни Каменный Ручей",
     "place": "горная тропа к деревне Каменный Ручей", "deadline": "3 дня",
     "reward": "18 лянов серебра", "reward_silver": 18, "reward_items": [], "value": 18, "danger": 3},
]


class RewardItem(BaseModel):
    """Предмет в награде: name — как он назван в заявке, kind — для чего он герою."""
    name: str
    kind: str


class Issue(BaseModel):
    """Заявка в ответе: поля трекера, от которых зависит карточка задания в игре."""
    key: str
    summary: str
    status: str
    town: str
    customer: str
    goal: str
    place: str
    deadline: str
    reward: str
    reward_silver: int
    reward_items: list[RewardItem]
    value: int
    danger: int
    holder: str = ""  # герой, который взял заявку; пусто — заявка на доске


class FindResult(BaseModel):
    """Ответ инструмента: очередь, число подходящих заявок и сами заявки (не больше лимита)."""
    queue: str
    total: int
    issues: list[Issue]


def canonical_key(key: str) -> str:
    """ЗАЛ-5: латинская запись ZAL, строчные буквы и пробелы по краям не мешают."""
    return key.strip().upper().replace("ZAL", QUEUE)


def norm(text: str) -> str:
    return text.lower().replace("ё", "е").strip()


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def open_board(path: Path) -> sqlite3.Connection:
    """База заявок мира: создаётся при первом открытии и наполняется заявками из кода. Соединение открыто в
    автокоммите, транзакции явные (BEGIN IMMEDIATE): запись блокирует базу, и две игры не перепишут статус друг друга."""
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10, isolation_level=None)
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute("CREATE TABLE IF NOT EXISTS issues (key TEXT PRIMARY KEY, status TEXT NOT NULL, "
                   "holder TEXT NOT NULL, payload TEXT NOT NULL, updated_at TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, "
                   "key TEXT NOT NULL, action TEXT NOT NULL, holder TEXT NOT NULL)")
        for issue in ISSUES:
            payload = {k: v for k, v in issue.items() if k not in ("key", "status")}
            holder = "" if issue["status"] == "open" else "другой герой"
            db.execute("INSERT OR IGNORE INTO issues VALUES (?, ?, ?, ?, ?)",
                       (issue["key"], issue["status"], holder, json.dumps(payload, ensure_ascii=False), now()))
        db.execute("COMMIT")
    except Exception:
        db.execute("ROLLBACK")
        db.close()
        raise
    return db


def load_issues(db: sqlite3.Connection) -> list[dict]:
    rows = db.execute("SELECT key, status, holder, payload FROM issues").fetchall()
    items = [dict(json.loads(payload), key=key, status=status, holder=holder) for key, status, holder, payload in rows]
    return sorted(items, key=lambda i: int(i["key"].split("-")[1]))


def search_issues(town: str = "", status: str = "open", max_danger: int = 0, key: str = "", limit: int = 5) -> FindResult:
    """Поиск заявок в базе мира. Ошибки — ValueError с текстом, который увидит модель."""
    db = open_board(db_path)
    try:
        issues = load_issues(db)
    finally:
        db.close()
    if key.strip():
        found = [i for i in issues if i["key"] == canonical_key(key)]
        if not found:
            raise ValueError(f"нет заявки {canonical_key(key)}. Ключи: {', '.join(i['key'] for i in issues)}.")
        return FindResult(queue=QUEUE, total=1, issues=[Issue(**found[0])])
    if status not in (*STATUSES, "any"):
        raise ValueError(f"статус — open, taken, done или any, а не «{status}».")
    if not 0 <= max_danger <= MAX_DANGER:
        raise ValueError(f"опасность — от 0 до {MAX_DANGER}, где 0 — без ограничения.")
    items = issues
    if town.strip():
        items = [i for i in items if norm(town) in norm(i["town"])]
        if not items:
            towns = sorted({i["town"] for i in issues})
            raise ValueError(f"нет очереди «{town}». Есть: {', '.join(towns)}.")
    if status != "any":
        items = [i for i in items if i["status"] == status]
    if max_danger:
        items = [i for i in items if i["danger"] <= max_danger]
    return FindResult(queue=QUEUE, total=len(items),
                      issues=[Issue(**i) for i in items[:max(1, min(limit, MAX_LIMIT))]])


def set_status(key: str, to: str, holder: str) -> Issue:
    """Смена статуса заявки: open → taken (взять), taken → done (сдать), taken → open (вернуть на доску).
    Атомарно: если две игры берут одну заявку, выигрывает одна, у второй — отказ."""
    key, holder = canonical_key(key), holder.strip()
    if to not in ("taken", "open", "done"):
        raise ValueError(f"статус можно поставить: taken, open или done, а не «{to}»")
    if not holder:
        raise ValueError("нужен герой, от имени которого меняется статус")
    db = open_board(db_path)
    try:
        db.execute("BEGIN IMMEDIATE")
        try:
            row = db.execute("SELECT status, holder, payload FROM issues WHERE key = ?", (key,)).fetchone()
            if row is None:
                raise ValueError(f"нет заявки {key}")
            status, current, payload = row
            if to == "taken":
                if status != "open":
                    raise ValueError(f"заявка {key} не открыта: статус «{STATUS_TITLES[status]}»"
                                     + (f", её взял {current}" if current else ""))
                holder_after = holder
            elif status != "taken" or current != holder:
                raise ValueError(f"заявку {key} меняет только тот, кто её взял" if status == "taken"
                                 else f"заявка {key} не взята")
            else:
                holder_after = holder if to == "done" else ""
            db.execute("UPDATE issues SET status = ?, holder = ?, updated_at = ? WHERE key = ?",
                       (to, holder_after, now(), key))
            db.execute("INSERT INTO events (at, key, action, holder) VALUES (?, ?, ?, ?)", (now(), key, to, holder))
            db.execute("COMMIT")
        except Exception:
            db.execute("ROLLBACK")
            raise
    finally:
        db.close()
    return Issue(**dict(json.loads(payload), key=key, status=to, holder=holder_after))


mcp = FastMCP(SERVER_NAME)


@mcp.tool()
def find_missions(
    town: Annotated[str, Field(description="Город заказчика: можно часть названия, например «Речная» или "
                                           "«Железная». Пусто — все города.")] = "",
    status: Annotated[Literal["open", "taken", "done", "any"],
                      Field(description="Статус заявки: open — открыта, taken — уже взята, done — сдана, "
                                        "any — любой. По умолчанию open.")] = "open",
    max_danger: Annotated[int, Field(ge=0, le=MAX_DANGER,
                                     description="Не опаснее этого уровня, от 1 до 10. 0 — без ограничения.")] = 0,
    key: Annotated[str, Field(description="Ключ одной заявки, например ЗАЛ-2. Если задан, остальные фильтры "
                                          "не учитываются.")] = "",
    limit: Annotated[int, Field(ge=1, le=MAX_LIMIT, description="Сколько заявок вернуть, от 1 до 20.")] = 5,
) -> FindResult:
    """Заявки Зала заданий Секты Лазурного Облака: заказчик, цель, место, срок, награда и опасность каждой,
    а также кто её взял. Вызывай, когда игрок спрашивает о заказах, заданиях или работе в городе. Заявки называй
    только из ответа, а их условия (заказчика, срок, награду, опасность) — как в ответе; историю вокруг них веди сам.
    Взять заявку игрок может командой /mission new <ключ>, а предложить задания — командой /mission offer:
    это делает игра, а не Мастер."""
    return search_issues(town, status, max_danger, key, limit)


@mcp.tool()
def set_mission_status(
    key: Annotated[str, Field(description="Ключ заявки, например ЗАЛ-5.")],
    to: Annotated[Literal["taken", "open", "done"],
                  Field(description="Новый статус: taken — взять заявку, open — вернуть её на доску, done — сдать.")],
    holder: Annotated[str, Field(description="Имя героя, от имени которого меняется статус.")],
) -> Issue:
    """Меняет статус заявки на доске мира: взять (taken), вернуть на доску (open) или сдать (done). Вызывает только
    приложение игры: Мастер статусы не меняет. Взять можно только открытую заявку, вернуть или сдать — только тот,
    кто её взял. Если два героя берут одну заявку одновременно, выигрывает один, второй получает отказ."""
    return set_status(key, to, holder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MCP-сервер «Зал заданий»: заявки мира, общие для всех героев.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="база заявок мира (SQLite)")
    db_path = parser.parse_args().db
    mcp.run()
