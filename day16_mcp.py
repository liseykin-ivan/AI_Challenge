"""День 16. Подключение MCP: Мастер уся-РПГ получает инструменты внешнего MCP-сервера.

Агент — тот же `Agent` из Дня 6: цикл «запрос к модели → вызов инструментов → результат обратно в модель».
Что нового:

    MCPConnection   — клиент MCP (официальный Python SDK `mcp`): запускает MCP-сервер отдельным процессом,
                      говорит с ним по stdio (JSON-RPC), делает initialize, получает список инструментов
                      (tools/list) и вызывает их (tools/call). SDK асинхронный, а агент Дня 6 — синхронный,
                      поэтому соединение живёт в своём потоке со своим циклом asyncio;
    mcp_tools()     — переводит каждый инструмент MCP в `Tool` Дня 6: имя, описание и JSON Schema аргументов
                      берутся из ответа сервера, а функция — «прокси», которая отправляет вызов на сервер;
    MCPAgent        — `Agent` Дня 6 без изменений цикла: только помнит, какой инструмент чей (локальный или MCP),
                      и сохраняет тела запросов к модели, чтобы их можно было распечатать.

MCP-сервер — готовый `mcp-server-sqlite` (референсный сервер из modelcontextprotocol/servers, его код мы не писали):
read_query, write_query, create_table, list_tables, describe_table, append_insight. Мы даём ему только файл базы —
«летопись Земель Девяти Рек» (`memory/day16/world.db`): школы, люди, лавки и цены, звери, места, техники.
Мастеру по умолчанию передаются только инструменты чтения: летопись — правда мира, переписывать её он не должен.

Локальные инструменты — инструменты Дня 6, переделанные под мир уся:
    convert_money   — вместо convert_currency: медяки, ляны серебра и золота, духовные камни;
    shichen_now     — вместо get_current_time: текущий час по старому счёту (двенадцать двухчасий, ке, стражи);
    calculator      — из Дня 6 как есть;
    roll_dice       — кости Мастера из Дня 11.

    python day16_mcp.py                              # игра в консоли: Мастер с локальными и MCP-инструментами
    python day16_mcp.py --demo --only connect        # соединение, список инструментов, вызовы без модели
    python day16_mcp.py --demo                       # соединение + три сценария с моделью, отчёт в results/
    python day16_mcp.py --local convert_money --mcp read_query   # смешанный набор: один локальный и один MCP
    python day16_mcp.py --server "<команда MCP-сервера>"         # любой другой stdio MCP-сервер

Команды игры: /tools — инструменты и откуда они, /body — тело последнего запроса к модели, /reset, /exit.
"""
import argparse
import asyncio
import copy
import json
import re
import shlex
import sqlite3
import sys
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from config import ConfigError, load_settings
from day6_agent import Agent, AgentReply, Tool, calculator, short
from day7_memory import MEMORY_DIR, ROOT
from day11_memory_layers import GAME_TOOLS, WORLD, stamp_now
from llm_client import LLMClient, LLMError

RESULTS_DIR = ROOT / "results"
DAY_DIR = MEMORY_DIR / "day16"
WORLD_DB = DAY_DIR / "world.db"
SERVER_LOG = DAY_DIR / "server.log"
MCP_PREFIX = "mcp__{server}__"  # так MCP-инструменты называют и другие клиенты: mcp__<сервер>__<инструмент>
READ_ONLY = ("read_query", "list_tables", "describe_table")

# ---------------------------------------------------------------- локальные инструменты Дня 6 в мире уся

# Сколько медяков (вэнь) в одной единице. Условные значения мира игры.
MONEY_WEN = {"wen": 1, "silver": 1000, "gold": 10_000, "stone": 25_000}
MONEY_NAMES = {"wen": "медяк (вэнь)", "silver": "лян серебра", "gold": "лян золота", "stone": "духовный камень"}
MONEY_STEMS = (("мед", "wen"), ("вэн", "wen"), ("монет", "wen"), ("сереб", "silver"), ("зол", "gold"),
               ("дух", "stone"), ("камен", "stone"), ("камн", "stone"), ("лян", "silver"))


def money_unit(text: str) -> str | None:
    """Код единицы по коду или по-русски: «лян серебра», «духовных камней», «медяки»…"""
    value = (text or "").strip().lower()
    if value in MONEY_WEN:
        return value
    for stem, code in MONEY_STEMS:  # «лян» без уточнения — серебро, поэтому он последний
        if stem in value:
            return code
    return None


def convert_money(amount: float, from_unit: str, to_unit: str) -> dict:
    src, dst = money_unit(from_unit), money_unit(to_unit)
    missing = [u for u, code in ((from_unit, src), (to_unit, dst)) if code is None]
    if missing:
        return {"error": f"неизвестная единица: {', '.join(map(str, missing))}. "
                         f"Доступны: {', '.join(f'{k} — {v}' for k, v in MONEY_NAMES.items())}."}
    try:
        amount = float(amount)
    except (TypeError, ValueError):
        return {"error": f"сумма должна быть числом, а не {amount!r}"}
    rate = MONEY_WEN[src] / MONEY_WEN[dst]
    result = amount * rate
    return {"amount": amount, "from": MONEY_NAMES[src], "to": MONEY_NAMES[dst], "rate": round(rate, 6),
            "result": int(result) if result == int(result) else round(result, 3)}


# Двенадцать двухчасий; час Крысы начинается в 23:00. В каждом двухчасии 8 ке по 15 минут.
SHICHEN = ("Крысы", "Быка", "Тигра", "Кролика", "Дракона", "Змеи", "Лошади", "Козы", "Обезьяны", "Петуха",
           "Собаки", "Свиньи")
NIGHT_WATCH = {"Собаки": 1, "Свиньи": 2, "Крысы": 3, "Быка": 4, "Тигра": 5}  # пять ночных страж


def shichen_now(timezone: str = "Asia/Shanghai") -> dict:
    try:
        now = datetime.now(ZoneInfo(timezone))
    except (ZoneInfoNotFoundError, ValueError):
        return {"error": f"неизвестный часовой пояс «{timezone}». Нужно имя IANA, например Asia/Shanghai."}
    index = (now.hour + 1) // 2 % 12
    start = (index * 2 - 1) % 24
    minutes = (now.hour - start) % 24 * 60 + now.minute
    name = SHICHEN[index]
    result = {"timezone": timezone, "datetime": now.strftime("%Y-%m-%d %H:%M"), "shichen": f"час {name}",
              "range": f"{start:02d}:00–{(start + 2) % 24:02d}:00", "ke": minutes // 15 + 1}
    if name in NIGHT_WATCH:
        result["night_watch"] = f"{NIGHT_WATCH[name]}-я стража"
    return result


LOCAL_TOOLS = [
    Tool("convert_money",
         "Переводит деньги мира из одной единицы в другую по курсу мира: 1 лян серебра = 1000 медяков, "
         "1 лян золота = 10 лянов серебра, 1 духовный камень = 25 лянов серебра.",
         {"type": "object",
          "properties": {"amount": {"type": "number", "description": "Сумма в исходной единице"},
                         "from_unit": {"type": "string", "enum": list(MONEY_WEN),
                                       "description": "wen — медяк, silver — лян серебра, gold — лян золота, "
                                                      "stone — духовный камень"},
                         "to_unit": {"type": "string", "enum": list(MONEY_WEN), "description": "Целевая единица"}},
          "required": ["amount", "from_unit", "to_unit"]},
         convert_money),
    Tool("shichen_now",
         "Текущее время по старому счёту: двухчасие (час Крысы, Быка, …), ке (четверть часа) и ночная стража. "
         "Используй, когда в игре важно, который сейчас час.",
         {"type": "object",
          "properties": {"timezone": {"type": "string", "description": "Часовой пояс IANA, по умолчанию Asia/Shanghai"}},
          "required": []},
         shichen_now),
    Tool("calculator",
         "Вычисляет арифметическое выражение: числа, скобки, + - * / // % ** (степень).",
         {"type": "object",
          "properties": {"expression": {"type": "string", "description": "Выражение, например 3 * 25 - 60"}},
          "required": ["expression"]},
         calculator),
    *GAME_TOOLS,  # roll_dice из Дня 11
]

# ---------------------------------------------------------------- летопись мира: база для MCP-сервера sqlite

WORLD_TABLES = {
    "sects": ("школы и секты", "id INTEGER PRIMARY KEY, name TEXT, kind TEXT, specialty TEXT, seat TEXT, head TEXT", [
        (1, "Секта Лазурного Облака", "праведная", "мечи и техники ветра", "Пик Лазурного Облака", "глава Юнь Хэ"),
        (2, "Долина Нефритового Лотоса", "праведная", "целители и алхимики", "Долина Нефритового Лотоса",
         "матушка Цин Лянь"),
        (3, "Крепость Железной Горы", "праведная", "закалка тела, кулачный бой", "Железная Гора", "мастер Ши Ган"),
        (4, "Павильон Тысячи Свитков", "праведная", "учёные и стратеги", "Павильон над Рекой Туманов",
         "хранитель Вэнь Ци"),
        (5, "Секта Кровавой Луны", "демоническая", "яды и кровавые техники, грабят караваны, носят красное",
         "Ущелье Красного Полумесяца", "владыка Сюэ Е"),
    ]),
    "npcs": ("люди мира", "id INTEGER PRIMARY KEY, name TEXT, sect TEXT, role TEXT, location TEXT, circle TEXT, note TEXT", [
        (1, "Ло Ган", "Крепость Железной Горы", "старейшина", "Железная Гора", "Основание",
         "суров, называет себя «этот старик»"),
        (2, "Бай Шу", "Павильон Тысячи Свитков", "учёный", "Павильон над Рекой Туманов", "Очищение ци",
         "говорит витиевато, цитирует трактаты"),
        (3, "Хун Лин", "—", "мечница, бывшая разбойница", "постоялый двор «Хромой журавль»", "Очищение ци",
         "дерзкая, зовёт всех «братишка»"),
        (4, "управляющий Ван", "—", "управляющий торгового дома Ван", "город Линьцзян", "—",
         "заказчик задания «Пропавший караван»"),
        (5, "лекарка Мэй Сюэ", "Долина Нефритового Лотоса", "лекарка и хозяйка лавки «Нефритовый лотос»",
         "Долина Нефритового Лотоса", "Очищение ци", "продаёт пилюли, в долг не даёт"),
        (6, "Красный Шрам", "Секта Кровавой Луны", "атаман разбойников", "Ущелье Красного Полумесяца", "Основание",
         "носит метку красного полумесяца"),
    ]),
    "items": ("лавки, товары и цены", "id INTEGER PRIMARY KEY, name TEXT, kind TEXT, effect TEXT, price REAL, unit TEXT, shop TEXT", [
        (1, "Пилюля собирания ци", "пилюля", "ускоряет накопление ци при медитации", 8, "лян серебра",
         "лавка «Нефритовый лотос»"),
        (2, "Пилюля Лазурного Прорыва", "пилюля", "помогает прорыву на третью ступень Очищения ци", 3,
         "духовный камень", "лавка «Нефритовый лотос»"),
        (3, "Порошок от змеиного яда", "снадобье", "снимает яд змей и многоножек", 600, "медяк",
         "лавка «Нефритовый лотос»"),
        (4, "Талисман ветряного шага", "талисман", "на одно ке удваивает скорость шага", 2, "лян золота",
         "книжная лавка Павильона Тысячи Свитков"),
        (5, "Рубаха железной нити", "доспех", "держит удар когтя и ножа", 45, "лян серебра", "кузня Железной Горы"),
        (6, "Киноварная пыль", "снадобье", "отпугивает змей и туманных тварей", 1200, "медяк",
         "лавка «Нефритовый лотос»"),
        (7, "Кровавый женьшень", "трава", "быстро восполняет ци, но горячит кровь", 1, "духовный камень",
         "чёрный рынок Линьцзяна"),
    ]),
    "beasts": ("звери и твари", "id INTEGER PRIMARY KEY, name TEXT, place TEXT, circle TEXT, danger INTEGER, weakness TEXT, loot TEXT", [
        (1, "Каменная многоножка", "Ущелье Чёрного Ветра", "Закалка тела", 2, "мягкое брюхо", "хитиновые пластины"),
        (2, "Чёрный ветряной волк", "Ущелье Чёрного Ветра", "Очищение ци", 4, "огонь и громкий звук",
         "клык ветряного волка"),
        (3, "Туманный питон", "Ущелье Чёрного Ветра", "Основание", 7, "боится киновари, уязвим в глаза",
         "желчь питона"),
        (4, "Нефритовая лиса", "Лес Девяти Лун", "Очищение ци", 3, "холодное железо", "нефритовый хвост"),
        (5, "Кровавый ворон", "Ущелье Красного Полумесяца", "Очищение ци", 5, "солнечный свет",
         "перо кровавого ворона"),
    ]),
    "places": ("места", "id INTEGER PRIMARY KEY, name TEXT, region TEXT, description TEXT, danger INTEGER", [
        (1, "Ущелье Чёрного Ветра", "к северу от Линьцзяна", "узкий проход, ветер воет, туман по утрам", 6),
        (2, "Храм Серого Журавля", "Ущелье Чёрного Ветра", "заброшенный храм, укрытие разбойников", 5),
        (3, "Лес Девяти Лун", "к западу от Долины Нефритового Лотоса", "бамбуковый лес, тропы меняются ночью", 4),
        (4, "Ущелье Красного Полумесяца", "восточные горы", "логово Секты Кровавой Луны", 9),
        (5, "Линьцзян", "среднее течение Девяти Рек", "торговый город, пристань, чёрный рынок", 1),
    ]),
    "techniques": ("техники школ", "id INTEGER PRIMARY KEY, name TEXT, sect TEXT, circle TEXT, forms INTEGER, effect TEXT", [
        (1, "Меч Лазурного Ветра", "Секта Лазурного Облака", "Очищение ци", 9, "быстрые режущие удары, ветер в клинке"),
        (2, "Кулак Железной Горы", "Крепость Железной Горы", "Закалка тела", 6, "удар, ломающий камень"),
        (3, "Дыхание Нефритового Лотоса", "Долина Нефритового Лотоса", "Очищение ци", 4, "лечит раны ци"),
        (4, "Ладонь Кровавой Луны", "Секта Кровавой Луны", "Основание", 7, "отравляет ци противника"),
    ]),
}


def build_world_db(path: Path) -> dict[str, int]:
    """Пересоздаёт летопись с нуля: каждый прогон видит один и тот же мир. Возвращает число строк по таблицам."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    counts = {}
    with sqlite3.connect(path) as db:
        for table, (_, columns, rows) in WORLD_TABLES.items():
            db.execute(f"CREATE TABLE {table} ({columns})")
            marks = ", ".join("?" * len(rows[0]))
            db.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
            counts[table] = len(rows)
    return counts


# ---------------------------------------------------------------- клиент MCP


class MCPError(Exception):
    """Сбой MCP-соединения; текст сразу понятен пользователю."""


def error_text(e: BaseException) -> str:
    """anyio заворачивает ошибки в ExceptionGroup — достаём настоящую причину."""
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    return f"{type(e).__name__}: {e}"


class MCPConnection:
    """Соединение с одним MCP-сервером по stdio. SDK асинхронный, а агент Дня 6 синхронный: соединение живёт
    в отдельном потоке со своим циклом asyncio, а `call()` ждёт ответ из любого потока."""

    def __init__(self, name: str, command: str, args: list[str], log_path: Path, timeout: float = 30.0):
        self.name = name
        self.params = StdioServerParameters(command=command, args=args)
        self.log_path = log_path
        self.timeout = timeout
        self.server_info: dict = {}
        self.tools: list = []  # mcp.types.Tool: name, description, inputSchema
        self.calls = 0
        self._session: ClientSession | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop: asyncio.Event | None = None
        self._runner = None
        self._log = None

    def command_line(self) -> str:
        return " ".join([self.params.command, *self.params.args])

    # --- жизненный цикл

    def connect(self) -> "MCPConnection":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("a", encoding="utf-8")  # stderr сервера — в файл, а не в консоль игры
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name=f"mcp-{self.name}", daemon=True)
        self._thread.start()
        try:
            asyncio.run_coroutine_threadsafe(self._open(), self._loop).result(self.timeout)
        except Exception as e:
            self.close()
            raise MCPError(f"не удалось подключиться к MCP-серверу «{self.name}» ({self.command_line()}): "
                           f"{error_text(e)}. Подробности — в {self.log_path}.") from e
        return self

    async def _open(self) -> None:
        ready = asyncio.get_running_loop().create_future()
        self._stop = asyncio.Event()
        self._runner = asyncio.ensure_future(self._serve(ready))
        await ready

    async def _serve(self, ready: asyncio.Future) -> None:
        """Контексты SDK входят и выходят в одной задаче: этого требуют области отмены anyio."""
        try:
            async with stdio_client(self.params, errlog=self._log) as (read, write):
                async with ClientSession(read, write) as session:
                    init = await session.initialize()  # рукопожатие: версии протокола и возможности сторон
                    listed = await session.list_tools()  # tools/list
                    self._session = session
                    self.server_info = {"name": init.serverInfo.name, "version": init.serverInfo.version,
                                        "protocol": init.protocolVersion}
                    self.tools = list(listed.tools)
                    ready.set_result(None)
                    await self._stop.wait()
        except Exception as e:
            if not ready.done():
                ready.set_exception(e)
        finally:
            self._session = None

    def close(self) -> None:
        if self._loop and self._loop.is_running():
            if self._stop is not None:
                self._loop.call_soon_threadsafe(self._stop.set)
            if self._runner is not None:
                try:
                    asyncio.run_coroutine_threadsafe(asyncio.wait_for(asyncio.shield(self._runner), 10),
                                                     self._loop).result(15)
                except Exception:
                    pass  # сервер мог уже умереть: закрываем, что осталось
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(5)
        if self._loop and not self._loop.is_running():
            self._loop.close()
        if self._log:
            self._log.close()
        self._loop = self._thread = self._log = None

    def __enter__(self) -> "MCPConnection":
        return self.connect()

    def __exit__(self, *exc) -> None:
        self.close()

    # --- вызовы

    def call(self, name: str, arguments: dict) -> dict:
        """tools/call. Возвращает {"is_error", "text", "structured"}; сбой соединения — MCPError."""
        if self._session is None or self._loop is None:
            raise MCPError(f"нет соединения с MCP-сервером «{self.name}»")
        self.calls += 1
        coro = self._session.call_tool(name, arguments, read_timeout_seconds=timedelta(seconds=self.timeout))
        try:
            result = asyncio.run_coroutine_threadsafe(coro, self._loop).result(self.timeout + 5)
        except Exception as e:
            raise MCPError(f"вызов {name} на MCP-сервере «{self.name}» не прошёл: {error_text(e)}") from e
        parts = []
        for item in result.content:
            parts.append(item.text if getattr(item, "type", "") == "text" else f"[{item.type}]")
        return {"is_error": bool(result.isError), "text": "\n".join(parts), "structured": result.structuredContent}


def mcp_tool_func(conn: MCPConnection, name: str):
    """Функция-прокси для `Tool` Дня 6: агент вызывает её как обычную функцию, а она отправляет вызов на сервер."""

    def call(**arguments) -> dict:
        try:
            out = conn.call(name, arguments)
        except MCPError as e:
            return {"error": str(e)}
        text = out["text"]
        # Сервер sqlite сообщает об ошибке SQL текстом «Error: …» без флага isError — признаём и так.
        if out["is_error"] or text.startswith("Error:"):
            return {"error": text}
        result = {"result": text}
        if out["structured"] is not None:
            result["structured"] = out["structured"]
        return result

    return call


def mcp_tools(conn: MCPConnection, only: list[str] | None, prefix: bool = True) -> list[Tool]:
    """Список инструментов сервера → `Tool` Дня 6. Схема аргументов — inputSchema из tools/list как есть."""
    available = {t.name: t for t in conn.tools}
    names = list(available) if only is None else only
    unknown = [n for n in names if n not in available]
    if unknown:
        raise MCPError(f"у MCP-сервера «{conn.name}» нет инструментов {', '.join(unknown)}. "
                       f"Есть: {', '.join(available)}.")
    tools = []
    for name in names:
        t = available[name]
        schema = dict(t.inputSchema or {"type": "object", "properties": {}})
        schema.setdefault("properties", {})
        exposed = (MCP_PREFIX.format(server=conn.name) if prefix else "") + name
        tools.append(Tool(exposed, (t.description or name).strip(), schema, mcp_tool_func(conn, name)))
    return tools


# ---------------------------------------------------------------- агент


MASTER_PROMPT = (
    "Ты — Мастер текстовой ролевой игры в жанре уся. Игрок управляет героем, ты — миром, людьми и случаем. "
    "Пиши по-русски, живо и в духе уся, во втором лице («ты видишь…»), до 150 слов; на вопросы вне игры — коротко.\n"
    "Правда мира — летопись: база SQLite на MCP-сервере (школы, люди, лавки и цены, звери, места, техники). "
    "Названия, цены, слабости зверей, людей и места бери только из летописи, не выдумывай. Если не знаешь таблиц — "
    "посмотри список таблиц или выполни SELECT name, sql FROM sqlite_master. Если запрос вернул пустой список, "
    "не делай вывод сразу: попробуй другой запрос (часть названия, другое поле, SELECT * по таблице). Только когда "
    "и это пусто, говори, что в летописи этого нет.\n"
    "Деньги переводи только через convert_money, вычисления делай через calculator, исход рискованных действий "
    "решай броском roll_dice, а не по своей воле. Используй только те инструменты, что тебе даны." + WORLD)


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    prompt: str
    local: tuple[str, ...]  # какие локальные инструменты дать модели
    mcp: tuple[str, ...]  # какие инструменты MCP-сервера дать модели (имена на сервере)
    expected: tuple[str, ...]  # какие инструменты (имена на сервере / локальные) должны быть вызваны
    answer_has: tuple[tuple[str, ...], ...] = ()  # в ответе: из каждой группы — хотя бы одно слово (без регистра)
    only_mcp: bool = False  # задача решается только инструментами, которых мы не писали
    print_body: bool = False


SCENARIOS = [
    Scenario("mcp", "только MCP — инструмент, который мы не писали",
             "Мастер, загляни в летопись: какие твари водятся в Ущелье Чёрного Ветра? Какая из них самая опасная "
             "и чего она боится?",
             (), READ_ONLY, ("read_query",), (("питон",), ("киновар",)), only_mcp=True),
    Scenario("mixed", "смешанный набор: один локальный + один MCP",
             "У Лу Чэня в кошеле 60 лянов серебра. Хватит ли ему на Пилюлю Лазурного Прорыва из лавки "
             "«Нефритовый лотос»? Сколько стоит пилюля в лянах серебра и сколько не хватит или останется?",
             ("convert_money",), ("read_query",), ("read_query", "convert_money"),
             (("75", "семьдесят пять"), ("15", "пятнадцат")),  # первый прогон: «не хватает пятнадцати лянов»
             print_body=True),
    Scenario("game", "игровой ход: летопись + кости",
             "Я, Лу Чэнь, вхожу в Ущелье Чёрного Ветра. Из тумана выходит чёрный волк. Что о нём знает летопись? "
             "Зажигаю факел, бью в него огнём и мечом. Брось кости.",
             tuple(t.name for t in LOCAL_TOOLS), READ_ONLY, ("read_query", "roll_dice"), (("волк",), ("огон",))),
    Scenario("unknown", "вопрос без ответа в летописи",
             "Мастер, в летописи есть меч «Тихий тростник»? Из какой он кузни Железной Горы и сколько стоит в лянах серебра?",
             (), READ_ONLY, ("read_query",), (("в летописи нет", "нет в летописи", "в ней нет", "нет в ней",
                                                  "не найд", "не нашл", "не значится", "не упомина", "не знаю",
                                                  "нечего назвать", "пустот"),)),
]


class MCPAgent(Agent):
    """Агент Дня 6. Цикл не меняется: MCP-инструменты для него — такие же `Tool`, как локальные.
    Добавлено только то, что нужно для проверки: чей инструмент и какие тела запросов ушли в модель."""

    def __init__(self, client: LLMClient, local: list[Tool], remote: list[Tool], server: str, **kwargs):
        super().__init__(client, [*local, *remote], **kwargs)
        self.sources = {t.name: "local" for t in local} | {t.name: f"mcp:{server}" for t in remote}
        self.server_names = {t.name: t.name.removeprefix(MCP_PREFIX.format(server=server)) for t in remote}
        self.bodies: list[dict] = []

    def _call_model(self, schemas: list[dict]):
        # то же тело, что LLMClient.chat собирает для POST /chat/completions (ключ уходит заголовком, не в теле)
        self.bodies.append({"model": self.client.model, "messages": copy.deepcopy(self.history),
                            "tools": copy.deepcopy(schemas)})
        return super()._call_model(schemas)

    def base_name(self, name: str) -> str:
        """Имя инструмента без префикса MCP: так его знает сервер."""
        return self.server_names.get(name, name)


# ---------------------------------------------------------------- проверки


def short_name(name: str) -> str:
    """mcp__sqlite__read_query → read_query: так инструмент знает сам сервер."""
    return name.split("__")[-1] if name.startswith("mcp__") else name


def norm(text: str) -> str:
    """Для сравнения с летописью: без регистра, «ё» как «е», без кавычек, звёздочек и знаков препинания."""
    return re.sub(r"[\s«»\"'*.,!?;:—–()\[\]{}]+", " ", text.lower().replace("ё", "е")).strip()


NUMBER_RE = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?")
BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def numbers_in(text: str) -> set[float]:
    return {float(m.replace(",", ".")) for m in NUMBER_RE.findall(text)}


def name_in(name: str, data_words: set[str]) -> bool:
    """Каждое слово имени есть в данных с точностью до окончания: «каменную многоножку» → «каменная многоножка».
    Короткие слова (и, в, на) — только точным совпадением, иначе любое «и» найдёт что угодно."""
    for word in norm(name).split():
        stem = word if len(word) <= 3 else word[:max(4, len(word) - 2)]
        if not any(d == word or (len(word) > 3 and d.startswith(stem)) for d in data_words):
            return False
    return True


def audit_facts(text: str, names_data: str, numbers_data: str) -> tuple[list[str], list[str]]:
    """Имена в жирном и числа ответа должны быть в данных: в промпте, летописи (результатах инструментов)
    и аргументах не-читающих вызовов (деньги, кости). Число можно получить из двух данных арифметикой
    (75 − 60 = 15). Ограничение: проверяются имена в жирном и числа, а не каждое слово. Возвращает
    (чужие имена, чужие числа). Жирные фрагменты с числами (например, «3 духовных камня») не сверяются
    как имена: их числа проверяются отдельно."""
    data_words = set(norm(names_data).split())
    names = [n for n in BOLD_RE.findall(text) if not NUMBER_RE.search(n) and not name_in(n, data_words)]
    known = numbers_in(numbers_data)
    pool = set(known)
    for a in known:
        for b in known:
            pool |= {a + b, a - b, a * b} | ({a / b} if b else set())
    numbers = [m for m in NUMBER_RE.findall(text) if float(m.replace(",", ".")) not in pool]
    return names, numbers


def check(s: Scenario, text: str, calls: list[dict]) -> list[tuple[str, bool, str]]:
    """calls — вызовы инструментов: name, arguments, result, source (как в отчёте). Работает и с сохранённым
    прогоном, без модели: см. --recheck."""
    used = [short_name(c["name"]) for c in calls]
    checks = []
    missing = [t for t in s.expected if t not in used]
    checks.append(("вызваны нужные инструменты", not missing,
                   f"вызваны: {' → '.join(used) or '—'}" + (f"; не вызваны: {', '.join(missing)}" if missing else "")))
    kinds = {c["source"].split(":")[0] for c in calls}
    if s.only_mcp:
        checks.append(("решено инструментом MCP", kinds == {"mcp"},
                       f"вызовы по источникам: {', '.join(sorted(kinds)) or '—'}"))
    elif s.local and s.mcp:
        checks.append(("нужны оба вида", kinds >= {"local", "mcp"},
                       f"вызваны: {', '.join(sorted(kinds)) or '—'}"))
    errors = [c for c in calls if "error" in c["result"]]
    if errors:
        checks.append(("ошибки инструментов", True,
                       f"{len(errors)} — модель получила их как результат и продолжила"))

    empties = [i for i, c in enumerate(calls) if c["result"].get("result") == "[]"]
    if empties:
        retried = any(short_name(c["name"]) == "read_query" for c in calls[empties[0] + 1:])
        checks.append(("пустой ответ → повторный запрос", retried,
                       f"пустых ответов: {len(empties)}" + ("" if retried else "; повторного запроса не было")))
    elif s.id == "unknown":
        checks.append(("пустой ответ → повторный запрос", True,
                       "пустых ответов не было — правило не проверено"))

    low = text.lower().replace("\u00a0", " ")
    for group in s.answer_has:
        ok = any(word in low for word in group)
        checks.append((f"в ответе «{' / '.join(group)}»", ok, "есть" if ok else "нет"))

    results = [json.dumps(c["result"], ensure_ascii=False) for c in calls]
    names_data = "\n".join([s.prompt, MASTER_PROMPT, *results])
    numbers_data = "\n".join([s.prompt, *results,
                              *(json.dumps(c["arguments"], ensure_ascii=False) for c in calls
                                if short_name(c["name"]) not in READ_ONLY)])
    names, numbers = audit_facts(text, names_data, numbers_data)
    checks.append(("имена в жирном есть в летописи", not names,
                   "все есть" if not names else "нет в данных: " + ", ".join(names)))
    checks.append(("числа ответа есть в данных", not numbers,
                   "все есть" if not numbers else "нет в данных: " + ", ".join(numbers)))
    return checks


# ---------------------------------------------------------------- интерфейс (CLI)


def make_printer(agent_ref: list):
    """on_event: шаги цикла, у вызова — чей инструмент. agent_ref — список из одного агента (агент создаётся позже)."""

    def on_event(kind: str, data: dict) -> None:
        if kind == "llm":
            usage = data["usage"]
            what = f"просит инструменты: {data['tool_calls']}" if data["tool_calls"] else "финальный ответ"
            print(f"  · шаг {data['step']}: модель → {what} | токены {usage.get('prompt_tokens', '?')}/"
                  f"{usage.get('completion_tokens', '?')} | {data['latency']:.2f} с")
        elif kind == "tool":
            source = agent_ref[0].sources.get(data["name"], "?") if agent_ref else "?"
            icon = "🔌" if source.startswith("mcp:") else "🔧"
            print(f"    {icon} [{source}] {data['name']}({short(data['arguments'])}) → {short(data['result'], 220)}")

    return on_event


def print_tools(local: list[Tool], remote: list[Tool], conn: MCPConnection | None) -> None:
    if conn:
        info = conn.server_info
        print(f"MCP-сервер «{info.get('name', conn.name)}» {info.get('version', '')}, протокол {info.get('protocol', '?')}")
    for t in local:
        print(f"  🔧 local      {t.name}: {t.description}")
    for t in remote:
        print(f"  🔌 mcp:{conn.name if conn else '?'} {t.name}: {t.description}")
    print()


def print_body(body: dict, n: int) -> None:
    print(f"\n----- тело запроса №{n} к модели (POST /chat/completions) -----")
    print(json.dumps(body, ensure_ascii=False, indent=2))
    print("----- конец тела запроса -----\n")


def print_reply(reply: AgentReply, model: str) -> None:
    print(f"\nМастер: {reply.text.strip()}\n")
    print(f"{model} | запросов к модели: {reply.llm_calls} | вызовов инструментов: {len(reply.tool_calls)} | "
          f"токены: {reply.prompt_tokens}/{reply.completion_tokens} | {reply.latency:.2f} с")


def chat(agent: MCPAgent, local: list[Tool], remote: list[Tool], conn: MCPConnection, show_body: bool) -> int:
    print(f"Мастер игры на {agent.client.model}. Инструменты: {len(local)} локальных, {len(remote)} MCP. "
          f"Команды: /tools, /body, /reset, /exit\n")
    while True:
        try:
            text = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text in ("/exit", "/quit"):
            return 0
        if text == "/reset":
            agent.reset()
            print("История очищена.\n")
            continue
        if text == "/tools":
            print_tools(local, remote, conn)
            continue
        if text == "/body":
            if agent.bodies:
                print_body(agent.bodies[-1], len(agent.bodies))
            else:
                print("Запросов к модели ещё не было.\n")
            continue
        sent = len(agent.bodies)
        try:
            reply = agent.run(text)
        except LLMError as e:
            print(f"Ошибка: {e}\n", file=sys.stderr)
            continue
        if show_body:
            for i, body in enumerate(agent.bodies[sent:], sent + 1):
                print_body(body, i)
        print_reply(reply, agent.client.model)
        print()


# ---------------------------------------------------------------- демо


def connect_demo(conn: MCPConnection, db_counts: dict[str, int]) -> dict:
    """Без модели: соединение, список инструментов и несколько прямых вызовов через MCP."""
    print("=== Соединение и список инструментов (без модели)")
    print(f"Команда сервера: {conn.command_line()}")
    print_tools([], mcp_tools(conn, None), conn)
    names = [t.name for t in conn.tools]
    calls = [
        ("list_tables", {}, lambda out: all(t in out["text"] for t in WORLD_TABLES)),
        ("describe_table", {"table_name": "items"}, lambda out: "price" in out["text"] and "unit" in out["text"]),
        ("read_query", {"query": "SELECT name, price, unit FROM items WHERE name LIKE '%Прорыва%'"},
         lambda out: "Пилюля Лазурного Прорыва" in out["text"] and "духовный камень" in out["text"]),
        ("read_query", {"query": "DELETE FROM items"},  # сервер должен сам отказать: read_query — только SELECT
         lambda out: out["text"].startswith("Error:")),
    ]
    checks = [("соединение установлено", bool(conn.server_info), json.dumps(conn.server_info, ensure_ascii=False)),
              ("список инструментов", set(READ_ONLY) <= set(names), ", ".join(names))]
    trace = []
    for name, args, ok_if in calls:
        try:
            out = conn.call(name, args)
            ok = bool(ok_if(out))
        except MCPError as e:
            out, ok = {"is_error": True, "text": str(e), "structured": None}, False
        print(f"  🔌 {name}({short(args)}) → {short(out['text'], 200)}  {'✅' if ok else '❌'}")
        trace.append({"tool": name, "arguments": args, "result": out, "ok": ok})
        checks.append((f"вызов {name}", ok, short(args, 80)))
    with sqlite3.connect(WORLD_DB) as db:  # DELETE не должен был пройти
        left = db.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    checks.append(("летопись не изменилась", left == db_counts["items"], f"товаров: {left} из {db_counts['items']}"))
    for title, ok, note in checks:
        print(f"Проверка: {'✅' if ok else '❌'} {title} — {note}")
    print()
    return {"server": conn.server_info, "command": conn.command_line(),
            "tools": [{"name": t.name, "description": t.description, "inputSchema": t.inputSchema} for t in conn.tools],
            "calls": trace, "checks": [{"title": a, "ok": b, "note": c} for a, b, c in checks]}


def run_scenario(s: Scenario, client: LLMClient, conn: MCPConnection, max_steps: int) -> dict:
    local = [t for t in LOCAL_TOOLS if t.name in s.local]
    remote = mcp_tools(conn, list(s.mcp))
    print(f"=== {s.title}")
    print(f"Инструменты: локальные — {', '.join(t.name for t in local) or '—'}; "
          f"MCP — {', '.join(t.name for t in remote) or '—'}")
    print(f"Игрок: {s.prompt}")
    ref: list = []
    agent = MCPAgent(client, local, remote, conn.name, system_prompt=MASTER_PROMPT, max_steps=max_steps,
                     on_event=make_printer(ref))
    ref.append(agent)
    try:
        reply = agent.run(s.prompt)
    except LLMError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return {"scenario": asdict(s), "error": str(e), "ok": False, "checks": [], "bodies": agent.bodies}
    if s.print_body:
        for i, body in enumerate(agent.bodies, 1):
            print_body(body, i)
    print_reply(reply, client.model)
    calls = [dict(asdict(c), source=agent.sources.get(c.name, "?")) for c in reply.tool_calls]
    checks = check(s, reply.text, calls)
    for title, ok, note in checks:
        print(f"Проверка: {'✅' if ok else '❌'} {title} — {note}")
    print()
    return {"scenario": asdict(s), "ok": all(ok for _, ok, _ in checks),
            "checks": [{"title": a, "ok": b, "note": c} for a, b, c in checks],
            "reply": dict(asdict(reply), tool_calls=calls), "bodies": agent.bodies, "history": agent.history}


def save_report(report: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = report["stamp"]
    json_path, md_path = RESULTS_DIR / f"day16_{stamp}.json", RESULTS_DIR / f"day16_{stamp}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"# День 16 · Подключение MCP — прогон {stamp}", "", f"Модель: `{report['model']}`", ""]
    conn = report.get("connect")
    if conn:
        server = conn["server"]
        lines += ["## Соединение", "", f"Сервер: `{server.get('name')}` {server.get('version')}, протокол "
                  f"`{server.get('protocol')}`, команда `{conn['command']}`", "",
                  "| Инструмент MCP | Описание | Аргументы |", "|---|---|---|"]
        for t in conn["tools"]:
            props = ", ".join((t["inputSchema"] or {}).get("properties", {})) or "—"
            lines.append(f"| `{t['name']}` | {t['description']} | {props} |")
        lines += ["", "| Проверка | Итог | Подробности |", "|---|---|---|"]
        lines += [f"| {c['title']} | {'✅' if c['ok'] else '❌'} | {c['note']} |" for c in conn["checks"]]
        lines.append("")
    runs = report.get("scenarios") or []
    if runs:
        lines += ["## Сценарии с моделью", "", "| Сценарий | Вызовы (источник) | Запросов к модели | Токены вход/выход | "
                  "Время, с | Проверка |", "|---|---|---|---|---|---|"]
        for r in runs:
            rep = r.get("reply") or {}
            calls = " → ".join(f"{c['name']} ({c['source']})" for c in rep.get("tool_calls", [])) or "—"
            lines.append(f"| {r['scenario']['title']} | {calls} | {rep.get('llm_calls', '—')} | "
                         f"{rep.get('prompt_tokens', '—')}/{rep.get('completion_tokens', '—')} | "
                         f"{rep.get('latency', 0):.2f} | {'✅' if r['ok'] else '❌'} |")
        for r in runs:
            s = r["scenario"]
            lines += ["", f"### {s['title']}", "", f"**Игрок:** {s['prompt']}", ""]
            if r.get("error"):
                lines += [f"**Ошибка:** {r['error']}"]
                continue
            for c in r["reply"]["tool_calls"]:
                lines.append(f"- шаг {c['step']} [{c['source']}]: `{c['name']}"
                             f"({json.dumps(c['arguments'], ensure_ascii=False)})` → "
                             f"`{short(c['result'], 300)}`")
            lines += ["", f"**Мастер:** {r['reply']['text'].strip()}", ""]
            lines += [f"- {'✅' if c['ok'] else '❌'} {c['title']} — {c['note']}" for c in r["checks"]]
            if s["print_body"] and r["bodies"]:
                lines += ["", f"Тело первого запроса к модели (всего запросов: {len(r['bodies'])}, все — в `.json`):",
                          "", "```json", json.dumps(r["bodies"][0], ensure_ascii=False, indent=2), "```"]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Отчёт: {md_path.relative_to(ROOT)}, {json_path.name}")
    return md_path


def demo(client: LLMClient | None, conn: MCPConnection, parts: set[str], max_steps: int, db_counts: dict) -> int:
    report = {"model": client.model if client else "—", "stamp": stamp_now(), "scenarios": []}
    ok = True
    if "connect" in parts:
        report["connect"] = connect_demo(conn, db_counts)
        ok &= all(c["ok"] for c in report["connect"]["checks"])
    for s in SCENARIOS:
        if s.id in parts and client:
            result = run_scenario(s, client, conn, max_steps)
            report["scenarios"].append(result)
            ok &= result["ok"]
    if client:
        report["requests"] = dict(client.stats)
    report["mcp_calls"] = conn.calls
    runs = report["scenarios"]
    if runs:
        print(f"Итог: {sum(r['ok'] for r in runs)}/{len(runs)} сценариев прошли проверку; "
              f"вызовов MCP за прогон: {conn.calls}.")
    save_report(report)
    return 0 if ok else 2


def recheck(path: Path) -> int:
    """Пересчитывает проверки по сохранённому прогону: ответы и вызовы берутся из .json, модель не нужна."""
    data = json.loads(path.read_text(encoding="utf-8"))
    bad = 0
    for run in data.get("scenarios", []):
        if "reply" not in run:
            continue
        s = next(x for x in SCENARIOS if x.id == run["scenario"]["id"])
        checks = check(s, run["reply"]["text"], run["reply"]["tool_calls"])
        print(f"=== {s.title}")
        for title, ok, note in checks:
            print(f"Проверка: {'✅' if ok else '❌'} {title} — {note}")
        print()
        bad += sum(not ok for _, ok, _ in checks)
    print(f"Итог перепроверки: {'все проверки прошли' if bad == 0 else f'не прошло: {bad}'}")
    return 0 if bad == 0 else 2


# ---------------------------------------------------------------- запуск


def tool_list(value: str, available: list[str], default: list[str]) -> list[str]:
    if value == "all":
        return list(available)
    if value == "none":
        return []
    if value == "default":
        return list(default)
    return [v.strip() for v in value.split(",") if v.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="День 16: Мастер уся-РПГ с инструментами внешнего MCP-сервера "
                                                 "(летопись мира в SQLite) и локальными инструментами Дня 6.")
    parser.add_argument("prompt", nargs="?", help="один ход и выход; без него — игра в консоли")
    parser.add_argument("--demo", action="store_true", help="соединение и сценарии, отчёт в results/")
    parser.add_argument("--only", nargs="+", choices=("connect", *(s.id for s in SCENARIOS)),
                        help="для --demo: только эти части (connect — без модели)")
    parser.add_argument("--local", default="all",
                        help=f"локальные инструменты через запятую, all или none ({', '.join(t.name for t in LOCAL_TOOLS)})")
    parser.add_argument("--mcp", default="default",
                        help=f"инструменты MCP-сервера через запятую, all, none или default ({', '.join(READ_ONLY)})")
    parser.add_argument("--raw-names", action="store_true", help="не добавлять к MCP-инструментам префикс mcp__<сервер>__")
    parser.add_argument("--server", help="команда другого stdio MCP-сервера (по умолчанию mcp-server-sqlite с летописью)")
    parser.add_argument("--server-name", default="sqlite", help="имя сервера для префикса инструментов")
    parser.add_argument("--keep-db", action="store_true", help="не пересоздавать летопись memory/day16/world.db")
    parser.add_argument("--show-body", action="store_true", help="в игре печатать тело каждого запроса к модели")
    parser.add_argument("--model", help="id модели (по умолчанию LLM_MODEL из .env)")
    parser.add_argument("--max-steps", type=int, default=8, help="предел запросов к модели за один ход")
    parser.add_argument("--recheck", type=Path, metavar="JSON",
                        help="пересчитать проверки сохранённого прогона без модели и сервера")
    args = parser.parse_args()

    if args.recheck:
        return recheck(args.recheck)
    parts = set(args.only or ("connect", *(s.id for s in SCENARIOS)))
    need_model = not args.demo or bool(parts - {"connect"})
    client = None
    if need_model:
        try:
            settings = load_settings()
        except ConfigError as e:
            print(f"Ошибка: {e}", file=sys.stderr)
            return 1
        client = LLMClient(settings.base_url, settings.api_key, args.model or settings.model, settings.timeout,
                           retries=settings.retries,
                           on_retry=lambda i: print(f"  ⏳ повтор {i['attempt']}/{i['retries']} через "
                                                    f"{i['delay']:.1f} с: {i['error']}"))

    if args.server:
        if args.demo:
            print("Ошибка: --demo проверяет летопись на сервере sqlite, --server с ним не сочетается.", file=sys.stderr)
            return 1
        command, *server_args = shlex.split(args.server, posix=False)
        db_counts = {}
    else:
        if not (args.keep_db and WORLD_DB.exists()):
            db_counts = build_world_db(WORLD_DB)
        else:
            with sqlite3.connect(WORLD_DB) as db:
                db_counts = {t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in WORLD_TABLES}
        # у пакета нет __main__, поэтому запускаем его main() тем же интерпретатором, что и скрипт
        command, server_args = sys.executable, ["-c", "from mcp_server_sqlite import main; main()",
                                                "--db-path", str(WORLD_DB)]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.server_name):
        print("Ошибка: имя сервера — латиница, цифры, дефис, подчёркивание.", file=sys.stderr)
        return 1

    try:
        with MCPConnection(args.server_name, command, server_args, SERVER_LOG) as conn:
            if args.demo:
                return demo(client, conn, parts, args.max_steps, db_counts)
            local_names = tool_list(args.local, [t.name for t in LOCAL_TOOLS], [t.name for t in LOCAL_TOOLS])
            unknown = [n for n in local_names if n not in {t.name for t in LOCAL_TOOLS}]
            if unknown:
                print(f"Ошибка: нет локальных инструментов {', '.join(unknown)}.", file=sys.stderr)
                return 1
            local = [t for t in LOCAL_TOOLS if t.name in local_names]
            server_tools = [t.name for t in conn.tools]
            default = [n for n in READ_ONLY if n in server_tools] or server_tools
            remote = mcp_tools(conn, tool_list(args.mcp, server_tools, default), prefix=not args.raw_names)
            print_tools(local, remote, conn)
            ref: list = []
            agent = MCPAgent(client, local, remote, conn.name, system_prompt=MASTER_PROMPT, max_steps=args.max_steps,
                             on_event=make_printer(ref))
            ref.append(agent)
            if args.prompt:
                try:
                    reply = agent.run(args.prompt)
                except LLMError as e:
                    print(f"Ошибка: {e}", file=sys.stderr)
                    return 1
                if args.show_body:
                    for i, body in enumerate(agent.bodies, 1):
                        print_body(body, i)
                print_reply(reply, client.model)
                return 0
            return chat(agent, local, remote, conn, args.show_body)
    except MCPError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    from run_timer import run_timed
    sys.exit(run_timed(main))
