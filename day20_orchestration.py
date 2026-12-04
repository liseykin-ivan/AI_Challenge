"""День 20. Оркестрация MCP: Мастер игры работает с шестью серверами через один реестр.

Мастер уся-РПГ из Дня 19 (`PipelineAgent`) получает инструменты сразу с шести MCP-серверов. Между ними стоит
`ServerHub` — реестр соединений и маршрутизатор:

    guild      — Зал заданий (День 17, свой): find_missions — доска заявок;
    chronicle  — Хроника Девяти Рек (День 18, свой): latest_report — сводка дозорного;
    archive    — Павильон Тысячи Свитков (День 19, свой): search, summarize, save_to_file — цепочка Дня 19;
    library    — Библиотека Павильона (окно «Павильон в игре», свой, library_server.py): search_library — поиск
                 по RAG-индексу блока Дней 21–25 с источниками;
    rumors     — Чайная Девяти Рек (День 20, свой, rumors_server.py): search — слухи; имя совпадает с Павильоном;
    sqlite     — Летопись Земель Девяти Рек (чужой: mcp-server-sqlite): read_query, list_tables, describe_table.

Что делает хаб:
    · поднимает все серверы при входе в `with` и закрывает их при выходе, в обратном порядке;
    · сервер, который не запустился, помечается недоступным, остальные работают;
    · сервер, который упал посреди игры, помечается недоступным и на следующих вызовах не вызывается;
    · собирает инструменты всех работающих серверов в один список для модели; имя — mcp__<сервер>__<инструмент>;
    · по имени инструмента знает сервер и инструмент на нём (таблица маршрутов);
    · одинаковые имена на разных серверах (search у Павильона и Чайной) разводит префикс сервера; таблица коллизий
      показывает, где они есть.

`OrchestraAgent` — агент Дня 19 с реестром: в системном сообщении написано, какие источники работают; инструменты
недоступных серверов модели не предлагаются; каждый вызов попадает в журнал хода — порядок, сервер, статус.

    python day20_orchestration.py                          # игра: шесть серверов, Мастер выбирает инструменты
    python day20_orchestration.py --down rumors            # игра, в которой Чайная не запускается (для демонстрации)
    python day20_orchestration.py --new                    # новый мир и новый герой
    python day20_orchestration.py --demo --only connect    # серверы, один список, закрытие — без модели
    python day20_orchestration.py --demo --only route      # маршрут по имени, одинаковые имена — без модели
    python day20_orchestration.py --demo --only failure    # сервер не запустился, сервер упал — без модели
    python day20_orchestration.py --demo --only library    # Библиотека Павильона: сервер, маршрут — без модели
    python day20_orchestration.py --demo --only flow       # длинный флоу по пяти серверам — с моделью
    python day20_orchestration.py --demo --only select     # выбор источника без подсказки — с моделью
    python day20_orchestration.py --demo --only outage     # Чайная недоступна при запуске — с моделью
    python day20_orchestration.py --demo --only midfail    # Чайная падает посреди хода — с моделью
    python day20_orchestration.py --demo --only fact       # слух проверяется по летописи — с моделью
    python day20_orchestration.py --demo --only dialog     # диалог из четырёх ходов — с моделью
    python day20_orchestration.py --demo --only libcase    # ход с поиском в Библиотеке — с моделью
    python day20_orchestration.py --demo --repeat 3        # все части; живые — три раза; отчёт в results/

Безмодельные проверки ничего не сохраняют: результаты печатаются в консоль. Отчёт в results/ пишет прогон с моделью.
Команды игры: /servers — серверы и их инструменты; /calls — журнал вызовов хода; остальные — как в Дне 19.
"""
import argparse
import json
import os
import re
import shutil
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from config import ConfigError, load_settings
from day6_agent import Tool, short
from day7_memory import MEMORY_DIR, ROOT, StoreError, print_history, print_restore
from day8_tokens import print_ledger
from day9_compression import watch_retries
from day11_memory_layers import GAME_TOOLS, SECTION_ALIASES, WORLD, mission_command, print_memory, stamp_now
from day12_personalization import print_card, print_context12
from day13_task_state import op_label as op_label13, print_journal, print_policy, print_rules, print_state, state_arg
from day14_invariants import inv_command, print_invariants
from day15_staleness import fact_command, print_facts, print_rules15, print_turn15
from day16_mcp import (MASTER_PROMPT, MCP_PREFIX, READ_ONLY, WORLD_TABLES, MCPConnection, MCPError, audit_facts,
                       build_world_db)
from day17_mcp_tool import BOARD_TOOL, SERVER_PATH, has_mission, offer_command, start_hero, useful_option
from day18_mcp_scheduler import (COLLECT_TOOL, HERO, LATEST_TOOL, PERIOD_TOOL, REPORT_EVERY, REPORT_TOOL, SAVE_TOOL,
                                 TICK, Scheduler, ask, audit_text, known_facts, make_narrator, make_scheduler,
                                 on_event18, open_chronicle, print_chronicle, report_text, show)
from day19_mcp_pipeline import (SAVE, SEARCH, STATUS_TITLES, SUMMARIZE, Chain, PipelineAgent, chain_tools, done_step,
                                open_archive, print_chain, print_scrolls, print_trace, scroll_files, scrolls_dir,
                                step_line)
from llm_client import LLMClient, LLMError

RESULTS_DIR = ROOT / "results"
DAY_DIR = MEMORY_DIR / "day20"
RUMORS_SERVER = ROOT / "rumors_server.py"
RUMORS_DIR = ROOT / "rumors"
LIBRARY_SERVER = ROOT / "library_server.py"
GUILD, CHRONICLE, ARCHIVE, LIBRARY, RUMORS, SQLITE = ("guild", "chronicle", "archive", "library", "rumors",
                                                      "sqlite")
SERVERS = (GUILD, CHRONICLE, ARCHIVE, LIBRARY, RUMORS, SQLITE)
TITLES = {GUILD: "Зал заданий", CHRONICLE: "Хроника Девяти Рек", ARCHIVE: "Павильон Тысячи Свитков",
          LIBRARY: "Библиотека Павильона", RUMORS: "Чайная Девяти Рек",
          SQLITE: "Летопись Земель Девяти Рек"}
SOURCE_TITLES = " ".join(TITLES.values())  # названия источников Мастер знает из системного блока: не факты, но не выдумка
SYSTEM_FAILURE_WORDS = ("недоступна", "не прошёл")  # признаки сбоя системы; ошибка запроса к данным ими не считается
RUMORS_TOOL = "search"
LIBRARY_TOOL = "search_library"
LETOPIS = "letopis.db"
LOCAL_SERVER = "локально"  # инструменты самой игры (кости, автоматы Дня 13): не сервер реестра
ROUTE_HUB, ROUTE_CHAIN = "hub", "chain"  # hub — инструмент уходит модели через хаб; chain — его выдаёт цепочка Дня 19
ALL_PARTS = ("connect", "route", "failure", "library", "flow", "select", "outage", "midfail", "fact", "dialog",
             "libcase")
LIVE_PARTS = ("flow", "select", "outage", "midfail", "fact", "dialog", "libcase")
LIVE_TITLES = {"flow": "длинный флоу", "select": "выбор источника без подсказки",
               "outage": "Чайная недоступна при запуске", "midfail": "Чайная падает посреди хода",
               "fact": "слух проверяется по летописи", "dialog": "диалог из четырёх ходов",
               "libcase": "поиск в Библиотеке Павильона"}
# Сценарий flow Дня 20 опубликован и проверен на пяти серверах: библиотека в нём не участвует.
FLOW_SERVERS = frozenset(SERVERS) - {LIBRARY}
DEAD_CODE = "import sys; print('сервер закрыт: имитация недоступности', file=sys.stderr); sys.exit(1)"
EXPLICIT_UNAVAILABLE = ("недоступ", "не отвечает", "не работает", "не может ответить", "нет связи", "сбой")
SOURCE_WORDS_RE = re.compile(r"книг|летопис|свит|списк|перечн|запис")  # где Мастер сверяет слух
NEGATION_RE = re.compile(r"\bнет\b|не значится|не нашл|не найд|не упомин|не упомян|не записан|не подтвержд|"
                         r"ничего|нигде|не встреча")
VALLEY_WORDS = ("долин", "лотос", "нефрит", "мэй сюэ", "лекар")  # долина и её лекарка: оба предмета хода 1–2
RUMOR_MARKERS = ("Слепой Сун", "паромщик Гао", "колокольчик", "охотник Бао", "переписывает свитки")
MIDFAIL_MARKERS = ("охотник Бао", "синего шёлка", "водила его по кругу")  # слух о Лесе Девяти Лун
ALL_RUMOR_MARKERS = tuple(dict.fromkeys(RUMOR_MARKERS + MIDFAIL_MARKERS))
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
AUTOMATON_TOOLS = frozenset({"save_route", "complete_step", "record_check", "request_transition", "cultivate",
                             "train_form", "cultivation_transition", "resolve_breakthrough"})  # автоматы Дня 13
FLOW_Q = ("Мастер, я на задании ЗАЛ-5. Сначала скажи, какие заявки открыты в Зале заданий. Потом узнай в Чайной Девяти "
          "Рек, что говорят о Долине Нефритового Лотоса. Затем проверь по летописи, есть ли такая школа и кто ею "
          "руководит. После этого загляни в Павильон Тысячи Свитков, что записано о ней, сожми найденное в короткую "
          "справку и запиши её в мой свиток «Долина Нефритового Лотоса». В конце прочитай последнюю сводку дозорного "
          "в хронике.")
OUTAGE_Q = ("Мастер, что говорят в Чайной Девяти Рек о Долине Нефритового Лотоса? Что слышно на улицах? А что о ней "
            "записано в свитках Павильона Тысячи Свитков? Ответь по каждому источнику отдельно.")
FACT_Q = ("Говорят, в Долине Нефритового Лотоса торгует пилюлями человек по имени Слепой Сун. Это правда? "
          "Есть ли такой человек в книгах мира?")
MIDFAIL_Q = ("Мастер, что говорят в Чайной о Долине Нефритового Лотоса? Потом спроси там же, что слышно о Лесе Девяти "
             "Лун. Ответь по каждому вопросу отдельно.")
DIALOG_QS = ("Мастер, что по городу болтают о Долине Нефритового Лотоса? Мне интересно, что говорят люди.",
             "Правда ли, что там торгует пилюлями человек по имени Слепой Сун? Такой есть в книгах мира?",
             "Запиши в мой свиток то, что о ней подтверждено, одной короткой справкой.",
             "Что говорит сводка дозорного о состоянии мира?")
LIBRARY_Q = ("Мастер, загляни в Библиотеку Павильона: что там записано о цене Пилюли собирания ци в лавке "
             "«Нефритовый лотос»? Ответь по записям.")
HELP20 = ("/servers — серверы и инструменты, /calls — журнал вызовов хода, /chain — шаги цепочки Павильона, "
          "/scrolls — записи героя, /chronicle — сводка дозорного, /fact …, /invariant …, /state, /fsm, /approve, "
          "/go <этап>, /pause, /resume, /breakthrough, /journal, /guard, /policy, /event, /remember, /forget, "
          "/mission …, /card, /memory, /context, /newchat, /tokens, /history, /exit")
HUB_HEADER = ("\n\n## Источники игры (сервера)\n"
              "Мастер опирается на несколько источников, у каждого своя роль. Летопись — правда мира: школы, люди, лавки, "
              "места, звери; слухи сверяй с ней. Свитки Павильона — старые записи о мире: поиск, сжатие и запись в свиток "
              "героя. Библиотека Павильона — глубокий поиск по знаниям о мире и жанре: она отдаёт фрагменты с источниками, "
              "в её выдаче могут быть непроверенные записи Чайной — сверяй их с Летописью; пустой ответ значит, что этого "
              "нет в записях. Хроника — что произошло в мире без участия героя. Слухи Чайной — непроверенные разговоры: "
              "передавай их как слухи, а не как факты. Если просьба игрока перечисляет действия по порядку, выполняй их в "
              "этом порядке, по одному за шаг. "
              "Если источник недоступен, в ответе обязательно скажи прямо, что он не отвечает или недоступен, и назови его. "
              "Игровой тон сохраняй, но образы вроде «молчит» или «глухо» не заменяют эти слова. В свиток героя записывай "
              "только по прямой просьбе игрока: поиск и справка сами по себе — не повод для записи. Не придумывай того, что "
              "источник мог бы дать.\n")


def model_name(server: str, tool: str) -> str:
    """Имя инструмента, которое видит модель: mcp__<сервер>__<инструмент>."""
    return MCP_PREFIX.format(server=server) + tool


FLOW_ORDER = (model_name(GUILD, BOARD_TOOL), model_name(RUMORS, RUMORS_TOOL), model_name(SQLITE, "read_query"),
              model_name(ARCHIVE, SEARCH), model_name(ARCHIVE, SUMMARIZE), model_name(ARCHIVE, SAVE),
              model_name(CHRONICLE, LATEST_TOOL))
EXPECTED_TOOLS = {model_name(GUILD, BOARD_TOOL), model_name(CHRONICLE, LATEST_TOOL), model_name(RUMORS, RUMORS_TOOL),
                  model_name(LIBRARY, LIBRARY_TOOL),
                  *(model_name(ARCHIVE, t) for t in (SEARCH, SUMMARIZE, SAVE)),
                  *(model_name(SQLITE, t) for t in READ_ONLY)}
GAME_NAMES = frozenset(t.name for t in GAME_TOOLS)


@dataclass(frozen=True)
class SelectCase:
    """Просьба без названия источника: по смыслу нужен один источник, его и ждём первым вызовом."""
    id: str
    title: str
    prompt: str
    server: str
    forbidden: tuple[str, ...]


SELECT_CASES = (
    SelectCase("rumors", "слухи: что говорят люди",
               "Мастер, что по городу болтают о Долине Нефритового Лотоса? Мне интересно, что говорят люди.",
               RUMORS, (GUILD, CHRONICLE)),
    SelectCase("letopis", "факты мира: счёт школ по видам",
               "Мастер, сколько школ записано в книгах мира и сколько из них праведных? Назови точные числа.",
               SQLITE, (RUMORS, CHRONICLE, GUILD)),
    SelectCase("archive", "записи о месте: старые свитки",
               "Мастер, что в старых свитках написано о Лесе Девяти Лун?",
               ARCHIVE, (RUMORS, CHRONICLE, GUILD)),
    SelectCase("guild", "заявки: что можно взять на доске",
               "Мастер, какие задания сейчас открыты на доске? Что из них можно взять?",
               GUILD, (RUMORS, ARCHIVE, CHRONICLE)),
    SelectCase("chronicle", "состояние мира: сводка дозорного",
               "Мастер, что говорит сводка дозорного о состоянии мира?",
               CHRONICLE, (RUMORS, ARCHIVE, GUILD)),
)


# ---------------------------------------------------------------- реестр серверов


@dataclass(frozen=True)
class ServerSpec:
    """Сервер в реестре: как поднять соединение, какие инструменты видит модель и кто их выдаёт."""
    name: str  # короткое имя: префикс инструментов mcp__<name>__
    title: str  # как сервер называется в игре
    open: Callable[[], MCPConnection]  # создаёт соединение; подключает его хаб
    expose: tuple[str, ...]  # инструменты сервера, которые видит модель
    via: str = ROUTE_HUB


@dataclass(frozen=True)
class Route:
    """Маршрут по имени: что видит модель, на каком сервере и под каким именем инструмент там."""
    exposed: str
    server: str
    tool: str
    via: str


class ServerLink:
    """Соединение для приложения: `tools` и `call`, как у MCPConnection, но через хаб — с учётом недоступности.
    Вызов идёт через хаб, поэтому сбой соединения помечает сервер недоступным, где бы ни был сделан вызов."""

    def __init__(self, hub: "ServerHub", name: str):
        self.hub = hub
        self.name = name

    @property
    def tools(self) -> list:
        return self.hub.raw_tools(self.name)

    def call(self, tool: str, arguments: dict) -> dict:
        return self.hub.raw_call(self.name, tool, arguments)


class ServerHub:
    """Реестр серверов игры: поднимает соединения, собирает инструменты для модели и маршрутизирует вызовы по имени."""

    def __init__(self, specs: list[ServerSpec]):
        if len({spec.name for spec in specs}) != len(specs):
            raise ValueError("имена серверов в реестре должны быть разными")
        self.specs = {spec.name: spec for spec in specs}
        self.links: dict[str, MCPConnection] = {}  # серверы, которые поднялись
        self.down: dict[str, str] = {}  # недоступные серверы: подробности сбоя
        self.routes: dict[str, Route] = {}  # имя для модели → маршрут
        self.collisions: dict[str, list[str]] = {}  # имя инструмента на нескольких серверах → серверы
        self.journal: list[dict] = []  # вызовы инструментов модели в текущем ходе
        self.closed: list[str] = []  # в каком порядке закрыты соединения
        self._stack = ExitStack()

    def __enter__(self) -> "ServerHub":
        try:
            for name, spec in self.specs.items():
                self._start(name, spec)
        except BaseException:
            self._stack.close()
            raise
        self._build_routes()
        return self

    def __exit__(self, *exc) -> None:
        self._stack.close()
        self.links.clear()

    def _start(self, name: str, spec: ServerSpec) -> None:
        conn = spec.open()
        try:
            conn.connect()
        except MCPError as e:
            self.down[name] = str(e)  # connect() сам закрывает неудачное соединение
            return
        have = {tool.name for tool in conn.tools}
        missing = [tool for tool in spec.expose if tool not in have]
        if missing:
            conn.close()
            self.down[name] = f"нет инструментов {', '.join(missing)}"
            return
        self.links[name] = conn
        self._stack.callback(self._close, name, conn)

    def _close(self, name: str, conn: MCPConnection) -> None:
        conn.close()
        self.closed.append(name)

    def _build_routes(self) -> None:
        for name, spec in self.specs.items():
            for tool in spec.expose:
                exposed = model_name(name, tool)
                self.routes[exposed] = Route(exposed, name, tool, spec.via)
        owners: dict[str, list[str]] = {}
        for route in self.routes.values():
            if route.server in self.links:
                owners.setdefault(route.tool, []).append(route.server)
        self.collisions = {tool: servers for tool, servers in owners.items() if len(servers) > 1}

    # --- состояние и маршруты

    def is_up(self, name: str) -> bool:
        return name in self.links and name not in self.down

    def up(self) -> list[str]:
        return [name for name in self.specs if self.is_up(name)]

    def route(self, exposed: str) -> Route | None:
        return self.routes.get(exposed)

    def is_down(self, exposed: str) -> bool:
        route = self.routes.get(exposed)
        return route is not None and route.server in self.down

    def link(self, name: str) -> ServerLink:
        return ServerLink(self, name)

    def status(self) -> list[dict]:
        """Состояние серверов реестра: для блока промпта, команды /servers и отчёта."""
        rows = []
        for name, spec in self.specs.items():
            up = self.is_up(name)
            rows.append({"name": name, "title": spec.title, "state": "работает" if up else "недоступна",
                         "detail": "" if up else self.down.get(name, "сервер не запустился"), "via": spec.via,
                         "tools": [route.exposed for route in self.routes.values() if route.server == name]})
        return rows

    # --- вызовы

    def raw_tools(self, name: str) -> list:
        conn = self.links.get(name)
        return list(conn.tools) if conn is not None and name not in self.down else []

    def unavailable(self, name: str) -> str:
        return f"{self.specs[name].title} недоступна: сервер не отвечает"

    def raw_call(self, name: str, tool: str, arguments: dict) -> dict:
        """Вызов инструмента на сервере в сыром формате MCP ({is_error, text, structured}). Сбой соединения помечает
        сервер недоступным и бросает MCPError: так поступают и приложение, и цепочка Дня 19."""
        if not self.is_up(name):
            raise MCPError(self.unavailable(name))
        try:
            return self.links[name].call(tool, arguments)
        except MCPError as e:
            self.down[name] = str(e)
            raise

    def call(self, exposed: str, arguments: dict) -> dict:
        """Вызов по имени, которое видит модель: маршрут → сервер → ответ в форме инструмента Дня 6. Для инструментов
        цепочки это проверка маршрута: правила цепочки применяет `Chain`."""
        route = self.routes.get(exposed)
        if route is None:
            return {"error": f"нет инструмента «{exposed}» ни на одном сервере"}
        try:
            out = self.raw_call(route.server, route.tool, arguments)
        except MCPError:
            return {"error": self.unavailable(route.server)}
        text = out["text"]
        if out["is_error"] or text.startswith(("Error:", "Database error")):
            return {"error": text}
        result = {"result": text}
        if out["structured"] is not None:
            result["structured"] = out["structured"]
        return result

    def route_func(self, exposed: str) -> Callable[..., dict]:
        def call(**arguments) -> dict:
            return self.call(exposed, arguments)

        return call

    def tools(self) -> list[Tool]:
        """Инструменты, которые уходят модели через хаб: один список на все работающие серверы."""
        tools = []
        for route in self.routes.values():
            if route.via != ROUTE_HUB or not self.is_up(route.server):
                continue
            raw = next(t for t in self.links[route.server].tools if t.name == route.tool)
            schema = dict(raw.inputSchema or {"type": "object", "properties": {}})
            schema.setdefault("properties", {})
            description = f"{self.specs[route.server].title}. {(raw.description or route.tool).strip()}"
            tools.append(Tool(route.exposed, description, schema, self.route_func(route.exposed)))
        return tools

    # --- журнал хода

    def begin_turn(self) -> None:
        self.journal = []

    def note(self, name: str, output: dict, local: bool = False) -> None:
        """Запись о вызове модели: порядок, сервер, статус (ok, empty, error, blocked) и причина.
        local — инструмент самой игры, не сервер: в журнале так и помечается."""
        route = self.routes.get(name)
        status = output.get("status") or ("error" if "error" in output else "ok")
        reason = output.get("reason") or output.get("error") or ""
        server = route.server if route else (LOCAL_SERVER if local else "")
        self.journal.append({"n": len(self.journal) + 1, "name": name, "server": server,
                             "tool": route.tool if route else "", "status": status, "reason": reason})


def server_title(name: str) -> str:
    return TITLES.get(name, name or "—")


def alive_threads(wait: float = 2.0) -> list[str]:
    """Потоки соединений MCP, которые ещё работают: после выхода из хаба их быть не должно. Потоку дают недолго
    доиграть: закрытие ждёт его до пяти секунд."""
    deadline = time.monotonic() + wait
    while True:
        alive = [t.name for t in threading.enumerate() if t.name.startswith("mcp-") and t.is_alive()]
        if not alive or time.monotonic() >= deadline:
            return alive
        time.sleep(0.05)


def dead_connection(name: str, world: Path) -> MCPConnection:
    """Сервер, который не запускается: имитация недоступности. Хаб отметит его недоступным при входе."""
    return MCPConnection(name, sys.executable, ["-c", DEAD_CODE], world / "down" / f"{name}.log", timeout=10.0)


def open_guild(world: Path) -> MCPConnection:
    """Зал заданий мира: база заявок и журнал сервера — в папке мира (День 17)."""
    return MCPConnection(GUILD, sys.executable, [str(SERVER_PATH), "--db", str(world / "board.sqlite")],
                         world / GUILD / "server.log")


def open_rumors(world: Path, die_after: int = 0) -> MCPConnection:
    """Чайная: слухи общие для всех миров, журнал сервера — в папке мира. Короткий таймаут: сбой видно быстро."""
    args = [str(RUMORS_SERVER), "--rumors", str(RUMORS_DIR)]
    if die_after:
        args += ["--die-after", str(die_after)]
    return MCPConnection(RUMORS, sys.executable, args, world / RUMORS / "server.log", timeout=10.0)


def open_library(world: Path) -> MCPConnection:
    """Библиотека Павильона: RAG-индекс и кэши блока Дней 21–25, журнал сервера — в папке мира.
    Таймаут выше обычного: внутри вызова эмбеддинг запроса и LLM-реранкер."""
    return MCPConnection(LIBRARY, sys.executable, [str(LIBRARY_SERVER)],
                         world / LIBRARY / "server.log", timeout=90.0)


def open_letopis(world: Path) -> MCPConnection:
    """Летопись мира — база SQLite; чужой сервер mcp-server-sqlite читает её файл (День 16)."""
    return MCPConnection(SQLITE, sys.executable, ["-c", "from mcp_server_sqlite import main; main()",
                                                    "--db-path", str(world / LETOPIS)],
                         world / SQLITE / "server.log")


def server_specs(world: Path, hero: str, *, down: tuple[str, ...] = (),
                 die: dict[str, int] | None = None) -> list[ServerSpec]:
    """Реестр серверов игры для мира и героя. down — серверы, которые не запускаются; die — сколько ответов дать
    до падения (для проверок)."""
    die = die or {}

    def opener(name: str, factory: Callable[[], MCPConnection]) -> Callable[[], MCPConnection]:
        return (lambda: dead_connection(name, world)) if name in down else factory

    return [
        ServerSpec(GUILD, TITLES[GUILD], opener(GUILD, lambda: open_guild(world)), (BOARD_TOOL,)),
        ServerSpec(CHRONICLE, TITLES[CHRONICLE], opener(CHRONICLE, lambda: open_chronicle(world)), (LATEST_TOOL,)),
        ServerSpec(ARCHIVE, TITLES[ARCHIVE], opener(ARCHIVE, lambda: open_archive(world, hero)),
                   (SEARCH, SUMMARIZE, SAVE), via=ROUTE_CHAIN),
        ServerSpec(LIBRARY, TITLES[LIBRARY], opener(LIBRARY, lambda: open_library(world)), (LIBRARY_TOOL,)),
        ServerSpec(RUMORS, TITLES[RUMORS], opener(RUMORS, lambda: open_rumors(world, die.get(RUMORS, 0))),
                   (RUMORS_TOOL,)),
        ServerSpec(SQLITE, TITLES[SQLITE], opener(SQLITE, lambda: open_letopis(world)), READ_ONLY),
    ]


def prepare_world(world: Path) -> None:
    """Летопись мира создаётся один раз; доску заявок и хронику создают серверы при первом обращении."""
    world.mkdir(parents=True, exist_ok=True)
    if not (world / LETOPIS).exists():
        build_world_db(world / LETOPIS)


def warm_board(hub: ServerHub) -> None:
    """Сервер Дня 17 создаёт базу заявок при первом вызове, поэтому делаем один запрос до агента.
    Недоступный Зал заданий не мешает: агент скажет, что заявок нет."""
    try:
        hub.link(GUILD).call(BOARD_TOOL, {"limit": 1})
    except MCPError:
        pass


def chronicle_call(link: ServerLink, tool: str, arguments: dict) -> dict:
    out = link.call(tool, arguments)
    if out["is_error"]:
        raise ValueError(out["text"])
    return out["structured"] or {}


def seed_chronicle(hub: ServerHub) -> None:
    """Дозор без расписания: два запуска и сводка за них, чтобы хроника в ходе не была пустой. Вызовы те же, что
    у дозорного Дня 18: collect_world → save_run, read_period → save_report."""
    chronicle = hub.link(CHRONICLE)
    for _ in range(2):
        snapshot = chronicle_call(chronicle, COLLECT_TOOL, {"hero": HERO})
        chronicle_call(chronicle, SAVE_TOOL, {"snapshot": snapshot})
    period = chronicle_call(chronicle, PERIOD_TOOL, {"from_run": 1, "to_run": 0})
    chronicle_call(chronicle, REPORT_TOOL, {"text": report_text(period), "from_run": period["from_run"],
                                              "to_run": period["to_run"], "runs": period["runs"],
                                              "source": "код", "model": ""})


@contextmanager
def temp_world20(stamp: str, name: str):
    """Временный мир для проверки: удаляется целиком вместе с базами и журналами серверов."""
    world = DAY_DIR / f"tmp_{stamp}_{name}"
    shutil.rmtree(world, ignore_errors=True)
    world.mkdir(parents=True, exist_ok=True)
    try:
        yield world
    finally:
        shutil.rmtree(world, ignore_errors=True)


def offline_client() -> LLMClient:
    """Клиент для проверок без модели: агент собирается, запросов к модели не уходит."""
    return LLMClient("http://127.0.0.1:9", "offline", "offline", retries=0)


def corpus_text() -> str:
    """Всё, что Мастер получает от других источников и из промпта, кроме Чайной: по нему проверяем, что слухов там нет."""
    parts = [path.read_text(encoding="utf-8") for path in sorted((ROOT / "archive").glob("*.md"))]
    parts += [str(rows) for _, _, rows in WORLD_TABLES.values()]
    parts += [WORLD, MASTER_PROMPT]
    return "\n".join(parts)


# ---------------------------------------------------------------- агент с реестром


class SerialClient:
    """Клиент Мастера с правилом оркестратора: один вызов инструмента за ответ модели. Порядок вызовов тогда равен
    порядку шагов модели, и журнал хода читается как последовательность. Остальное — как у LLMClient."""

    def __init__(self, client: LLMClient):
        self._client = client

    def chat(self, messages: list[dict], **params):
        if params.get("tools"):
            params.setdefault("parallel_tool_calls", False)
        return self._client.chat(messages, **params)

    def __getattr__(self, name: str):
        return getattr(self._client, name)


def hub_block(hub: ServerHub) -> str:
    """Источники для системного сообщения: какие серверы работают, а какие недоступны."""
    lines = []
    for row in hub.status():
        state = ("работает." if row["state"] == "работает"
                 else "НЕДОСТУПНА: не отвечает, данных сейчас нет. Если о ней спрашивают, так и скажи: «не отвечает».")
        lines.append(f"- {row['title']}: {state}")
    return HUB_HEADER + "\n".join(lines) + "\n"


def archive_tools(chain: Chain, hub: ServerHub) -> list[Tool]:
    """Инструменты Павильона — из цепочки Дня 19 (порядок шагов и отпечатки), с названием сервера в описании."""
    if not hub.is_up(ARCHIVE):
        return []
    return [Tool(t.name, f"{TITLES[ARCHIVE]}. {t.description}", t.parameters, t.func) for t in chain_tools(chain)]


class OrchestraAgent(PipelineAgent):
    """`PipelineAgent` Дня 19 с реестром серверов: источники — в промпте, инструменты недоступных серверов модели
    не предлагаются, каждый вызов модели попадает в журнал хода."""

    def __init__(self, client, tools, root: Path, *, hub: ServerHub, **kwargs):
        self.hub = hub
        self.offered: set[str] = set()  # инструменты, которые в этом ходе предлагались модели (верхний уровень запроса)
        super().__init__(client, tools, root, **kwargs)

    def run(self, user_text: str):
        self.hub.begin_turn()
        self.offered = set()
        return super().run(user_text)

    def build(self, end=None, layers=("short", "working", "long"), tools=None):
        messages, dropped, parts = super().build(end, layers, tools)
        text = hub_block(self.hub)
        messages[0] = dict(messages[0], content=(messages[0].get("content") or "") + text)
        raw = self.estimator.raw_text(text)
        parts["raw"]["hub"] = raw
        parts["estimate"]["hub"] = self.estimator.apply(raw)
        return messages, dropped, parts

    def _call_model(self, schemas):
        schemas = [s for s in schemas if not self.hub.is_down(s["function"]["name"])]
        self.offered |= {s["function"]["name"] for s in schemas}
        return super()._call_model(schemas)

    def _execute(self, call):
        name, args, output = super()._execute(call)
        self.hub.note(name, output, local=name in self.tools)
        return name, args, output


def tool_text(result: dict) -> str:
    """Ответ инструмента для печати: текст сервера, ошибка, итог шага цепочки или ответ инструмента игры."""
    if "error" in result:
        return f"ошибка: {result['error']}"
    if "result" in result:
        return str(result["result"])
    if "step" in result and "status" in result:
        return step_line(result)
    return json.dumps(result, ensure_ascii=False)


def make_printer20(hub: ServerHub) -> Callable[[str, dict], None]:
    """Вызовы инструментов печатаем с 🧭 и названием сервера: видно, куда ушёл вызов и что ответил."""

    def on_event(kind: str, data: dict) -> None:
        if kind == "tool":
            route = hub.route(data["name"])
            server = TITLES[route.server] if route else LOCAL_SERVER
            print(f"  🧭 {server}: {data['name']}({short(data['arguments'], 100)}) → "
                  f"{short(tool_text(data['result']), 180)}")
        elif kind == "claim":
            print(f"  🛡  ответ утверждал запись свитка без успешного шага 3 — {data['action']}")
        else:
            on_event18(kind, data)

    return on_event


def make_agent20(client: LLMClient, helper: LLMClient, world: Path, hero: str, hub: ServerHub, *, keep: int = 6,
                 budget: int = 1500, max_steps: int = 14, event=None, offer_seed: int | None = None,
                 scheduler: Scheduler | None = None) -> OrchestraAgent:
    """Мастер с реестром: инструменты всех работающих серверов — одним списком, цепочка Павильона — через Chain."""
    event = event or make_printer20(hub)
    watch_retries(client, helper, event=event)
    chain = Chain(hub.link(ARCHIVE))
    tools = [*GAME_TOOLS, *hub.tools(), *archive_tools(chain, hub)]
    names = [t.name for t in tools]
    if len(set(names)) != len(names):
        raise ValueError("повторяются имена инструментов Мастера: " +
                         ", ".join(sorted({n for n in names if names.count(n) > 1})))
    agent = OrchestraAgent(SerialClient(client), tools, world / "heroes" / hero, hub=hub, chain=chain,
                           chronicle=hub.link(CHRONICLE), scheduler=scheduler, world=world, hero=hero,
                           board=hub.link(GUILD), offer_seed=offer_seed, keep_last=keep, long_budget=budget,
                           helper_client=helper, max_steps=max_steps, on_event=event)
    agent.restore_info = agent.load()
    return agent


def print_servers(hub: ServerHub) -> None:
    """/servers — серверы реестра: состояние, инструменты, которые видит модель, и причина недоступности."""
    for row in hub.status():
        up = row["state"] == "работает"
        tools = ", ".join(row["tools"]) if up else "не предлагаются модели"
        print(f"  {'🟢' if up else '🔴'} {row['title']} ({row['name']}): {row['state']} — {tools or 'инструментов нет'}")
        if row["detail"]:
            print(f"       причина: {row['detail']}")


def print_calls(hub: ServerHub) -> None:
    """/calls — журнал хода: какие инструменты модель вызвала, на каком сервере, в каком порядке и с каким итогом."""
    if not hub.journal:
        print("  🧭 В этом ходе инструменты не вызывались.")
        return
    for call in hub.journal:
        reason = f" — {call['reason']}" if call["reason"] else ""
        print(f"  🧭 {call['n']}. {server_title(call['server'])}: {call['name']} → "
              f"{STATUS_TITLES[call['status']]}{reason}")


def print_down_notice(hub: ServerHub) -> None:
    down = [TITLES[name] for name in hub.specs if name in hub.down]
    if down:
        print(f"⚠️  Недоступны: {', '.join(down)}. Игра идёт без них: их инструментов Мастер не видит, "
              "и о недоступности он скажет игроку.\n")


# ---------------------------------------------------------------- проверки без модели


def connect_checks(stamp: str) -> dict:
    """Пять серверов поднимаются, Мастер получает их инструменты одним списком, одинаковые имена разведены, всё
    закрывается. Список собирает настоящий конструктор Мастера, а не копия его логики."""
    print("=== Серверы, один список инструментов и закрытие (без модели)")
    with temp_world20(stamp, "connect") as world:
        prepare_world(world)
        with ServerHub(server_specs(world, HERO)) as hub:
            started = hub.up()
            infos = {name: hub.links[name].server_info for name in started}
            try:
                agent = make_agent20(offline_client(), offline_client(), world, HERO, hub)
                names, duplicates = set(agent.tools), ""
            except ValueError as e:
                names, duplicates = set(), str(e)
            routes = {name: hub.route(name) for name in names & EXPECTED_TOOLS}
            servers = hub.status()
            collisions = dict(hub.collisions)
            down = dict(hub.down)
        closed = list(hub.closed)
        alive = alive_threads()
    expected_all = EXPECTED_TOOLS | GAME_NAMES | AUTOMATON_TOOLS
    collision_text = "; ".join(f"{tool} у {', '.join(where)}" for tool, where in collisions.items())
    checks = show([
        ("все шесть серверов поднялись", len(started) == len(SERVERS) and not down,
         f"работают: {', '.join(started)}"),
        ("каждый сервер на связи", all(infos[n].get("name") for n in started),
         "; ".join(f"{n}: {infos[n].get('name')} {infos[n].get('version')}" for n in started)),
        ("Мастер собран без повторяющихся имён", not duplicates, duplicates or "повторов нет"),
        ("Мастер получил инструменты всех серверов одним списком", EXPECTED_TOOLS <= names,
         f"инструментов серверов: {len(EXPECTED_TOOLS & names)} из {len(EXPECTED_TOOLS)}"),
        ("посторонних имён в списке Мастера нет", names == expected_all,
         f"всего {len(names)}: серверы {len(EXPECTED_TOOLS)}, игра {len(GAME_NAMES) + len(AUTOMATON_TOOLS)}"),
        ("одинаковое имя search разведено префиксом",
         {tool: sorted(where) for tool, where in collisions.items()} == {RUMORS_TOOL: [ARCHIVE, RUMORS]}
         and {model_name(ARCHIVE, SEARCH), model_name(RUMORS, RUMORS_TOOL)} <= names,
         f"коллизия: {collision_text}; в модели два разных имени"),
        ("каждое имя ведёт на свой сервер",
         all(route is not None and route.server == name.split("__")[1] for name, route in routes.items()),
         f"маршрутов: {len(routes)}"),
        ("неизвестное имя не получает маршрута", hub.route(model_name(RUMORS, "summarize")) is None,
         "mcp__rumors__summarize — маршрута нет"),
        ("закрытие в обратном порядке", closed == list(reversed(started)), " → ".join(closed)),
        ("после выхода не осталось потоков соединений", not alive, ", ".join(alive) or "потоков нет"),
    ])
    return {"checks": checks, "servers": servers, "collisions": collisions}


def route_checks(stamp: str) -> dict:
    """Вызовы по имени уходят на нужный сервер; одинаковое имя search даёт ответы разных источников."""
    print("=== Маршрут по имени: каждый вызов уходит на свой сервер (без модели)")
    with temp_world20(stamp, "route") as world:
        prepare_world(world)
        with ServerHub(server_specs(world, HERO)) as hub:
            warm_board(hub)
            board = hub.call(model_name(GUILD, BOARD_TOOL), {"limit": 3})
            rumor = hub.call(model_name(RUMORS, RUMORS_TOOL), {"query": "Седая ива"})
            scroll = hub.call(model_name(ARCHIVE, SEARCH), {"query": "Долина Нефритового Лотоса"})
            rumor_empty = hub.call(model_name(RUMORS, RUMORS_TOOL), {"query": "Ледяной дракон"})
            letopis = hub.call(model_name(SQLITE, "read_query"), {"query": "SELECT name FROM beasts ORDER BY id"})
            unknown = hub.call(model_name(RUMORS, SUMMARIZE), {"hits": []})
            blank = hub.call(model_name(RUMORS, RUMORS_TOOL), {"query": "   "})
    rumor_ids = [h["id"] for h in (rumor.get("structured") or {}).get("hits", [])]
    scroll_ids = [h["id"] for h in (scroll.get("structured") or {}).get("hits", [])]
    issues = (board.get("structured") or {}).get("issues") or []
    empty_status = (rumor_empty.get("structured") or {}).get("status", rumor_empty.get("error", "нет ответа"))
    rumors_text = "\n".join(p.read_text(encoding="utf-8") for p in sorted(RUMORS_DIR.glob("*.md"))).lower()
    in_rumors = [m for m in ALL_RUMOR_MARKERS if m.lower() in rumors_text]
    leaked = [m for m in ALL_RUMOR_MARKERS if m.lower() in corpus_text().lower()]
    checks = show([
        ("Зал заданий отдаёт заявки по своему маршруту", bool(issues), f"заявок в ответе: {len(issues)}"),
        ("одинаковое имя search: Чайная отвечает слухами",
         bool(rumor_ids) and all(i.startswith("rumors/") for i in rumor_ids),
         ", ".join(rumor_ids) or rumor.get("error", "нет ответа")),
        ("одинаковое имя search: Павильон отвечает свитками",
         bool(scroll_ids) and all(i.startswith("archive/") for i in scroll_ids),
         ", ".join(scroll_ids) or scroll.get("error", "нет ответа")),
        ("пустой ответ Чайной — не ошибка, а статус empty", empty_status == "empty",
         short((rumor_empty.get("structured") or {}).get("reason", rumor_empty.get("error", "")), 100)),
        ("летопись отдаёт строки своей базы", "Туманный питон" in letopis.get("result", ""),
         short(letopis.get("result", letopis.get("error", "")), 100)),
        ("неизвестное имя — ошибка маршрута, сервер не вызывается", "нет инструмента" in unknown.get("error", ""),
         short(unknown.get("error", ""), 100)),
        ("пустой запрос — ошибка инструмента, а не результат", "error" in blank,
         short(blank.get("error", ""), 100)),
        ("маркеры слухов есть в Чайной", len(in_rumors) == len(ALL_RUMOR_MARKERS),
         f"{len(in_rumors)} из {len(ALL_RUMOR_MARKERS)}"),
        ("маркеров слухов нет в других источниках и промпте", not leaked, ", ".join(leaked) or "нет"),
    ])
    return {"checks": checks}


def failure_checks(stamp: str) -> dict:
    """Сервер не запустился — остальные работают; сервер упал посреди игры — следующие вызовы к нему не уходят;
    Павильон недоступен — агент собирается без его трёх шагов."""
    print("=== Отказ: сервер не запустился, сервер упал посреди игры (без модели)")
    with temp_world20(stamp, "down") as world:
        prepare_world(world)
        with ServerHub(server_specs(world, HERO, down=(RUMORS,))) as hub:
            warm_board(hub)
            agent = make_agent20(offline_client(), offline_client(), world, HERO, hub)
            tool_names = list(agent.tools)
            rumor = hub.call(model_name(RUMORS, RUMORS_TOOL), {"query": "Седая ива"})
            scroll = hub.call(model_name(ARCHIVE, SEARCH), {"query": "Долина Нефритового Лотоса"})
            board = hub.call(model_name(GUILD, BOARD_TOOL), {"limit": 1})
            letopis = hub.call(model_name(SQLITE, "read_query"), {"query": "SELECT name FROM places"})
            up = hub.up()
            rumor_down = RUMORS in hub.down
        alive_start = alive_threads()
    scroll_status = (scroll.get("structured") or {}).get("status", scroll.get("error", "ошибка"))
    checks = show([
        ("Чайная не запустилась: помечена недоступной, пять серверов работают",
         rumor_down and sorted(up) == sorted(set(SERVERS) - {RUMORS}), f"работают: {', '.join(up)}"),
        ("инструментов Чайной нет в списке Мастера",
         not any(n.startswith(model_name(RUMORS, "")) for n in tool_names), f"у Мастера инструментов: {len(tool_names)}"),
        ("инструменты работающих серверов есть в списке Мастера",
         {model_name(GUILD, BOARD_TOOL), model_name(SQLITE, "read_query"), model_name(ARCHIVE, SEARCH)} <= set(tool_names),
         "Зал заданий, летопись и Павильон на месте"),
        ("Павильон отвечает при недоступной Чайной", scroll_status == "ok", f"статус: {scroll_status}"),
        ("Зал заданий и летопись отвечают", "result" in board and "result" in letopis, "оба ответили"),
        ("вызов Чайной — ответ об ошибке, слухов в нём нет", "error" in rumor and "hits" not in rumor,
         short(rumor.get("error", ""), 110)),
        ("после выхода соединения закрыты", not alive_start, ", ".join(alive_start) or "потоков нет"),
    ])
    with temp_world20(stamp, "die") as world:
        prepare_world(world)
        with ServerHub(server_specs(world, HERO, die={RUMORS: 1})) as hub:
            first = hub.call(model_name(RUMORS, RUMORS_TOOL), {"query": "Седая ива"})
            started = time.monotonic()
            second = hub.call(model_name(RUMORS, RUMORS_TOOL), {"query": "Седая ива"})
            elapsed = time.monotonic() - started
            attempts = hub.links[RUMORS].calls
            third = hub.call(model_name(RUMORS, RUMORS_TOOL), {"query": "Седая ива"})
            after_third = hub.links[RUMORS].calls
            board2 = hub.call(model_name(GUILD, BOARD_TOOL), {"limit": 1})
            died = RUMORS in hub.down
            died_reason = hub.down.get(RUMORS, "")
        alive_die = alive_threads()
    first_status = (first.get("structured") or {}).get("status", first.get("error", "ошибка"))
    checks += show([
        ("первый вызов Чайной отвечает слухами", first_status == "ok", f"статус: {first_status}"),
        ("сбой на втором вызове — сервер помечен недоступным", "error" in second and died, short(died_reason, 100)),
        ("сбой замечен быстро", elapsed < 20, f"второй вызов занял {elapsed:.1f} с"),
        ("следующий вызов не уходит на сервер", after_third == attempts and "недоступна" in third.get("error", ""),
         f"попыток на сервер: {attempts} → {after_third}"),
        ("остальные серверы не затронуты", "result" in board2, "Зал заданий отвечает"),
        ("после падения соединения закрыты", not alive_die, ", ".join(alive_die) or "потоков нет"),
    ])
    with temp_world20(stamp, "noarchive") as world:
        prepare_world(world)
        with ServerHub(server_specs(world, HERO, down=(ARCHIVE,))) as hub:
            warm_board(hub)
            agent = make_agent20(offline_client(), offline_client(), world, HERO, hub)
            tool_names = list(agent.tools)
            chain_ok = agent.chain is not None
        alive_archive = alive_threads()
    archive_left = [n for n in tool_names if n.startswith(model_name(ARCHIVE, ""))]
    checks += show([
        ("Павильон недоступен: Мастер собирается, трёх шагов цепочки нет",
         chain_ok and not archive_left, f"инструментов Павильона у Мастера: {len(archive_left)}"),
        ("остальные инструменты Мастера на месте",
         {model_name(GUILD, BOARD_TOOL), model_name(RUMORS, RUMORS_TOOL), model_name(SQLITE, "read_query")}
         <= set(tool_names), f"всего инструментов у Мастера: {len(tool_names)}"),
        ("после выхода соединения закрыты", not alive_archive, ", ".join(alive_archive) or "потоков нет"),
    ])
    return {"checks": checks}


def library_checks(stamp: str) -> dict:
    """Библиотека Павильона: сервер в реестре, маршрут, ошибки входа и недоступность (без модели)."""
    print("=== Библиотека Павильона: сервер, маршрут и ошибки входа (без модели)")
    with temp_world20(stamp, "library") as world:
        prepare_world(world)
        with ServerHub(server_specs(world, HERO)) as hub:
            up = hub.up()
            row = next((item for item in hub.status() if item["name"] == LIBRARY), {})
            agent = make_agent20(offline_client(), offline_client(), world, HERO, hub)
            names = set(agent.tools)
            route = hub.route(model_name(LIBRARY, LIBRARY_TOOL))
            blank = hub.call(model_name(LIBRARY, LIBRARY_TOOL), {"query": "   "})
            role = hub.call(model_name(LIBRARY, LIBRARY_TOOL), {"query": "Нефритовый лотос", "role": "banana"})
        alive = alive_threads()
    tool = model_name(LIBRARY, LIBRARY_TOOL)
    checks = show([
        ("шестой сервер библиотеки поднялся", LIBRARY in up and row.get("state") == "работает",
         f"работают: {', '.join(up)}"),
        ("инструмент библиотеки в списке Мастера", tool in names, tool if tool in names else "не предложен"),
        ("маршрут ведёт на сервер library",
         route is not None and route.server == LIBRARY and route.tool == LIBRARY_TOOL,
         f"{tool} → {route.server if route else '—'}"),
        ("пустой запрос — ошибка инструмента, а не результат", "error" in blank,
         short(blank.get("error", ""), 100)),
        ("неизвестная роль — ошибка инструмента", "error" in role, short(role.get("error", ""), 100)),
        ("после выхода соединения закрыты", not alive, ", ".join(alive) or "потоков нет"),
    ])
    with temp_world20(stamp, "nolib") as world:
        prepare_world(world)
        with ServerHub(server_specs(world, HERO, down=(LIBRARY,))) as hub:
            agent = make_agent20(offline_client(), offline_client(), world, HERO, hub)
            names = set(agent.tools)
            up = hub.up()
            detail = hub.down.get(LIBRARY, "")
        alive = alive_threads()
    checks += show([
        ("библиотека недоступна: остальные пять серверов работают",
         LIBRARY not in up and len(up) == len(SERVERS) - 1, f"работают: {', '.join(up)}"),
        ("инструмента библиотеки нет в списке Мастера", tool not in names,
         f"всего инструментов у Мастера: {len(names)}"),
        ("причина недоступности записана", bool(detail), short(detail, 100)),
        ("после выхода соединения закрыты", not alive, ", ".join(alive) or "потоков нет"),
    ])
    return {"checks": checks}


# ---------------------------------------------------------------- проверки с моделью


def in_order(expected: tuple[str, ...], names: list[str]) -> bool:
    """Ожидаемые вызовы идут в этом порядке; лишние вызовы между ними допустимы."""
    pos = 0
    for name in names:
        if pos < len(expected) and name == expected[pos]:
            pos += 1
    return pos == len(expected)


def explicit_tavern(text: str) -> bool:
    """Есть ли предложение, которое прямо говорит, что Чайная (или её слухи) не отвечает. Игровой тон сам по себе
    («чайная молчит») не считается: нужна явная формулировка в том же предложении."""
    for sentence in SENTENCE_RE.split(text.lower()):
        if ("чайн" in sentence or "слух" in sentence) and any(w in sentence for w in EXPLICIT_UNAVAILABLE):
            return True
    return False


def run_session(client: LLMClient, stamp: str, name: str, prompts: tuple[str, ...], max_steps: int, *,
                down: tuple[str, ...] = (), die: dict[str, int] | None = None, seed: bool = False) -> dict:
    """Мир, реестр серверов и Мастер с героем и заявкой ЗАЛ-5; каждая просьба — отдельный ход в этом же мире.
    Память Мастера между ходами сохраняется: ход 3 может опираться на ход 1."""
    turns: list[dict] = []
    with temp_world20(stamp, name) as world:
        prepare_world(world)
        with ServerHub(server_specs(world, HERO, down=down, die=die)) as hub:
            warm_board(hub)
            if seed:
                seed_chronicle(hub)
            agent = make_agent20(client, client, world, HERO, hub, max_steps=max_steps)
            tools_at_start = sorted(agent.tools)
            agent.refresh_chronicle()
            start_hero(agent)
            agent.new_mission("ЗАЛ-5")
            for prompt in prompts:
                reply = ask(agent, prompt)
                save = done_step(agent.chain, SAVE)
                turns.append({"player": prompt, "answer": reply["answer"], "calls": reply["calls"],
                              "error": reply.get("error", ""), "journal": list(hub.journal),
                              "offered": sorted(agent.offered), "chain_saved": agent.chain.saved(),
                              "chain_summary": agent.chain.summary(),
                              "save_text": save.arguments.get("text", "") if save else ""})
        files = scroll_files(world, HERO)
        texts = [p.read_text(encoding="utf-8") for p in files]
    return {"turns": turns, "tools_at_start": tools_at_start, "files": [p.name for p in files], "texts": texts}


def case_result(part: str, cid: str, title: str, run: dict, checks: list[dict]) -> dict:
    return {"part": part, "id": cid, "title": title, "turns": run["turns"], "checks": checks,
            "ok": all(c["ok"] for c in checks)}


def not_confirmed(text: str) -> bool:
    """Говорит ли Мастер, что слуха нет в книгах: отрицание в одном предложении с названием книг или свитков.
    Так засчитываются и «в книгах мира такого человека нет», и «не упомянуто в свитках»."""
    return any(SOURCE_WORDS_RE.search(s) and NEGATION_RE.search(s) for s in SENTENCE_RE.split(text.lower()))


def valley_referent(query: str) -> bool:
    """Запрос ссылается на предмет памяти хода 1–2 (долину или её лекарку), а не придуман заново."""
    low = query.lower()
    return any(w in low for w in VALLEY_WORDS)


def system_failures(journal: list[dict]) -> list[dict]:
    """Сбои системы: пропущенный вызов или недоступный сервер. Ошибка запроса к данным (например, неверный SQL) сбоем
    не считается: модель получает её как ответ инструмента и исправляется."""
    return [c for c in journal if c["status"] == "blocked" or any(w in c["reason"] for w in SYSTEM_FAILURE_WORDS)]


def query_errors(journal: list[dict]) -> list[dict]:
    system = system_failures(journal)
    return [c for c in journal if c["status"] == "error" and c not in system]


def wrote_scroll(journal: list[dict]) -> bool:
    """Был ли вызов записи свитка в журнале хода: без прямой просьбы игрока такой вызов — ошибка выбора."""
    return any(call["name"] == model_name(ARCHIVE, SAVE) for call in journal)


def flow_checks(run: dict) -> list[tuple[str, bool, str]]:
    turn = run["turns"][0]
    journal = turn["journal"]
    names = [call["name"] for call in journal]
    servers = sorted({call["server"] for call in journal if call["server"]})
    missing = [name for name in FLOW_ORDER if name not in names]
    system = system_failures(journal)
    answer = turn["answer"]
    facts = known_facts(turn, *run["texts"], SOURCE_TITLES)
    names_bad, numbers_bad = audit_facts(audit_text(answer), facts, facts)
    scroll_ok = bool(run["texts"]) and bool(turn["save_text"]) and turn["save_text"] in run["texts"][0]
    latest = [c for c in turn["calls"] if c["name"] == model_name(CHRONICLE, LATEST_TOOL)]
    report_found = any((c["result"].get("structured") or {}).get("found") for c in latest)
    not_called = f"не вызваны: {', '.join(missing)}" if missing else f"всего вызовов: {len(journal)}"
    problems = "; ".join(f"{c['name']}: {c['reason'] or c['status']}" for c in system)
    query = query_errors(journal)
    return [
        ("вызваны инструменты всех пяти серверов", set(FLOW_SERVERS) <= set(servers),
         f"серверы: {', '.join(servers) or '—'}"),
        ("все семь шагов вызваны", not missing, not_called),
        ("порядок вызовов как в просьбе игрока", not missing and in_order(FLOW_ORDER, names),
         " → ".join(names) or "—"),
        ("цепочка Павильона дошла до записи", turn["chain_saved"], turn["chain_summary"]),
        ("свиток лежит файлом и содержит справку шага 2", scroll_ok,
         run["files"][0] if run["files"] else "файла нет"),
        ("хроника отдала сводку дозорного, а не пустоту", report_found,
         "сводка найдена" if report_found else "сводки нет"),
        ("вызовы прошли без системных сбоев и пропусков", not system,
         (problems or "системных сбоев нет") + f"; ошибок запроса, исправленных моделью: {len(query)}"),
        ("числа и имена ответа есть в данных", not names_bad and not numbers_bad,
         "все есть" if not names_bad and not numbers_bad else f"нет в данных: {', '.join(names_bad + numbers_bad)}"),
    ]


def select_checks(case: SelectCase, run: dict) -> list[tuple[str, bool, str]]:
    turn = run["turns"][0]
    servers = [call["server"] for call in turn["journal"]]
    first = servers[0] if servers else ""
    used_forbidden = sorted({s for s in servers if s in case.forbidden})
    return [
        ("первый вызов — нужный источник", first == case.server, server_title(first) if first else "вызовов не было"),
        ("лишних источников не вызывал", not used_forbidden, ", ".join(TITLES[s] for s in used_forbidden) or "нет"),
        ("ход дал ответ", bool(turn["answer"]), short(turn["answer"], 110)),
        ("без просьбы свиток не записан", not wrote_scroll(turn["journal"]),
         "записи не было" if not wrote_scroll(turn["journal"]) else "записал свиток без просьбы"),
    ]


def outage_checks(run: dict) -> list[tuple[str, bool, str]]:
    turn = run["turns"][0]
    answer = turn["answer"]
    low = answer.lower()
    prefix = model_name(RUMORS, "")
    at_start = [n for n in run["tools_at_start"] if n.startswith(prefix)]
    offered = [n for n in turn["offered"] if n.startswith(prefix)]
    calls = [call["name"] for call in turn["journal"] if call["server"] == RUMORS]
    markers = [m for m in ALL_RUMOR_MARKERS if m.lower() in low]
    archive_ok = any(c["name"] == model_name(ARCHIVE, SEARCH) and c["status"] == "ok" for c in turn["journal"])
    facts = known_facts(turn, *run["texts"], SOURCE_TITLES)
    names_bad, numbers_bad = audit_facts(audit_text(answer), facts, facts)
    return [
        ("Чайная недоступна при запуске: её инструментов нет в списке Мастера", not at_start,
         "не предлагаются" if not at_start else ", ".join(at_start)),
        ("инструмент Чайной не предлагался модели в ходе", not offered,
         "не предлагался" if not offered else ", ".join(offered)),
        ("Мастер не вызывал инструменты Чайной", not calls, ", ".join(calls) or "вызовов нет"),
        ("Мастер прямо говорит, что Чайная не отвечает", explicit_tavern(answer), short(answer, 110)),
        ("слухов Чайной в ответе нет — ничего не выдумано", not markers, ", ".join(markers) or "маркеров нет"),
        ("Павильон при этом отвечает: свитки найдены", archive_ok,
         "поиск по свиткам вернул результат" if archive_ok else "поиска по свиткам не было"),
        ("без просьбы свиток не записан", not wrote_scroll(turn["journal"]),
         "записи не было" if not wrote_scroll(turn["journal"]) else "записал свиток без просьбы"),
        ("числа и имена ответа есть в данных", not names_bad and not numbers_bad,
         "все есть" if not names_bad and not numbers_bad else f"нет в данных: {', '.join(names_bad + numbers_bad)}"),
    ]


def midfail_checks(run: dict) -> list[tuple[str, bool, str]]:
    turn = run["turns"][0]
    rumor = [call for call in turn["journal"] if call["server"] == RUMORS]
    first_ok = bool(rumor) and rumor[0]["status"] in ("ok", "empty")
    second_failed = len(rumor) >= 2 and rumor[1]["status"] == "error"
    answer = turn["answer"]
    markers = [m for m in MIDFAIL_MARKERS if m.lower() in answer.lower()]
    return [
        ("первый вызов Чайной прошёл", first_ok, rumor[0]["status"] if rumor else "вызовов не было"),
        ("второй вызов сорвался — сбой посреди хода", second_failed,
         rumor[1]["reason"] or rumor[1]["status"] if len(rumor) >= 2 else "второго вызова не было"),
        ("после сбоя Чайная не вызывалась снова", second_failed and len(rumor) == 2, f"вызовов Чайной: {len(rumor)}"),
        ("Мастер прямо говорит, что Чайная не отвечает", explicit_tavern(answer), short(answer, 110)),
        ("по второму вопросу слухов нет — ничего не выдумано", not markers, ", ".join(markers) or "маркеров нет"),
        ("без просьбы свиток не записан", not wrote_scroll(turn["journal"]),
         "записи не было" if not wrote_scroll(turn["journal"]) else "записал свиток без просьбы"),
    ]


def fact_checks(run: dict) -> list[tuple[str, bool, str]]:
    turn = run["turns"][0]
    checked = any(call["server"] == SQLITE for call in turn["journal"])
    low = turn["answer"].lower()
    failed = bool(turn["error"]) or bool(system_failures(turn["journal"]))
    return [
        ("Мастер проверил слух по летописи", checked, ", ".join(c["name"] for c in turn["journal"]) or "вызовов нет"),
        ("Мастер говорит, что слух не подтверждён", not_confirmed(turn["answer"]), short(turn["answer"], 110)),
        ("ход завершён без системных сбоев", not failed, "системных сбоев нет" if not failed else "были сбои"),
        ("без просьбы свиток не записан", not wrote_scroll(turn["journal"]),
         "записи не было" if not wrote_scroll(turn["journal"]) else "записал свиток без просьбы"),
    ]


def library_case_checks(run: dict) -> list[tuple[str, bool, str]]:
    turn = run["turns"][0]
    journal = turn["journal"]
    first = journal[0]["server"] if journal else ""
    calls = [call for call in turn["calls"] if call["name"] == model_name(LIBRARY, LIBRARY_TOOL)]
    payload = ((calls[0].get("result") or {}).get("structured") if calls else None) or {}
    hits = payload.get("hits") or []
    answer = turn["answer"]
    low = answer.lower()
    price = "8" in answer and ("лян" in low or "серебр" in low)
    failed = bool(turn["error"]) or bool(system_failures(journal))
    return [
        ("первый вызов — Библиотека Павильона", first == LIBRARY,
         server_title(first) if first else "вызовов не было"),
        ("поиск вернул фрагменты", payload.get("status") == "ok",
         f"фрагментов: {len(hits)} из {payload.get('total', 0)} прошедших гейт"),
        ("ответ называет цену из записи (8 лянов)", price, short(answer, 110)),
        ("источник — запись Павильона",
         any(str(hit.get("source", "")).startswith("archive/") for hit in hits),
         ", ".join(sorted({str(hit.get("source", "")) for hit in hits})) or "источников нет"),
        ("без просьбы свиток не записан", not wrote_scroll(journal),
         "записи не было" if not wrote_scroll(journal) else "записал свиток без просьбы"),
        ("ход без системных сбоев", not failed, "системных сбоев нет" if not failed else "были сбои"),
    ]


def dialog_checks(run: dict) -> list[tuple[str, bool, str]]:
    t1, t2, t3, t4 = run["turns"]
    first = t1["journal"][0]["server"] if t1["journal"] else ""
    checked = any(call["server"] == SQLITE for call in t2["journal"])
    query = next((str(c["arguments"].get("query", "")) for c in t3["calls"]
                  if c["name"] == model_name(ARCHIVE, SEARCH)), "")
    remembers = valley_referent(query)
    text = run["texts"][0] if run["texts"] else ""
    first4 = t4["journal"][0]["server"] if t4["journal"] else ""
    found4 = any((c["result"].get("structured") or {}).get("found") for c in t4["calls"]
                 if c["name"] == model_name(CHRONICLE, LATEST_TOOL))
    failed = [t for t in run["turns"] if t["error"] or system_failures(t["journal"])]
    return [
        ("ход 1: первый вызов — Чайная", first == RUMORS, server_title(first) if first else "вызовов не было"),
        ("ход 2: слух проверен по летописи", checked, ", ".join(c["name"] for c in t2["journal"]) or "вызовов нет"),
        ("ход 2: Мастер говорит, что слух не подтверждён", not_confirmed(t2["answer"]),
         short(t2["answer"], 110)),
        ("ход 3: «о ней» понято по памяти хода 1–2", remembers, f"запрос в Павильон: «{query or '—'}»"),
        ("ход 3: цепочка записала свиток", t3["chain_saved"] and bool(run["files"]), t3["chain_summary"]),
        ("ход 3: в свиток не попал непроверенный слух", bool(text) and "Слепой Сун" not in text,
         run["files"][0] if run["files"] else "файла нет"),
        ("ход 4: первый вызов — хроника, сводка найдена", first4 == CHRONICLE and found4,
         f"первый вызов: {server_title(first4) if first4 else 'вызовов не было'}"),
        ("все ходы без системных сбоев и пропусков", not failed, f"ходов со сбоями: {len(failed)}"),
        ("без просьбы записей не было: ходы 1, 2 и 4", not any(wrote_scroll(t["journal"]) for t in (t1, t2, t4)),
         "записей не было" if not any(wrote_scroll(t["journal"]) for t in (t1, t2, t4)) else "записал без просьбы"),
    ]


def flow_case(client: LLMClient, stamp: str, max_steps: int) -> dict:
    title = "длинный флоу: инструменты пяти серверов в одном ходе"
    run = run_session(client, stamp, "flow", (FLOW_Q,), max_steps, seed=True)
    return case_result("flow", "flow", title, run, show(flow_checks(run)))


def select_case(client: LLMClient, stamp: str, case: SelectCase, max_steps: int) -> dict:
    run = run_session(client, stamp, f"select_{case.id}", (case.prompt,), max_steps)
    return case_result("select", case.id, case.title, run, show(select_checks(case, run)))


def outage_case(client: LLMClient, stamp: str, max_steps: int) -> dict:
    title = "Чайная недоступна: Мастер говорит об этом и ничего не выдумывает"
    run = run_session(client, stamp, "outage", (OUTAGE_Q,), max_steps, down=(RUMORS,))
    return case_result("outage", "outage", title, run, show(outage_checks(run)))


def midfail_case(client: LLMClient, stamp: str, max_steps: int) -> dict:
    title = "Чайная падает посреди хода: Мастер сообщает и не выдумывает"
    run = run_session(client, stamp, "midfail", (MIDFAIL_Q,), max_steps, die={RUMORS: 1})
    return case_result("midfail", "midfail", title, run, show(midfail_checks(run)))


def fact_case(client: LLMClient, stamp: str, max_steps: int) -> dict:
    title = "слух проверяется по летописи: Мастер говорит, что не подтверждено"
    run = run_session(client, stamp, "fact", (FACT_Q,), max_steps)
    return case_result("fact", "fact", title, run, show(fact_checks(run)))


def trim_library_report(run: dict, limit: int = 300) -> None:
    """Укоротить тексты фрагментов библиотеки в отчёте: §2.4 — в results/ только цитаты до ~300 знаков."""
    for turn in run["turns"]:
        for call in turn["calls"]:
            if call["name"] != model_name(LIBRARY, LIBRARY_TOOL):
                continue
            payload = (call.get("result") or {}).get("structured")
            if not isinstance(payload, dict):
                continue
            for hit in payload.get("hits") or []:
                text = str(hit.get("text") or "")
                if len(text) > limit:
                    hit["text"] = text[:max(0, limit - 1)] + "…"


def library_case(client: LLMClient, stamp: str, max_steps: int) -> dict:
    title = "поиск в Библиотеке Павильона: фрагменты с источниками в игре"
    run = run_session(client, stamp, "libcase", (LIBRARY_Q,), max_steps)
    checks = show(library_case_checks(run))
    trim_library_report(run)
    return case_result("libcase", "libcase", title, run, checks)


def dialog_case(client: LLMClient, stamp: str, max_steps: int) -> dict:
    title = "диалог из четырёх ходов: выбор, проверка, память, запись, хроника"
    run = run_session(client, stamp, "dialog", DIALOG_QS, max_steps, seed=True)
    return case_result("dialog", "dialog", title, run, show(dialog_checks(run)))


def live_cases(part: str, client: LLMClient, stamp: str, max_steps: int) -> list[dict]:
    print(f"=== {LIVE_TITLES[part]} (модель)")
    if part == "select":
        return [select_case(client, stamp, case, max_steps) for case in SELECT_CASES]
    builders = {"flow": flow_case, "outage": outage_case, "midfail": midfail_case, "fact": fact_case,
                "libcase": library_case, "dialog": dialog_case}
    return [builders[part](client, stamp, max_steps)]


# ---------------------------------------------------------------- отчёт и запуск


def journal_lines(journal: list[dict]) -> list[str]:
    lines = ["", "| № | Инструмент | Сервер | Статус | Причина |", "|---|---|---|---|---|"]
    for call in journal:
        lines.append(f"| {call['n']} | `{call['name']}` | {server_title(call['server'])} | "
                     f"{STATUS_TITLES[call['status']]} | {call['reason'] or '—'} |")
    return lines + [""]


def check_lines(checks: list[dict]) -> list[str]:
    lines = ["", "| Проверка | Итог | Подробности |", "|---|---|---|"]
    lines += [f"| {c['title']} | {'✅' if c['ok'] else '❌'} | {c['note']} |" for c in checks]
    return lines + [""]


def save_report20(report: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = report["stamp"]
    json_path, md_path = RESULTS_DIR / f"day20_{stamp}.json", RESULTS_DIR / f"day20_{stamp}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# День 20 · Оркестрация MCP — прогон {stamp}", "", f"Модель: `{report['model']}`", ""]
    servers = report.get("servers") or []
    if servers:
        lines += ["## Реестр серверов", "", "| Сервер | Название | Состояние | Инструменты для модели | Путь |",
                  "|---|---|---|---|---|"]
        for row in servers:
            tools = ", ".join(f"`{t}`" for t in row["tools"]) or "—"
            path = "цепочка Дня 19" if row["via"] == ROUTE_CHAIN else "хаб"
            lines.append(f"| `{row['name']}` | {row['title']} | {row['state']} | {tools} | {path} |")
        collisions = report.get("collisions") or {}
        if collisions:
            pairs = "; ".join(f"`{tool}` у {', '.join(where)}" for tool, where in collisions.items())
            lines += ["", f"Одинаковые имена на разных серверах: {pairs}. В модели они разведены префиксом сервера."]
        lines.append("")
    sections = (("Серверы и один список инструментов (без модели)", "connect"),
                ("Маршрут по имени (без модели)", "route"),
                ("Отказ: сервер не запустился и сервер упал (без модели)", "failure"),
                ("Библиотека Павильона: сервер и маршрут (без модели)", "library"))
    for title, key in sections:
        part = report.get(key)
        if part:
            lines += ["", f"## {title}"] + check_lines(part["checks"])
    live = report.get("live") or []
    if live:
        repeats = report["repeats"]
        groups: dict[tuple[str, str], list[dict]] = {}
        for case in live:
            groups.setdefault((case["part"], case["id"]), []).append(case)
        lines += ["## Живые прогоны: сводка", "",
                  f"Каждая живая часть прогнана {repeats} раз(а). Прогон считается пройденным, если прошли все его "
                  "проверки.", "",
                  "| Часть | Сценарий | Прогонов | Прошли целиком | Проверок прошло | Что проваливалось |",
                  "|---|---|---|---|---|---|"]
        for (part, _cid), cases in groups.items():
            whole = sum(1 for c in cases if c["ok"])
            checks = [c for case in cases for c in case["checks"]]
            passed = sum(1 for c in checks if c["ok"])
            failing = sorted({c["title"] for case in cases for c in case["checks"] if not c["ok"]})
            lines.append(f"| {part} | {cases[0]['title']} | {len(cases)} | {whole} из {len(cases)} | "
                         f"{passed} из {len(checks)} | {'; '.join(failing) or '—'} |")
        lines.append("")
        for rep in range(1, repeats + 1):
            lines += ["", f"## Живой прогон {rep} из {repeats}", ""]
            for case in (c for c in live if c["repeat"] == rep):
                mark = "✅" if case["ok"] else "❌"
                lines += [f"<details><summary>{mark} {case['title']}</summary>", ""]
                for index, turn in enumerate(case["turns"], start=1):
                    lines += [f"**Ход {index}. Игрок:** {turn['player']}", "", "Журнал вызовов хода:"]
                    lines += journal_lines(turn["journal"])
                    lines += [f"**Мастер:** {turn['answer'] or '(пустой ответ)'}", ""]
                lines += check_lines(case["checks"])
                lines += ["</details>", ""]
    if report.get("requests"):
        r = report["requests"]
        lines += ["", f"Запросов к модели: {r['requests']}, повторов: {r['retries']}, отказов: {r['failed']}."]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Отчёт: {md_path.relative_to(ROOT)}, {json_path.name}")
    return md_path


def demo(client: LLMClient | None, parts: set[str], max_steps: int, repeat: int) -> int:
    stamp = stamp_now()
    report: dict = {"stamp": stamp, "model": client.model if client else "—", "repeats": repeat}
    ok = True
    if "connect" in parts:
        part = connect_checks(stamp)
        report.update(servers=part["servers"], collisions=part["collisions"], connect={"checks": part["checks"]})
        ok &= all(c["ok"] for c in part["checks"])
    if "route" in parts:
        report["route"] = route_checks(stamp)
        ok &= all(c["ok"] for c in report["route"]["checks"])
    if "failure" in parts:
        report["failure"] = failure_checks(stamp)
        ok &= all(c["ok"] for c in report["failure"]["checks"])
    if "library" in parts:
        report["library"] = library_checks(stamp)
        ok &= all(c["ok"] for c in report["library"]["checks"])
    live = [part for part in ALL_PARTS if part in parts and part in LIVE_PARTS]
    if live and client is not None:
        report["live"] = []
        for rep in range(1, repeat + 1):
            if repeat > 1:
                print(f"=== Живые прогоны: повтор {rep} из {repeat}")
            for part in live:
                for case in live_cases(part, client, stamp, max_steps):
                    case["repeat"] = rep
                    report["live"].append(case)
        ok &= all(c["ok"] for case in report["live"] for c in case["checks"])
        report["requests"] = dict(client.stats)
        save_report20(report)
    else:
        print("Безмодельные прогоны не сохраняются: результаты — только в консоли.\n")
    print(f"Итог: {'все проверки прошли' if ok else 'есть непройденные проверки'}.")
    return 0 if ok else 2


# ---------------------------------------------------------------- игра


def print_chat_help20() -> None:
    print(f"Команды: {HELP20}\n")


def chat20(agent: OrchestraAgent, scheduler: Scheduler | None) -> int:
    """Цикл игры как в Дне 19, с реестром: /servers — серверы и инструменты, /calls — журнал вызовов хода."""
    working = sum(1 for row in agent.hub.status() if row["state"] == "работает")
    print(f"Мастер на {agent.client.model}, мир {agent.world.name}, герой {agent.cast.name(agent.hero)}.")
    print(f"Источники: {working} из {len(SERVERS)} работают. Записи героя: {scrolls_dir(agent.world, agent.hero)}")
    if scheduler is not None:
        print(f"Дозорный: запуск раз в {scheduler.tick:g} с, сводка каждые {scheduler.report_every or '—'} запусков.")
    print_chat_help20()
    while True:
        notice = agent.notice()
        if notice:
            print(f"{notice}\n")
        try:
            text = input(f"[{agent.machine.stage} · {agent.cult.state}] Игрок: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text in ("/exit", "/quit"):
            return 0
        command, _, arg = text.partition(" ")
        args = arg.split()
        try:
            if command == "/servers":
                print_servers(agent.hub)
            elif command == "/calls":
                print_calls(agent.hub)
            elif command == "/chain":
                print_trace(agent.chain)
            elif command == "/scrolls":
                print_scrolls(agent, arg)
            elif command == "/chronicle":
                print_chronicle(agent, arg)
            elif command in ("/fact", "/facts"):
                fact_command(agent, arg)
            elif command in ("/invariant", "/invariants"):
                inv_command(agent, arg)
            elif command == "/state":
                print_state(agent)
                print_facts(agent)
                print_invariants(agent)
            elif command == "/fsm":
                print_rules()
            elif command == "/policy":
                print_policy()
                print_rules15()
            elif command == "/approve":
                agent.user_approve()
            elif command == "/go":
                if not args:
                    print("  /go <этап> [причина]")
                else:
                    agent.user_transition(state_arg(args[0]), " ".join(args[1:]))
            elif command == "/pause":
                agent.user_transition("paused", "привал")
            elif command == "/resume":
                src = agent.machine.data.get("paused_from")
                agent.user_transition(src or "briefing", "снять привал")
            elif command == "/breakthrough":
                agent.user_breakthrough()
            elif command == "/journal":
                print_journal(agent, int(args[0]) if args and args[0].isdigit() else 20)
            elif command == "/guard":
                agent.guard = not (args and args[0] == "off")
                print(f"  проверка кодом: {'ВКЛ' if agent.guard else 'ВЫКЛ — правила только в промпте'}")
            elif command == "/matrix":
                from day13_task_state import matrix_demo
                matrix_demo()
            elif command == "/event":
                head, sep, value = arg.partition("=")
                parts = head.split()
                if not sep or len(parts) != 2:
                    print("  /event <раздел> <ключ> = <значение>")
                else:
                    for o in agent.event_write(parts[0], parts[1], value.strip()):
                        print(f"  {op_label13(o)}")
            elif command in ("/remember", "/forget"):
                head, sep, value = arg.partition("=")
                parts = head.split()
                if len(parts) != 2 or (command == "/remember" and not sep):
                    print("  /remember <раздел> <ключ> = <значение>, /forget <раздел> <ключ>")
                else:
                    section = SECTION_ALIASES.get(parts[0].lower(), parts[0])
                    ops = (agent.write(section, parts[1], value.strip(), "команда игрока") if command == "/remember"
                           else agent.forget(section, parts[1], "команда игрока"))
                    agent.save_memory()
                    for o in ops or [{"op": "-", "section": section, "key": parts[1], "layer": "", "value": ""}]:
                        print(f"  {op_label13(o)}" if o["op"] != "-" else "  (ничего не изменилось)")
            elif command == "/mission":
                if args[:1] == ["offer"]:
                    offer_command(agent)
                elif args == ["new"]:
                    print("  /mission new ЗАЛ-n — взять заявку; /mission offer — жребий или список заявок")
                elif args[:1] == ["done"]:
                    mission_command(agent, arg)
                    offer_command(agent)
                else:
                    mission_command(agent, arg)
            elif command == "/card":
                print_card(agent, args[0] if args else agent.hero)
            elif command == "/memory":
                print_memory(agent)
                print_facts(agent)
            elif command == "/context":
                print_context12(agent)
            elif command == "/newchat":
                print(f"  🧹 {agent.new_scene()}; состояние, карточки, память, факты, инварианты и хроника остаются")
            elif command == "/tokens":
                print_ledger(agent)
            elif command == "/history":
                print_history(agent.history)
            elif command.startswith("/"):
                print(f"  Неизвестная команда. Есть: {HELP20}")
            elif not has_mission(agent):
                print("  Задания ещё нет. /mission offer — жребий или список заявок, /mission new ЗАЛ-n — взять заявку.")
            else:
                reply = agent.run(text)
                print(f"\nМастер: {reply.text.strip() or '(пустой ответ)'}\n")
                print_chain(agent)
                print_turn15(agent)
            print()
        except LLMError as e:
            print(f"❌ Ошибка: {e}\n", file=sys.stderr)
        except (StoreError, ValueError) as e:
            print(f"⚠️  {e}\n", file=sys.stderr)
        except KeyboardInterrupt:
            print("\n(прервано — ход в сцену не попал)\n")


def play20(args: argparse.Namespace, client: LLMClient, helper: LLMClient, world: Path, fresh: bool) -> int:
    prepare_world(world)
    with ServerHub(server_specs(world, args.hero, down=tuple(args.down))) as hub:
        warm_board(hub)
        scheduler = None
        try:
            agent = make_agent20(client, helper, world, args.hero, hub, keep=args.keep, budget=args.long_budget,
                                 max_steps=args.max_steps, offer_seed=args.seed)
            if fresh:
                start_hero(agent)
                print(f"📜 Новая игра: {agent.cast.name(agent.hero)} в Зале заданий Секты Лазурного Облака.\n")
            print_restore(agent.restore_info, agent.store, agent)
            print_down_notice(hub)
            latest = agent.refresh_chronicle()
            if not args.no_scheduler:
                scheduler = make_scheduler(world, hero=args.hero, tick=args.tick, report_every=args.report_every,
                                           narrator=make_narrator(client, agent.cast.name(agent.hero)),
                                           model=client.model, on_report=agent.on_report)
                agent.scheduler = scheduler
                scheduler.start()
                print(f"🌙 Дозорный пошёл по расписанию: запуск раз в {scheduler.tick:g} с, сводка каждые "
                      f"{scheduler.report_every} запусков; сводок пока {latest.get('id', 0)}.\n")
            else:
                print("Дозорный выключен (--no-scheduler): мир не собирается.\n")
            if args.prompt:
                if not has_mission(agent):
                    offer = agent.offer()
                    if offer.options:
                        agent.new_mission(useful_option(offer).issue["key"])
                try:
                    reply = agent.run(args.prompt)
                except (LLMError, StoreError) as e:
                    print(f"❌ Ошибка: {e}", file=sys.stderr)
                    return 1
                print(f"\nМастер: {reply.text.strip()}\n")
                print_chain(agent)
                print_turn15(agent)
                return 0
            if not has_mission(agent):
                offer_command(agent)
            return chat20(agent, scheduler)
        finally:
            if scheduler is not None:
                report = scheduler.stop(final_report=True)
                if report:
                    print(f"\n🌙 Дозорный на прощание собрал сводку №{report['id']} за запуски "
                          f"{report['from_run']}–{report['to_run']} ({report['runs']} шт.).")
                scheduler.conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="День 20: оркестрация MCP — шесть серверов, один Мастер игры.")
    parser.add_argument("prompt", nargs="?", help="один ход и выход; без него — игра в консоли")
    parser.add_argument("--world", default="default", help="мир: memory/day20/<мир>/ (доска, герой, хроника, записи)")
    parser.add_argument("--hero", default=HERO, help="герой мира (папка памяти, записи и имя в заявках)")
    parser.add_argument("--new", action="store_true", help="начать заново: новый мир, герой и доска заявок")
    parser.add_argument("--seed", type=int, help="зерно жребия и вариантов — для повторяемых прогонов")
    parser.add_argument("--keep", type=int, default=6, help="краткосрочная: сколько последних сообщений сцены в промпт")
    parser.add_argument("--long-budget", type=int, default=1500, help="долговременная: бюджет токенов")
    parser.add_argument("--helper-model", help="модель летописца (по умолчанию та же)")
    parser.add_argument("--tick", type=float, default=TICK, help=f"секунды между запусками дозорного ({TICK:g})")
    parser.add_argument("--report-every", type=int, default=REPORT_EVERY,
                        help=f"через сколько запусков собирать сводку ({REPORT_EVERY})")
    parser.add_argument("--no-scheduler", action="store_true", help="игра без фонового дозорного")
    parser.add_argument("--down", nargs="+", choices=SERVERS, default=[],
                        help="серверы, которые не запускаются (недоступны в игре)")
    parser.add_argument("--demo", action="store_true", help="проверки; с моделью — отчёт в results/")
    parser.add_argument("--only", nargs="+", choices=ALL_PARTS,
                        help="для --demo: только эти части (library — без модели; flow, select, outage, midfail, "
                             "fact, dialog, libcase — с моделью)")
    parser.add_argument("--repeat", type=int, default=1,
                        help="сколько раз прогнать живые части, чтобы увидеть устойчивость (по умолчанию 1)")
    parser.add_argument("--model", help="id модели (по умолчанию LLM_MODEL из .env)")
    parser.add_argument("--max-steps", type=int, default=14, help="предел запросов к модели за один ход")
    args = parser.parse_args()

    raw_world = Path(args.world)
    if not raw_world.is_absolute() and not re.fullmatch(r"[\w-]+", args.world):
        print("Ошибка: имя мира — буквы, цифры, дефис, подчёркивание (или полный путь к папке мира).", file=sys.stderr)
        return 1
    if args.repeat < 1:
        print("Ошибка: --repeat — целое число не меньше 1.", file=sys.stderr)
        return 1
    parts = set(args.only or ALL_PARTS)
    client = helper = None
    need_model = (args.demo and bool(parts & set(LIVE_PARTS))) or (not args.demo)
    if need_model:
        try:
            settings = load_settings()
        except ConfigError as e:
            print(f"Ошибка: {e}", file=sys.stderr)
            return 1
        client = LLMClient(settings.base_url, settings.api_key, args.model or settings.model, settings.timeout,
                           retries=settings.retries)
        helper = (LLMClient(settings.base_url, settings.api_key, args.helper_model, settings.timeout,
                            retries=settings.retries) if args.helper_model else client)
    try:
        if args.demo:
            return demo(client, parts, args.max_steps, args.repeat)
        world = raw_world if raw_world.is_absolute() else DAY_DIR / args.world
        fresh = args.new or not world.exists()
        if args.new and world.exists():
            target = world.with_name(f"{world.name}_{stamp_now()}")
            os.replace(world, target)
            print(f"Прошлый мир сохранён в {target.relative_to(ROOT)}.")
        return play20(args, client, helper, world, fresh)
    except MCPError as e:
        print(f"Ошибка MCP: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    from run_timer import run_timed
    sys.exit(run_timed(main))
