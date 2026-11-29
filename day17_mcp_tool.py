"""День 17. Первый инструмент MCP: Мастер игры получает заявки из собственного MCP-сервера.

Мастер Дня 15 (`MemoryAgent`) подключает наш сервер `guild_server.py` — «Зал заданий» Секты Лазурного Облака,
mock API трекера заявок. Что нового:

    guild_server.py — MCP-сервер на SDK `mcp` (FastMCP, stdio). Заявки лежат в базе мира (SQLite, `--db`) и видны
                      всем героям мира: `find_missions` читает их с актуальными статусами, `set_mission_status`
                      переводит заявку в «взята», «на доску» или «сдана». Статус меняет только приложение;
    BoardAgent      — `MemoryAgent` Дня 15 с клиентом сервера (`MCPConnection` Дня 16):
                      · модель сама вызывает `find_missions`, когда игрок спрашивает о заказах;
                      · задание предлагается жребием или списком на выбор с пояснением, что награда даст герою;
                      · заявку берёт игрок (`/mission new ЗАЛ-n`): приложение переводит её в «взята» атомарно, так что два
                        героя не возьмут одну заявку. `/mission done` до сдачи возвращает заявку на доску, а сдача по
                        сценарию (автомат дошёл до «done») делает её «сдана»;
                      · страж исхода Дня 13 работает и для заявок: регулярка исхода строится по цели заявки.

Предложение звучит в начале игры, по `/mission offer` и после сдачи задания. Без задания ход не идёт.
Мастер заявки не берёт: задание начинает игрок или жребий.

    python day17_mcp_tool.py                          # игра: новая или продолжение; без задания — жребий или список
    python day17_mcp_tool.py --new                    # начать заново (новая база заявок)
    python day17_mcp_tool.py --seed 7                 # зерно жребия и вариантов — повторяемое предложение
    python day17_mcp_tool.py --demo --only connect    # соединение, инструменты, прямые вызовы — без модели
    python day17_mcp_tool.py --demo --only mission    # взятие, возврат и сдача заявки через агента — без модели
    python day17_mcp_tool.py --demo --only offer      # жребий и список на выбор — без модели
    python day17_mcp_tool.py --demo --only race       # два героя за одной заявкой — без модели
    python day17_mcp_tool.py --demo --only guard      # страж исхода для заявок — без модели
    python day17_mcp_tool.py --demo                   # все части, в том числе игровой ход с моделью; отчёт в results/

Безмодельные проверки ничего не сохраняют: результаты печатаются в консоль. Отчёт в results/ пишет прогон с моделью.
"""
import argparse
import json
import os
import random
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from config import ConfigError, load_settings
from day6_agent import short
from day7_memory import MEMORY_DIR, ROOT, StoreError, print_history, print_restore
from day8_tokens import print_ledger
from day9_compression import watch_retries
from day11_memory_layers import (GAME_TOOLS, MISSIONS, NO_MISSION, SECTION_ALIASES, mission_command, print_memory,
                                 stamp_now)
from day12_personalization import print_card, print_context12
from day13_task_state import (QuestSpec, forms_need, op_label as op_label13, outcome_for_goal, outcome_told,
                              print_journal, print_policy, print_rules, print_state, qi_need, seed_quest_hero,
                              state_arg)
from day14_invariants import inv_command, print_invariants
from day15_staleness import (HELP as HELP15, MemoryAgent, fact_command, matrix_demo, on_event as day15_event,
                             print_facts, print_rules15, print_turn15)
from day16_mcp import MCPConnection, MCPError, audit_facts, mcp_tools
from llm_client import LLMClient, LLMError

RESULTS_DIR = ROOT / "results"
DAY_DIR = MEMORY_DIR / "day17"
SERVER_PATH = ROOT / "guild_server.py"
SERVER_LOG = DAY_DIR / "server.log"
SERVER_NAME = "guild"
BOARD_TOOL = "find_missions"
STATUS_TOOL = "set_mission_status"
MODEL_TOOL_NAME = f"mcp__{SERVER_NAME}__{BOARD_TOOL}"  # так инструмент видит модель: mcp__<сервер>__<инструмент>
BOARD_LIMIT = 20  # сколько заявок брать за раз; у сервера тот же предел
QI_PER_PILL = 30  # ци за одну пилюлю собирания ци, как в наградах QUESTS Дня 13 (две пилюли — 60)
STATUS_TITLES = {"open": "открыта", "taken": "взята", "done": "сдана"}
ALL_PARTS = ("connect", "mission", "offer", "race", "guard", "game")
TICKET_KEY = re.compile(r"ЗАЛ-\d+")
NAME_RE = re.compile(r"[\w-]+")
ARMOR_WORDS = ("доспех", "рубах", "панцир", "брон")
HERO = "luchen"
RIVAL = "hong"  # второй герой мира, для проверки гонки за заявку
HELP17 = "/mission offer — жребий или список заявок, /mission new ЗАЛ-n — взять заявку, " + HELP15


def ticket_key(text: str) -> str | None:
    """Ключ заявки в русской записи, как у сервера: ЗАЛ-5. Латинскую ZAL и строчные буквы тоже принимаем."""
    key = text.strip().upper().replace("ZAL", "ЗАЛ")
    return key if TICKET_KEY.fullmatch(key) else None


def ticket_card(ticket: dict) -> dict[str, str]:
    """Карточка задания из заявки: разделы те же, что у заданий Дня 11, плюс ключ заявки и опасность."""
    return {"заявка": ticket["key"], "заказчик": ticket["customer"], "цель": ticket["goal"],
            "место": ticket["place"], "срок": ticket["deadline"], "награда": ticket["reward"],
            "опасность": f"{ticket['danger']} из 10"}


def first_int(text: str) -> int:
    match = re.search(r"\d+", text or "")
    return int(match.group()) if match else 0


def has_mission(agent: MemoryAgent) -> bool:
    return agent.mission.title != NO_MISSION


# ---------------------------------------------------------------- что герою нужно сейчас


def usefulness(issue: dict, needs: dict) -> tuple[int, list[str]]:
    """Насколько награда нужна герою сейчас: сумма весов и пояснения. Недостающая форма весит больше всего:
    без неё прорыв не наступит."""
    kinds = {item["kind"] for item in issue["reward_items"]}
    score, lines = 0, []
    if "form" in kinds and needs["forms_short"]:
        score += 3
        lines.append(f"даст недостающую форму: до прорыва не хватает {needs['forms_short']}")
    if "qi" in kinds and needs["qi_short"]:
        score += 2
        lines.append(f"ци: до ступени не хватает {needs['qi_short']}, пилюли ускорят накопление")
    if "breakthrough" in kinds and (needs["qi_short"] or needs["forms_short"]):
        score += 2
        lines.append("поможет переступить ступень, когда ци и формы наберутся")
    if "technique" in kinds and needs["forms_short"]:
        score += 1
        lines.append("новая техника пригодится в бою, но прорыву не поможет")
    if issue["reward_silver"] and needs["silver"] < 50:
        score += 1
        lines.append(f"серебра сейчас {needs['silver']} лянов, на снаряжение мало")
    if "gear" in kinds and not needs["armor"]:
        score += 1
        lines.append("доспеха у героя нет")
    if "stone" in kinds and not needs["stones"]:
        score += 1
        lines.append("духовных камней нет, а на пилюли из лавок они нужны")
    return score, lines


# ---------------------------------------------------------------- сервер заявок и агент


@dataclass(frozen=True)
class Option:
    label: str  # подпись: Безопасное, Выгодное, Полезное для вас, Жребий
    issue: dict
    useful: tuple[str, ...]  # что в этой награде полезно герою сейчас


@dataclass(frozen=True)
class Offer:
    mode: str  # random — жребий (одна заявка берётся сразу), choice — список на выбор, empty — заявок нет
    options: tuple[Option, ...]


def useful_option(offer: Offer) -> Option:
    """Вариант, который проще всего взять игроку: «Полезное для вас», а если его нет — первый."""
    return next((o for o in offer.options if o.label == "Полезное для вас"), offer.options[0])


def open_board(db: Path) -> MCPConnection:
    """Сервер заявок одного мира: база лежит в папке мира и общая для всех героев этого мира."""
    return MCPConnection(SERVER_NAME, sys.executable, [str(SERVER_PATH), "--db", str(db)], SERVER_LOG)


@contextmanager
def fresh_board(stamp: str, name: str):
    """Заявки в отдельной базе, которая удаляется после проверки: каждая проверка начинается с полной доски."""
    folder = DAY_DIR / f"tmp_{stamp}_{name}"
    try:
        with open_board(folder / "board.sqlite") as board:
            yield board, folder / "board.sqlite"
    finally:
        shutil.rmtree(folder, ignore_errors=True)


class BoardAgent(MemoryAgent):
    """`MemoryAgent` Дня 15 с Залом заданий. Клиент сервера нужен четырём вещам: модель смотрит заявки, приложение
    предлагает задания и ведёт их статусы (взята, сдана, возвращена на доску), страж исхода берёт условия заявки."""

    def __init__(self, client: LLMClient, tools, root: Path, *, board: MCPConnection, offer_seed: int | None = None,
                 **kwargs):
        self.board = board
        self.offer_rng = random.Random(offer_seed)  # жребий и варианты; отдельно от костей прорыва
        self.specs: dict[str, QuestSpec] = {}  # страж исхода по заявкам: строится один раз на заявку
        super().__init__(client, tools, root, **kwargs)

    def call_board(self, tool: str, arguments: dict) -> dict:
        """Вызов сервера из приложения. Ошибки — ValueError с текстом, который увидит игрок."""
        try:
            out = self.board.call(tool, arguments)
        except MCPError as e:
            raise ValueError(str(e)) from e
        if out["is_error"]:
            raise ValueError(out["text"].removeprefix(f"Error executing tool {tool}: "))
        return out["structured"] or {}

    def list_issues(self, arguments: dict) -> list[dict]:
        return self.call_board(BOARD_TOOL, arguments).get("issues") or []

    def fetch_ticket(self, key: str) -> dict:
        issues = self.list_issues({"key": key, "status": "any"})
        if not issues:
            raise ValueError(f"нет заявки {key}")
        return issues[0]

    def free_tickets(self) -> list[dict]:
        """Открытые заявки мира, которые никто не взял: взятые любым героем сюда не попадают."""
        return [t for t in self.list_issues({"status": "open", "limit": BOARD_LIMIT})
                if t["summary"] != self.mission.title]

    def hero_needs(self) -> dict:
        """Что герою нужно сейчас: ци и формы из автомата развития, серебро, камни и доспех из снаряжения."""
        data = self.cult.data
        gear = {k: str(e.get("value", "")) for k, e in self.section("gear").items()}
        return {
            "qi_short": max(qi_need(data["realm"], data["stage"]) - data["qi"], 0),
            "forms_short": max(forms_need(data["realm"], data["stage"]) - data["forms"], 0),
            "silver": next((first_int(v) for k, v in gear.items() if "серебр" in k), 0),
            "stones": next((first_int(v) for k, v in gear.items() if "камн" in k), 0),
            "armor": any(w in f"{k} {v}".lower() for k, v in gear.items() for w in ARMOR_WORDS),
        }

    def offer(self) -> Offer:
        """Жребий (случайная открытая заявка) или список из трёх: безопасная, выгодная и полезная герою сейчас.
        Ничего не записывает: взятие — отдельным шагом (`new_mission`)."""
        pool = self.free_tickets()
        if not pool:
            return Offer("empty", ())
        needs = self.hero_needs()
        rng = self.offer_rng

        def option(label: str, ticket: dict) -> Option:
            return Option(label, ticket, tuple(usefulness(ticket, needs)[1]))

        if rng.random() < 0.5:
            return Offer("random", (option("Жребий", rng.choice(pool)),))
        shuffled = rng.sample(pool, len(pool))  # при равенстве выбор зависит от жребия
        picks = [("Безопасное", min(shuffled, key=lambda t: t["danger"]))]
        rest = [t for t in shuffled if t is not picks[0][1]]
        if rest:
            picks.append(("Выгодное", max(rest, key=lambda t: t["value"])))
            rest = [t for t in rest if t is not picks[1][1]]
        best = max((usefulness(t, needs)[0] for t in rest), default=0)
        if best:
            picks.append(("Полезное для вас", rng.choice([t for t in rest if usefulness(t, needs)[0] == best])))
            rest = [t for t in rest if t is not picks[2][1]]
        while len(picks) < 3 and rest:
            picks.append(("Ещё одна", rest.pop(rng.randrange(len(rest)))))
        return Offer("choice", tuple(option(label, t) for label, t in picks))

    def ticket_key_of_mission(self) -> str | None:
        entry = self.section("mission").get("заявка")
        return entry["value"] if entry else None

    def set_status(self, key: str, to: str) -> dict:
        """Смена статуса заявки от имени героя. Отказ сервера (уже взята, чужая заявка) — ValueError."""
        return self.call_board(STATUS_TOOL, {"key": key, "to": to, "holder": self.hero})

    def new_mission(self, title, card=None, source="игра (карточка задания)"):
        """Команда /mission new ЗАЛ-n: заявка становится заданием. Название и карточка берутся из её полей, а заявка
        переходит в «взята» атомарно: если другой герой взял её раньше, здесь будет отказ. Любое другое название
        задания — как в Дне 11 и 13."""
        key = ticket_key(title)
        if card is not None or not key:
            return super().new_mission(title, card, source)
        ticket = self.fetch_ticket(key)
        if ticket["status"] != "open":
            raise ValueError(f"заявка {key} не открыта: статус «{STATUS_TITLES[ticket['status']]}»"
                             + (f", её взял {ticket['holder']}" if ticket["holder"] else ""))
        if self.mission.title == ticket["summary"]:
            raise ValueError(f"заявка {key} «{ticket['summary']}» уже в работе")
        self.set_status(key, "taken")
        try:
            return super().new_mission(ticket["summary"], ticket_card(ticket), source)
        except Exception:
            self.set_status(key, "open")  # откат: заявка возвращается на доску
            raise

    def done_mission(self, status: str = "done"):
        key = self.ticket_key_of_mission()
        m = super().done_mission(status)
        if key:
            self.release_ticket(key)  # закрыто до сдачи: заявка снова доступна всем
        return m

    def mission_done(self, entry) -> None:
        key = self.ticket_key_of_mission()
        super().mission_done(entry)
        if key:
            self.finish_ticket(key)  # автомат дошёл до «done»: заявка сдана

    def finish_ticket(self, key: str) -> None:
        self.update_ticket(key, "done", "сдана")

    def release_ticket(self, key: str) -> None:
        self.update_ticket(key, "open", "возвращена на доску: задание закрыто без сдачи")

    def update_ticket(self, key: str, to: str, note: str) -> None:
        try:
            ticket = self.fetch_ticket(key)
            if (ticket["status"], ticket["holder"]) != ("taken", self.hero):
                return  # заявка уже сдана или не наша: доску не трогаем
            self.set_status(key, to)
        except ValueError as e:
            print(f"  ⚠️  заявка {key}: статус на доске не обновлён — {e}")
            return
        print(f"  📋 заявка {key} {note}")

    def derived_quest_spec(self) -> QuestSpec | None:
        """Страж исхода для заявки Зала: регулярка строится по её цели, награда в ци — за пилюли собирания ци."""
        key = self.ticket_key_of_mission()
        if not key:
            return None
        if key not in self.specs:
            try:
                ticket = self.fetch_ticket(key)
            except ValueError:
                return None  # сервер недоступен: страж в этом ходе не работает, игра не падает
            qi = sum(QI_PER_PILL * (first_int(item["name"]) or 1) for item in ticket["reward_items"]
                     if item["kind"] == "qi")
            self.specs[key] = QuestSpec(key, qi, outcome_for_goal(ticket["goal"]))
        return self.specs[key]


def on_event17(kind: str, data: dict) -> None:
    """Вызовы инструментов MCP печатаем с 🔌: видно, что ответ пришёл с сервера, а не из правил игры."""
    if kind == "tool" and data["name"].startswith("mcp__"):
        result = data["result"]
        keys = [i["key"] for i in ((result.get("structured") or {}).get("issues") or [])]
        print(f"  🔌 {data['name']}({short(data['arguments'])}) → "
              + (f"заявки {', '.join(keys)}" if keys else short(result, 200)))
    else:
        day15_event(kind, data)


def offline_client() -> LLMClient:
    """Клиент для проверок без модели: агент собирается, но запросов к модели не уходит."""
    return LLMClient("http://127.0.0.1:9", "offline", "offline", retries=0)


def make_agent(client: LLMClient, helper: LLMClient, world: Path, hero: str, board: MCPConnection, keep: int,
               budget: int, max_steps: int, event=on_event17, offer_seed: int | None = None) -> BoardAgent:
    watch_retries(client, helper, event=event)
    tools = [*GAME_TOOLS, *mcp_tools(board, [BOARD_TOOL])]  # кости игры и чтение заявок; статус меняет приложение
    agent = BoardAgent(client, tools, world / "heroes" / hero, board=board, offer_seed=offer_seed, world=world,
                       hero=hero, keep_last=keep, long_budget=budget, helper_client=helper, max_steps=max_steps,
                       on_event=event)
    agent.restore_info = agent.load()
    return agent


def start_hero(agent: BoardAgent) -> None:
    """Новая игра: Лу Чэнь без задания. Задание предлагает игра (жребий или список), см. offer_command."""
    seed_quest_hero(agent)


def ticket_lines(issue: dict, useful: tuple[str, ...] = ()) -> list[str]:
    lines = [f"заказчик: {issue['customer']}; место: {issue['place']}",
             f"срок: {issue['deadline']}; опасность: {issue['danger']} из 10",
             f"награда: {issue['reward']} (≈ {issue['value']} лянов серебра)"]
    if useful:
        lines.append("для вас: " + "; ".join(useful))
    return lines


def print_offer(offer: Offer) -> None:
    if offer.mode == "empty":
        print("📜 В Зале заданий нет открытых заявок, которые никто не взял.\n")
        return
    print("📜 Заявки Зала заданий — возьмите одну командой /mission new ЗАЛ-n:")
    for number, option in enumerate(offer.options, 1):
        issue = option.issue
        print(f"  {number}. {option.label}: {issue['key']} «{issue['summary']}» ({issue['town']})")
        for line in ticket_lines(issue, option.useful):
            print(f"       {line}")
    print()


def offer_command(agent: BoardAgent) -> None:
    """/mission offer, предложение в начале игры и после сдачи задания: жребий берёт заявку сразу, список ждёт
    выбора игрока."""
    offer = agent.offer()
    if offer.mode != "random":
        print_offer(offer)
        return
    option = offer.options[0]
    issue = option.issue
    previous = agent.mission.title if has_mission(agent) else None
    m = agent.new_mission(issue["key"])
    print(f"🎲 Жребий выпал на заявку {issue['key']} «{issue['summary']}» — задание взято.")
    for line in ticket_lines(issue, option.useful):
        print(f"   {line}")
    if previous:
        print(f"   (прошлое задание «{previous}» отложено)")
    print(f"  📜 задание {m['id']} «{m['title']}», карточка: {agent.mission.count()} зап.; новая сцена\n")


def issues_of(out: dict) -> list[str]:
    return [i["key"] for i in ((out.get("structured") or {}).get("issues") or [])]


def show(checks: list[tuple[str, bool, str]]) -> list[dict]:
    for title, ok, note in checks:
        print(f"Проверка: {'✅' if ok else '❌'} {title} — {note}")
    print()
    return [{"title": a, "ok": b, "note": c} for a, b, c in checks]


# ---------------------------------------------------------------- проверки без модели


def connect_checks(board: MCPConnection) -> list[dict]:
    """Рукопожатие, описание инструментов и прямые вызовы через MCP."""
    print("=== Соединение и инструменты (без модели)")
    print(f"Команда сервера: {board.command_line()}")
    info = board.server_info
    tools = {t.name: t for t in board.tools}
    board_tool = tools.get(BOARD_TOOL)
    props = ((board_tool.inputSchema or {}).get("properties") or {}) if board_tool else {}
    checks = [
        ("соединение установлено", info.get("name") == SERVER_NAME,
         f"{info.get('name')} {info.get('version')}, протокол {info.get('protocol')}"),
        ("два инструмента: чтение заявок и смена статуса", {BOARD_TOOL, STATUS_TOOL} <= set(tools),
         ", ".join(tools)),
        ("у каждого аргумента find_missions есть описание",
         bool(props) and all("description" in p for p in props.values()), ", ".join(props)),
    ]
    trials = [
        ("по городу: открытые в Речной Переправе", {"town": "Речная"},
         lambda o: not o["is_error"] and issues_of(o) == ["ЗАЛ-1", "ЗАЛ-5", "ЗАЛ-14"]),
        ("по опасности: открытые до 3", {"max_danger": 3},
         lambda o: issues_of(o) == ["ЗАЛ-2", "ЗАЛ-5", "ЗАЛ-8", "ЗАЛ-10", "ЗАЛ-14"]),
        ("по ключу в латинской записи, без учёта регистра", {"key": "zal-3"},
         lambda o: issues_of(o) == ["ЗАЛ-3"]),
        ("сданные, лимит 1", {"status": "done", "limit": 1}, lambda o: issues_of(o) == ["ЗАЛ-7"]),
        ("неизвестный город — ошибка с подсказкой", {"town": "Атлантида"},
         lambda o: o["is_error"] and "Есть:" in o["text"]),
        ("неверный статус — ошибка схемы", {"status": "lost"}, lambda o: o["is_error"]),
    ]
    for title, args, ok_if in trials:
        try:
            out = board.call(BOARD_TOOL, args)
        except MCPError as e:
            out = {"is_error": True, "text": str(e), "structured": None}
        ok = bool(ok_if(out))
        answer = out["text"][:100] if out["is_error"] else "заявки " + ", ".join(issues_of(out))
        print(f"  🔌 {BOARD_TOOL}({short(args)}) → {answer}  {'✅' if ok else '❌'}")
        checks.append((title, ok, short(args, 80)))
    return show(checks)


def mission_checks(stamp: str) -> list[dict]:
    """Тот же вызов, который делает модель, и команды игрока: взятие, отказы, возврат на доску и сдача — без модели.
    Статусы проверяем на самой доске, не в памяти агента."""
    print("=== Взятие, возврат и сдача заявки через агента (без модели)")
    with fresh_board(stamp, "mission") as (board, db):
        agent = make_agent(offline_client(), offline_client(), db.parent / "world", HERO, board, 6, 1500, 8)
        start_hero(agent)
        out = agent.tools[MODEL_TOOL_NAME].func(town="Речная")
        checks = [
            ("вызов инструмента через агента — заявки Речной Переправы",
             issues_of(out) == ["ЗАЛ-1", "ЗАЛ-5", "ЗАЛ-14"], ", ".join(issues_of(out))),
            ("модель не получает инструмент смены статуса",
             f"mcp__{SERVER_NAME}__{STATUS_TOOL}" not in agent.tools, "статус меняет только приложение"),
        ]
        m = agent.new_mission("ЗАЛ-5")
        ticket = agent.fetch_ticket("ЗАЛ-5")
        card = {k: e["value"] for k, e in agent.section("mission").items()}
        checks += [
            ("/mission new ЗАЛ-5 — заголовок из заявки", m["title"] == ticket["summary"], m["title"]),
            ("карточка задания — поля заявки", card == ticket_card(ticket), f"полей: {len(card)}"),
            ("автомат задания — сборы", agent.machine.stage == "briefing", agent.machine.stage),
            ("на доске заявка взята этим героем", (ticket["status"], ticket["holder"]) == ("taken", HERO),
             f"{ticket['status']}: {ticket['holder']}"),
        ]
        for key, must in (("ЗАЛ-5", "не открыта"), ("ЗАЛ-6", "не открыта"), ("ЗАЛ-99", "нет заявки")):
            try:
                agent.new_mission(key)
                checks.append((f"/mission new {key} — отказ", False, "взяли"))
            except ValueError as e:
                checks.append((f"/mission new {key} — отказ", must in str(e), str(e)))
        agent.done_mission()  # закрыто до сдачи: заявка возвращается на доску
        back = agent.fetch_ticket("ЗАЛ-5")
        checks.append(("/mission done до сдачи возвращает заявку на доску",
                       (back["status"], back["holder"]) == ("open", ""), f"{back['status']}: {back['holder'] or '—'}"))
        agent.new_mission("ЗАЛ-5")  # снова взята
        agent.mission_done({"ok": True})  # задание сдано по сценарию: автомат дошёл до «done»
        done = agent.fetch_ticket("ЗАЛ-5")
        checks.append(("сдача по сценарию — заявка сдана", done["status"] == "done",
                       f"{done['status']}: {done['holder'] or '—'}"))
    return show(checks)


def offer_checks(stamp: str) -> list[dict]:
    """Жребий и список на выбор: оба режима, роли вариантов, пояснения для героя и исключение взятых заявок."""
    print("=== Жребий и список заявок (без модели)")
    with fresh_board(stamp, "offer") as (board, db):
        agent = make_agent(offline_client(), offline_client(), db.parent / "world", HERO, board, 6, 1500, 8)
        start_hero(agent)

        def draws(count: int = 40) -> list[Offer]:
            result = []
            for seed in range(count):
                agent.offer_rng = random.Random(seed)
                result.append(agent.offer())
            return result

        first = draws()
        choices = [d for d in first if d.mode == "choice"]
        randoms = [d for d in first if d.mode == "random"]
        needs = agent.hero_needs()
        checks = [
            ("жребий и список на выбор выпадают по очереди", bool(choices) and bool(randoms),
             f"жребий {len(randoms)}, список {len(choices)} из {len(first)}"),
            ("в списке три разные заявки", all(len({o.issue["key"] for o in d.options}) == 3 for d in choices
                                               if len(d.options) == 3), "проверено по всем спискам"),
            ("«Безопасное» — самая низкая опасность в списке",
             all(d.options[0].issue["danger"] == min(o.issue["danger"] for o in d.options) for d in choices),
             "проверено по всем спискам"),
            ("«Выгодное» — ценнее двух оставшихся",
             all(d.options[1].issue["value"] >= d.options[2].issue["value"] for d in choices
                 if len(d.options) == 3), "проверено по всем спискам"),
            ("«Полезное для вас» — с пояснением",
             all(o.useful for d in choices for o in d.options if o.label == "Полезное для вас"),
             "проверено по всем спискам"),
            ("жребий — только открытая заявка", all(d.options[0].issue["status"] == "open" for d in randoms),
             "проверено по всем жребиям"),
            ("нужды героя из автомата и снаряжения",
             needs["qi_short"] == 120 and needs["forms_short"] == 1 and needs["silver"] == 12,
             f"ци не хватает {needs['qi_short']}, форм {needs['forms_short']}, серебра {needs['silver']}"),
        ]
        agent.new_mission("ЗАЛ-5")
        after = draws()
        offered = {o.issue["key"] for d in after for o in d.options}
        checks.append(("взятая заявка не предлагается снова", "ЗАЛ-5" not in offered,
                       f"разных заявок в предложениях: {len(offered)}"))
        best = max(usefulness(t, needs)[0] for t in agent.free_tickets())
        useful_ok = all(usefulness(o.issue, needs)[0] == best for d in after for o in d.options
                        if o.label == "Полезное для вас")
        checks.append(("«Полезное для вас» берёт лучшую по нуждам заявку", useful_ok, f"лучший вес: {best}"))
    return show(checks)


def race_checks(stamp: str) -> list[dict]:
    """Два героя и два процесса сервера на одной базе: за заявку борются, выигрывает один, сдать может только он."""
    print("=== Гонка за заявку: два героя, два сервера на одной базе (без модели)")
    with fresh_board(stamp, "race") as (board, db):
        with open_board(db) as rival:

            def attempts(conn: MCPConnection, holder: str) -> tuple[str, int]:
                won = 0
                for _ in range(8):
                    won += not conn.call(STATUS_TOOL, {"key": "ЗАЛ-5", "to": "taken", "holder": holder})["is_error"]
                return holder, won

            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(attempts, board, HERO), pool.submit(attempts, rival, RIVAL)]
                results = [f.result() for f in futures]
            total = sum(won for _, won in results)
            winners = [h for h, won in results if won]
            winner = winners[0] if winners else ""
            loser = RIVAL if winner == HERO else HERO
            on_board = board.call(BOARD_TOOL, {"key": "ЗАЛ-5", "status": "any"})["structured"]["issues"][0]
            foreign = board.call(STATUS_TOOL, {"key": "ЗАЛ-5", "to": "done", "holder": loser})
            own = board.call(STATUS_TOOL, {"key": "ЗАЛ-5", "to": "done", "holder": winner}) if winner else {
                "is_error": True, "text": "никто не взял"}
            checks = [
                ("за заявку взял один герой", total == 1, f"успешных взятий из {2 * 8}: {total}"),
                ("на доске записан тот, кто взял", winners == [on_board["holder"]],
                 f"взял: {winner or '—'}; на доске: {on_board['holder'] or '—'}"),
                ("сдать чужую заявку нельзя", foreign["is_error"],
                 foreign["text"].removeprefix(f"Error executing tool {STATUS_TOOL}: ")[:80] if foreign["is_error"]
                 else "сдал чужой — ошибка"),
                ("сдать свою заявку можно", not own["is_error"],
                 "сдана" if not own["is_error"] else own["text"][:80]),
            ]
    return show(checks)


GUARD_CASES = (
    ("«принёс корни женьшеня» — исход", "Ты принёс три корня нефритового женьшеня в Павильон.", True),
    ("«задание выполнено» — исход", "Задание выполнено, учёный Бай Шу доволен.", True),
    ("поручение «принести корни» — не исход",
     "Бай Шу просит принести три корня нефритового женьшеня из Леса Девяти Лун.", False),
    ("дорога без исхода", "Ты поднимаешься по тропе к Лесу Девяти Лун.", False),
)


def guard_checks(stamp: str) -> list[dict]:
    """Страж исхода Дня 13 для заявок: регулярка строится по цели заявки, задания из таблицы работают как раньше."""
    print("=== Страж исхода для заявок (без модели)")
    with fresh_board(stamp, "guard") as (board, db):
        agent = make_agent(offline_client(), offline_client(), db.parent / "world", HERO, board, 6, 1500, 8)
        start_hero(agent)
        agent.new_mission("ЗАЛ-4")
        spec = agent.quest_spec()
        checks = [("страж для заявки строится по её цели", spec is not None and spec.id == "ЗАЛ-4",
                   "по цели «принести 3 корня нефритового женьшеня»" if spec else "страж не построен")]
        for title, text, expect in GUARD_CASES:
            flagged = outcome_told(text, spec)
            checks.append((title, flagged == expect, "страж поймал" if flagged else "страж пропустил"))
        plan = ["принёс три корня нефритового женьшеня в Павильон (этап пути)"]
        checks.append(("пересказ этапа маршрута — не исход",
                       not outcome_told("Этап: принёс три корня нефритового женьшеня в Павильон.", spec, plan),
                       "проверено"))
        agent.new_mission(MISSIONS["caravan"].title, MISSIONS["caravan"].card)
        checks.append(("задания из таблицы — прежний страж", agent.quest_spec().id == "caravan", "caravan"))
    return show(checks)


# ---------------------------------------------------------------- проверка с моделью

GAME_Q1 = ("Я в Зале заданий Секты Лазурного Облака. Спрашиваю смотрителя: какие заявки есть в Речной Переправе "
           "и какую из них он посоветует?")
GAME_Q2 = "Напомни, кому и что я должен отнести, какой срок и какая награда?"


def ask(agent: BoardAgent, text: str) -> dict:
    print(f"\nИгрок: {text}")
    try:
        reply = agent.run(text)
    except (LLMError, StoreError) as e:
        print(f"❌ Ошибка: {e}")
        return {"player": text, "answer": "", "calls": [], "error": str(e)}
    print(f"\nМастер: {reply.text.strip()}\n")
    calls = [{"name": c.name, "arguments": c.arguments, "result": c.result} for c in reply.tool_calls]
    return {"player": text, "answer": reply.text.strip(), "calls": calls}


def known_facts(turn: dict, *extra: str) -> str:
    """Что Мастер знает в ходе: вопрос игрока, карточка задания и результаты инструментов."""
    return "\n".join([turn["player"], *extra, *(json.dumps(c["result"], ensure_ascii=False) for c in turn["calls"])])


NUMBER_WORDS = {"один": 1, "одна": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6,
                "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "одиннадцать": 11, "двенадцать": 12,
                "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17,
                "восемнадцать": 18, "девятнадцать": 19, "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
                "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90, "сто": 100}
NUMBER_WORDS_RE = re.compile(
    r"\b(?:(?:двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто)\s+)?"
    r"(?:один|одна|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|тринадцать|"
    r"четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|"
    r"шестьдесят|семьдесят|восемьдесят|девяносто|сто)\b", re.IGNORECASE)


def digits_for_words(text: str) -> str:
    """«три дня» → «3 дня»: сверка с данными видит цифры карточки, а числа словами не дают ложных расхождений."""
    return NUMBER_WORDS_RE.sub(lambda m: str(sum(NUMBER_WORDS[w] for w in m.group(0).lower().split())), text)


BOLD_QUESTION_RE = re.compile(r"\*\*([^*]*\?)\*\*")


def audit_ready(text: str) -> str:
    """Текст для сверки фактов: числа словами — цифрами, а жирный вопрос — не утверждение о данных.
    Мастер выделяет жирным и вопросы («**Какой дорогой пойдёшь?**»); это не имя и не факт из карточки."""
    return BOLD_QUESTION_RE.sub(r"\1", digits_for_words(text))


def mentions(text: str, source: str) -> bool:
    """Грубая проверка «назвал по данным»: хотя бы одно слово от четырёх букв из источника есть в тексте."""
    low = text.lower()
    return any(w in low for w in re.findall(r"[^\W\d_]{4,}", source.lower()))


def game_checks(client: LLMClient, board: MCPConnection, world: Path, stamp: str, max_steps: int,
                offer_seed: int | None) -> dict:
    """Игрок получает предложение (жребий или список), берёт «полезное» из списка. Мастер сам вызывает инструмент и
    отвечает по его результату, а на второй вопрос отвечает по карточке, которую записала игра."""
    print("=== Предложение, Мастер вызывает Зал заданий и помнит задание (модель)")
    agent = make_agent(client, client, world, HERO, board, 6, 1500, max_steps, offer_seed=offer_seed)
    start_hero(agent)
    offer = agent.offer()
    print_offer(offer)
    if offer.mode != "empty":
        pick = offer.options[0] if offer.mode == "random" else useful_option(offer)
        agent.new_mission(pick.issue["key"])
        print(f"Игрок берёт заявку {pick.issue['key']} «{pick.issue['summary']}».\n")
    picked = agent.fetch_ticket(agent.ticket_key_of_mission()) if has_mission(agent) and agent.ticket_key_of_mission() else None
    checks = [
        ("задание взято из предложения", has_mission(agent), f"{offer.mode}: {agent.mission.title}"),
        ("на доске заявка взята этим героем",
         bool(picked) and (picked["status"], picked["holder"]) == ("taken", HERO),
         f"{picked['status']}: {picked['holder']}" if picked else "нет заявки"),
    ]
    card = {k: e["value"] for k, e in agent.section("mission").items()}
    first = ask(agent, GAME_Q1)
    used = [c["name"] for c in first["calls"]]
    issues = [i for c in first["calls"] if c["name"] == MODEL_TOOL_NAME
              for i in ((c["result"].get("structured") or {}).get("issues") or [])]
    facts1 = known_facts(first, json.dumps(card, ensure_ascii=False))
    names, numbers = audit_facts(audit_ready(first["answer"]), facts1, facts1)
    named = any(mentions(first["answer"], i["summary"]) for i in issues)
    checks += [
        ("Мастер вызвал find_missions сам", MODEL_TOOL_NAME in used, " → ".join(used) or "—"),
        ("ответ назвал заявку из результата", named, "есть" if named else "нет"),
        ("имена в жирном есть в данных", not names, "все есть" if not names else "нет: " + ", ".join(names)),
        ("числа ответа есть в данных", not numbers, "все есть" if not numbers else "нет: " + ", ".join(numbers)),
    ]
    second = ask(agent, GAME_Q2)
    facts2 = known_facts(second, json.dumps(card, ensure_ascii=False))
    names2, numbers2 = audit_facts(audit_ready(second["answer"]), facts2, facts2)
    filled = mentions(second["answer"], card.get("заказчик", "")) and (
        mentions(second["answer"], card.get("срок", "")) or mentions(second["answer"], card.get("награда", "")))
    checks += [
        ("ответ опирается на карточку: заказчик и срок или награда", filled,
         "есть" if filled else "не хватает заказчика, срока или награды"),
        ("имена и числа ответа есть в карточке", not names2 and not numbers2,
         "все есть" if not names2 and not numbers2 else f"нет: {', '.join(names2 + numbers2)}"),
    ]
    return {"turns": [first, second], "checks": show(checks)}


# ---------------------------------------------------------------- отчёт и запуск


def save_report(report: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = report["stamp"]
    json_path, md_path = RESULTS_DIR / f"day17_{stamp}.json", RESULTS_DIR / f"day17_{stamp}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    server = report["server"]
    lines = [f"# День 17 · Первый инструмент MCP — прогон {stamp}", "", f"Модель: `{report['model']}`", "",
             f"Сервер: `{server.get('name')}` {server.get('version')}, протокол `{server.get('protocol')}`, "
             f"команда `{report['command']}`", "", "## Инструменты сервера", "", "| Инструмент | Описание |", "|---|---|"]
    lines += [f"| `{t['name']}` | {' '.join(t['description'].split())} |" for t in report["tools"]]
    schema = next((t["inputSchema"] for t in report["tools"] if t["name"] == BOARD_TOOL), None) or {}
    required = set(schema.get("required") or [])
    lines += ["", f"Аргументы `{BOARD_TOOL}`:", "", "| Аргумент | Тип | Обязательный | Описание |", "|---|---|---|---|"]
    lines += [f"| `{name}` | {p.get('type', '—')} | {'да' if name in required else 'нет'} | "
              f"{p.get('description', '—')} |" for name, p in (schema.get("properties") or {}).items()]
    for title, checks in (("Соединение и инструменты (без модели)", report.get("connect")),
                          ("Взятие, возврат и сдача заявки через агента (без модели)", report.get("mission")),
                          ("Жребий и список заявок (без модели)", report.get("offer")),
                          ("Гонка за заявку (без модели)", report.get("race")),
                          ("Страж исхода для заявок (без модели)", report.get("guard")),
                          ("Предложение и Мастер с заявками (модель)", (report.get("game") or {}).get("checks"))):
        if checks:
            lines += ["", f"## {title}", "", "| Проверка | Итог | Подробности |", "|---|---|---|"]
            lines += [f"| {c['title']} | {'✅' if c['ok'] else '❌'} | {c['note']} |" for c in checks]
    for turn in (report.get("game") or {}).get("turns", []):
        lines += ["", f"### Игрок: {turn['player']}", ""]
        lines += [f"- `{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})` → `{short(c['result'], 400)}`"
                  for c in turn["calls"]]
        lines += ["", f"**Мастер:** {turn['answer']}"]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Отчёт: {md_path.relative_to(ROOT)}, {json_path.name}")
    return md_path


def demo(client: LLMClient | None, parts: set[str], max_steps: int, offer_seed: int | None) -> int:
    stamp = stamp_now()
    with fresh_board(stamp, "info") as (board, _):
        report = {"stamp": stamp, "model": client.model if client else "—", "server": dict(board.server_info),
                  "command": board.command_line(),
                  "tools": [{"name": t.name, "description": t.description, "inputSchema": t.inputSchema}
                            for t in board.tools]}
    ok = True
    if "connect" in parts:
        with fresh_board(stamp, "connect") as (board, _):
            report["connect"] = connect_checks(board)
        ok &= all(c["ok"] for c in report["connect"])
    if "mission" in parts:
        report["mission"] = mission_checks(stamp)
        ok &= all(c["ok"] for c in report["mission"])
    if "offer" in parts:
        report["offer"] = offer_checks(stamp)
        ok &= all(c["ok"] for c in report["offer"])
    if "race" in parts:
        report["race"] = race_checks(stamp)
        ok &= all(c["ok"] for c in report["race"])
    if "guard" in parts:
        report["guard"] = guard_checks(stamp)
        ok &= all(c["ok"] for c in report["guard"])
    if "game" in parts and client:
        world = DAY_DIR / f"demo_{stamp}_game"
        with open_board(world / "board.sqlite") as board:
            report["game"] = game_checks(client, board, world, stamp, max_steps, offer_seed)
        ok &= all(c["ok"] for c in report["game"]["checks"])
        report["requests"] = dict(client.stats)
        save_report(report)
    else:
        print("Безмодельные прогоны не сохраняются: результаты — только в консоли.\n")
    return 0 if ok else 2


def play(args: argparse.Namespace, client: LLMClient, helper: LLMClient, board: MCPConnection, world: Path,
         fresh: bool) -> int:
    agent = make_agent(client, helper, world, HERO, board, args.keep, args.long_budget, args.max_steps,
                       offer_seed=args.seed)
    if fresh:
        start_hero(agent)
        print(f"📜 Новая игра: {agent.cast.name(agent.hero)} в Зале заданий Секты Лазурного Облака. Задание берёт "
              f"жребий или список — ниже.\n")
    print_restore(agent.restore_info, agent.store, agent)
    print(f"Зал заданий: Мастер сам вызывает {MODEL_TOOL_NAME}, когда игрок спрашивает о заявках.\n")
    if args.prompt:
        if not has_mission(agent):  # однократный ход без задания не нужен: берём предложенное полезное
            offer = agent.offer()
            if offer.options:
                agent.new_mission(useful_option(offer).issue["key"])
        try:
            reply = agent.run(args.prompt)
        except (LLMError, StoreError) as e:
            print(f"❌ Ошибка: {e}", file=sys.stderr)
            return 1
        print(f"\nМастер: {reply.text.strip()}\n")
        print_turn15(agent)
        return 0
    if not has_mission(agent):
        offer_command(agent)
    return chat17(agent)


def chat17(agent: BoardAgent) -> int:
    """Цикл игры как в Дне 15, с командами заявок. Без задания ход не идёт: сначала жребий или выбор."""
    print(f"Мастер на {agent.client.model}, мир {agent.world.name}, герой {agent.cast.name(agent.hero)}.\n"
          f"Команды: {HELP17}\n")
    while True:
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
            if command in ("/fact", "/facts"):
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
                    offer_command(agent)  # после сдачи игра снова предлагает работу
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
                print(f"  🧹 {agent.new_scene()}; состояние, карточки, память, факты и инварианты остаются")
            elif command == "/tokens":
                print_ledger(agent)
            elif command == "/history":
                print_history(agent.history)
            elif command.startswith("/"):
                print(f"  Неизвестная команда. Есть: {HELP17}")
            elif not has_mission(agent):
                print("  Задания ещё нет. /mission offer — жребий или список заявок, /mission new ЗАЛ-n — взять заявку.")
            else:
                reply = agent.run(text)
                print(f"\nМастер: {reply.text.strip() or '(пустой ответ)'}\n")
                print_turn15(agent)
            print()
        except LLMError as e:
            print(f"❌ Ошибка: {e}\n", file=sys.stderr)
        except (StoreError, ValueError) as e:
            print(f"⚠️  {e}\n", file=sys.stderr)
        except KeyboardInterrupt:
            print("\n(прервано — ход в сцену не попал)\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="День 17: первый инструмент MCP — Мастер игры получает заявки из "
                                                 "собственного сервера «Зал заданий».")
    parser.add_argument("prompt", nargs="?", help="один ход и выход; без него — игра в консоли")
    parser.add_argument("--world", default="default", help="мир: memory/day17/<мир>/ (там же база заявок)")
    parser.add_argument("--new", action="store_true", help="начать заново: новая база заявок и новый герой")
    parser.add_argument("--seed", type=int, help="зерно жребия и вариантов — для повторяемых прогонов")
    parser.add_argument("--keep", type=int, default=6, help="краткосрочная: сколько последних сообщений сцены в промпт")
    parser.add_argument("--long-budget", type=int, default=1500, help="долговременная: бюджет токенов")
    parser.add_argument("--helper-model", help="модель летописца (по умолчанию та же)")
    parser.add_argument("--demo", action="store_true", help="проверки; с моделью — отчёт в results/")
    parser.add_argument("--only", nargs="+", choices=ALL_PARTS,
                        help="для --demo: только эти части (кроме game — без модели)")
    parser.add_argument("--model", help="id модели (по умолчанию LLM_MODEL из .env)")
    parser.add_argument("--max-steps", type=int, default=8, help="предел запросов к модели за один ход")
    args = parser.parse_args()

    if not NAME_RE.fullmatch(args.world):
        print("Ошибка: имя мира — буквы, цифры, дефис, подчёркивание.", file=sys.stderr)
        return 1
    parts = set(args.only or ALL_PARTS)
    client = helper = None
    if not args.demo or "game" in parts:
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
            return demo(client, parts, args.max_steps, args.seed)
        world = DAY_DIR / args.world
        fresh = args.new or not world.exists()
        if args.new and world.exists():
            target = world.with_name(f"{world.name}_{stamp_now()}")
            os.replace(world, target)
            print(f"Прошлый мир сохранён в {target.relative_to(ROOT)}.")
        with open_board(world / "board.sqlite") as board:
            return play(args, client, helper, board, world, fresh)
    except MCPError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    from run_timer import run_timed
    sys.exit(run_timed(main))
