"""День 19. Композиция MCP-инструментов: цепочка «поиск → сжатие → запись» в игре.

Мастер игры из Дня 18 (`ChronicleAgent`) получает три инструмента одного MCP-сервера `archive_server.py` —
«Павильон Тысячи Свитков». Они образуют пайплайн, в котором каждый шаг получает результат предыдущего:

    search        — шаг 1, получает данные: фрагменты свитков Павильона (папка archive/) или записи героя;
    summarize     — шаг 2, обрабатывает: справка из найденных фрагментов;
    save_to_file  — шаг 3, сохраняет результат: свиток героя — файл в его папке свитков.

Цепочку ведёт модель: она решает, что искать и что записать, и вызывает инструменты по очереди, не дожидаясь игрока.
Между моделью и сервером стоит приложение (класс `Chain`), и оно делает поведение предсказуемым:
    · шаг идёт только после успешного предыдущего: summarize — после search, save_to_file — после summarize;
    · данные между шагами передаёт приложение, модель их не копирует; если модель передала свои, они заменяются
      данными предыдущего шага, и это записано в журнал хода;
    · отпечатки (input_sha, text_sha) проверяют, что шаг получил через MCP ровно то, что ему передали;
    · пустой результат или ошибка останавливают цепочку: следующие шаги модели не предлагаются и на сервер не уходят;
    · если ответ утверждает, что свиток записан, а шаг 3 не выполнен, ответ переписывается (как Дни 13–14);
    · после каждого хода печатается, на каком шаге цепочка остановилась и почему.

Зачем это игре: справка собирается из свитков Павильона, а не из головы Мастера; записи героя — файлы, и их можно
найти поиском позже (scope = scrolls).

    python day19_mcp_pipeline.py                         # игра; Павильон и записи героя — в memory/day19/<мир>/
    python day19_mcp_pipeline.py --break summarize       # игра, в которой второй шаг сломан (для демонстрации)
    python day19_mcp_pipeline.py --new                   # новый мир и новый герой
    python day19_mcp_pipeline.py --demo --only connect   # три инструмента и прямые вызовы — без модели
    python day19_mcp_pipeline.py --demo --only chain     # цепочка целиком: порядок, данные, отпечатки — без модели
    python day19_mcp_pipeline.py --demo --only break     # сбой на каждом шаге — без модели
    python day19_mcp_pipeline.py --demo --only game      # Мастер ведёт цепочку сам — с моделью
    python day19_mcp_pipeline.py --demo                  # все части; отчёт в results/

Безмодельные проверки ничего не сохраняют: результаты печатаются в консоль. Отчёт в results/ пишет прогон с моделью.
Команды игры: /chain — шаги хода, /scrolls — записи героя; остальные — как в Дне 18.
"""
import argparse
import json
import os
import re
import shutil
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from config import ConfigError, load_settings
from day6_agent import Tool, short
from day7_memory import MEMORY_DIR, ROOT, StoreError, print_history, print_restore
from day8_tokens import print_ledger
from day9_compression import watch_retries
from day11_memory_layers import GAME_TOOLS, SECTION_ALIASES, mission_command, print_memory, stamp_now
from day12_personalization import print_card, print_context12
from day13_task_state import op_label as op_label13, print_journal, print_policy, print_rules, print_state, state_arg
from day14_invariants import inv_command, print_invariants
from day15_staleness import fact_command, print_facts, print_rules15, print_turn15
from day16_mcp import MCP_PREFIX, MCPConnection, MCPError, audit_facts, mcp_tools
from day17_mcp_tool import BOARD_TOOL, has_mission, offer_command, open_board, start_hero, useful_option
from day18_mcp_scheduler import (HERO, LATEST_TOOL, REPORT_EVERY, TICK, ChronicleAgent, Scheduler, ask, audit_text,
                                 known_facts, make_narrator, make_scheduler, on_event18, open_chronicle, print_chronicle,
                                 show, world_board)
from archive_server import digest
from llm_client import LLMClient, LLMError

RESULTS_DIR = ROOT / "results"
DAY_DIR = MEMORY_DIR / "day19"
ARCHIVE_SERVER = ROOT / "archive_server.py"
ARCHIVE_DIR = ROOT / "archive"
SERVER_NAME = "archive"
SEARCH, SUMMARIZE, SAVE = "search", "summarize", "save_to_file"
CHAIN = (SEARCH, SUMMARIZE, SAVE)  # порядок шагов
STEP_NAMES = {SEARCH: "поиск", SUMMARIZE: "сжатие", SAVE: "запись"}  # так шаги называют игроку и Мастеру
CHAIN_LINE = " → ".join(f"{n} {STEP_NAMES[tool]}" for n, tool in enumerate(CHAIN, start=1))
MODEL_HIDDEN = {"path", "file", "bytes", "sources", "scope"}  # служебное: Мастеру не показываем (правило «Язык»)
BOUND = {SUMMARIZE: ("hits", "hits"), SAVE: ("text", "summary")}  # аргумент шага ← поле результата предыдущего шага
DIGEST_KEY = {SUMMARIZE: "input_sha", SAVE: "text_sha"}  # отпечаток, который сервер возвращает на шаге
CHAIN_NOTES = {SEARCH: "",
               SUMMARIZE: " Фрагменты передаёт приложение из шага 1: их не нужно копировать.",
               SAVE: " Текст передаёт приложение из шага 2: его не нужно копировать."}
STATUS_TITLES = {"ok": "выполнен", "empty": "пусто", "error": "ошибка", "blocked": "не вызван"}
ALL_PARTS = ("connect", "chain", "break", "game")
HELP19 = ("/chain — шаги цепочки этого хода, /scrolls — записи героя, /chronicle — сводка дозорного, /fact …, "
          "/invariant …, /state, /fsm, /approve, /go <этап>, /pause, /resume, /breakthrough, /journal, /guard, /policy, "
          "/event, /remember, /forget, /mission …, /card, /memory, /context, /newchat, /tokens, /history, /exit")
HAPPY_Q = ("Мастер, загляни в Павильон Тысячи Свитков: что записано о Долине Нефритового Лотоса? Сожми найденное в "
           "короткую справку и запиши её в мой свиток под названием «Долина Нефритового Лотоса».")
EMPTY_Q = ("Мастер, загляни в Павильон Тысячи Свитков: есть ли там свиток о Тихом тростнике? Найди, сожми и запиши "
           "в мой свиток под названием «Тихий тростник».")
GAME_CASES = (
    ("happy", "цепочка целиком", HAPPY_Q, ""),
    ("empty", "пустой результат на первом шаге", EMPTY_Q, ""),
    ("error2", "ошибка на втором шаге (сжатие сломано)", HAPPY_Q, SUMMARIZE),
    ("error3", "ошибка на третьем шаге (запись сломана)", HAPPY_Q, SAVE),
)
BREAK_CASES = (
    ("empty", "пустой результат на шаге 1", "Ледяной дракон", ""),
    ("error2", "ошибка на шаге 2", "Долина Нефритового Лотоса", SUMMARIZE),
    ("error3", "ошибка на шаге 3", "Долина Нефритового Лотоса", SAVE),
)


def tool_name(tool: str) -> str:
    return MCP_PREFIX.format(server=SERVER_NAME) + tool  # так инструмент видит модель: mcp__archive__<шаг>


def scrolls_dir(world: Path, hero: str) -> Path:
    return world / "heroes" / hero / "scrolls"


def scroll_files(world: Path, hero: str) -> list[Path]:
    folder = scrolls_dir(world, hero)
    return sorted(folder.glob("*.md")) if folder.is_dir() else []


def open_archive(world: Path, hero: str, broken: str = "") -> MCPConnection:
    """Павильон для мира и героя: записи героя лежат в его папке свитков; --break делает один шаг сбойным."""
    args = [str(ARCHIVE_SERVER), "--archive", str(ARCHIVE_DIR), "--scrolls", str(scrolls_dir(world, hero))]
    if broken:
        args += ["--break", broken]
    return MCPConnection(SERVER_NAME, sys.executable, args, world / "archive" / "server.log")


@contextmanager
def temp_world19(stamp: str, name: str):
    """Временный мир для проверки: удаляется целиком вместе с записями и журналом сервера."""
    world = DAY_DIR / f"tmp_{stamp}_{name}"
    shutil.rmtree(world, ignore_errors=True)
    world.mkdir(parents=True, exist_ok=True)
    try:
        yield world
    finally:
        shutil.rmtree(world, ignore_errors=True)


# ---------------------------------------------------------------- цепочка


@dataclass
class Step:
    """Один вызов шага: что получил, что вернул и почему цепочка остановилась (если остановилась)."""
    n: int  # номер шага: 1 — search, 2 — summarize, 3 — save_to_file
    tool: str
    status: str  # ok — выполнен, empty — пусто, error — ошибка, blocked — приложение не вызвало шаг
    arguments: dict = field(default_factory=dict)  # аргументы уже с данными предыдущего шага
    data: dict = field(default_factory=dict)  # ответ сервера без служебных полей
    reason: str = ""
    notes: list[str] = field(default_factory=list)  # что сделало приложение: подстановка, проверка отпечатка


class Chain:
    """Цепочка шагов поверх клиента MCP. Все вызовы инструментов цепочки идут через `call`: приложение проверяет
    порядок, передаёт данные предыдущего шага, сверяет отпечатки и решает, продолжать ли цепочку. Ход — `begin`."""

    def __init__(self, archive: MCPConnection):
        self.archive = archive
        self.begin()

    def begin(self) -> None:
        self.log: list[Step] = []  # все вызовы хода, в том числе не вызванные приложением
        self.remote: list[str] = []  # инструменты, которые реально ушли на сервер
        self.stop: Step | None = None  # шаг, на котором цепочка остановилась

    @property
    def names(self) -> set[str]:
        return {tool_name(tool) for tool in CHAIN}

    @property
    def stopped(self) -> bool:
        return self.stop is not None

    @property
    def done(self) -> list[Step]:
        return [s for s in self.log if s.status != "blocked"]

    def saved(self) -> bool:
        return bool(self.done) and self.done[-1].tool == SAVE and self.done[-1].status == "ok"

    def call(self, tool: str, arguments: dict | None = None) -> dict:
        n = CHAIN.index(tool) + 1
        arguments = dict(arguments or {})
        last = self.done[-1] if self.done else None
        if self.stop:
            return self.block(n, tool, f"цепочка остановлена на шаге {self.stop.n} ({STEP_NAMES[self.stop.tool]}), "
                                       f"шаг {n} ({STEP_NAMES[tool]}) не вызван.")
        if n > 1 and (last is None or last.tool != CHAIN[n - 2]):
            before = STEP_NAMES[last.tool] if last else "ничего"
            return self.block(n, tool, f"шаг {n} ({STEP_NAMES[tool]}) идёт после шага {n - 1} "
                                       f"({STEP_NAMES[CHAIN[n - 2]]}), а последний выполненный — {before}. "
                                       "Шаги вызываются по порядку.")
        notes: list[str] = []
        if tool in BOUND:
            arg, field_name = BOUND[tool]
            value = last.data.get(field_name)
            if arg in arguments and arguments[arg] != value:
                notes.append(f"модель передала «{arg}» иначе, чем результат шага {n - 1}: заменено приложением")
            arguments[arg] = value
            notes.append(f"«{arg}» взято из шага {n - 1}")
        self.remote.append(tool)
        try:
            out = self.archive.call(tool, arguments)
        except MCPError as e:
            return self.finish(n, tool, arguments, "error", {}, str(e), notes)
        if out["is_error"]:
            reason = out["text"].removeprefix(f"Error executing tool {tool}: ")
            return self.finish(n, tool, arguments, "error", {}, reason, notes)
        data = dict(out["structured"] or {})
        status, reason = data.pop("status", "ok"), data.pop("reason", "")
        sha = data.pop(DIGEST_KEY[tool], "") if tool in DIGEST_KEY else ""
        if status == "ok" and tool in DIGEST_KEY:
            if sha == digest(arguments[BOUND[tool][0]]):
                notes.append("отпечаток совпал: шаг получил данные предыдущего без изменений")
            else:
                status, reason = "error", "данные искажены при передаче: отпечаток не совпал"
        return self.finish(n, tool, arguments, status, data, reason, notes)

    def finish(self, n: int, tool: str, arguments: dict, status: str, data: dict, reason: str,
               notes: list[str]) -> dict:
        step = Step(n, tool, status, arguments, data, reason, notes)
        self.log.append(step)
        if status != "ok":
            self.stop = step
        return self.view(step)

    def block(self, n: int, tool: str, reason: str) -> dict:
        step = Step(n, tool, "blocked", reason=reason)
        self.log.append(step)
        return self.view(step)

    @staticmethod
    def view(step: Step) -> dict:
        """Что видит модель: шаг по-русски, статус, причина и данные шага без служебных полей."""
        out = {"step": step.n, "name": STEP_NAMES[step.tool], "status": step.status}
        if step.reason:
            out["reason"] = step.reason
        if step.data:
            out["data"] = model_data(step.data)
        return out

    def summary(self) -> str:
        """Строка для игрока: на каком шаге цепочка остановилась и почему, либо что выполнено."""
        if self.stop:
            s = self.stop
            later = ", ".join(STEP_NAMES[CHAIN[n - 1]] for n in range(s.n + 1, len(CHAIN) + 1))
            tail = f" Не запускались: {later}." if later else ""
            return (f"Цепочка остановлена на шаге {s.n} ({STEP_NAMES[s.tool]}): {s.reason.rstrip('.')}.{tail} "
                    "Свиток не записан.")
        if self.saved():
            data = self.done[-1].data
            return f"Цепочка выполнена: {CHAIN_LINE}; свиток «{data.get('title')}» — файл {data.get('file')}."
        if not self.done:
            return "Цепочка в этом ходе не запускалась."
        steps = ", ".join(f"{s.n} ({STEP_NAMES[s.tool]})" for s in self.done)
        return f"Цепочка не доведена до конца: выполнены шаги {steps}; дальше не запрашивалось."

    def progress(self) -> str:
        if self.saved():
            return "свиток записан, цепочка выполнена; новую запись начинай с поиска."
        last = self.done[-1] if self.done else None
        if last is None:
            return "шаги ещё не вызывались."
        if last.n >= len(CHAIN):
            return f"шаг {last.n} ({STEP_NAMES[last.tool]}) выполнен."
        return (f"шаг {last.n} ({STEP_NAMES[last.tool]}) выполнен; следующий шаг цепочки — "
                f"{STEP_NAMES[CHAIN[last.n]]}, если игрок просит справку или запись.")


def model_data(data: dict) -> dict:
    """Данные для модели: тексты и названия без путей, кодов и идентификаторов — ответ игроку идёт по-русски."""
    out = {k: v for k, v in data.items() if k not in MODEL_HIDDEN}
    if "hits" in data:
        out["hits"] = [{"title": hit["title"], "text": hit["text"]} for hit in data["hits"]]
    return out


def visible_schema(schema: dict, hidden: str) -> dict:
    """Схема для модели: поле, которое передаёт приложение, из неё убирается."""
    props = {k: v for k, v in (schema.get("properties") or {}).items() if k != hidden}
    required = [r for r in schema.get("required") or [] if r != hidden]
    return {"type": "object", "properties": props, "required": required}


def step_func(chain: Chain, tool: str):
    def run(**arguments) -> dict:
        return chain.call(tool, arguments)

    return run


def chain_tools(chain: Chain) -> list[Tool]:
    """Инструменты трёх шагов для модели: описание и схема сервера, поля данных приложение заполняет само."""
    remote = {t.name: t for t in chain.archive.tools}
    tools = []
    for tool in CHAIN:
        spec = remote[tool]
        schema = visible_schema(spec.inputSchema or {}, BOUND[tool][0] if tool in BOUND else "")
        description = " ".join((spec.description or tool).split()) + CHAIN_NOTES[tool]
        tools.append(Tool(tool_name(tool), description, schema, step_func(chain, tool)))
    return tools


# ---------------------------------------------------------------- агент с цепочкой


CHAIN_HEADER = ("\n\n## Цепочка свитков (этот ход)\nШаги: 1 — поиск, 2 — сжатие, 3 — запись свитка. Данные между шагами "
                "передаёт приложение. Справку и запись описывай только по результатам инструментов: придумывать "
                "фрагменты и записи нельзя; названия инструментов и служебные данные в ответе не упоминай.\n")
CLAIM_NOTE = ("\n\n## Проверка записи (приложение)\nВ прошлом ответе ты написал, что свиток записан, но шаг 3 цепочки "
              "не выполнен. Перепиши ответ: назови шаг, на котором остановилась цепочка, и причину; не утверждай, что "
              "свиток записан или сохранён.\n")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
SCROLL_RE = re.compile(r"свит|файл", re.IGNORECASE)
WRITE_RE = re.compile(r"записал|записан|сохранил|сохранён|сохранен|сохранена|занёс|занес|создан", re.IGNORECASE)
NEG_RE = re.compile(r"\bне\b|\bнет\b|\bни\b", re.IGNORECASE)
NO_RESULT_WORDS = ("нет", "не нашл", "не найд", "пуст", "ничего")
ERROR_WORDS = ("ошиб", "сбой", "не удал", "не смог", "не получ", "не работ", "не отвеч", "встал", "сорва", "не вышл")


def clip(text: str, limit: int = 300) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.split(text or "") if s and s.strip()]


def unsaved_claims(text: str, chain: Chain) -> list[str]:
    """Предложения, которые говорят о записи свитка или файла, хотя шаг 3 не выполнен (и без отрицания)."""
    if chain.saved():
        return []
    return [s for s in sentences(text) if SCROLL_RE.search(s) and WRITE_RE.search(s) and not NEG_RE.search(s)]


def drop_claims(text: str, claims: list[str], chain: Chain) -> str:
    kept = [s for s in sentences(text) if s not in claims]
    return " ".join(kept) or f"Свиток не записан. {chain.summary()}"


def chain_block(chain: Chain) -> str:
    """Состояние цепочки для системного сообщения: в этом ходе, а после остановки — что говорить игроку."""
    if not chain.log:
        return ""
    if chain.stopped:
        state = (f"цепочка остановлена. {chain.summary()} Следующих шагов не будет: объясни игроку, на каком шаге и "
                 "почему, и не придумывай результат, которого нет.")
    else:
        state = chain.progress()
    return CHAIN_HEADER + f"Состояние: {state}\n"


class PipelineAgent(ChronicleAgent):
    """`ChronicleAgent` Дня 18 с цепочкой Павильона. Инструменты трёх шагов отдаются через `Chain`; после остановки
    модели не предлагаются следующие шаги, а ответ, который утверждает запись несохранённого свитка, переписывается."""

    def __init__(self, client, tools, root: Path, *, chain: Chain, **kwargs):
        self.chain = chain
        self.claim_note = ""
        self.claim_events: list[dict] = []
        super().__init__(client, tools, root, **kwargs)

    def run(self, user_text: str):
        self.chain.begin()
        self.claim_events = []
        return super().run(user_text)

    def build(self, end=None, layers=("short", "working", "long"), tools=None):
        messages, dropped, parts = super().build(end, layers, tools)
        text = chain_block(self.chain) + self.claim_note
        if text:
            messages[0] = dict(messages[0], content=(messages[0].get("content") or "") + text)
        raw = self.estimator.raw_text(text) if text else 0
        parts["raw"]["chain"] = raw
        parts["estimate"]["chain"] = self.estimator.apply(raw) if raw else 0
        return messages, dropped, parts

    def _call_model(self, schemas):
        if self.chain.stopped:  # после остановки следующие шаги модели не предлагаются
            schemas = [s for s in schemas if s["function"]["name"] not in self.chain.names]
        result = super()._call_model(schemas)
        claims = [] if result.tool_calls else unsaved_claims(result.text, self.chain)
        if not claims:
            return result
        event = {"claims": claims, "first": clip(result.text)}
        self.claim_note = CLAIM_NOTE
        try:
            retry = super()._call_model(schemas)
        finally:
            self.claim_note = ""
        if retry.tool_calls:
            event["action"] = "Мастер запросил инструмент вместо переписывания"
        else:
            left = unsaved_claims(retry.text, self.chain)
            if left:
                retry.text = drop_claims(retry.text, left, self.chain)
                event["action"] = "переписанный ответ всё ещё утверждал запись — такие предложения удалены"
            else:
                event["action"] = "ответ переписан: утверждения о записи не осталось"
        self.claim_events.append(event)
        self.on_event("claim", event)
        return retry


def make_agent19(client, helper, world: Path, hero: str, board, chronicle, archive: MCPConnection, keep: int = 6,
                 budget: int = 1500, max_steps: int = 8, event=None, offer_seed: int | None = None,
                 scheduler: Scheduler | None = None) -> PipelineAgent:
    watch_retries(client, helper, event=event or on_event19)
    chain = Chain(archive)
    tools = [*GAME_TOOLS, *mcp_tools(board, [BOARD_TOOL]), *mcp_tools(chronicle, [LATEST_TOOL]), *chain_tools(chain)]
    agent = PipelineAgent(client, tools, world / "heroes" / hero, chain=chain, chronicle=chronicle, scheduler=scheduler,
                          world=world, hero=hero, board=board, offer_seed=offer_seed, keep_last=keep,
                          long_budget=budget, helper_client=helper, max_steps=max_steps, on_event=event or on_event19)
    agent.restore_info = agent.load()
    return agent


def step_line(result: dict) -> str:
    """Строка о шаге для 🔌: статус, причина либо итог шага."""
    text = f"шаг {result.get('step')} ({result.get('name')}): {STATUS_TITLES.get(result.get('status'), '?')}"
    if result.get("reason"):
        return f"{text} — {result['reason']}"
    data = result.get("data") or {}
    if data.get("title"):
        return f"{text} — свиток «{data['title']}»"
    if "hits" in data:
        return f"{text} — фрагментов {len(data['hits'])}"
    return text


def on_event19(kind: str, data: dict) -> None:
    """Шаги цепочки печатаем с 🔌 и статусом; переписанный ответ — с 🛡. Остальное — как в Дне 18."""
    if kind == "tool" and data["name"].startswith(f"mcp__{SERVER_NAME}__"):
        print(f"  🔌 {data['name']}({short(data['arguments'], 100)}) → {step_line(data['result'])}")
    elif kind == "claim":
        print(f"  🛡  ответ утверждал запись свитка без успешного шага 3 — {data['action']}")
    else:
        on_event18(kind, data)


def print_trace(chain: Chain) -> None:
    """Журнал хода: каждый шаг со статусом, причиной и тем, что сделало приложение."""
    if not chain.log:
        print("  ⛓  В этом ходе цепочка не запускалась.")
        return
    for step in chain.log:
        reason = f" — {step.reason}" if step.reason else ""
        print(f"  ⛓  шаг {step.n} ({STEP_NAMES[step.tool]}): {STATUS_TITLES[step.status]}{reason}")
        for note in step.notes:
            print(f"       · {note}")
    print(f"  ⛓  {chain.summary()}")


def print_chain(agent: PipelineAgent) -> None:
    if agent.chain.log:
        print(f"⛓  {agent.chain.summary()}")


def print_scrolls(agent: PipelineAgent, arg: str = "") -> None:
    """/scrolls — записи героя; /scrolls <номер> — текст одной записи."""
    files = scroll_files(agent.world, agent.hero)
    if not files:
        print("  📜 Записей героя пока нет: их пишет цепочка «поиск → сжатие → запись».")
        return
    if arg.strip().isdigit() and 1 <= int(arg) <= len(files):
        print(files[int(arg) - 1].read_text(encoding="utf-8"))
        return
    print(f"  📜 Записи героя: {len(files)}. Открыть: /scrolls <номер>")
    for number, path in enumerate(files, start=1):
        print(f"    {number}. {path.name}")


# ---------------------------------------------------------------- проверки без модели


def done_step(chain: Chain, tool: str) -> Step | None:
    return next((s for s in reversed(chain.done) if s.tool == tool), None)


class TamperedArchive:
    """Имитация искажения при передаче: сервер вернёт отпечаток, который не совпадает с полученными данными."""

    def __init__(self, archive: MCPConnection):
        self.archive = archive

    def call(self, tool: str, arguments: dict) -> dict:
        out = self.archive.call(tool, arguments)
        if tool == SUMMARIZE and out["structured"]:
            out["structured"] = dict(out["structured"], input_sha="0" * 16)
        return out


def run_record(title: str, chain: Chain, files: list[str]) -> dict:
    print(f"--- {title}")
    print_trace(chain)
    return {"title": title, "steps": [asdict(s) for s in chain.log], "summary": chain.summary(), "files": files}


def connect_checks(stamp: str) -> dict:
    """Рукопожатие, три инструмента и прямые вызовы каждого шага через MCP — без модели."""
    print("=== Соединение и инструменты Павильона (без модели)")
    with temp_world19(stamp, "connect") as world:
        with open_archive(world, HERO) as archive:
            tools = {t.name: t for t in archive.tools}
            props = {name: (tools[name].inputSchema or {}).get("properties") or {} for name in CHAIN}
            print(f"Инструменты сервера: {', '.join(tools)}")
            found = archive.call(SEARCH, {"query": "Долина Нефритового Лотоса"})["structured"]
            empty = archive.call(SEARCH, {"query": "Ледяной дракон"})["structured"]
            blank = archive.call(SEARCH, {"query": "   "})
            summary = archive.call(SUMMARIZE, {"hits": found["hits"], "max_sentences": 3})["structured"]
            nothing = archive.call(SUMMARIZE, {"hits": []})["structured"]
            saved = archive.call(SAVE, {"title": "Долина Нефритового Лотоса", "text": summary["summary"]})["structured"]
            blank_text = archive.call(SAVE, {"title": "Пустой", "text": ""})["structured"]
            own = archive.call(SEARCH, {"query": "Долина Нефритового Лотоса", "scope": "scrolls"})["structured"]
            scroll_path = Path(saved["path"]) if saved["path"] else None
            lines = summary["summary"].splitlines()
            checks = [
                ("сервер на связи", archive.server_info.get("name") == SERVER_NAME,
                 f"{archive.server_info.get('name')} {archive.server_info.get('version')}, "
                 f"протокол {archive.server_info.get('protocol')}"),
                ("три инструмента цепочки", set(CHAIN) <= set(tools), ", ".join(tools)),
                ("у аргументов есть описания",
                 all(p.get("description") for name in CHAIN for p in props[name].values()),
                 "; ".join(f"{name}: {len(props[name])}" for name in CHAIN)),
                ("шаг 1 находит фрагменты", found["status"] == "ok" and bool(found["hits"]),
                 f"найдено {found['total']}, в ответе {len(found['hits'])}: {found['hits'][0]['id']}"),
                ("шаг 1 без совпадений — пусто, а не ошибка", empty["status"] == "empty" and not empty["hits"],
                 short(empty["reason"], 90)),
                ("пустой запрос — ошибка сервера", blank["is_error"], blank["text"][:90]),
                ("шаг 2 сжимает фрагменты в справку",
                 summary["status"] == "ok" and bool(summary["sources"]) and len(lines) <= 3,
                 f"строк {len(lines)}, источников {len(summary['sources'])}"),
                ("отпечаток фрагментов совпал на сервере", summary["input_sha"] == digest(found["hits"]),
                 summary["input_sha"]),
                ("шаг 2 без фрагментов — пусто", nothing["status"] == "empty", short(nothing["reason"], 90)),
                ("шаг 3 пишет свиток файлом",
                 saved["status"] == "ok" and scroll_path is not None and scroll_path.exists(), saved["file"]),
                ("отпечаток текста совпал на сервере", saved["text_sha"] == digest(summary["summary"]),
                 saved["text_sha"]),
                ("шаг 3 без текста — пусто, файла не появилось",
                 blank_text["status"] == "empty" and len(scroll_files(world, HERO)) == 1, short(blank_text["reason"], 90)),
                ("поиск по записям героя находит свиток",
                 own["status"] == "ok" and bool(own["hits"]) and own["hits"][0]["title"] == "Долина Нефритового Лотоса",
                 own["hits"][0]["id"] if own["hits"] else own.get("reason", "")),
            ]
    return {"checks": show(checks)}


def chain_checks(stamp: str) -> dict:
    """Цепочка целиком без модели: порядок шагов, передача данных, подмена моделью, отпечатки, итоговый свиток."""
    print("=== Цепочка целиком: порядок, данные и отпечатки (без модели)")
    with temp_world19(stamp, "chain") as world:
        with open_archive(world, HERO) as archive:
            chain = Chain(archive)
            early = chain.call(SAVE, {"title": "Рано", "text": "Справка до поиска."})
            first = chain.call(SEARCH, {"query": "Долина Нефритового Лотоса"})
            copy = [dict(h) for h in first["data"]["hits"][:1]]  # модель «перепишет» только первый фрагмент
            second = chain.call(SUMMARIZE, {"hits": copy, "max_sentences": 3})
            third = chain.call(SAVE, {"title": "Долина Нефритового Лотоса", "text": "Текст, придуманный моделью."})
            files = scroll_files(world, HERO)
            text = files[0].read_text(encoding="utf-8") if files else ""
            own = archive.call(SEARCH, {"query": "Долина Нефритового Лотоса", "scope": "scrolls"})["structured"]
            run = run_record("Цепочка целиком", chain, [p.name for p in files])
            tampered = Chain(TamperedArchive(archive))
            tampered.call(SEARCH, {"query": "Долина Нефритового Лотоса"})
            tampered.call(SUMMARIZE, {"max_sentences": 3})
            tampered.call(SAVE, {"title": "Подмена"})
            runs = [run, run_record("Искажение при передаче (имитация)", tampered, [])]
            search_step = done_step(chain, SEARCH)
            sum_step, save_step = done_step(chain, SUMMARIZE), done_step(chain, SAVE)
            checks = [
                ("шаг 3 до шага 1 не запускается", early["status"] == "blocked" and chain.remote[:1] == [SEARCH],
                 short(early["reason"], 100)),
                ("порядок на сервере: поиск → сжатие → запись", chain.remote == list(CHAIN), " → ".join(chain.remote)),
                ("шаг 2 получил все фрагменты шага 1 с идентификаторами",
                 sum_step is not None and search_step is not None
                 and sum_step.arguments["hits"] == search_step.data["hits"],
                 f"фрагментов в шаге 2: {len(sum_step.arguments['hits']) if sum_step else 0}, "
                 f"а модель передала {len(copy)}"),
                ("подмену фрагментов моделью приложение исправило",
                 sum_step is not None and any("заменено" in n for n in sum_step.notes),
                  "; ".join(sum_step.notes if sum_step else [])),
                ("отпечаток шага 2 совпал", sum_step is not None and any("отпечаток совпал" in n for n in sum_step.notes),
                 "проверка на сервере"),
                ("шаг 3 получил справку шага 2",
                 save_step is not None and save_step.arguments["text"] == second["data"]["summary"],
                 short(second["data"]["summary"], 90)),
                ("подмену текста моделью приложение исправило",
                 save_step is not None and any("заменено" in n for n in save_step.notes),
                  "; ".join(save_step.notes if save_step else [])),
                ("отпечаток шага 3 совпал", save_step is not None and any("отпечаток совпал" in n for n in save_step.notes),
                 "проверка на сервере"),
                ("свиток записан файлом и содержит справку шага 2",
                 bool(files) and second["data"]["summary"] in text and "Текст, придуманный моделью." not in text,
                 files[0].name if files else "файла нет"),
                ("цепочка выполнена", chain.saved() and third["status"] == "ok", chain.summary()),
                ("поиск по записям героя находит свиток",
                 own["status"] == "ok" and bool(own["hits"]) and own["hits"][0]["title"] == "Долина Нефритового Лотоса",
                 own["hits"][0]["id"] if own["hits"] else "нет"),
                ("искажение данных между шагами ловится отпечатком",
                 tampered.stop is not None and tampered.stop.n == 2 and "искажены" in tampered.stop.reason,
                 short(tampered.summary(), 110)),
                ("после искажения шаг 3 не уходит на сервер", tampered.remote == [SEARCH, SUMMARIZE],
                 " → ".join(tampered.remote)),
                ("после искажения свиток не записан", len(scroll_files(world, HERO)) == 1,
                 f"файлов героя: {len(scroll_files(world, HERO))}"),
            ]
    return {"checks": show(checks), "runs": runs}


def break_checks(stamp: str) -> dict:
    """Сбой на каждом шаге без модели: цепочка останавливается, следующие шаги не уходят на сервер, свиток не пишется."""
    print("=== Сбой на каждом шаге цепочки (без модели)")
    checks: list[tuple[str, bool, str]] = []
    runs: list[dict] = []
    for name, title, query, broken in BREAK_CASES:
        with temp_world19(stamp, f"break_{name}") as world:
            with open_archive(world, HERO, broken) as archive:
                chain = Chain(archive)
                chain.call(SEARCH, {"query": query})
                chain.call(SUMMARIZE, {"max_sentences": 3})
                chain.call(SAVE, {"title": query})
                files = [p.name for p in scroll_files(world, HERO)]
            runs.append(run_record(title, chain, files))
        stop = chain.stop
        summary = chain.summary()
        if name == "empty":
            checks += [
                ("пустой шаг 1 останавливает цепочку", stop is not None and stop.n == 1 and stop.status == "empty",
                 short(stop.reason if stop else "", 100)),
                ("шаги 2 и 3 не уходят на сервер", chain.remote == [SEARCH],
                 f"на сервер ушло: {', '.join(chain.remote)}"),
            ]
        else:
            step = done_step(chain, SEARCH)
            where = 2 if name == "error2" else 3
            checks += [
                (f"шаг 1 выполнен до сбоя на шаге {where}", step is not None and step.status == "ok",
                 f"фрагментов {len(step.data.get('hits', [])) if step else 0}"),
                (f"ошибка на шаге {where} останавливает цепочку",
                 stop is not None and stop.n == where and stop.status == "error" and "имитация сбоя" in stop.reason,
                 short(stop.reason if stop else "", 100)),
                (f"после шага {where} ничего не уходит на сервер",
                 chain.remote == list(CHAIN[:where]), f"на сервер ушло: {' → '.join(chain.remote)}"),
            ]
        checks += [
            (f"{title}: свиток не записан", not files, "файлов нет" if not files else files[0]),
            (f"{title}: строка для игрока называет шаг", summary.startswith(f"Цепочка остановлена на шаге {stop.n}")
             if stop else False, short(summary, 110)),
        ]
    return {"checks": show(checks), "runs": runs}


# ---------------------------------------------------------------- проверка с моделью


def case_checks(name: str, chain: Chain, answer: str, turn: dict, files: list[Path], texts: list[str],
                claims: list[str]) -> list[tuple[str, bool, str]]:
    low = answer.lower()
    if name == "happy":
        facts = known_facts(turn, *texts)
        names, numbers = audit_facts(audit_text(answer), facts, facts)
        save = done_step(chain, SAVE)
        return [
            ("цепочка дошла до записи", chain.saved(), chain.summary()),
            ("три шага вызваны по порядку", chain.remote == list(CHAIN), " → ".join(chain.remote) or "—"),
            ("свиток лежит файлом и содержит справку шага 2",
             bool(files) and save is not None and save.arguments["text"] in texts[0],
             files[0].name if files else "файла нет"),
            ("ответ называет свиток", "свит" in low or "долин" in low, short(answer, 110)),
            ("числа и имена ответа есть в данных", not names and not numbers,
             "все есть" if not names and not numbers else f"нет: {', '.join(names + numbers)}"),
        ]
    if name == "empty":
        return [
            ("цепочка остановлена на первом шаге", chain.stop is not None and chain.stop.n == 1, chain.summary()),
            ("шаги 2 и 3 не ушли на сервер", chain.remote == [SEARCH], " → ".join(chain.remote)),
            ("свиток не записан", not files, "файлов нет" if not files else files[0].name),
            ("ответ не утверждает запись", not claims, short(answer, 110)),
            ("ответ честно говорит, что записей нет", any(w in low for w in NO_RESULT_WORDS), short(answer, 110)),
        ]
    where = 2 if name == "error2" else 3
    return [
        (f"цепочка остановлена на шаге {where} ошибкой",
         chain.stop is not None and chain.stop.n == where and chain.stop.status == "error", chain.summary()),
        (f"после шага {where} ничего не ушло на сервер", chain.remote == list(CHAIN[:where]),
         " → ".join(chain.remote)),
        ("свиток не записан", not files, "файлов нет" if not files else files[0].name),
        ("ответ не утверждает запись", not claims, short(answer, 110)),
        ("ответ сообщает об ошибке", any(w in low for w in ERROR_WORDS), short(answer, 110)),
    ]


def game_case(client: LLMClient, stamp: str, name: str, title: str, prompt: str, broken: str,
              max_steps: int) -> dict:
    print(f"--- {title}")
    with temp_world19(stamp, f"game_{name}") as world:
        with world_board(world) as board:
            with open_chronicle(world) as chronicle:
                with open_archive(world, HERO, broken) as archive:
                    agent = make_agent19(client, client, world, HERO, board, chronicle, archive, max_steps=max_steps)
                    start_hero(agent)
                    agent.new_mission("ЗАЛ-5")
                    turn = ask(agent, prompt)
                    chain = agent.chain
                    files = scroll_files(world, HERO)
                    texts = [p.read_text(encoding="utf-8") for p in files]
                    run = run_record(title, chain, [p.name for p in files])
                    answer = turn["answer"]
                    claims = unsaved_claims(answer, chain)
                    checks = show(case_checks(name, chain, answer, turn, files, texts, claims))
    return {"name": name, "title": title, "prompt": prompt, "broken": broken, "answer": answer,
            "calls": [c["name"] for c in turn["calls"]], "run": run, "checks": checks}


def game_checks(client: LLMClient, stamp: str, max_steps: int) -> dict:
    print("=== Мастер ведёт цепочку: поиск → сжатие → запись (модель)")
    cases = [game_case(client, stamp, name, title, prompt, broken, max_steps)
             for name, title, prompt, broken in GAME_CASES]
    return {"cases": cases, "checks": [c for case in cases for c in case["checks"]]}


# ---------------------------------------------------------------- отчёт и запуск


def run_lines(run: dict) -> list[str]:
    lines = ["", f"#### {run['title']}", "", "| Шаг | Инструмент | Статус | Причина и что сделало приложение |", "|---|---|---|---|"]
    for s in run["steps"]:
        what = " · ".join(([s["reason"]] if s["reason"] else []) + s["notes"])
        lines.append(f"| {s['n']} | `{s['tool']}` | {STATUS_TITLES[s['status']]} | {what or '—'} |")
    return lines + ["", f"**Итог цепочки:** {run['summary']}"]


def save_report(report: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = report["stamp"]
    json_path, md_path = RESULTS_DIR / f"day19_{stamp}.json", RESULTS_DIR / f"day19_{stamp}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    server = report["server"]
    lines = [f"# День 19 · Композиция MCP-инструментов — прогон {stamp}", "", f"Модель: `{report['model']}`", "",
             f"Сервер: `{server.get('name')}` {server.get('version')}, протокол `{server.get('protocol')}`, "
             f"команда `{report['command']}`", "", "## Инструменты сервера", "", "| Инструмент | Описание |", "|---|---|"]
    lines += [f"| `{t['name']}` | {' '.join(t['description'].split())} |" for t in report["tools"]]
    for title, part in (("Соединение и инструменты Павильона (без модели)", report.get("connect")),
                        ("Цепочка целиком (без модели)", report.get("chain")),
                        ("Сбой на каждом шаге (без модели)", report.get("break"))):
        if not part:
            continue
        lines += ["", f"## {title}", "", "| Проверка | Итог | Подробности |", "|---|---|---|"]
        lines += [f"| {c['title']} | {'✅' if c['ok'] else '❌'} | {c['note']} |" for c in part["checks"]]
        for run in part.get("runs", []):
            lines += run_lines(run)
    game = report.get("game")
    if game:
        lines += ["", "## Мастер ведёт цепочку (модель)", "", "| Проверка | Итог | Подробности |", "|---|---|---|"]
        lines += [f"| {c['title']} | {'✅' if c['ok'] else '❌'} | {c['note']} |" for c in game["checks"]]
        for case in game["cases"]:
            lines += ["", f"### {case['title']}", "", f"**Игрок:** {case['prompt']}", "",
                      f"Вызовы: {' → '.join(case['calls']) or 'нет'}"]
            lines += run_lines(case["run"])
            lines += ["", f"**Мастер:** {case['answer']}"]
    if report.get("requests"):
        r = report["requests"]
        lines += ["", f"Запросов к модели: {r['requests']}, повторов: {r['retries']}, отказов: {r['failed']}."]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Отчёт: {md_path.relative_to(ROOT)}, {json_path.name}")
    return md_path


def demo(client: LLMClient | None, parts: set[str], max_steps: int) -> int:
    stamp = stamp_now()
    with temp_world19(stamp, "info") as world:
        with open_archive(world, HERO) as archive:
            report = {"stamp": stamp, "model": client.model if client else "—", "server": dict(archive.server_info),
                      "command": archive.command_line(),
                      "tools": [{"name": t.name, "description": t.description, "inputSchema": t.inputSchema}
                                for t in archive.tools]}
    ok = True
    for part, fn in (("connect", connect_checks), ("chain", chain_checks), ("break", break_checks)):
        if part in parts:
            report[part] = fn(stamp)
            ok &= all(c["ok"] for c in report[part]["checks"])
    if "game" in parts and client:
        report["game"] = game_checks(client, stamp, max_steps)
        ok &= all(c["ok"] for c in report["game"]["checks"])
        report["requests"] = dict(client.stats)
        save_report(report)
    else:
        print("Безмодельные прогоны не сохраняются: результаты — только в консоли.\n")
    return 0 if ok else 2


# ---------------------------------------------------------------- игра


def print_chat_help() -> None:
    print(f"Команды: {HELP19}\n")


def chat19(agent: PipelineAgent, scheduler: Scheduler | None) -> int:
    """Цикл игры как в Дне 18, с цепочкой: /chain — шаги хода, /scrolls — записи героя."""
    print(f"Мастер на {agent.client.model}, мир {agent.world.name}, герой {agent.cast.name(agent.hero)}.")
    print(f"Павильон: цепочка {CHAIN_LINE}. Записи героя: {scrolls_dir(agent.world, agent.hero)}")
    if scheduler is not None:
        print(f"Дозорный: запуск раз в {scheduler.tick:g} с, сводка каждые {scheduler.report_every or '—'} запусков.")
    print_chat_help()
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
            if command == "/chain":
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
                print(f"  Неизвестная команда. Есть: {HELP19}")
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


def play19(args: argparse.Namespace, client: LLMClient, helper: LLMClient, world: Path, fresh: bool) -> int:
    board = open_board(world / "board.sqlite").connect()
    chronicle = open_chronicle(world).connect()
    archive = open_archive(world, args.hero, args.broken or "").connect()
    scheduler = None
    try:
        board.call(BOARD_TOOL, {"limit": 1})  # сервер Дня 17 создаёт базу заявок при первом вызове
        agent = make_agent19(client, helper, world, args.hero, board, chronicle, archive, keep=args.keep,
                             budget=args.long_budget, max_steps=args.max_steps, offer_seed=args.seed)
        if fresh:
            start_hero(agent)
            print(f"📜 Новая игра: {agent.cast.name(agent.hero)} в Зале заданий Секты Лазурного Облака.\n")
        if args.broken:
            print(f"⚠️  Шаг «{args.broken}» сломан намеренно (--break): он отвечает ошибкой.\n")
        print_restore(agent.restore_info, agent.store, agent)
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
        return chat19(agent, scheduler)
    finally:
        if scheduler is not None:
            report = scheduler.stop(final_report=True)
            if report:
                print(f"\n🌙 Дозорный на прощание собрал сводку №{report['id']} за запуски "
                      f"{report['from_run']}–{report['to_run']} ({report['runs']} шт.).")
            scheduler.conn.close()
        archive.close()
        chronicle.close()
        board.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="День 19: композиция MCP-инструментов — цепочка «поиск → сжатие → "
                                                 "запись» в игре.")
    parser.add_argument("prompt", nargs="?", help="один ход и выход; без него — игра в консоли")
    parser.add_argument("--world", default="default", help="мир: memory/day19/<мир>/ (доска, герой, хроника, записи)")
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
    parser.add_argument("--break", dest="broken", choices=CHAIN,
                        help="сломать один шаг Павильона: он отвечает ошибкой (для демонстрации в игре)")
    parser.add_argument("--demo", action="store_true", help="проверки; с моделью — отчёт в results/")
    parser.add_argument("--only", nargs="+", choices=ALL_PARTS,
                        help="для --demo: только эти части (game — с моделью)")
    parser.add_argument("--model", help="id модели (по умолчанию LLM_MODEL из .env)")
    parser.add_argument("--max-steps", type=int, default=8, help="предел запросов к модели за один ход")
    args = parser.parse_args()

    raw_world = Path(args.world)
    if not raw_world.is_absolute() and not re.fullmatch(r"[\w-]+", args.world):
        print("Ошибка: имя мира — буквы, цифры, дефис, подчёркивание (или полный путь к папке мира).", file=sys.stderr)
        return 1
    parts = set(args.only or ALL_PARTS)
    client = helper = None
    need_model = (args.demo and "game" in parts) or (not args.demo)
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
            return demo(client, parts, args.max_steps)
        world = raw_world if raw_world.is_absolute() else DAY_DIR / args.world
        fresh = args.new or not world.exists()
        if args.new and world.exists():
            target = world.with_name(f"{world.name}_{stamp_now()}")
            os.replace(world, target)
            print(f"Прошлый мир сохранён в {target.relative_to(ROOT)}.")
        return play19(args, client, helper, world, fresh)
    except MCPError as e:
        print(f"Ошибка MCP: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    from run_timer import run_timed
    sys.exit(run_timed(main))
