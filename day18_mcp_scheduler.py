"""День 18. Планировщик и фоновые задачи: дозорный собирает мир по расписанию и пишет летопись за период.

Мастер игры из Дня 17 (`BoardAgent`: Зал заданий, задания, память, факты) получает **дозорного** — фоновый
процесс, который запускается по расписанию и работает, пока герой отдыхает:

    chronicle_server.py — наш MCP-сервер «Хроника Девяти Рек» (FastMCP, stdio):
                          · collect_world — получение данных: доска заявок из SQLite мира, опубликованное состояние
                            героя (hero_state.json), напоминания о сроках и перемены с прошлого запуска;
                          · save_run — сохранение запуска: строка в SQLite и файл runs/run_NNNNNN.json;
                          · read_period — чтение накопленного за период: агрегат по всем запускам диапазона;
                          · save_report — сохранение сводки за период (SQLite + reports/report_NNN.md);
                          · latest_report — последняя сводка: её читает Мастер;
    Scheduler           — фоновый поток: каждые --tick секунд делает запуск (collect_world → save_run), а каждый
                          --report-every запусков собирает сводку (read_period → save_report). Исключения
                          в запуске не роняют игру: дозорный пишет их в журнал и живёт дальше;
    ChronicleAgent      — `BoardAgent` Дня 17, которому дозорный отдаёт сводку: она входит в промпт как «Хроника
                          мира», а инструмент `latest_report` Мастер может вызвать сам (что нового в мире);
    --daemon            — планировщик отдельным процессом, без игры и без модели: несколько запусков подряд
                          без участия человека.

Зачем это игре: между сессиями мир не замирает — дозорный копит, что случилось (заявки взяли, сдали, герой
продвинулся, срок истекает), а регулярная сводка возвращается в игру как «что случилось, пока герой отдыхал».
Сводка собирается из всех запусков периода, а не из последнего.

    python day18_mcp_scheduler.py                        # игра; дозорный идёт в фоне, пока идёт игра
    python day18_mcp_scheduler.py --new                  # новый мир и новый герой
    python day18_mcp_scheduler.py --tick 30 --report-every 4   # расписание: запуск раз в 30 с, сводка каждые 4
    python day18_mcp_scheduler.py --no-scheduler         # игра без дозорного (как День 17)
    python day18_mcp_scheduler.py --daemon --ticks 3     # только планировщик: 3 запуска и выход, без модели
    python day18_mcp_scheduler.py --demo --only connect     # рукопожатие, инструменты, прямые вызовы — без модели
    python day18_mcp_scheduler.py --demo --only runs        # несколько запусков по расписанию — без модели
    python day18_mcp_scheduler.py --demo --only accumulate  # данные копятся между запусками — без модели
    python day18_mcp_scheduler.py --demo --only report      # сводка из всех запусков периода — без модели
    python day18_mcp_scheduler.py --demo --only daemon      # планировщик отдельным процессом — без модели
    python day18_mcp_scheduler.py --demo                    # все части, игровой ход с моделью и отчёт в results/

Безмодельные проверки ничего не сохраняют: результаты печатаются в консоль. Отчёт в results/ пишет прогон с моделью.
"""
import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from config import ConfigError, load_settings
from day6_agent import short
from day7_memory import MEMORY_DIR, ROOT, StoreError, now_iso, print_history, print_restore
from day8_tokens import print_ledger
from day9_compression import watch_retries
from day10_strategies import write_json
from day11_memory_layers import GAME_TOOLS, SECTION_ALIASES, mission_command, print_memory, stamp_now
from day12_personalization import print_card, print_context12
from day13_task_state import circle_title, forms_need, op_label as op_label13, print_journal, print_policy, \
    print_rules, print_state, qi_need, state_arg
from day14_invariants import inv_command, print_invariants
from day15_staleness import fact_command, print_facts, print_rules15, print_turn15
from day16_mcp import MCPConnection, MCPError, audit_facts, mcp_tools
from day17_mcp_tool import (BOARD_TOOL, BoardAgent, audit_ready, has_mission, offer_command, open_board, start_hero,
                            useful_option)
from llm_client import LLMClient, LLMError

RESULTS_DIR = ROOT / "results"
DAY_DIR = MEMORY_DIR / "day18"
CHRONICLE_SERVER = ROOT / "chronicle_server.py"
SERVER_NAME = "chronicle"
HERO = "luchen"
COLLECT_TOOL = "collect_world"
SAVE_TOOL = "save_run"
PERIOD_TOOL = "read_period"
REPORT_TOOL = "save_report"
LATEST_TOOL = "latest_report"
LATEST_TOOL_NAME = f"mcp__{SERVER_NAME}__{LATEST_TOOL}"  # так инструмент видит модель
HERO_STATE = "hero_state.json"
TICK = 120.0  # секунды между запусками дозорного
REPORT_EVERY = 15  # через сколько запусков собирать сводку
ALL_PARTS = ("connect", "runs", "accumulate", "report", "daemon", "game")
HELP18 = ("/chronicle — сводка дозорного, /chronicle runs — последние запуски, /fact …, /invariant …, /state, /fsm, "
          "/approve, /go <этап>, /pause, /resume, /breakthrough, /journal, /guard, /policy, /event, /remember, /forget, "
          "/mission …, /card, /memory, /context, /newchat, /tokens, /history, /exit")


def short_stamp(stamp: str) -> str:
    """«2026-11-30T01:22:57+03:00» → «30.11 01:22:57»: время в сводке должно быть коротким."""
    try:
        return datetime.fromisoformat(stamp).strftime("%d.%m %H:%M:%S")
    except (TypeError, ValueError):
        return stamp


def open_chronicle(world: Path) -> MCPConnection:
    """Сервер хроники этого мира: у каждого мира своя база запусков и сводок."""
    return MCPConnection(SERVER_NAME, sys.executable, [str(CHRONICLE_SERVER), "--world", str(world)],
                         world / "chronicle" / "server.log")


@contextmanager
def world_board(world: Path):
    """Доска заявок мира. Сервер Дня 17 создаёт базу при первом вызове, поэтому сразу делаем один запрос:
    иначе хроника прочитает ещё не созданную доску."""
    with open_board(world / "board.sqlite") as board:
        board.call(BOARD_TOOL, {"limit": 1})
        yield board


@contextmanager
def temp_world(stamp: str, name: str):
    """Временный мир для проверки: удаляется целиком, база заявок создаётся сервером Дня 17."""
    world = DAY_DIR / f"tmp_{stamp}_{name}"
    shutil.rmtree(world, ignore_errors=True)
    world.mkdir(parents=True, exist_ok=True)
    try:
        yield world
    finally:
        shutil.rmtree(world, ignore_errors=True)


# ---------------------------------------------------------------- планировщик


def report_text(period: dict) -> str:
    """Черновик сводки по агрегату: его пишет код, а Мастер может пересказать своими словами."""
    first, last = period.get("board_first") or {}, period.get("board_last") or {}
    lines = [f"Запуски №{period.get('from_run', 0)}–№{period.get('to_run', 0)}: всего {period.get('runs', 0)}, "
             f"с {short_stamp(period.get('first_at', ''))} по {short_stamp(period.get('last_at', ''))}.",
             f"Доска: открыто {first.get('open', 0)} → {last.get('open', 0)}, "
             f"взято {first.get('taken', 0)} → {last.get('taken', 0)}, "
             f"сдано {first.get('done', 0)} → {last.get('done', 0)}."]
    changes = period.get("changes") or []
    lines.append("Перемены:" if changes else "Перемены: нет — мир стоял на месте.")
    lines += [f"- {c['text']}" for c in changes]
    old, new = period.get("hero_first") or {}, period.get("hero_last") or {}
    if old and new:
        delta = int(new.get("qi", 0)) - int(old.get("qi", 0))
        lines.append(f"Герой {new.get('name') or new.get('hero') or '—'}: {new.get('circle') or '—'}; "
                     f"ци {old.get('qi', 0)} → {new.get('qi', 0)} ({delta:+d}); "
                     f"ходов {old.get('turns', 0)} → {new.get('turns', 0)}; "
                     f"задание «{new.get('mission') or 'нет'}»" +
                     (f", этап {new['stage']}" if new.get("stage") else "") + ".")
    reminders = period.get("reminders") or []
    deadlines = [r for r in reminders if r.get("kind") == "deadline"]
    stale = [r for r in reminders if r.get("kind") == "stale"]
    if deadlines:
        lines.append("Напоминания:")
        lines += [f"- {r['text']}" for r in deadlines]
    if stale:
        keys = ", ".join(r["key"] for r in stale)
        lines.append(f"- {len(stale)} заявок подряд висят на доске без дела: {keys}")
    hero_id = (new.get("hero") or "") if old and new else ""
    if hero_id:  # «держатель luchen» — id для папок; в тексте сводки нужно имя героя
        lines = [line.replace(f"держатель {hero_id}", f"держатель {new.get('name') or hero_id}") for line in lines]
    return "\n".join(lines)


class Scheduler:
    """Фоновый процесс приложения: по расписанию вызывает инструменты хроники через MCP.

    Один запуск — collect_world и save_run; каждые report_every запусков — read_period и save_report.
    Работает в своём потоке (в игре) или в отдельном процессе (--daemon). Ошибка запуска не убивает дозорного:
    он пишет её в журнал и повторяет следующий запуск по расписанию.
    """

    def __init__(self, conn: MCPConnection, *, hero: str = "", world: Path | None = None, tick: float = TICK,
                 report_every: int = REPORT_EVERY, narrator=None, model: str = "", log_path: Path | None = None,
                 echo: bool = True, on_report=None):
        self.conn = conn
        self.hero = hero
        self.world = world
        self.tick = max(tick, 0.01)
        self.report_every = max(report_every, 0)
        self.narrator = narrator
        self.model = model
        self.log_path = log_path
        self.echo = echo
        self.on_report = on_report
        self.runs: list[dict] = []
        self.reports: list[dict] = []
        self.errors: list[str] = []
        self.report_from = 1
        self.last_saved = 0
        self.stopped = threading.Event()
        self.thread: threading.Thread | None = None
        self._prepared = False
        self._lock = threading.Lock()

    # --- инструменты MCP

    def call(self, tool: str, arguments: dict | None = None) -> dict:
        out = self.conn.call(tool, arguments or {})
        if out["is_error"]:
            raise ValueError(out["text"].removeprefix(f"Error executing tool {tool}: "))
        return out["structured"] or {}

    def log(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        if self.echo:
            print(f"  [{stamp}] {text}")
        if self.log_path is not None:
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(f"[{stamp}] {text}\n")
            except OSError:
                pass  # журнал — не повод останавливать дозорного

    def prepare(self) -> None:
        """С какого запуска считать период: с первого, следующего за последней сводкой."""
        if self._prepared:
            return
        self._prepared = True
        try:
            latest = self.call(LATEST_TOOL)
        except (MCPError, ValueError) as e:
            self.errors.append(str(e))
            return
        if latest.get("found"):
            self.report_from = int(latest.get("to_run") or 0) + 1

    # --- один запуск и сводка

    def tick_once(self) -> dict:
        self.prepare()
        snapshot = self.call(COLLECT_TOOL, {"hero": self.hero})
        saved = self.call(SAVE_TOOL, {"snapshot": snapshot})
        record = {"run": saved["run"], "at": saved["at"], "total": saved["total"],
                  "changes": snapshot.get("changes") or [], "reminders": snapshot.get("reminders") or []}
        with self._lock:
            self.runs.append(record)
            self.last_saved = max(self.last_saved, record["run"])
        changes = [c["text"] for c in record["changes"]]
        tail = ("; ".join(changes) if changes else "без перемен")
        notes = f"; напоминаний {len(record['reminders'])}" if record["reminders"] else ""
        self.log(f"🌙 дозор №{record['run']}: {tail}{notes}")
        if self.report_every and record["run"] % self.report_every == 0:
            self.build_report()
        return record

    def build_report(self) -> dict | None:
        """Сводка за период с прошлой сводки: read_period по всем запускам периода, при возможности — рассказ Мастера."""
        self.prepare()
        period = self.call(PERIOD_TOOL, {"from_run": self.report_from, "to_run": 0})
        if not period.get("runs"):
            return None
        draft = report_text(period)
        text, source = draft, "код"
        if self.narrator is not None:
            try:
                written = (self.narrator(period, draft) or "").strip()
            except LLMError as e:
                self.errors.append(str(e))
                self.log(f"⚠️  Мастер не составил сводку: {e}; остаётся черновик кода")
                written = ""
            if written:
                text, source = written, "модель"
        saved = self.call(REPORT_TOOL, {"text": text, "from_run": period["from_run"], "to_run": period["to_run"],
                                        "runs": period["runs"], "source": source,
                                        "model": self.model if source == "модель" else ""})
        self.report_from = period["to_run"] + 1
        report = {"id": saved["id"], "at": saved["at"], "from_run": period["from_run"], "to_run": period["to_run"],
                  "runs": period["runs"], "source": source, "text": text, "draft": draft, "period": period}
        with self._lock:
            self.reports.append(report)
        self.log(f"📜 сводка №{report['id']}: запуски {report['from_run']}–{report['to_run']} "
                 f"({report['runs']} шт.), источник: {source}")
        if self.on_report is not None:
            self.on_report(report)
        return report

    # --- поток и режимы

    def start(self) -> "Scheduler":
        if self.thread is not None:
            return self
        self.stopped.clear()
        self.thread = threading.Thread(target=self.loop, name="chronicle-scheduler", daemon=True)
        self.thread.start()
        return self

    def loop(self) -> None:
        while not self.stopped.is_set():
            try:
                self.tick_once()
            except (MCPError, ValueError, OSError) as e:
                self.errors.append(str(e))
                self.log(f"⚠️  дозор: запуск не прошёл — {e}")
            self.stopped.wait(self.tick)

    def stop(self, final_report: bool = False) -> dict | None:
        """Остановить дозорного. final_report — дописать сводку за запуски, не попавшие в последнюю по расписанию."""
        self.stopped.set()
        if self.thread is not None:
            self.thread.join(timeout=15)
            self.thread = None
        if final_report and self.last_saved >= self.report_from:
            try:
                return self.build_report()
            except (MCPError, ValueError, OSError) as e:
                self.errors.append(str(e))
                self.log(f"⚠️  дозор: итоговая сводка не собрана — {e}")
        return None

    def run_blocking(self, max_ticks: int = 0, max_reports: int = 0) -> None:
        """Дозорный отдельным процессом: работает, пока не наберёт max_ticks запусков или его не прервут."""
        print(f"Дозорный запущен: мир {self.world.name if self.world else '—'}, запуск раз в {self.tick:g} с, "
              f"сводка каждые {self.report_every or '—'} запусков. Ctrl+C — остановить.\n")
        try:
            while not self.stopped.is_set():
                try:
                    self.tick_once()
                except (MCPError, ValueError, OSError) as e:
                    self.errors.append(str(e))
                    self.log(f"⚠️  дозор: запуск не прошёл — {e}")
                if max_ticks and len(self.runs) >= max_ticks:
                    break
                if max_reports and len(self.reports) >= max_reports:
                    break
                self.stopped.wait(self.tick)
        except KeyboardInterrupt:
            print("\nДозорный остановлен вручную.")
        finally:
            self.stopped.set()
        print(f"\nИтог дозорного: запусков {len(self.runs)}, сводок {len(self.reports)}, ошибок {len(self.errors)}.")

    def wait_runs(self, count: int, timeout: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if len(self.runs) >= count:
                return True
            time.sleep(0.02)
        return len(self.runs) >= count

    def close(self) -> None:
        """Остановить дозорного и закрыть его соединение с сервером."""
        self.stop()
        self.conn.close()


def make_narrator(client: LLMClient, hero_name: str = "герой"):
    """Мастер пересказывает черновик дозорного своими словами: сводку читает не игрок, а Мастер следующей сцены."""

    def narrate(period: dict, draft: str) -> str:
        prompt = (f"Дозорный собрал сводку о мире за период (запуски {period['from_run']}–{period['to_run']}).\n\n"
                  f"Черновик дозорного:\n{draft}\n\n"
                  f"Перескажи это короткой летописью — 3–5 предложений, по-русски, в духе уся, о мире и о герое "
                  f"{hero_name}. Бери только то, что есть в черновике: заявки, события, имена, числа. Ничего не "
                  f"придумывай, новых людей и событий не добавляй, к читателю не обращайся и вопросов не задавай.")
        result = client.chat([{"role": "system", "content": "Ты — летописец мира уся. Пишешь кратко и точно."},
                              {"role": "user", "content": prompt}])
        return result.text.strip()

    return narrate


# ---------------------------------------------------------------- агент с хроникой


CHRONICLE_HEADER = (
    "\n\n## Хроника мира (сводка дозорного)\n"
    "Пока герой отдыхал, дозорный по расписанию собирал состояние мира: заявки, действия героя, сроки. Это последняя "
    "сводка за период — правда мира, опирайся на неё. Не пересказывай её целиком и не выдумывай того, чего в ней "
    "нет; подробности заявок бери из Зала заданий.\n"
)
CHRONICLE_EMPTY = ("\n\n## Хроника мира\nДозорный ещё не собрал ни одной сводки: за миром пока не наблюдали.\n")


def chronicle_block(latest: dict) -> str:
    """Блок хроники для промпта: период, число запусков и текст последней сводки."""
    if not latest.get("found"):
        return CHRONICLE_EMPTY
    return (CHRONICLE_HEADER + f"Сводка №{latest.get('id')} за запуски {latest.get('from_run')}–"
            f"{latest.get('to_run')} ({latest.get('runs')} шт.), {short_stamp(latest.get('at', ''))}:\n"
            + (latest.get("text") or "").strip() + "\n")


class ChronicleAgent(BoardAgent):
    """`BoardAgent` Дня 17 с дозорным: свежая сводка входит в промпт, а инструмент `latest_report` Мастер
    вызывает сам, когда игрок спрашивает, что нового в мире."""

    def __init__(self, client: LLMClient, tools, root: Path, *, chronicle: MCPConnection, scheduler: Scheduler | None = None,
                 **kwargs):
        self.chronicle = chronicle
        self.scheduler = scheduler
        self.chronicle_block = CHRONICLE_EMPTY
        self.chronicle_info: dict = {"found": False}
        self.chronicle_dirty = False
        self.pending_report: dict | None = None
        self.last_system = ""
        super().__init__(client, tools, root, **kwargs)

    # --- хроника

    def call_chronicle(self, tool: str, arguments: dict | None = None) -> dict:
        out = self.chronicle.call(tool, arguments or {})
        if out["is_error"]:
            raise ValueError(out["text"].removeprefix(f"Error executing tool {tool}: "))
        return out["structured"] or {}

    def refresh_chronicle(self) -> dict:
        """Прочитать последнюю сводку. Сервер недоступен — игра идёт дальше без хроники, а не падает."""
        try:
            latest = self.call_chronicle(LATEST_TOOL)
        except (MCPError, ValueError) as e:
            latest = {"found": False}
            print(f"  ⚠️  хроника недоступна: {e}")
        self.chronicle_info = latest
        self.chronicle_block = chronicle_block(latest)
        self.chronicle_dirty = False
        return latest

    def on_report(self, report: dict) -> None:
        """Дозорный собрал сводку: обновим промпт на следующем ходу и скажем об этом игроку."""
        self.pending_report = report
        self.chronicle_dirty = True

    def notice(self) -> str:
        report, self.pending_report = self.pending_report, None
        if not report:
            return ""
        return (f"🌙 Дозор: сводка №{report['id']} за запуски {report['from_run']}–{report['to_run']} "
                f"({report['runs']} шт.) — /chronicle, чтобы прочитать.")

    def run(self, user_text: str):
        if self.chronicle_dirty:
            self.refresh_chronicle()
        return super().run(user_text)

    # --- состояние героя для дозорного

    def publish_state(self) -> dict:
        """Публикует состояние героя в hero_state.json: дозорный читает его как «данные приложения»."""
        c = self.cult.data
        state = {"format": 1, "updated_at": now_iso(), "hero": self.hero, "name": self.cast.name(self.hero),
                 "world": self.world.name,
                 "circle": {"realm": c.get("realm", 1), "stage": c.get("stage", 1),
                            "title": circle_title(int(c.get("realm", 1)), int(c.get("stage", 1))),
                            "qi": int(c.get("qi", 0)), "forms": int(c.get("forms", 0)),
                            "need_qi": qi_need(int(c.get("realm", 1)), int(c.get("stage", 1))),
                            "need_forms": forms_need(int(c.get("realm", 1)), int(c.get("stage", 1)))},
                 "mission": {"id": str(self.mission.slot.get("id") or ""), "title": self.mission.title,
                             "stage": self.machine.stage, "approved": bool(self.machine.approved),
                             "ticket": self.ticket_key_of_mission() or ""},
                 "turns": len(self.turns), "facts": len(self.facts.facts), "scene": self.scene,
                 "history_messages": max(len(self.history) - 1, 0)}
        try:
            write_json(self.world / HERO_STATE, state)
        except StoreError as e:
            print(f"  ⚠️  состояние героя не опубликовано: {e}")
        return state

    def save_memory(self) -> None:
        super().save_memory()
        self.publish_state()

    # --- запрос: хроника в конце системного сообщения

    def build(self, end=None, layers=("short", "working", "long"), tools=None):
        messages, dropped, parts = super().build(end, layers, tools)
        text = self.chronicle_block
        if text:
            messages[0] = dict(messages[0], content=(messages[0].get("content") or "") + text)
            raw = self.estimator.raw_text(text)
            parts["raw"]["chronicle"] = raw
            parts["estimate"]["chronicle"] = self.estimator.apply(raw)
        self.last_system = messages[0].get("content") or ""
        return messages, dropped, parts


def on_event18(kind: str, data: dict) -> None:
    """Вызовы инструментов обоих серверов печатаем с 🔌: видно, что ответ пришёл с сервера, а не из правил игры."""
    if kind == "tool" and data["name"].startswith(f"mcp__{SERVER_NAME}__"):
        result = data["result"]
        text = (result.get("structured") or {}).get("text") if isinstance(result, dict) else ""
        print(f"  🔌 {data['name']}({short(data['arguments'])}) → {short(text or result, 200)}")
        return
    from day17_mcp_tool import on_event17
    on_event17(kind, data)


def offline_client() -> LLMClient:
    """Клиент для проверок без модели: агент собирается, но запросов к модели не уходит."""
    return LLMClient("http://127.0.0.1:9", "offline", "offline", retries=0)


def make_agent(client: LLMClient, helper: LLMClient, world: Path, hero: str, board: MCPConnection,
               chronicle: MCPConnection, keep: int = 6, budget: int = 1500, max_steps: int = 8,
               event=on_event18, offer_seed: int | None = None, scheduler: Scheduler | None = None) -> ChronicleAgent:
    watch_retries(client, helper, event=event)
    tools = [*GAME_TOOLS, *mcp_tools(board, [BOARD_TOOL]), *mcp_tools(chronicle, [LATEST_TOOL])]
    agent = ChronicleAgent(client, tools, world / "heroes" / hero, chronicle=chronicle, scheduler=scheduler,
                           world=world, hero=hero, board=board, offer_seed=offer_seed, keep_last=keep,
                           long_budget=budget, helper_client=helper, max_steps=max_steps, on_event=event)
    agent.restore_info = agent.load()
    return agent


def make_scheduler(world: Path, *, hero: str = HERO, tick: float = 0.2, report_every: int = 0, echo: bool = False,
                   on_report=None, narrator=None, model: str = "") -> Scheduler:
    """Дозорный этого мира со своим соединением: у планировщика отдельный процесс сервера, а не соединение агента."""
    conn = open_chronicle(world).connect()  # у дозорного своё соединение: он живёт в отдельном потоке
    return Scheduler(conn, hero=hero, world=world, tick=tick, report_every=report_every, narrator=narrator,
                     model=model, log_path=world / "chronicle" / "scheduler.log", echo=echo, on_report=on_report)


# ---------------------------------------------------------------- проверки без модели


def show(checks: list[tuple[str, bool, str]]) -> list[dict]:
    for title, ok, note in checks:
        print(f"Проверка: {'✅' if ok else '❌'} {title} — {note}")
    print()
    return [{"title": a, "ok": b, "note": c} for a, b, c in checks]


def connect_checks(stamp: str) -> list[dict]:
    """Рукопожатие, инструменты и прямые вызовы всех пяти инструментов через MCP."""
    print("=== Соединение и инструменты хроники (без модели)")
    with temp_world(stamp, "connect") as world:
        with world_board(world) as board:
            with open_chronicle(world) as chronicle:
                agent = make_agent(offline_client(), offline_client(), world, HERO, board, chronicle)
                start_hero(agent)
                tools = {t.name: t for t in chronicle.tools}
                props = {name: ((t.inputSchema or {}).get("properties") or {})
                         for name, t in tools.items() if name in (COLLECT_TOOL, PERIOD_TOOL, REPORT_TOOL)}
                print(f"Инструменты сервера: {', '.join(tools)}")
                checks = [
                    ("сервер хроники на связи", chronicle.server_info.get("name") == SERVER_NAME,
                     f"{chronicle.server_info.get('name')} {chronicle.server_info.get('version')}, "
                     f"протокол {chronicle.server_info.get('protocol')}"),
                    ("пять инструментов: сбор, сохранение, период, сводка, чтение сводки",
                     {COLLECT_TOOL, SAVE_TOOL, PERIOD_TOOL, REPORT_TOOL, LATEST_TOOL} <= set(tools),
                     ", ".join(tools)),
                    ("у аргументов есть описания",
                     all(p.get("description") for args in props.values() for p in args.values()),
                     "; ".join(f"{n}: {len(a)}" for n, a in props.items())),
                ]
                snapshot = chronicle.call(COLLECT_TOOL, {"hero": HERO})["structured"]
                open_count = snapshot["board"]["open"]
                checks.append(("collect_world читает доску мира", open_count == 12 and len(snapshot["board"]["issues"]) == 15,
                               f"открыто {open_count}, взято {snapshot['board']['taken']}, "
                               f"сдано {snapshot['board']['done']}, всего {len(snapshot['board']['issues'])}"))
                checks.append(("collect_world видит героя", snapshot["hero"]["hero"] == HERO,
                               f"ци {snapshot['hero']['qi']}, задание «{snapshot['hero']['mission']}»"))
                checks.append(("напоминания о сроках", any("истекает" in r["text"] for r in snapshot["reminders"]),
                               "; ".join(r["text"] for r in snapshot["reminders"][:2])))
                saved = chronicle.call(SAVE_TOOL, {"snapshot": snapshot})["structured"]
                json_path = Path(saved["json_path"])
                checks.append(("save_run пишет JSON и SQLite", saved["run"] == 1 and json_path.exists()
                               and saved["total"] == 1, f"запуск {saved['run']}, файл {json_path.name}"))
                period = chronicle.call(PERIOD_TOOL, {"from_run": 1, "to_run": 0})["structured"]
                checks.append(("read_period читает накопленное", period["runs"] == 1 and period["from_run"] == 1,
                               f"запусков {period['runs']}, перемен {len(period['changes'])}"))
                saved_report = chronicle.call(REPORT_TOOL, {"text": "Сводка: дозорный на связи.", "from_run": 1,
                                                            "to_run": 1, "runs": 1})["structured"]
                latest = chronicle.call(LATEST_TOOL, {})["structured"]
                checks.append(("save_report и latest_report", latest["found"] and latest["id"] == saved_report["id"]
                               and Path(saved_report["path"]).exists(), f"сводка №{latest['id']}"))
                wrong = chronicle.call(COLLECT_TOOL, {"hero": "hong"})
                wrong_note = wrong["text"].split(": ", 1)[-1] if wrong["is_error"] else "ошибки нет"
                checks.append(("чужой герой — понятная ошибка", wrong["is_error"] and "другого героя" in wrong["text"],
                               short(wrong_note, 90)))
    return show(checks)


def runs_checks(stamp: str) -> list[dict]:
    """Несколько запусков подряд по расписанию: дозорный работает в своём потоке, никто его не подгоняет."""
    print("=== Несколько запусков по расписанию без вмешательства (без модели)")
    with temp_world(stamp, "runs") as world:
        with world_board(world) as board:
            with open_chronicle(world) as chronicle:
                agent = make_agent(offline_client(), offline_client(), world, HERO, board, chronicle)
                start_hero(agent)
                scheduler = make_scheduler(world, tick=0.12, report_every=0)
                scheduler.log_path = world / "chronicle" / "runs.log"
                run_file = lambda n: world / "chronicle" / "runs" / f"run_{n:06d}.json"
                started = time.monotonic()
                scheduler.start()
                got = scheduler.wait_runs(3, timeout=20)
                scheduler.stop()
                elapsed = time.monotonic() - started
                runs = list(scheduler.runs)
                db = sqlite3.connect(world / "chronicle" / "chronicle.sqlite")
                in_db = db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
                db.close()
                checks = [
                    ("дозорный сделал три запуска сам", got and len(runs) == 3,
                     f"запусков {len(runs)} за {elapsed:.1f} с, пауза {scheduler.tick:g} с"),
                    ("номера запусков идут по порядку", [r["run"] for r in runs] == [1, 2, 3],
                     ", ".join(f"№{r['run']}" for r in runs)),
                    ("все запуски в SQLite", in_db == 3, f"строк {in_db}"),
                    ("каждому запуску — свой JSON", all(run_file(n).exists() for n in (1, 2, 3)), "три файла runs/"),
                    ("ошибок в запусках нет", not scheduler.errors, "; ".join(scheduler.errors) or "нет"),
                    ("поток дозорного остановлен", scheduler.thread is None, "join прошёл"),
                ]
                scheduler.close()
    return show(checks)


def accumulate_checks(stamp: str) -> list[dict]:
    """Данные копятся между запусками: каждый видит прошлый, а перезапуск дозорного продолжает нумерацию."""
    print("=== Данные копятся между запусками (без модели)")
    with temp_world(stamp, "accumulate") as world:
        with world_board(world) as board:
            with open_chronicle(world) as chronicle:
                agent = make_agent(offline_client(), offline_client(), world, HERO, board, chronicle)
                start_hero(agent)
                base_qi = int(agent.cult.data["qi"])  # стартовое ци героя: считаем прирост от него, а не от нуля
                scheduler = make_scheduler(world, report_every=0)
                try:
                    first = scheduler.tick_once()
                    agent.new_mission("ЗАЛ-5")  # заявка взята: состояние героя меняется к следующему запуску
                    second = scheduler.tick_once()
                    agent.cult.add_qi(15, "проверка", "тест")
                    agent.save_memory()
                    third = scheduler.tick_once()
                    period3 = chronicle.call(PERIOD_TOOL, {"from_run": 1, "to_run": 0})["structured"]
                finally:
                    scheduler.close()
                changes2 = [c["text"] for c in second["changes"]]
                changes3 = [c["text"] for c in third["changes"]]
                fresh = make_scheduler(world, report_every=0)  # дозорный перезапущен: накопленное не теряется
                try:
                    fourth = fresh.tick_once()
                    period4 = chronicle.call(PERIOD_TOOL, {"from_run": 1, "to_run": 0})["structured"]
                    state = json.loads((world / HERO_STATE).read_text(encoding="utf-8"))
                    db = sqlite3.connect(world / "chronicle" / "chronicle.sqlite")
                    rows = db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
                    db.close()
                finally:
                    fresh.close()
                checks = [
                    ("три запуска подряд", [first["run"], second["run"], third["run"]] == [1, 2, 3],
                     ", ".join(f"№{r['run']}" for r in (first, second, third))),
                    ("второй запуск видит взятие заявки", any("ЗАЛ-5" in t and "взята" in t for t in changes2),
                     "; ".join(changes2)),
                    ("третий запуск видит рост ци", any(f"ци {base_qi} → {base_qi + 15}" in t for t in changes3),
                     "; ".join(changes3)),
                    ("накоплено в SQLite и JSON", fourth["run"] == 4 and fourth["total"] == 4 and rows == 4,
                     f"строк {rows}, файлов {len(list((world / 'chronicle' / 'runs').glob('run_*.json')))}"),
                    ("новый дозорный продолжает нумерацию", fourth["run"] == 4, f"№{fourth['run']}"),
                    ("период отдаёт все четыре запуска", period3["runs"] == 3 and period4["runs"] == 4,
                     f"было {period3['runs']}, стало {period4['runs']}"),
                    ("герой публикует состояние в файл", state["circle"]["qi"] == base_qi + 15,
                     f"hero_state.json: ци {state['circle']['qi']}, ходов {state['turns']}"),
                ]
    return show(checks)


def report_checks(stamp: str) -> list[dict]:
    """Сводка собирается из всех запусков периода, а не из последнего: перемены разных запусков в одном тексте."""
    print("=== Сводка за период из всех запусков (без модели)")
    with temp_world(stamp, "report") as world:
        with world_board(world) as board:
            with open_chronicle(world) as chronicle:
                agent = make_agent(offline_client(), offline_client(), world, HERO, board, chronicle)
                start_hero(agent)
                base_qi = int(agent.cult.data["qi"])
                scheduler = make_scheduler(world, report_every=5)
                try:
                    scheduler.tick_once()  # №1 — исходное состояние
                    agent.new_mission("ЗАЛ-5")
                    scheduler.tick_once()  # №2 — заявка взята
                    scheduler.tick_once()  # №3 — без перемен
                    agent.cult.add_qi(15, "проверка", "тест")
                    agent.save_memory()
                    scheduler.tick_once()  # №4 — выросло ци
                    scheduler.tick_once()  # №5 — по расписанию собирается сводка
                    report = scheduler.reports[-1] if scheduler.reports else None
                finally:
                    scheduler.close()
                later = chronicle.call(PERIOD_TOOL, {"from_run": 4, "to_run": 0})["structured"]
                earlier = chronicle.call(PERIOD_TOOL, {"from_run": 1, "to_run": 3})["structured"]
                text = report["text"] if report else ""
                report_file = world / "chronicle" / "reports" / f"report_{report['id']:03d}.md" if report else None
                qi_line = f"ци {base_qi} → {base_qi + 15}"
                checks = [
                    ("сводка собралась по расписанию", bool(report) and report["runs"] == 5,
                     f"№{report['id']} за запуски {report['from_run']}–{report['to_run']}: {report['runs']} шт."
                     if report else "сводки нет"),
                    ("в сводке первый и последний запуски", "№1" in text and "№5" in text,
                     "период указан целиком" if "№1" in text and "№5" in text else text[:100]),
                    ("в сводке перемены не последнего запуска", "№2" in text and "№4" in text,
                     "взятие ЗАЛ-5 из №2 и рост ци из №4 в одном тексте"),
                    ("взятие заявки в сводке", "ЗАЛ-5" in text and "взята" in text, "ЗАЛ-5: взята"),
                    ("рост ци в сводке", qi_line in text, qi_line),
                    ("сводка сохранена в SQLite и файлом", bool(report) and report_file.exists(),
                     report_file.name if report else "—"),
                    ("период с №4 — только два запуска", later["runs"] == 2 and
                     not any(c["text"].startswith("№2:") for c in later["changes"]),
                     f"запуски {later['from_run']}–{later['to_run']}"),
                    ("период №1–№3 знает о взятии, но не о росте ци",
                     earlier["runs"] == 3 and any("ЗАЛ-5" in c["text"] for c in earlier["changes"])
                     and not any(qi_line in c["text"] for c in earlier["changes"]),
                     f"запуски {earlier['from_run']}–{earlier['to_run']}"),
                ]
    return show(checks)


def daemon_checks(stamp: str) -> list[dict]:
    """Планировщик отдельным процессом: три запуска и сводка без консоли, модели и участия человека."""
    print("=== Дозорный отдельным процессом (без модели)")
    with temp_world(stamp, "daemon") as world:
        with world_board(world) as board:
            with open_chronicle(world) as chronicle:
                agent = make_agent(offline_client(), offline_client(), world, HERO, board, chronicle)
                start_hero(agent)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--daemon", "--world", str(world), "--ticks", "3",
               "--tick", "0.15", "--report-every", "3", "--hero", HERO]
        done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=180)
        out = done.stdout or ""
        db = sqlite3.connect(world / "chronicle" / "chronicle.sqlite")
        runs = db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        reports = db.execute("SELECT COUNT(*) FROM reports").fetchone()[0]
        report_text = (db.execute("SELECT text FROM reports ORDER BY id DESC LIMIT 1").fetchone() or [""])[0]
        db.close()
        jsons = sorted((world / "chronicle" / "runs").glob("run_*.json"))
        log = (world / "chronicle" / "scheduler.log").read_text(encoding="utf-8") if (
            world / "chronicle" / "scheduler.log").exists() else ""
        proof = next((line for line in out.splitlines() if "дозор" in line.lower()), "")
        checks = [
            ("процесс дозорного завершился сам", done.returncode == 0, f"код {done.returncode}"),
            ("три запуска без участия человека", runs == 3 and len(jsons) == 3, f"строк {runs}, файлов {len(jsons)}"),
            ("сводка по расписанию", reports == 1, f"сводок {reports}"),
            ("сводка собрана из всех трёх запусков", "№1" in report_text and "№3" in report_text,
             "запуски №1–№3 в одном тексте"),
            ("в журнале видны запуски", log.count("дозор №") == 3, f"строк журнала {len(log.splitlines())}"),
            ("вывод процесса говорит о работе", bool(proof), short(proof.strip(), 90)),
        ]
    return show(checks)


# ---------------------------------------------------------------- проверка с моделью

GAME_Q1 = ("Я вернулся в Речную Переправу и спрашиваю дозорного: что случилось в мире, пока меня не было? "
           "Коротко, по сводке.")
GAME_Q2 = "Иду по тракту от Речной Переправы к Железной Горе. Что вижу по дороге?"

BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def audit_text(text: str) -> str:
    """Текст для сверки: числа словами — цифрами, жирные вопросы — не утверждения, а жирные заголовки
    («**Путь**», «**Условия приёмки**») — не имена. Именами считаем только жирные фрагменты из двух слов с
    заглавных: «**Хун Лин**», «**Железная Гора**»."""

    def keep(match: re.Match) -> str:
        words = match.group(1).split()
        return match.group(0) if len(words) >= 2 and all(w[:1].isupper() for w in words) else match.group(1)

    return BOLD_RE.sub(keep, audit_ready(text))


def known_facts(turn: dict, *extra: str) -> str:
    """Что Мастер знает в ходе: реплика игрока, карточка задания, сводка и результаты инструментов."""
    return "\n".join([turn["player"], *extra,
                      *(json.dumps(c["result"], ensure_ascii=False) for c in turn["calls"])])


def ask(agent: ChronicleAgent, text: str) -> dict:
    print(f"\nИгрок: {text}")
    try:
        reply = agent.run(text)
    except (LLMError, StoreError) as e:
        print(f"❌ Ошибка: {e}")
        return {"player": text, "answer": "", "calls": [], "error": str(e)}
    print(f"\nМастер: {reply.text.strip()}\n")
    calls = [{"name": c.name, "arguments": c.arguments, "result": c.result} for c in reply.tool_calls]
    return {"player": text, "answer": reply.text.strip(), "calls": calls}


def game_checks(client: LLMClient, stamp: str, max_steps: int) -> dict:
    """Дозорный собирает период с моделью-летописцем; Мастер получает сводку в промпт и может прочитать её сам."""
    print("=== Дозорный и Мастер с хроникой (модель)")
    with temp_world(stamp, "game") as world:
        with world_board(world) as board:
            with open_chronicle(world) as chronicle:
                agent = make_agent(client, client, world, HERO, board, chronicle, max_steps=max_steps)
                start_hero(agent)
                narrator = make_narrator(client, agent.cast.name(HERO))
                scheduler = make_scheduler(world, tick=0.2, report_every=3, narrator=narrator, model=client.model)
                scheduler.on_report = agent.on_report
                report = None
                try:
                    scheduler.tick_once()  # №1 — исходное состояние
                    agent.new_mission("ЗАЛ-5")
                    scheduler.tick_once()  # №2 — заявка взята героем
                    agent.cult.add_qi(15, "проверка", "тест")
                    agent.save_memory()
                    scheduler.tick_once()  # №3 — выросло ци; по расписанию собирается сводка
                    report = scheduler.reports[-1] if scheduler.reports else None
                finally:
                    scheduler.close()
                latest = agent.refresh_chronicle()
                story = (report or {}).get("text", "")
                checks = [
                    ("дозорный собрал сводку за три запуска", bool(report) and report["runs"] == 3,
                     f"сводка №{report['id']}, запуски {report['from_run']}–{report['to_run']}" if report else "нет"),
                    ("сводку составил Мастер", bool(report) and report["source"] == "модель",
                     report["source"] if report else "—"),
                    ("в сводке есть событие периода",
                     any(word in story for word in ("ЗАЛ-5", "Письмо", "письм", "ци")),
                     short(story, 120) if story else "—"),
                    ("сводка вернулась в игру", bool(latest.get("found")) and latest.get("id") == (report or {}).get("id"),
                     f"сводка №{latest.get('id')}"),
                ]
                first = ask(agent, GAME_Q1)
                used = [c["name"] for c in first["calls"]]
                low = first["answer"].lower()
                answer_ok = any(word in low for word in ("зал-5", "письм", "заявк"))
                checks += [
                    ("сводка в промпте Мастера", "Хроника мира" in agent.last_system,
                     "блок хроники в системном сообщении" if "Хроника мира" in agent.last_system else "блока нет"),
                    ("Мастер прочитал сводку инструментом или по промпту",
                     LATEST_TOOL_NAME in used or answer_ok, " → ".join(used) or "без вызова, по блоку"),
                    ("ответ называет событие периода", answer_ok, short(first["answer"], 130)),
                ]
                second = ask(agent, GAME_Q2)
                facts = known_facts(second, agent.mission_card()[0], json.dumps(latest.get("text") or "",
                                                                               ensure_ascii=False),
                                    json.dumps(agent.publish_state(), ensure_ascii=False))
                names, numbers = audit_facts(audit_text(second["answer"]), facts, facts)
                checks += [
                    ("игровой ход прошёл после сводки", bool(second["answer"]),
                     short(second["answer"], 100) or second.get("error", "нет ответа")),
                    ("числа и имена ответа есть в данных", not names and not numbers,
                     "все есть" if not names and not numbers else f"нет: {', '.join(names + numbers)}"),
                ]
    return {"turns": [first, second], "checks": show(checks), "report": report,
            "draft": report["draft"] if report else ""}


# ---------------------------------------------------------------- отчёт и запуск


def save_report(report: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = report["stamp"]
    json_path, md_path = RESULTS_DIR / f"day18_{stamp}.json", RESULTS_DIR / f"day18_{stamp}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    server = report["server"]
    lines = [f"# День 18 · Планировщик и фоновые задачи — прогон {stamp}", "", f"Модель: `{report['model']}`", "",
             f"Сервер: `{server.get('name')}` {server.get('version')}, протокол `{server.get('protocol')}`, "
             f"команда `{report['command']}`", "", "## Инструменты сервера", "",
             "| Инструмент | Описание |", "|---|---|"]
    lines += [f"| `{t['name']}` | {' '.join(t['description'].split())} |" for t in report["tools"]]
    schema = next((t["inputSchema"] for t in report["tools"] if t["name"] == PERIOD_TOOL), None) or {}
    required = set(schema.get("required") or [])
    lines += ["", f"Аргументы `{PERIOD_TOOL}`:", "", "| Аргумент | Тип | Обязательный | Описание |", "|---|---|---|---|"]
    lines += [f"| `{name}` | {p.get('type', '—')} | {'да' if name in required else 'нет'} | "
              f"{p.get('description', '—')} |" for name, p in (schema.get("properties") or {}).items()]
    for title, checks in (("Соединение и инструменты хроники (без модели)", report.get("connect")),
                          ("Несколько запусков по расписанию (без модели)", report.get("runs")),
                          ("Данные копятся между запусками (без модели)", report.get("accumulate")),
                          ("Сводка за период из всех запусков (без модели)", report.get("report")),
                          ("Дозорный отдельным процессом (без модели)", report.get("daemon")),
                          ("Дозорный и Мастер с хроникой (модель)", (report.get("game") or {}).get("checks"))):
        if checks:
            lines += ["", f"## {title}", "", "| Проверка | Итог | Подробности |", "|---|---|---|"]
            lines += [f"| {c['title']} | {'✅' if c['ok'] else '❌'} | {c['note']} |" for c in checks]
    game = report.get("game") or {}
    if game.get("draft"):
        lines += ["", "## Сводка дозорного (черновик кода)", "", "```text", game["draft"], "```"]
    if game.get("report"):
        lines += ["", "## Сводка Мастера (что вернулось в игру)", "", game["report"]["text"]]
    for turn in game.get("turns", []):
        lines += ["", f"### Игрок: {turn['player']}", ""]
        lines += [f"- `{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})` → `{short(c['result'], 400)}`"
                  for c in turn["calls"]]
        lines += ["", f"**Мастер:** {turn['answer']}"]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Отчёт: {md_path.relative_to(ROOT)}, {json_path.name}")
    return md_path


def demo(client: LLMClient | None, parts: set[str], max_steps: int) -> int:
    stamp = stamp_now()
    with temp_world(stamp, "info") as world:
        with open_chronicle(world) as chronicle:
            report = {"stamp": stamp, "model": client.model if client else "—",
                      "server": dict(chronicle.server_info), "command": chronicle.command_line(),
                      "tools": [{"name": t.name, "description": t.description, "inputSchema": t.inputSchema}
                                for t in chronicle.tools]}
    ok = True
    if "connect" in parts:
        report["connect"] = connect_checks(stamp)
        ok &= all(c["ok"] for c in report["connect"])
    if "runs" in parts:
        report["runs"] = runs_checks(stamp)
        ok &= all(c["ok"] for c in report["runs"])
    if "accumulate" in parts:
        report["accumulate"] = accumulate_checks(stamp)
        ok &= all(c["ok"] for c in report["accumulate"])
    if "report" in parts:
        report["report"] = report_checks(stamp)
        ok &= all(c["ok"] for c in report["report"])
    if "daemon" in parts:
        report["daemon"] = daemon_checks(stamp)
        ok &= all(c["ok"] for c in report["daemon"])
    if "game" in parts and client:
        report["game"] = game_checks(client, stamp, max_steps)
        ok &= all(c["ok"] for c in report["game"]["checks"])
        report["requests"] = dict(client.stats)
        save_report(report)
    else:
        print("Безмодельные прогоны не сохраняются: результаты — только в консоли.\n")
    return 0 if ok else 2


def print_chronicle(agent: ChronicleAgent, arg: str = "") -> None:
    """/chronicle — сводка дозорного; /chronicle runs — последние запуски."""
    if arg.strip() == "runs":
        scheduler = agent.scheduler
        if scheduler is None or not scheduler.runs:
            print("  📜 В этом сеансе дозорный ещё не сделал запусков.")
            return
        print(f"  📜 Запуски дозорного в этом сеансе: {len(scheduler.runs)}, сводок {len(scheduler.reports)}")
        for run in scheduler.runs[-10:]:
            changes = "; ".join(c["text"] for c in run["changes"]) or "без перемен"
            print(f"    №{run['run']} {short_stamp(run['at'])} — {changes}")
        return
    latest = agent.refresh_chronicle()
    if not latest.get("found"):
        print("  📜 Сводок пока нет: дозорный ещё не собрал период.")
        return
    print(f"  📜 Сводка №{latest['id']}: запуски {latest['from_run']}–{latest['to_run']} "
          f"({latest['runs']} шт.), {short_stamp(latest['at'])}")
    for line in (latest["text"] or "").splitlines():
        print(f"    {line}")


def chat18(agent: ChronicleAgent, scheduler: Scheduler | None) -> int:
    """Цикл игры как в Дне 17, с дозорным: /chronicle и сообщение о новой сводке."""
    print(f"Мастер на {agent.client.model}, мир {agent.world.name}, герой {agent.cast.name(agent.hero)}.")
    if scheduler is not None:
        print(f"Дозорный: запуск раз в {scheduler.tick:g} с, сводка каждые {scheduler.report_every or '—'} запусков.")
    print(f"Команды: {HELP18}\n")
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
            if command == "/chronicle":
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
                print(f"  Неизвестная команда. Есть: {HELP18}")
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


def play(args: argparse.Namespace, client: LLMClient, helper: LLMClient, world: Path, fresh: bool) -> int:
    board = open_board(world / "board.sqlite").connect()
    chronicle = open_chronicle(world).connect()
    scheduler = None
    try:
        board.call(BOARD_TOOL, {"limit": 1})  # сервер Дня 17 создаёт базу заявок при первом вызове
        agent = make_agent(client, helper, world, args.hero, board, chronicle, keep=args.keep,
                           budget=args.long_budget, max_steps=args.max_steps, offer_seed=args.seed)
        if fresh:
            start_hero(agent)
            print(f"📜 Новая игра: {agent.cast.name(agent.hero)} в Зале заданий Секты Лазурного Облака.\n")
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
            print_turn15(agent)
            return 0
        if not has_mission(agent):
            offer_command(agent)
        return chat18(agent, scheduler)
    finally:
        if scheduler is not None:
            report = scheduler.stop(final_report=True)
            if report:
                print(f"\n🌙 Дозорный на прощание собрал сводку №{report['id']} за запуски "
                      f"{report['from_run']}–{report['to_run']} ({report['runs']} шт.).")
            scheduler.conn.close()
        chronicle.close()
        board.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="День 18: планировщик и фоновые задачи — дозорный по расписанию "
                                                 "собирает мир через MCP-сервер и возвращает сводку в игру.")
    parser.add_argument("prompt", nargs="?", help="один ход и выход; без него — игра в консоли")
    parser.add_argument("--world", default="default", help="мир: memory/day18/<мир>/ (доска, герой, хроника)")
    parser.add_argument("--hero", default=HERO, help="герой мира (папка памяти и имя в заявках)")
    parser.add_argument("--new", action="store_true", help="начать заново: новый мир, герой и доска заявок")
    parser.add_argument("--seed", type=int, help="зерно жребия и вариантов — для повторяемых прогонов")
    parser.add_argument("--keep", type=int, default=6, help="краткосрочная: сколько последних сообщений сцены в промпт")
    parser.add_argument("--long-budget", type=int, default=1500, help="долговременная: бюджет токенов")
    parser.add_argument("--helper-model", help="модель летописца (по умолчанию та же)")
    parser.add_argument("--tick", type=float, default=TICK, help=f"секунды между запусками дозорного ({TICK:g})")
    parser.add_argument("--report-every", type=int, default=REPORT_EVERY,
                        help=f"через сколько запусков собирать сводку ({REPORT_EVERY})")
    parser.add_argument("--no-scheduler", action="store_true", help="игра без фонового дозорного")
    parser.add_argument("--daemon", action="store_true", help="только планировщик: работает без консоли и модели")
    parser.add_argument("--ticks", type=int, default=0, help="для --daemon: сколько запусков сделать (0 — без предела)")
    parser.add_argument("--demo", action="store_true", help="проверки; с моделью — отчёт в results/")
    parser.add_argument("--only", nargs="+", choices=ALL_PARTS,
                        help="для --demo: только эти части (кроме game — без модели)")
    parser.add_argument("--model", help="id модели (по умолчанию LLM_MODEL из .env)")
    parser.add_argument("--max-steps", type=int, default=8, help="предел запросов к модели за один ход")
    args = parser.parse_args()

    raw_world = Path(args.world)
    if not raw_world.is_absolute() and not re.fullmatch(r"[\w-]+", args.world):
        print("Ошибка: имя мира — буквы, цифры, дефис, подчёркивание (или полный путь к папке мира).",
              file=sys.stderr)
        return 1
    parts = set(args.only or ALL_PARTS)
    client = helper = None
    need_model = (args.demo and "game" in parts) or (not args.demo and not args.daemon)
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
        if args.daemon:
            with open_chronicle(world) as chronicle:
                scheduler = Scheduler(chronicle, hero=args.hero, world=world, tick=args.tick,
                                      report_every=args.report_every, log_path=world / "chronicle" / "scheduler.log",
                                      echo=True)
                scheduler.run_blocking(max_ticks=args.ticks)
            return 0
        return play(args, client, helper, world, fresh)
    except MCPError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    from run_timer import run_timed
    sys.exit(run_timed(main))
