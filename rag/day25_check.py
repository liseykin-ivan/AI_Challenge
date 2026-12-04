"""Проверки Дня 25 без модели: память задачи и калибровка порога `pavilion`.

`report_memory` (`--demo --only memory`) проверяет историю, правила
`FactStore`, фильтр ключей §8.5, ветку `memory`, команды и дедупликацию
источников. `report_tau` (`--demo --only tau`) вызывает только модель
эмбеддингов и меряет косинус top-1 эталонных standalone d1 с уликами после
фильтра коллекций `world`+`genre`. Обе проверки возвращают код и отдают строки
в переданный `log`; печатает скрипт дня, файлов в `results/` проверки не пишут
(§9).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from day24_citations import ANSWER_STRATEGY, CitingAgent
from rag.rewrite import filter_facts, restore_question
from rag.schema import RagAnswer

from .chat import K, ROLE_COLLECTIONS, TAU_MASTER, TAU_PAVILION, parse_command
from .day25_agent import PavilionAgent

ROOT = Path(__file__).resolve().parents[1]
DIALOGS_PATH = ROOT / "rag_eval" / "dialogs.json"


def _say(log, text: str = "") -> None:
    """Строка проверки; без переданного `log` модуль молчит."""
    if log is not None:
        log(text)


class _FakeRestore:
    """Клиент-заглушка для `restore_question` в проверке без модели."""

    model = "fake"

    def __init__(self, payload: str):
        self.payload = payload

    def chat(self, messages, **params):
        return SimpleNamespace(text=self.payload, usage={}, latency=0.0,
                               model=self.model)


def report_memory(log=None) -> int:
    """`--demo --only memory`: история, факты, ключи, команды — без модели."""
    _say(log, "День 25 · память задачи и команды (без модели)")
    failed = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal failed
        failed += int(not ok)
        tail = f" — {detail}" if detail else ""
        _say(log, f"  {name}: {'OK' if ok else 'ОШИБКА'}{tail}")

    class OfflineAgent(PavilionAgent):
        """Проверка без эмбеддингов: выдача поиска пустая, модель не зовётся."""

        def _vector(self, store, query, k=None):
            return []

    payloads = {
        "knowledge": json.dumps(
            {
                "standalone": "Куда идут караваны из Линьцзяна и что о них говорят?",
                "intent": "knowledge",
                "facts": [
                    {"key": "цель", "value": "вернуть пропавший караван торгового дома Ван"},
                    {"key": "условие: бюджет", "value": "не больше 60 лянов серебра"},
                    {"key": "погода", "value": "ясно"},
                ],
            },
            ensure_ascii=False,
        ),
        "memory": json.dumps(
            {
                "standalone": "К чему мы готовимся по делу?",
                "intent": "memory",
                "facts": [
                    {"key": "решения", "value": "сначала расспросить Бай Шу"},
                    {"key": "решения", "value": "потом осмотреть место разгрома"},
                ],
            },
            ensure_ascii=False,
        ),
        "broken": "не JSON",
    }

    class FakeClient:
        model = "fake"

        def __init__(self):
            self.payload = payloads["knowledge"]

        def chat(self, messages, **params):
            return SimpleNamespace(text=self.payload, usage={"total_tokens": 1},
                                   latency=0.0, model="fake")

    with tempfile.TemporaryDirectory(prefix="day25_memory_") as temporary:
        sessions = Path(temporary)
        fake = FakeClient()
        agent = OfflineAgent(ROOT, role="pavilion", session="check",
                             sessions_root=sessions, model="offline")
        agent.client = fake

        first = agent.turn(
            "У меня дело: торговый дом Ван просил вернуть караван из Линьцзяна, "
            "а на снаряжение всего 60 лянов."
        )
        current = agent.facts.current()
        check("восстановленный вопрос", first.standalone.startswith("Куда идут караваны"))
        check("свои ключи записаны", "цель" in current and "условие: бюджет" in current)
        check("чужой ключ отброшен", "погода" not in current)
        check("файлы сессии", (agent.session_dir / "history.json").is_file()
              and (agent.session_dir / "facts.json").is_file())

        reloaded = OfflineAgent(ROOT, role="pavilion", session="check",
                                sessions_root=sessions, model="offline")
        reloaded.client = fake
        check("история восстановлена", len(reloaded.history) == 2)
        check("факты восстановлены",
              reloaded.facts.current().get("цель") == current.get("цель"))

        fake.payload = payloads["memory"]
        second = reloaded.turn("Бай Шу, напомни, к чему мы готовимся?")
        check("ветка memory", second.mode == "memory" and "цель" in second.text)
        check("источник памяти", any(item.get("source") == "память задачи"
                                     for item in second.sources))
        check("гейт не применялся", reloaded.last_trace.get("gate") == "memory")
        check("решения накоплены",
              "сначала расспросить" in reloaded.facts.current().get("решения", "")
              and "потом осмотреть" in reloaded.facts.current().get("решения", ""))

        reloaded.last_answer = RagAnswer(
            question="q", mode="rag", text="a", hits=[], usage={}, latency=0.0,
            sources=[
                {"chunk_id": "structure:archive/pavilion:0001",
                 "source": "archive/pavilion.md", "section": "Лавки"},
                {"chunk_id": "structure:archive/pavilion:0002",
                 "source": "archive/pavilion.md", "section": "Лавки"},
                {"chunk_id": "structure:rumors/tea:0001",
                 "source": "rumors/tea.md", "section": "Слухи"},
            ],
        )
        sources = reloaded.handle_command("/sources").text
        source_rows = [line for line in sources.splitlines() if line.startswith("- ")]
        check("источники свёрнуты по файлу",
              len(source_rows) == 2 and "0001" in sources and "0002" in sources,
              f"строк-источников {len(source_rows)}")

        goal_text = reloaded.handle_command("/goal").text
        check("команда /goal", "вернуть пропавший караван" in goal_text)
        facts_text = reloaded.handle_command("/facts").text
        check("команда /facts", "условие: бюджет" in facts_text)
        done_text = reloaded.handle_command("/done").text
        after_done = reloaded.facts.current()
        check("команда /done убирает временные",
              "условие: бюджет" not in after_done and "цель" in after_done,
              done_text)
        check("решения после /done остаются", "решения" in after_done)

        new_text = reloaded.handle_command("/new renew").text
        check("команда /new", reloaded.session == "renew" and not reloaded.history,
              new_text)
        check("команда /exit", reloaded.handle_command("/exit").exit)
        check("неизвестная команда",
              "Неизвестная команда" in reloaded.handle_command("/help").text)
        check("разбор команды",
              parse_command("/SOURCES extra") == ("/sources", "extra"))

        allowed = filter_facts([
            {"key": "условие: бюджет", "value": "60 лянов"},
            {"key": "погода", "value": "ясно"},
        ])
        check("фильтр ключей §8.5", allowed == [
            {"key": "условие: бюджет", "value": "60 лянов"}
        ])

        broken = restore_question(
            _FakeRestore(payloads["broken"]),
            [{"role": "user", "text": "и сколько это стоит?"}],
        )
        check("битый ответ — исходная реплика",
              broken["standalone"] == "и сколько это стоит?"
              and broken["intent"] == "knowledge" and broken["facts"] == [])

    _say(log, f"  итог: {'проверка пройдена' if not failed else f'ОШИБОК: {failed}'}")
    return 0 if not failed else 1


def report_tau(log=None) -> int:
    """`--demo --only tau`: калибровка τ `pavilion` по эталонным d1 (эмбеддинги)."""
    _say(log, "День 25 · порог роли pavilion по эталонным d1 (только эмбеддинги)")
    if not DIALOGS_PATH.is_file():
        _say(log, f"  нет файла диалогов: {DIALOGS_PATH.name}")
        return 1
    dialogs = json.loads(DIALOGS_PATH.read_text(encoding="utf-8"))
    dialog = next((item for item in dialogs if item.get("id") == "d1"), None)
    if dialog is None:
        _say(log, "  в dialogs.json нет сценария d1")
        return 1

    from rag.search import vector_search

    retriever = CitingAgent(
        ROOT, ANSWER_STRATEGY, None, K, ROLE_COLLECTIONS["pavilion"],
        tau=TAU_PAVILION,
    )
    store = retriever.store()
    rows, below = [], []
    _say(log, f"  τ pavilion = {TAU_PAVILION:.2f}; τ master = {TAU_MASTER:.2f}; "
          f"коллекции {sorted(ROLE_COLLECTIONS['pavilion'])}")
    for number, turn in enumerate(dialog.get("turns", []), 1):
        standalone = str(turn.get("standalone") or "").strip()
        if not standalone or not turn.get("evidence"):
            continue
        hits = vector_search(store, retriever.embedder, standalone, k=1,
                             collections=ROLE_COLLECTIONS["pavilion"])
        score = float(hits[0].score) if hits else None
        ok = score is not None and score >= TAU_PAVILION
        rows.append((number, score, ok, standalone))
        if not ok:
            below.append(number)
        shown = "—" if score is None else f"{score:.4f}"
        _say(log, f"  реплика {number:2d}: {shown}  {'проходит' if ok else 'НИЖЕ ПОРОГА'}"
              f"  {standalone}")
    if not rows:
        _say(log, "  в d1 нет эталонных standalone с уликами")
        return 1
    scores = [score for _, score, _, _ in rows if score is not None]
    minimum = min(scores) if scores else 0.0
    _say(log, f"  минимум {minimum:.4f}; ниже порога: "
          f"{', '.join(map(str, below)) or 'нет'}")
    verdict = not below
    _say(log, f"  итог: {'все реплики с уликами проходят' if verdict else 'есть ложные отказы'}")
    return 0 if verdict else 1
