"""Помощники мини-чата Дня 25: роли, пороги, сессия, команды и источники.

Модуль не печатает и не создаёт клиентов: только чистые функции и константы
ролей §2.3 и порогов §10. Ими пользуются `rag/day25_agent.py` (сам агент),
`rag/day25_check.py` (проверки без модели) и тонкий скрипт `day25_rag_chat.py`.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from .schema import RagAnswer

# Роли §2.3 и пороги §10: `master` остаётся 0,59, у `pavilion` — отдельный τ.
ROLE_COLLECTIONS = {"pavilion": {"world", "genre"}, "master": None}
TAU_MASTER = 0.59
TAU_PAVILION = 0.55
DEFAULT_SESSION = "chat"
K = 5

COMMANDS = ("/sources", "/facts", "/goal", "/done", "/new", "/exit")
_SAFE_NAME_RE = re.compile(r"[^\w.-]+", re.UNICODE)


def now() -> str:
    """Время записи истории и сессии — локальное, с секундами."""
    return datetime.now().isoformat(timespec="seconds")


def safe_name(name: str) -> str:
    """Имя сессии без опасных символов; пустое заменяется на `chat`."""
    value = _SAFE_NAME_RE.sub("_", str(name or "").strip()).strip("._-")
    return value or DEFAULT_SESSION


def write_json(path: Path, payload) -> None:
    """Записать JSON атомарно: временный файл рядом и `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def load_history(path: Path) -> list[dict]:
    """Прочитать историю сессии; отсутствующий или битый файл — пустая история."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return []
    turns = data.get("turns") if isinstance(data, dict) else data
    if not isinstance(turns, list):
        return []
    return [item for item in turns if isinstance(item, dict)]


def parse_command(line: str) -> tuple[str, str]:
    """Разобрать строку команды: `("/sources", "")`, `("/new", "имя")`."""
    parts = str(line or "").strip().split(maxsplit=1)
    name = parts[0].lower() if parts else ""
    return name, (parts[1].strip() if len(parts) > 1 else "")


def dedupe_sources(sources) -> list[dict]:
    """Свернуть источники по файлу; `chunk_id` одного файла сохраняются списком.

    Один файл с двумя фрагментами — не дубль (ревизия 24); метрика «источники
    в ответе» считается по наличию файла, а не по числу записей.
    """
    order: list[str] = []
    rows: dict[str, dict] = {}
    for item in sources or ():
        if not isinstance(item, Mapping):
            continue
        source = str(item.get("source") or "").strip() or "(без источника)"
        chunk_id = str(item.get("chunk_id") or "").strip()
        section = str(item.get("section") or "").strip()
        if source not in rows:
            rows[source] = {"source": source, "chunk_ids": [], "sections": []}
            order.append(source)
        row = rows[source]
        if chunk_id and chunk_id not in row["chunk_ids"]:
            row["chunk_ids"].append(chunk_id)
        if section and section not in row["sections"]:
            row["sections"].append(section)
    return [rows[source] for source in order]


def format_sources(sources) -> str:
    """Источники ответа строками Markdown, по одному файлу на строку."""
    rows = dedupe_sources(sources)
    if not rows:
        return "Источников нет."
    lines = ["Источники:"]
    for row in rows:
        section = "; ".join(row["sections"])
        chunks = ", ".join(row["chunk_ids"]) or "—"
        head = f"- {row['source']}"
        if section:
            head += f" — {section}"
        lines.append(f"{head} (`{chunks}`)")
    return "\n".join(lines)


def format_answer(answer: RagAnswer) -> str:
    """Ответ и источники для консоли; восстановленный вопрос — если отличается."""
    lines = [answer.text]
    if answer.standalone and answer.standalone != answer.question:
        lines += ["", f"Вопрос для поиска: {answer.standalone}"]
    lines += ["", format_sources(answer.sources)]
    return "\n".join(lines)


def bai_persona() -> str:
    """Манера речи Бай Шу из карточки `PRESETS["bai"]` (День 12, §3.3)."""
    from day12_personalization import PRESETS

    preset = PRESETS["bai"]
    rules = "; ".join(pref.value for pref in preset.prefs)
    return (
        f"Ты — {preset.about['имя']}, {preset.about['роль']}. "
        f"Отвечай в его образе: {rules}. Эти требования важнее краткости, "
        "но сохрани формат ответа из предыдущей инструкции: один JSON-объект."
    )


def memory_payload(current: dict, history: list[dict]) -> tuple[str, list[dict]]:
    """Ответ ветки `memory` из фактов и истории и источники «память задачи».

    Цель идёт первой, затем условия, требования и решения; последние две
    реплики пользователя (кроме текущей) добавляются как уточнения. Источник —
    «память задачи»: `chunk_id` — ключ `FactStore`, `section` — тот же ключ.
    """
    if not current:
        previous = [
            row["text"] for row in history[:-1]
            if row.get("role") == "user" and row.get("text")
        ][-2:]
        if previous:
            return (
                "В памяти задачи нет записанных фактов. Последние уточнения: "
                + " / ".join(previous),
                [{"chunk_id": "memory:история", "source": "память задачи",
                  "section": "история"}],
            )
        return (
            "В памяти задачи пока ничего не записано: цель и ограничения "
            "не названы.",
            [],
        )

    def rank(key: str) -> tuple[int, str]:
        if key == "цель":
            return (0, key)
        if key.startswith("условие"):
            return (1, key)
        if key.startswith("требование"):
            return (2, key)
        if key == "решения":
            return (3, key)
        return (4, key)

    keys = sorted(current, key=rank)
    lines = ["Память задачи:"] + [f"- {key}: {current[key]}" for key in keys]
    previous = [
        row["text"] for row in history[:-1]
        if row.get("role") == "user" and row.get("text")
    ][-2:]
    if previous:
        lines.append("")
        lines.append("Последние уточнения: " + " / ".join(previous))
    sources = [
        {"chunk_id": f"memory:{key}", "source": "память задачи", "section": key}
        for key in keys
    ]
    return "\n".join(lines), sources


class CommandResult(NamedTuple):
    """Результат команды: текст для консоли и признак выхода из чата."""

    text: str
    exit: bool = False
