"""Переформулировка вопроса и восстановление вопроса из истории (Дни 23, 25).

Модуль не печатает, не создаёт клиентов и не читает `.env`: клиент передаётся
аргументом и используется по duck typing (`client.chat`).

Интерфейс:

    class CacheMiss(RuntimeError): ...
    def rewrite_query(client, question, *, cache_path=None, model=None) -> dict
    def restore_question(client, history, facts=None, *, model=None,
                         max_turns=8) -> dict
    def fact_key_allowed(key) -> bool
    def filter_facts(items) -> list[dict]

`rewrite_query` делает ровно один вызов `client.chat(messages,
temperature=0, max_tokens=120, reasoning_effort="none")` и возвращает словарь:

    {"query": str, "original": str, "cached": bool,
     "usage": dict, "latency": float, "model": str}

Кэш — JSON-файл `cache_path` (если задан): ключ — sha256 от `model|question`,
значение — `{"query": ..., "model": ..., "at": iso}`. Отсутствующий или битый
файл считается пустым кэшем. Запись атомарная: временный файл рядом с целевым
и `os.replace`. При промахе без клиента поднимается `CacheMiss`; если
`cache_path is None`, кэш не используется и `client` обязателен.
`model` по умолчанию — `getattr(client, "model", "")`.

`restore_question` — один вспомогательный вызов Дня 25 (§8.5): последние
реплики и блок фактов задачи → `{"standalone", "intent", "facts"}`. Ключи
фактов вне `цель`, `условие: …`, `требование: …` и `решения` код отбрасывает.
Восстановленный вопрос подставляет точный референт из истории (место, лавку,
источник), а не похожий предмет, и сохраняет тему вопроса; рамку задачи (имя
героя, «первое дело») он не добавляет: в вопросах о каноне она уводит поиск
(окно 25.3).

Рассуждение отключено (`reasoning_effort="none"`): при малом `max_tokens`
модель тратила их на `reasoning_content`, получала пустой ответ, и код
возвращал исходный вопрос — переформулировка не проверялась (окно 23.2).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

# Системная инструкция переформулировки: точные термины важнее гладкости.
_SYSTEM_PROMPT = (
    "Ты переписываешь вопрос пользователя в поисковый запрос по русскоязычной "
    "базе знаний; сохраняй имена, точные термины, ID, числа и версии; "
    "верни только запрос, без кавычек и пояснений."
)

# Парные кавычки, которые модель может добавить вокруг запроса.
_QUOTE_PAIRS = (('"', '"'), ("«", "»"), ("'", "'"))
_WHITESPACE_RE = re.compile(r"\s+")


class CacheMiss(RuntimeError):
    """Кэш не дал ответа, а клиент модели не передан — переформулировать нечем."""


# --- очистка ответа ----------------------------------------------------------


def clean_query(text: str) -> str:
    """Очистить ответ модели: пробелы, переводы строк и парные кавычки.

    Переводы строк схлопываются вместе с прочими пробелами; парные кавычки
    снимаются с обоих концов, в том числе вложенные. Пустая строка означает,
    что пригодного запроса нет — вызывающий код возвращает исходный вопрос.
    """
    value = _WHITESPACE_RE.sub(" ", str(text or "")).strip()
    changed = True
    while changed and len(value) >= 2:
        changed = False
        for left, right in _QUOTE_PAIRS:
            if value.startswith(left) and value.endswith(right):
                value = value[1:-1].strip()
                changed = True
                break
    return _WHITESPACE_RE.sub(" ", value).strip()


# --- кэш ---------------------------------------------------------------------


def cache_key(model: str, question: str) -> str:
    """Ключ кэша: sha256 от `model|question` (модель и вопрос как есть)."""
    raw = f"{model}|{question}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_cache(path: Path) -> dict:
    """Прочитать кэш; отсутствующий или битый файл — пустой словарь."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _valid_entry(entry) -> bool:
    """Годная запись кэша: словарь с непустым текстом запроса."""
    return (
        isinstance(entry, dict)
        and isinstance(entry.get("query"), str)
        and bool(entry["query"].strip())
    )


def _find_entry(cache: dict, key: str, question: str, known: bool):
    """Найти запись кэша по ключу; без известной модели — по любому кандидату.

    Если модель не задана и клиента нет, ключ `|question` может не совпасть
    с записью, сделанной с моделью. Тогда перебираются модели из самого кэша:
    ключ каждой записи проверяется тем же sha256(`модель|вопрос`).
    """
    entry = cache.get(key)
    if _valid_entry(entry):
        return entry
    if known:
        return None
    for stored_key, candidate in cache.items():
        if not _valid_entry(candidate):
            continue
        candidate_model = str(candidate.get("model") or "")
        if cache_key(candidate_model, question) == stored_key:
            return candidate
    return None


def _save_cache(path: Path, cache: dict) -> None:
    """Атомарно записать кэш: временный файл рядом, затем `os.replace`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(cache, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


# --- основной вызов ----------------------------------------------------------


def rewrite_query(client, question, *, cache_path=None, model=None) -> dict:
    """Переписать вопрос в поисковый запрос, по возможности из кэша.

    Один вызов модели при промахе; ответ очищается `clean_query`, пустой ответ
    заменяется исходным вопросом. Кэш читается до вызова модели и пишется
    после удачного ответа. Без `cache_path` кэш не используется.
    """
    original = str(question or "")
    known_model = model is not None or client is not None
    if model is None:
        model = getattr(client, "model", "") if client is not None else ""
    model = str(model or "")
    key = cache_key(model, original)

    if cache_path is not None:
        cache = _load_cache(cache_path)
        entry = _find_entry(cache, key, original, known_model)
        if entry is not None:
            cached_model = str(entry.get("model") or model)
            return {
                "query": entry["query"],
                "original": original,
                "cached": True,
                "usage": {},
                "latency": 0.0,
                "model": cached_model,
            }
    else:
        cache = {}

    if client is None:
        raise CacheMiss(
            "Кэш переформулировки пуст, а клиент модели не передан: "
            f"вопрос «{original}» переписать нечем."
        )

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": original},
    ]
    result = client.chat(messages, temperature=0, max_tokens=120,
                         reasoning_effort="none")

    query = clean_query(getattr(result, "text", "")) or original
    usage = getattr(result, "usage", None)
    usage = usage if isinstance(usage, dict) else {}
    try:
        latency = float(getattr(result, "latency", 0.0) or 0.0)
    except (TypeError, ValueError):
        latency = 0.0
    answer_model = str(getattr(result, "model", "") or "") or model

    if cache_path is not None:
        # Перечитываем перед записью: не теряем записи, добавленные другими окнами.
        cache = _load_cache(cache_path)
        cache[key] = {
            "query": query,
            "model": answer_model,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        _save_cache(Path(cache_path), cache)

    return {
        "query": query,
        "original": original,
        "cached": False,
        "usage": usage,
        "latency": latency,
        "model": answer_model,
    }


# --- восстановление вопроса из истории (День 25, §8.5) -----------------------

# Сколько последних реплик отдавать модели и предел ответа вспомогательного вызова.
RESTORE_MAX_TURNS = 8
RESTORE_MAX_TOKENS = 500

# Ключи памяти задачи, которые пускает код (§3.3, §8.5).
FACT_KEYS = ("цель", "решения")
FACT_PREFIXES = ("условие", "требование")

_RESTORE_SYSTEM = (
    "Ты восстанавливаешь вопрос пользователя в диалоге с базой знаний по "
    "миру уся. Тебе дают последние реплики диалога и блок фактов задачи.\n"
    "Верни один JSON-объект без пояснений вокруг и без ```:\n"
    '{"standalone": "полный вопрос", "intent": "knowledge", '
    '"facts": [{"key": "…", "value": "…"}]}\n'
    "Правила:\n"
    "1. standalone — тот же вопрос, что задал пользователь, только с явными "
    "референтами вместо местоимений. Подставь предмет точным названием из "
    "прошлых реплик или ответов; похожий предмет не подставляй. Для вопросов "
    "о мире сохраняй место, лавку и источник из истории — они помогают "
    "поиску. Референт выбирай по смыслу вопроса, а не по ближайшему "
    "упоминанию: «где это всё происходит?» в разговоре о мире «Пути» — "
    "вопрос о Поясах мира, а не о последней названной фракции.\n"
    "2. Не добавляй к вопросу о каноне или мире рамку задачи (имя героя, "
    "«первое дело», цель, ограничения): она уводит поиск от канонического "
    "фрагмента. Сохрани имена, термины и числа; не добавляй того, чего в "
    "истории нет.\n"
    "3. intent = \"memory\", если пользователь просит напомнить цель, "
    "ограничения или уже принятые решения по текущей задаче. Просьба "
    "«напомни…» о сведениях из базы (этапы, Указы, фракции, места) — это "
    "knowledge, а не memory. Иначе — \"knowledge\".\n"
    "4. facts — только новые или уточнённые сведения задачи из последней "
    "реплики пользователя. Ключи строго: «цель», «решения», "
    "«условие: <что>», «требование: <что>». Уже известные факты не повторяй; "
    "если новых нет — верни пустой список.\n"
)

_FENCE_OPEN_RE = re.compile(r"^```[a-zA-Z]*\s*")
_FENCE_CLOSE_RE = re.compile(r"```\s*$")


def fact_key_allowed(key: str) -> bool:
    """Ключ памяти задачи разрешён §8.5: `цель`, `решения`, `условие: …`, `требование: …`."""
    value = _WHITESPACE_RE.sub(" ", str(key or "").strip().lower())
    if value in FACT_KEYS:
        return True
    return any(
        value == prefix or value.startswith(prefix + ":")
        for prefix in FACT_PREFIXES
    )


def filter_facts(items) -> list[dict]:
    """Оставить факты с разрешёнными ключами (§8.5); прочие ключи отбрасываются.

    `items` — список словарей `{"key", "value"}` (или пар); пустые значения и
    неизвестные ключи не попадают в результат. Порядок сохраняется.
    """
    result = []
    for item in items or ():
        if isinstance(item, Mapping):
            key = str(item.get("key") or "").strip()
            value = str(item.get("value") or "").strip()
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            key, value = str(item[0]).strip(), str(item[1]).strip()
        else:
            continue
        if key and value and fact_key_allowed(key):
            result.append({"key": key, "value": value})
    return result


def _history_lines(history, limit: int) -> list[str]:
    """Последние реплики диалога строками «Пользователь: …» / «Собеседник: …»."""
    rows = []
    for item in list(history or ())[-max(1, int(limit)):]:
        if not isinstance(item, Mapping):
            continue
        role = str(item.get("role") or "").strip().lower()
        text = str(item.get("text") or item.get("content") or "").strip()
        if not text:
            continue
        label = "Пользователь" if role == "user" else "Собеседник"
        rows.append(f"{label}: {text}")
    return rows


def _facts_block(facts) -> str:
    """Блок фактов задачи для промпта: по строке «- ключ: значение»."""
    if isinstance(facts, Mapping):
        rows = [(str(key), str(value)) for key, value in facts.items()
                if str(value).strip()]
    else:
        rows = [(item["key"], item["value"]) for item in filter_facts(facts)]
    return "\n".join(f"- {key}: {value}" for key, value in rows) or "(фактов пока нет)"


def _parse_json(text: str) -> dict:
    """Разобрать JSON ответа, в том числе внутри ```json … ```."""
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = _FENCE_CLOSE_RE.sub("", _FENCE_OPEN_RE.sub("", raw)).strip()

    candidates = [raw]
    start, end = raw.find("{"), raw.rfind("}")
    if 0 <= start < end:
        candidates.append(raw[start:end + 1])

    for candidate in candidates:
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(data, dict):
            return data
    return {}


def restore_question(client, history, facts=None, *, model=None,
                     max_turns: int = RESTORE_MAX_TURNS) -> dict:
    """Восстановить полный вопрос и факты задачи одним вызовом модели (§8.5).

    `history` — список реплик `{"role": "user" | "assistant", "text": …}`;
    `facts` — `dict[str, str]` из `FactStore.current()` или список
    `{"key", "value"}`. Возвращает:

        {"standalone": str, "intent": "knowledge" | "memory",
         "facts": [{"key", "value"}], "original": str, "ok": bool,
         "usage": dict, "latency": float, "model": str}

    Пустой или битый ответ модели не роняет диалог: `standalone` становится
    последней репликой пользователя, `intent` — `knowledge`, факты — пустыми.
    Ключи фактов вне §8.5 отбрасываются кодом, а не доверяются модели.
    """
    rows = list(history or ())
    original = ""
    for item in reversed(rows):
        if not isinstance(item, Mapping):
            continue
        if str(item.get("role") or "").strip().lower() == "user":
            original = str(item.get("text") or item.get("content") or "").strip()
            if original:
                break

    if client is None:
        raise ValueError("restore_question: клиент модели не передан")

    visible = _history_lines(rows, max_turns)
    if not visible and original:
        visible = [f"Пользователь: {original}"]
    prompt = (
        "Реплики диалога:\n" + ("\n".join(visible) or "(история пуста)")
        + "\n\nФакты задачи:\n" + _facts_block(facts)
    )
    result = client.chat(
        [
            {"role": "system", "content": _RESTORE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        max_tokens=RESTORE_MAX_TOKENS,
        response_format={"type": "json_object"},
        reasoning_effort="none",
    )
    data = _parse_json(getattr(result, "text", ""))

    standalone = clean_query(str(data.get("standalone") or "")) or original
    intent = str(data.get("intent") or "").strip().lower()
    if intent not in ("knowledge", "memory"):
        intent = "knowledge"
    facts_out = filter_facts(data.get("facts"))

    usage = getattr(result, "usage", None)
    usage = usage if isinstance(usage, dict) else {}
    try:
        latency = float(getattr(result, "latency", 0.0) or 0.0)
    except (TypeError, ValueError):
        latency = 0.0
    answer_model = str(getattr(result, "model", "") or "")
    if not answer_model:
        answer_model = str(model or "")

    return {
        "standalone": standalone,
        "intent": intent,
        "facts": facts_out,
        "original": original,
        "ok": bool(data),
        "usage": usage,
        "latency": latency,
        "model": answer_model,
    }
