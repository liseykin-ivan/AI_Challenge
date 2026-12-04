"""Переформулировка вопроса в поисковый запрос (День 23, §8.3).

Модуль не печатает, не создаёт клиентов и не читает `.env`: клиент передаётся
аргументом и используется по duck typing (`client.chat`). Для Дня 25 здесь же
лежит основа восстановления вопроса из истории — очистка ответа модели.

Интерфейс:

    class CacheMiss(RuntimeError): ...
    def rewrite_query(client, question, *, cache_path=None, model=None) -> dict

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

Рассуждение отключено (`reasoning_effort="none"`): при 120 токенах модель
тратила их на `reasoning_content`, получала пустой ответ, и код возвращал
исходный вопрос — переформулировка не проверялась (найдено в окне 23.2).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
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
