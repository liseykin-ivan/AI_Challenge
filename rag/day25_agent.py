"""Агент Дня 25: мини-чат, восстановление вопроса и память задачи (§8.5).

`PavilionAgent` продолжает ветку RAG (§3.2): на каждой реплике один
вспомогательный вызов восстанавливает полный вопрос из истории и достаёт факты
задачи, затем поиск идёт итоговой конфигурацией §10 — `vector+rerank` на
нарезке `fixed` в коллекциях роли (§2.3). Гейт ветки `knowledge` — LLM-реранкер:
он запускается на каждой реплике и оставляет фрагменты с оценкой ≥ 2; пустой
результат — отказ «не знаю». Косинус top-1 пишется в след и отчёт только для
диагностики: τ роли (0,55 / 0,59) служит Дню 24 и калибровке. Ветка `memory`
(«напомни, к чему мы готовимся») ищет и пишет журнал, но гейт не применяет:
ответ строится из фактов `FactStore` и истории, источник — «память задачи».

Сессия — `memory/day25/<сессия>/`: `history.json`, а также `facts.json` и
`conflicts.jsonl` — файлы `FactStore` Дня 15. Модуль ничего не печатает:
выводом занимается скрипт дня.
"""

from __future__ import annotations

import time
from pathlib import Path

from day15_staleness import FactStore
from day24_citations import (
    ANSWER_STRATEGY,
    CitingAgent,
)
from rag.cite import (
    UNKNOWN_TEXT,
    build_messages,
    check_quotes,
    check_sources,
    parse_answer,
    quote_summary,
    source_summary,
)
from rag.rerank import llm_rerank
from rag.rewrite import filter_facts, restore_question
from rag.schema import RagAnswer

from .chat import (
    COMMANDS,
    DEFAULT_SESSION,
    K,
    ROLE_COLLECTIONS,
    TAU_MASTER,
    TAU_PAVILION,
    CommandResult,
    bai_persona,
    format_sources,
    load_history,
    memory_payload,
    now,
    parse_command,
    safe_name,
    write_json,
)


class PavilionAgent(CitingAgent):
    """Агент Дня 25: сессия, восстановление вопроса, память задачи и роли.

    `turn(text)` — одна реплика пользователя: вспомогательный вызов §8.5,
    запись фактов в `FactStore`, поиск итоговой конфигурацией, ответ. Ветка
    `memory` не применяет порог и отвечает из памяти задачи.
    `handle_command(line)` разбирает `/sources`, `/facts`, `/goal`, `/done`,
    `/new`, `/exit`.
    """

    def __init__(
        self,
        root: Path,
        role: str = "pavilion",
        session: str = DEFAULT_SESSION,
        model: str | None = None,
        k: int = K,
        tau: float | None = None,
        *,
        sessions_root: Path | None = None,
        rerank_cache: Path | None = None,
    ):
        role = str(role or "").strip().lower()
        if role not in ROLE_COLLECTIONS:
            raise ValueError(f"неизвестная роль: {role!r}")
        default_tau = TAU_PAVILION if role == "pavilion" else TAU_MASTER
        super().__init__(
            root,
            ANSWER_STRATEGY,
            model,
            k,
            ROLE_COLLECTIONS[role],
            tau=default_tau if tau is None else tau,
            rerank_cache=(
                Path(root) / "memory" / "rag" / "rerank_cache.json"
                if rerank_cache is None else Path(rerank_cache)
            ),
        )
        self.role = role
        self.persona = bai_persona() if role == "pavilion" else ""
        self.sessions_root = (
            Path(sessions_root) if sessions_root is not None
            else Path(root) / "memory" / "day25"
        )
        self.session = safe_name(session)
        self.last_answer: RagAnswer | None = None
        self.last_trace: dict = {}
        self.last_restore: dict = {}
        self._open_session(self.session)

    # --- сессия ---------------------------------------------------------------

    def _open_session(self, name: str) -> None:
        """Открыть папку сессии, прочитать историю и факты."""
        self.session = safe_name(name)
        self.session_dir = self.sessions_root / self.session
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.session_dir / "history.json"
        self.history = load_history(self.history_path)
        self.facts = FactStore(
            self.session_dir / "facts.json",
            self.session_dir / "conflicts.jsonl",
        )
        self.facts.load()
        self.last_answer = None
        self.last_trace = {}
        self.last_restore = {}

    def save_session(self) -> None:
        """Сохранить историю сессии; факты пишет `FactStore.save()`."""
        write_json(
            self.history_path,
            {
                "format": 1,
                "session": self.session,
                "role": self.role,
                "updated_at": now(),
                "turns": self.history,
            },
        )

    # --- реплика --------------------------------------------------------------

    def turn(self, text: str) -> RagAnswer:
        """Обработать реплику пользователя и вернуть ответ с источниками."""
        text = str(text or "").strip()
        if not text:
            raise ValueError("пустая реплика")
        self.history.append({"role": "user", "text": text, "at": now()})

        restored = self._restore(text)
        self.last_restore = restored
        standalone = restored["standalone"] or text
        intent = restored["intent"]
        self.history[-1].update(
            standalone=standalone,
            intent=intent,
            restore_ok=restored.get("ok"),
            restore_error=restored.get("error", ""),
        )
        written = self._apply_facts(restored["facts"])
        self.facts.save()

        if intent == "memory":
            answer = self._memory_answer(text, standalone)
        else:
            answer = self._knowledge_answer(text, standalone)
        answer.standalone = standalone
        self.history.append(
            {
                "role": "assistant",
                "text": answer.text,
                "at": now(),
                "known": answer.known,
                "intent": intent,
                "facts_written": written,
            }
        )
        self.save_session()
        self.last_answer = answer
        return answer

    def _restore(self, text: str) -> dict:
        """Вспомогательный вызов §8.5; сбой не обрывает диалог."""
        try:
            result = restore_question(
                self.client, self.history, self.facts.current(), model=self.model
            )
            result["error"] = ""
            return result
        except Exception as exc:  # диалог важнее диагностики одного вызова
            return {
                "standalone": text,
                "intent": "knowledge",
                "facts": [],
                "original": text,
                "ok": False,
                "usage": {},
                "latency": 0.0,
                "model": self.model,
                "error": str(exc),
            }

    def _apply_facts(self, items) -> list[dict]:
        """Записать факты в `FactStore` по его правилам; вернуть журнал записи."""
        source = f"реплика {sum(1 for row in self.history if row.get('role') == 'user')}"
        written = []
        for item in filter_facts(items):
            try:
                op = self.facts.write(item["key"], item["value"], source=source)
            except (KeyError, ValueError) as exc:
                written.append({"key": str(item.get("key") or ""), "op": "error",
                                "reason": str(exc)})
                continue
            written.append({"key": item["key"], "op": op.get("op", ""),
                            "value": op.get("after", "")})
        return written

    # --- ветки ответа ---------------------------------------------------------

    def _knowledge_answer(self, original: str, standalone: str) -> RagAnswer:
        """Поиск, реранкер-гейт и ответ с источниками и цитатами (§8.5)."""
        started = time.perf_counter()
        store = self.store(self.strategy)
        before = self._vector(store, standalone, self.rerank_top_n)
        best_cosine = float(before[0].score) if before else None
        trace = {
            "question": original,
            "standalone": standalone,
            "intent": "knowledge",
            "strategy": self.strategy,
            "variant": self.variant,
            "tau": self.tau,
            "gate": "reranker",
            "best_cosine": best_cosine,
            "before_count": len(before),
            "best_rerank": None,
            "after_count": 0,
            "context_count": 0,
            "rerank_cached": None,
            "rerank_usage": {},
            "parsed": False,
            "known": False,
            "quote_checks": [],
            "quote_summary": quote_summary([]),
            "source_checks": [],
            "source_summary": source_summary([]),
            "answer_usage": {},
        }
        self.last_trace = trace

        reranked = llm_rerank(
            self.client, standalone, before,
            top_n=self.rerank_top_n, min_score=self.rerank_min_score,
            cache_path=self.rerank_cache, model=self.model,
        )
        hits = reranked["after"][: self.k]
        trace.update(
            best_rerank=reranked.get("best"),
            after_count=len(reranked.get("after", [])),
            context_count=len(hits),
            rerank_cached=reranked.get("cached"),
            rerank_usage=reranked.get("usage") or {},
        )
        if not hits:
            answer = RagAnswer(
                question=original, mode="rag", text=UNKNOWN_TEXT, hits=[],
                usage={}, latency=time.perf_counter() - started, known=False,
            )
            trace["note"] = "реранкер не оставил фрагментов"
            trace["latency"] = answer.latency
            return answer

        messages = build_messages(standalone, hits)
        if self.persona:
            messages[0] = {
                "role": "system",
                "content": messages[0]["content"] + "\n\n" + self.persona,
            }
        result = self.client.chat(
            messages,
            temperature=0,
            max_tokens=1200,
            response_format={"type": "json_object"},
            reasoning_effort="none",
        )
        parsed = parse_answer(getattr(result, "text", ""))
        checks = check_quotes(parsed["quotes"], hits)
        source_checks = check_sources(parsed["sources"], hits)
        usage = getattr(result, "usage", None)
        usage = dict(usage) if isinstance(usage, dict) else {}
        answer = RagAnswer(
            question=original,
            mode="rag",
            text=parsed["answer"] if parsed["ok"] else UNKNOWN_TEXT,
            hits=hits,
            usage=usage,
            latency=time.perf_counter() - started,
            known=parsed["known"],
            sources=parsed["sources"],
            quotes=parsed["quotes"],
        )
        trace.update(
            parsed=parsed["ok"],
            known=parsed["known"],
            quote_checks=checks,
            quote_summary=quote_summary(checks),
            source_checks=source_checks,
            source_summary=source_summary(source_checks),
            answer_usage=usage,
            latency=answer.latency,
        )
        return answer

    def _memory_answer(self, original: str, standalone: str) -> RagAnswer:
        """Ветка «напомни…»: поиск в журнал, но гейт не применяется (§8.5)."""
        started = time.perf_counter()
        hits = self._vector(self.store(self.strategy), standalone, self.k)
        text, sources = memory_payload(self.facts.current(), self.history)
        self.last_trace = {
            "question": original,
            "standalone": standalone,
            "intent": "memory",
            "strategy": self.strategy,
            "variant": self.variant,
            "tau": self.tau,
            "gate": "memory",
            "best_cosine": float(hits[0].score) if hits else None,
            "before_count": len(hits),
            "context_count": len(hits),
            "note": "память задачи: гейт не применяется",
            "answer_usage": {},
        }
        return RagAnswer(
            question=original,
            mode="memory",
            text=text,
            hits=list(hits),
            usage={},
            latency=time.perf_counter() - started,
            known=True,
            sources=sources,
        )

    # --- команды --------------------------------------------------------------

    def handle_command(self, line: str) -> CommandResult:
        """Разобрать и выполнить команду чата."""
        name, arg = parse_command(line)
        if name == "/sources":
            if self.last_answer is None:
                return CommandResult("Пока нет ответа: источники появятся после вопроса.")
            return CommandResult(format_sources(self.last_answer.sources))
        if name == "/facts":
            return CommandResult(self._facts_text())
        if name == "/goal":
            goal = self.facts.current().get("цель")
            return CommandResult(
                f"Цель задачи: {goal}" if goal else "Цель задачи ещё не задана."
            )
        if name == "/done":
            return CommandResult(self._finish_task())
        if name == "/new":
            return CommandResult(self._new_session(arg))
        if name == "/exit":
            return CommandResult("До встречи.", True)
        return CommandResult(
            "Неизвестная команда. Доступны: " + ", ".join(COMMANDS) + "."
        )

    def _facts_text(self) -> str:
        """Текущие факты задачи и отметки об отменённых."""
        current = self.facts.current()
        if not current and not self.facts.deleted:
            return "Память задачи пуста."
        lines = ["Факты задачи:"]
        lines += [f"- {key}: {value}" for key, value in current.items()]
        if self.facts.deleted:
            lines.append("Отменённые: " + ", ".join(sorted(self.facts.deleted)))
        return "\n".join(lines)

    def _finish_task(self) -> str:
        """`/done`: убрать временные факты задачи (`delete_transient`)."""
        removed = self.facts.delete_transient(source="команда /done")
        self.facts.save()
        if not removed:
            return "Задача завершена. Временных фактов не было."
        keys = ", ".join(item["key"] for item in removed)
        return f"Задача завершена. Убраны временные факты: {keys}."

    def _new_session(self, name: str) -> str:
        """`/new [имя]`: открыть новую сессию, не затирая прежнюю."""
        from datetime import datetime

        base = safe_name(name) if name else "session_" + datetime.now().strftime("%H%M%S")
        candidate, number = base, 2
        while (self.sessions_root / candidate / "history.json").is_file():
            candidate = f"{base}_{number}"
            number += 1
        self._open_session(candidate)
        self.save_session()
        return f"Новая сессия: {self.session}."
