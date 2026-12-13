"""Гибридный агент Дня 30: правило маршрута в коде, local-first и эскалация.

`HybridAgent` продолжает `LocalRagAgent`: retrieval, реранк и генерация локальные,
облачный `LLMClient` ходит только через прокси (`local_llm/proxy.py`), ключа в
клиенте нет. Правило (порядок важен): офлайн → только локально; private → только
локально; контекст > 4096−1024 → облако; `complex` → облако; иначе локально, при
непрохождении проверки — эскалация в облако.

Проверка локального ответа: `parse_answer` + `threshold_decision` +
подтверждённые цитаты `check_quotes`; `check_facts` только сигнал (ревизия 28).
Бюджет: `canon` — полный контекст, остальным 1200/`drop`; реранк 8192, генерация
4096 (перезагрузки приняты, §9). `RouteDecision` и `last_trace` содержат байты
облака/устройства, фактическую стоимость, оценку «всё в облако» (`price_for`) и
tok/s как completion/latency (§5.2). Модуль не печатает.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from llm_client import LLMError
from rag.cite import (
    UNKNOWN_TEXT,
    build_messages,
    check_quotes,
    check_sources,
    parse_answer,
    quote_summary,
    source_summary,
    threshold_decision,
)
from rag.facts import check_facts
from rag.rerank import llm_rerank
from rag.schema import Hit, RagAnswer
from rag.search import vector_search

from .accounting import account_request
from .cloud import (  # имена доступны и как `router.cloud_available` и т. п.
    DEFAULT_CLOUD_MODEL,
    cloud_available,
    judge_client,
    proxy_cloud_client,
)
from .context_budget import fit_context
from .rag_local import LocalRagAgent

LOCAL_MODEL_TAG = "qwen2.5:7b-instruct-q8_0"
LOCAL_NUM_CTX = 4096  # генерация выбранной конфигурации Дня 29
RERANK_NUM_CTX = 8192  # реранк 15 кандидатов по 700 знаков (~5,3k токенов)
ANSWER_RESERVE = 1024  # max_tokens ответа внутри num_ctx
LOCAL_INPUT_LIMIT = LOCAL_NUM_CTX - ANSWER_RESERVE  # 3 072 токена промпта

BUDGET_DEFAULT = 1200  # замер Дня 28, стратегия drop
BUDGET_BY_SCOPE = {"canon": 0}  # 0 — полный контекст, без обрезки
STRATEGY_BY_SCOPE = {"canon": "drop"}
DEFAULT_SCOPE = "world"

CLOUD_MAX_TOKENS = 1024


@dataclass
class Request:
    """Запрос пользователя с метками приватности, сложности и длины контекста."""

    text: str
    id: str = ""
    privacy: str = "public"  # private | public
    complexity: str = "medium"  # simple | medium | complex
    context_tokens: int = 0  # длина приложенного контекста, токены
    scope: str = DEFAULT_SCOPE  # world | canon | design | data | table
    expected_route: str | None = None  # эталон роутера из local_eval/requests.json
    private_fields: tuple[str, ...] = ()  # поля, которые не должны уходить в облако
    note: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "Request":
        """Собрать запрос из записи `local_eval/requests.json`."""
        privacy = str(data.get("privacy") or "public").strip().lower()
        complexity = str(data.get("complexity") or "medium").strip().lower()
        return cls(
            text=str(data.get("request") or data.get("text") or "").strip(),
            id=str(data.get("id") or ""),
            privacy="private" if privacy == "private" else "public",
            complexity=complexity if complexity in ("simple", "medium", "complex") else "medium",
            context_tokens=max(0, int(data.get("context_tokens") or 0)),
            scope=str(data.get("scope") or DEFAULT_SCOPE).strip().lower(),
            expected_route=data.get("expected_route"),
            private_fields=tuple(str(item) for item in data.get("private_fields") or ()),
            note=str(data.get("note") or ""),
        )

    def as_dict(self) -> dict:
        """Короткое представление для трассы (без текста запроса)."""
        return {"id": self.id, "privacy": self.privacy, "complexity": self.complexity,
                "context_tokens": self.context_tokens, "scope": self.scope,
                "expected_route": self.expected_route,
                "private_fields": list(self.private_fields)}


@dataclass
class RouteDecision:
    """Решение роутера: маршрут, причина и можно ли эскалировать в облако."""

    route: str  # local | cloud
    reason: str
    privacy: str
    complexity: str
    context_tokens: int
    local_ctx: int
    offline: bool
    can_escalate: bool

    @property
    def mode(self) -> str:
        """Понятный пользователю режим работы."""
        if self.offline:
            return "офлайн: только локальная модель"
        if self.privacy == "private":
            return "локально: приватные данные остаются на устройстве"
        if self.route == "cloud":
            return "облако через прокси (локальная не справится по правилу)"
        return "локально; при непрохождении проверки — облако через прокси"

    def as_dict(self) -> dict:
        """Реализация для JSON-трассы и проверок."""
        return {"route": self.route, "reason": self.reason, "privacy": self.privacy,
                "complexity": self.complexity, "context_tokens": self.context_tokens,
                "local_ctx": self.local_ctx, "offline": self.offline,
                "can_escalate": self.can_escalate, "mode": self.mode}


def budget_for(scope: str) -> tuple[int, str]:
    """Бюджет контекста по типу запроса: canon — полный, остальным 1 200/drop."""
    scope = (scope or DEFAULT_SCOPE).strip().lower()
    budget = BUDGET_BY_SCOPE.get(scope, BUDGET_DEFAULT)
    return int(budget), STRATEGY_BY_SCOPE.get(scope, "drop")


def validate_local_answer(answer: RagAnswer, trace: dict | None,
                          facts=None) -> dict:
    """Проверка локального ответа: схема + порог + цитаты; факты — сигнал.

    Порог не пройден — корректный отказ «не знаю» (эскалировать некуда: улик
    нет). При пройденном пороге ответ обязан быть разобран, `known=true` и
    иметь хотя бы одну дословно подтверждённую цитату. `check_facts` пишется в
    трассу, но в причины отказа не входит (морфология даёт ложные промахи).
    """
    trace = trace or {}
    parsed = bool(trace.get("parsed"))
    threshold = bool(trace.get("threshold_pass"))
    notes = str(trace.get("note") or "")
    # Улик после реранка и бюджета нет — порог пройден по косинусу, но
    # ответить не по чему: отказ «не знаю» корректен, это не провал модели.
    no_evidence = (trace.get("after_count") == 0
                   or notes in ("реранкер не оставил фрагментов",
                                "бюджет контекста не оставил фрагментов"))
    quotes = trace.get("quote_summary") or {}
    quotes_ok = int(quotes.get("verified") or 0) >= 1
    known = bool(getattr(answer, "known", False))
    reasons: list[str] = []
    if not threshold:
        ok = not known
        refusal = True
        if not ok:
            reasons.append("ответ при непройденном пороге «не знаю»")
    elif no_evidence and not known:
        ok, refusal = True, True
    else:
        refusal = False
        ok = parsed and known and quotes_ok
        if not parsed:
            reasons.append("схема ответа не разобрана")
        if not known:
            reasons.append("модель ответила «не знаю» при достаточной улике")
        if not quotes_ok:
            reasons.append("нет подтверждённых дословных цитат")
    facts_info = check_facts(answer.text, facts) if facts else {
        "correct": None, "found": [], "missing": []}
    return {"ok": ok, "refusal": refusal, "reasons": reasons, "facts": facts_info,
            "facts_auxiliary": True,
            "checks": {"schema": parsed, "threshold": threshold,
                       "quotes": quotes_ok, "known": known}}


class HybridAgent(LocalRagAgent):
    """Local-first гибрид: правило маршрута в коде, эскалация в облако через прокси.

    `cloud` — облачный `LLMClient` с `base_url` прокси и без настоящего ключа.
    Признак офлайна: у фейка может быть `available = False`, у живого клиента
    проверяется `/health` прокси. `cloud_online=None` — автоопределение.
    """

    def __init__(self, client, spec, *, cloud=None, cloud_model: str | None = None,
                 proxy_url: str | None = None, cloud_online: bool | None = None,
                 num_ctx: int = LOCAL_NUM_CTX, rerank_num_ctx: int = RERANK_NUM_CTX,
                 **kwargs):
        # Шаблон `base` выбранной конфигурации Дня 29: промпт Дня 24 как есть,
        # JSON словами, без json-schema на стороне Ollama (structured проиграл).
        kwargs.setdefault("schema", False)
        super().__init__(client, spec, num_ctx=num_ctx,
                         rerank_num_ctx=rerank_num_ctx, **kwargs)
        self.cloud = cloud
        self.cloud_model = (cloud_model or getattr(cloud, "model", None)
                            or DEFAULT_CLOUD_MODEL)
        base = str(getattr(cloud, "base_url", "") or "").rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        self.proxy_url = proxy_url or base or "http://localhost:8080"
        self._cloud_online = cloud_online
        self.last_route: RouteDecision | None = None
        self.last_trace: dict = {}

    def is_online(self) -> bool:
        """Доступен ли облачный эндпоинт: флаг фейка или `/health` прокси."""
        if self._cloud_online is not None:
            return bool(self._cloud_online)
        if self.cloud is None:
            return False
        flag = getattr(self.cloud, "available", None)
        if flag is not None:
            return bool(flag() if callable(flag) else flag)
        return cloud_available(self.proxy_url)

    def route(self, request: Request | dict, *, offline: bool | None = None) -> RouteDecision:
        """Правило маршрута в коде: офлайн → приватность → контекст → сложность."""
        req = request if isinstance(request, Request) else Request.from_dict(request)
        is_offline = (not self.is_online()) if offline is None else bool(offline)
        if is_offline:
            route, reason = "local", "облачный эндпоинт недоступен — только локальная модель"
        elif req.privacy == "private":
            route, reason = "local", "приватные данные не покидают устройство"
        elif req.context_tokens > LOCAL_INPUT_LIMIT:
            route, reason = "cloud", (f"контекст {req.context_tokens} > локального окна "
                                      f"{LOCAL_INPUT_LIMIT} токенов")
        elif req.complexity == "complex":
            route, reason = "cloud", "высокая сложность — нужна точность облака"
        else:
            route, reason = "local", "простая/средняя задача — хватает локальной модели"
        decision = RouteDecision(
            route=route, reason=reason, privacy=req.privacy,
            complexity=req.complexity, context_tokens=req.context_tokens,
            local_ctx=LOCAL_NUM_CTX, offline=is_offline,
            can_escalate=(route == "local" and req.privacy != "private" and not is_offline),
        )
        self.last_route = decision
        return decision

    def ask(self, request: Request | dict, *, facts=None, offline: bool | None = None) -> RagAnswer:
        """Ответить: local-first, проверка, при непрохождении — эскалация в облако."""
        req = request if isinstance(request, Request) else Request.from_dict(request)
        if not req.text:
            raise ValueError("пустой запрос")
        started = time.perf_counter()
        decision = self.route(req, offline=offline)
        budget, strategy = budget_for(req.scope)
        trace = {"request": req.as_dict(), "route": decision.as_dict(),
                 "route_used": "local", "escalated": False, "validation": None,
                 "note": None, "cloud_error": None}
        self.last_trace = trace

        if decision.route == "cloud":
            hits, retrieval = self._retrieve(req.text, budget=budget, strategy=strategy)
            trace["retrieval"] = retrieval
            if not hits and not retrieval.get("threshold_pass"):
                trace["note"] = "улик нет: облако отвечает без контекста"
            try:
                answer = self._cloud_answer(req.text, hits, trace, started)
            except LLMError as error:
                trace["cloud_error"] = str(error)
                answer = _unknown(req.text, started)
            return self._finish_route(answer, trace, req, decision, "cloud", started)

        local = self._ask_local(req.text, budget=budget)
        local_trace = dict(self.last_trace)
        validation = validate_local_answer(local, local_trace, facts)
        trace.update({key: local_trace.get(key) for key in (
            "best_cosine", "threshold_pass", "before_count", "best_rerank",
            "after_count", "context_count", "prompt_estimate", "prompt_tokens",
            "completion_tokens", "finish_reason", "eval_tps", "ttft", "parsed",
            "known", "quote_summary", "source_summary", "generation_attempts",
            "generation_retries", "budget", "rerank_latency", "rerank_cached")})
        trace["validation"] = validation
        can_escalate = bool(decision.can_escalate and local.hits
                            and local_trace.get("threshold_pass"))
        if validation["ok"] or not can_escalate:
            if not validation["ok"]:
                trace["note"] = "эскалация недоступна: " + (
                    "приватный запрос" if req.privacy == "private" else
                    "офлайн" if decision.offline else "нет фрагментов-улик")
            return self._finish_route(local, trace, req, decision, "local", started)

        trace["escalated"] = True
        trace["escalation_reason"] = "; ".join(validation["reasons"])
        try:
            answer = self._cloud_answer(req.text, local.hits, trace, started)
        except LLMError as error:
            trace["cloud_error"] = str(error)
            trace["note"] = "облако не ответило — остаётся локальный ответ"
            return self._finish_route(local, trace, req, decision, "local", started)
        return self._finish_route(answer, trace, req, decision, "cloud", started)

    # --- retrieval для прямого облачного маршрута -----------------------------

    def _ask_local(self, text: str, *, budget: int, strategy: str = "drop") -> RagAnswer:
        """Локальный ответ; отдельный метод — точка подмены в безмодельных проверках."""
        return super().ask(text, budget=budget)

    def _retrieve(self, text: str, *, budget: int, strategy: str) -> tuple[list[Hit], dict]:
        """Локальный retrieval+реранк+бюджет без локальной генерации."""
        before = vector_search(self.store(), self.embedder, text, k=self.rerank_top_n)
        best = float(before[0].score) if before else None
        decision = threshold_decision(best, self.tau)
        info = {"best_cosine": best, "threshold_pass": decision["known"],
                "before_count": len(before), "after_count": 0, "best_rerank": None,
                "cached": None, "budget": None}
        if not decision["known"]:
            return [], info
        reranked = llm_rerank(self.adapter, text, before, top_n=self.rerank_top_n,
                              min_score=self.rerank_min_score,
                              cache_path=self.rerank_cache, model=self.spec.tag)
        hits = reranked["after"][: self.k]
        info.update(after_count=len(reranked.get("after") or []),
                    best_rerank=reranked.get("best"),
                    cached=reranked.get("cached"),
                    rerank_latency=round(float(reranked.get("latency") or 0.0), 3))
        if hits and budget:
            plan = fit_context(hits, text, max_tokens=int(budget), strategy=strategy)
            info["budget"] = plan.as_dict()
            hits = plan.hits
        return hits, info

    # --- облачный ответ -------------------------------------------------------

    def _cloud_answer(self, question: str, hits: list[Hit], trace: dict,
                      started: float) -> RagAnswer:
        """Облачный ответ через прокси: с фрагментами — JSON+цитаты, без — текст."""
        if self.cloud is None:
            raise LLMError("облачный клиент не настроен: нет прокси.")
        rag = bool(hits)
        if rag:
            messages = build_messages(question, hits)
        else:
            messages = [
                {"role": "system", "content": "Ты — аккуратный помощник. Ответь по-русски "
                                              "кратко и по существу запроса."},
                {"role": "user", "content": question},
            ]
        reply = None
        parsed: dict = {}
        for attempt in (1, 2):
            reply = self.cloud.chat(messages, temperature=0,
                                    max_tokens=CLOUD_MAX_TOKENS)
            parsed = parse_answer(reply.text)
            if not rag or parsed.get("ok"):
                break
        latency = time.perf_counter() - started
        raw_text = (reply.text or "").strip()
        if not raw_text:
            trace["note"] = (f"облако вернуло пустой ответ "
                             f"(finish_reason={reply.finish_reason})")
        if rag:
            checks = check_quotes(parsed.get("quotes") or [], hits)
            answer = RagAnswer(
                question=question, mode="rag",
                text=parsed["answer"] if parsed.get("ok")
                else (raw_text or UNKNOWN_TEXT),
                hits=list(hits), usage=dict(reply.usage or {}), latency=latency,
                known=bool(parsed.get("known")) and bool(parsed.get("ok")),
                sources=parsed.get("sources") or [], quotes=parsed.get("quotes") or [],
            )
            trace["cloud_quote_summary"] = quote_summary(checks)
            trace["cloud_source_summary"] = source_summary(
                check_sources(answer.sources, hits))
        else:
            answer = RagAnswer(question=question, mode="plain", text=raw_text or UNKNOWN_TEXT,
                               hits=[], usage=dict(reply.usage or {}), latency=latency,
                               known=bool(raw_text))
        usage = reply.usage or {}
        completion = int(usage.get("completion_tokens") or 0)
        trace.update({
            "cloud_model": self.cloud_model, "cloud_attempts": attempt,
            "cloud_prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "cloud_completion_tokens": completion,
            "cloud_latency": round(float(reply.latency or 0.0), 3),
            "cloud_finish_reason": reply.finish_reason,
            "cloud_tps": round(completion / reply.latency, 1) if reply.latency else 0.0,
            "cloud_rag": rag,
        })
        return answer

    # --- трасса и стоимость ----------------------------------------------------

    def _finish_route(self, answer: RagAnswer, trace: dict, req: Request,
                      decision: RouteDecision, route_used: str,
                      started: float) -> RagAnswer:
        """Записать трассу маршрута, приватности и стоимости; вернуть ответ."""
        trace.update(account_request(answer, req, route_used=route_used,
                                     cloud_model=self.cloud_model))
        trace.update({
            "route_used": route_used,
            "mode": decision.mode,
            "answer_known": bool(answer.known),
            "answer_mode": answer.mode,
            "latency": round(time.perf_counter() - started, 3),
        })
        self.last_trace = trace
        return answer


def _unknown(question: str, started: float) -> RagAnswer:
    """Отказ без улик: локальная модель или недоступное облако."""
    return RagAnswer(question=question, mode="rag", text=UNKNOWN_TEXT, hits=[],
                     usage={}, latency=time.perf_counter() - started, known=False)
