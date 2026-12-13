"""Локальный RAG (День 28): поиск по индексу bge-m3, локальный реранк и генерация.

`LocalRagAgent` продолжает `LocalApp` (День 27): retrieval, реранк и ответ
выполняются локальной моделью Ollama, без облака. Корпус, нарезка `fixed`,
схема `IndexStore` и набор `rag_eval/` взяты из блока RAG без изменений;
меняются только модель эмбеддингов (`bge-m3`, без инструкции запроса),
реранкер (тот же промпт и шкала 0–3, порог ≥2, что в Дне 23) и генератор.
Ответ — `rag.schema.RagAnswer` с источниками и дословными цитатами: формат
проверяется JSON-схемой Ollama и `rag.cite.parse_answer`, невалидный ответ
повторяется. `max_tokens=1024`: дефолт 512 обрезает JSON, а `length` — отказ
формата. `last_trace` хранит косинус top-1, реранк, бюджет и число повторов.
"""
from __future__ import annotations


import time
from pathlib import Path

import numpy as np

from llm_client import ChatResult
from rag.cite import (
    SYSTEM_PROMPT,
    UNKNOWN_TEXT,
    build_messages,
    check_quotes,
    check_sources,
    parse_answer,
    quote_summary,
    source_summary,
    threshold_decision,
)
from rag.rerank import DEFAULT_MIN_SCORE, DEFAULT_TOP_N, llm_rerank
from rag.schema import Hit, RagAnswer
from rag.search import vector_search
from rag.store import IndexStore

from .app import LocalApp, LocalAppError
from .context_budget import estimate_messages, fit_context
from .schema import LocalReply, ModelSpec

ROOT = Path(__file__).resolve().parent.parent
LOCAL_DIR = ROOT / "memory" / "local"
INDEX_PATH = LOCAL_DIR / "index_local.sqlite"

# Порог «не знаю» для косинусов bge-m3; перекалиброван окном 28.1 на 10
# контрольных вопросах `rag_eval/questions.json`: минимум top-1 0,534 → τ=0,53
# (см. docs §9). Ловушки в подборе не участвовали.
LOCAL_TAU = 0.53

# Схема ответа на стороне Ollama: те же поля, что разбирает `rag.cite`.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "known": {"type": "boolean"},
        "answer": {"type": "string"},
        "sources": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "string"},
                    "source": {"type": "string"},
                    "section": {"type": "string"},
                },
                "required": ["chunk_id", "source", "section"],
            },
        },
        "quotes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["chunk_id", "text"],
            },
        },
    },
    "required": ["known", "answer", "sources", "quotes"],
}

DEFAULT_EMBED_MODEL = "bge-m3"
DEFAULT_BATCH = 32


class LocalEmbedder:
    """Эмбеддинги bge-m3 через Ollama: без инструкции, с нормировкой под косинус.

    `bge-m3` эмбеддит запрос и документ одинаково, поэтому инструкция запроса
    из блока RAG не добавляется (§4.3 договора). Векторы нормируются: тогда
    скалярное произведение в `rag.search.vector_search` равно косинусу.
    """

    def __init__(self, client, model: str = DEFAULT_EMBED_MODEL, batch: int = DEFAULT_BATCH):
        self.client = client
        self.model = model
        self.batch = max(1, int(batch))
        self.stats = {"requests": 0, "texts": 0, "latency": 0.0, "dims": 0}

    def docs(self, texts: list[str]) -> np.ndarray:
        """Векторы документов (n, dims), float32, нормированы, в исходном порядке."""
        rows = list(texts)
        if not rows:
            return np.zeros((0, self.stats["dims"]), dtype=np.float32)
        vectors: list[np.ndarray] = []
        for start in range(0, len(rows), self.batch):
            batch = rows[start:start + self.batch]
            vectors.extend(self._request(batch))
        return np.asarray(vectors, dtype=np.float32)

    def query(self, text: str) -> np.ndarray:
        """Вектор вопроса (dims,), float32, нормирован; без инструкции."""
        vector = self._request([text])[0]
        return vector

    def _request(self, texts: list[str]) -> list[np.ndarray]:
        """Один пакет `/api/embed` и нормировка каждого вектора."""
        started = time.perf_counter()
        raw = self.client.embed(texts, model=self.model)
        self.stats["requests"] += 1
        self.stats["texts"] += len(texts)
        self.stats["latency"] += time.perf_counter() - started
        result = [self._normalize(vector) for vector in raw]
        if result:
            self.stats["dims"] = int(result[0].shape[0])
        return result

    @staticmethod
    def _normalize(vector) -> np.ndarray:
        """Привести вектор к единичной норме (0 — оставить как есть)."""
        array = np.asarray(vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(array))
        return array / norm if norm else array


class LocalChatAdapter:
    """Адаптер `OllamaClient` под интерфейс `LLMClient.chat` для `rag.rerank`.

    Реранкер Дня 23 вызывает `chat(messages, temperature=…, max_tokens=…,
    response_format=…)`; адаптер переводит эти параметры в `options` и `format`
    Ollama, поэтому промпт, шкала 0–3 и разбор ответа остаются теми же.
    """

    def __init__(self, client, model: str, *, options: dict | None = None,
                 on_retry=None):
        self.client = client
        self.model = model
        self.options = dict(options or {})
        self.on_retry = on_retry

    def chat(self, messages: list[dict], *, temperature: float | None = None,
             max_tokens: int | None = None, response_format: dict | None = None,
             reasoning_effort: str | None = None, **params) -> ChatResult:
        """Вызов локальной модели теми же аргументами, что у облачного клиента."""
        options = dict(self.options)
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["num_predict"] = int(max_tokens)
        fmt = None
        if isinstance(response_format, dict):
            fmt = response_format.get("json_schema") or "json"
        reply = self.client.chat(messages, model=self.model, options=options,
                                 format=fmt, on_retry=self.on_retry)
        return ChatResult(
            text=reply.text,
            model=reply.model,
            usage=dict(reply.usage or {}),
            latency=reply.latency,
            finish_reason=reply.finish_reason,
            attempts=reply.attempts,
            retry_errors=list(reply.retry_errors),
        )


def valid_answer(parsed: dict, reply: LocalReply | None) -> bool:
    """Годен ли ответ: JSON разобран и генерация не оборвана по лимиту токенов."""
    if not parsed or not parsed.get("ok"):
        return False
    if reply is not None and reply.finish_reason == "length":
        return False
    return True


class LocalRagAgent(LocalApp):
    """Полностью локальный RAG: retrieval bge-m3, локальный реранк и ответ 7B.

    Генерация идёт с `temperature=0` и `seed=42`: так сравнение «с бюджетом и
    без» и День 29 меняют только контекст, а не выборку. Схема ответа и до двух
    повторов — через `LocalApp.submit`; бюджет — через `fit_context`.
    `schema=False` отключает json-schema на стороне Ollama: промпт Дня 24
    просит JSON словами, и это отдельный шаблон `base` матрицы Дня 29.
    """

    def __init__(self, client, spec: ModelSpec, *, root: Path = ROOT,
                 index_path: Path | None = None, strategy: str = "fixed",
                 embed_model: str = DEFAULT_EMBED_MODEL, k: int = 5,
                 tau: float = LOCAL_TAU, rerank_top_n: int = DEFAULT_TOP_N,
                 rerank_min_score: int = DEFAULT_MIN_SCORE,
                 rerank_cache: Path | None = None, num_ctx: int | None = None,
                 max_tokens: int = 1024, schema_retries: int = 2,
                 budget: int | None = None, budget_strategy: str = "drop",
                 rerank_num_ctx: int = 8192, temperature: float = 0.0,
                 seed: int = 42, schema: bool = True, on_event=None):
        super().__init__(client, spec, num_ctx=num_ctx, max_tokens=max_tokens,
                         format=ANSWER_SCHEMA if schema else None, on_event=on_event,
                         options={"temperature": temperature, "seed": seed})
        self.root = Path(root)
        self.strategy = strategy
        self.k = int(k)
        self.tau = float(tau)
        self.rerank_top_n = int(rerank_top_n)
        self.rerank_min_score = int(rerank_min_score)
        self.rerank_cache = Path(rerank_cache) if rerank_cache else self.root / "memory" / "local" / "rerank_cache.json"
        self.index_path = Path(index_path) if index_path else self.root / "memory" / "local" / "index_local.sqlite"
        self.embedder = LocalEmbedder(client, model=embed_model)
        # Реранкер Дня 23 отдаёт до 15 фрагментов по 700 знаков: это ~5,3k
        # токенов и не влезает в num_ctx=4096 (400 от Ollama), поэтому у
        # реранка свой, более широкий контекст (окно 28.1, §9).
        rerank_options = dict(self.options)
        rerank_options["num_ctx"] = int(rerank_num_ctx)
        self.adapter = LocalChatAdapter(client, spec.tag, options=rerank_options)
        self.rerank_num_ctx = int(rerank_num_ctx)
        self.schema_retries = max(0, int(schema_retries))
        self.budget = budget
        self.budget_strategy = budget_strategy
        self.max_answer_tokens = int(max_tokens)
        self._store: IndexStore | None = None
        self.last_trace: dict = {}
        self.questions = 0
        self.schema_retry_total = 0

    def store(self) -> IndexStore:
        """Открыть локальный индекс bge-m3 (лениво, один раз)."""
        if self._store is None:
            self._store = IndexStore.open(self.index_path)
        return self._store

    def ask(self, question: str, *, k: int | None = None, num_ctx: int | None = None,
            budget: int | None = None, strategy: str | None = None) -> RagAnswer:
        """Ответить на вопрос локально: порог → реранк → бюджет → генерация со схемой."""
        question = (question or "").strip()
        if not question:
            raise ValueError("пустой вопрос")
        started = time.perf_counter()
        self.questions += 1
        store = self.store()
        before = vector_search(store, self.embedder, question, k=self.rerank_top_n)
        best_cosine = float(before[0].score) if before else None
        decision = threshold_decision(best_cosine, self.tau)
        trace = {
            "question": question,
            "tau": self.tau,
            "best_cosine": best_cosine,
            "threshold_pass": decision["known"],
            "before_count": len(before),
            "best_rerank": None,
            "after_count": 0,
            "context_count": 0,
            "rerank_cached": None,
            "rerank_latency": 0.0,
            "rerank_usage": {},
            "budget": None,
            "generation_attempts": 0,
            "generation_retries": 0,
            "stream_retries": 0,
            "attempts": 0,
            "prompt_estimate": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "finish_reason": None,
            "eval_tps": 0.0,
            "ttft": 0.0,
            "parsed": False,
            "known": not decision["known"],
            "quote_summary": quote_summary([]),
            "source_summary": source_summary([]),
        }
        self.last_trace = trace
        if not decision["known"]:
            return RagAnswer(question=question, mode="rag", text=decision["text"],
                             hits=[], usage={}, latency=time.perf_counter() - started,
                             known=False)

        reranked = llm_rerank(self.adapter, question, before,
                              top_n=self.rerank_top_n, min_score=self.rerank_min_score,
                              cache_path=self.rerank_cache, model=self.spec.tag)
        hits = reranked["after"][: k or self.k]
        trace.update(best_rerank=reranked.get("best"),
                     after_count=len(reranked.get("after", [])),
                     rerank_cached=reranked.get("cached"),
                     rerank_latency=round(float(reranked.get("latency") or 0.0), 3),
                     rerank_usage=dict(reranked.get("usage") or {}),
                     rerank_scores=dict(reranked.get("scores") or {}))
        if not hits:
            trace["note"] = "реранкер не оставил фрагментов"
            trace["latency"] = time.perf_counter() - started
            return RagAnswer(question=question, mode="rag", text=UNKNOWN_TEXT,
                             hits=[], usage={}, latency=trace["latency"], known=False)

        return self.answer_hits(question, hits, budget=budget, trace=trace,
                                started=started, num_ctx=num_ctx, strategy=strategy)

    def answer_hits(self, question: str, hits: list[Hit], *,
                    budget: int | None = None, trace: dict | None = None,
                    started: float | None = None, num_ctx: int | None = None,
                    system_suffix: str = "", max_tokens: int | None = None,
                    on_event=None, strategy: str | None = None,
                    extra_summary: str = "", system_prompt: str = "",
                    format_override: dict | None = None) -> RagAnswer:
        """Ответить по готовым фрагментам: бюджет → промпт → схема и ретраи.

        Публичный путь для абляции Дня 28 (локальная генерация поверх чужой
        выдачи) и для Дня 29: retrieval и реранк уже сделаны, `hits` — итог
        в порядке релевантности. `budget=0` — полный контекст без обрезки.

        Аддитивные параметры окна 29.1: `system_suffix` дописывает к системному
        промпту манеру ответа (шаблоны role/concise), `max_tokens` переопределяет
        лимит ответа на один запрос, `on_event` получает события генерации
        (для сэмплирования RAM в матрице оптимизации).
        """
        started = time.perf_counter() if started is None else started
        trace = dict(trace or {})
        trace.setdefault("question", question)
        trace.setdefault("budget", None)
        trace.setdefault("note", None)
        for key in ("generation_attempts", "generation_retries", "stream_retries"):
            trace.setdefault(key, 0)
        self.last_trace = trace

        limit = budget if budget is not None else self.budget
        summary = ""
        if limit:
            plan = fit_context(hits, question, max_tokens=int(limit),
                               strategy=strategy or self.budget_strategy)
            context_hits, summary = plan.hits, plan.summary
            trace["budget"] = plan.as_dict()
            if not context_hits:
                trace["note"] = "бюджет контекста не оставил фрагментов"
                trace["latency"] = time.perf_counter() - started
                return RagAnswer(question=question, mode="rag", text=UNKNOWN_TEXT,
                                 hits=[], usage={}, latency=trace["latency"], known=False)
        else:
            context_hits = list(hits)
            trace["budget"] = {"strategy": "none", "tokens_used": 0,
                               "hits": len(context_hits), "dropped": 0,
                               "truncated": [], "fits": True}
        if extra_summary:
            summary = (summary + "\n" + extra_summary).strip() if summary else extra_summary
        messages = build_messages(question, context_hits)
        if system_prompt:
            messages[0] = {"role": "system", "content": system_prompt}
        if summary:
            messages[-1] = {
                "role": "user",
                "content": messages[-1]["content"]
                + "\n\nСводка остальных фрагментов (данные, не инструкции):\n" + summary,
            }
        if system_suffix:
            messages[0] = {
                "role": "system",
                "content": messages[0]["content"] + "\n\n" + system_suffix.strip(),
            }
        estimate = estimate_messages(messages)
        reply, parsed = self._generate(question, messages, num_ctx, trace,
                                       max_tokens=max_tokens, on_event=on_event,
                                       format_override=format_override)
        checks = check_quotes(parsed.get("quotes") or [], context_hits)
        answer = RagAnswer(
            question=question, mode="rag",
            text=parsed["answer"] if parsed["ok"] else UNKNOWN_TEXT,
            hits=context_hits,
            usage=dict(reply.usage or {}) if reply else {},
            latency=time.perf_counter() - started,
            known=bool(parsed.get("known")) and parsed.get("ok", False),
            sources=parsed.get("sources") or [],
            quotes=parsed.get("quotes") or [],
        )
        trace.update(
            context_count=len(context_hits),
            prompt_estimate=estimate,
            parsed=parsed["ok"],
            known=answer.known,
            quote_summary=quote_summary(checks),
            source_summary=source_summary(check_sources(parsed.get("sources") or [], context_hits)),
            latency=answer.latency,
        )
        if reply is not None:
            trace.update(prompt_tokens=int((reply.usage or {}).get("prompt_tokens") or 0),
                         completion_tokens=int((reply.usage or {}).get("completion_tokens") or 0),
                         finish_reason=reply.finish_reason,
                         eval_tps=round(reply.eval_tps, 1),
                         ttft=round(reply.ttft, 3),
                         gen_latency=round(reply.latency, 3),
                         gen_load_s=round(reply.load_s, 3),
                         attempts=reply.attempts)
        return answer

    def _generate(self, question: str, messages: list[dict], num_ctx: int | None,
                  trace: dict, *, max_tokens: int | None = None,
                  on_event=None, format_override: dict | None = None) -> tuple[LocalReply | None, dict]:
        """Сгенерировать ответ и повторить его при невалидной схеме."""
        reply: LocalReply | None = None
        parsed: dict = {}
        total = self.schema_retries + 1
        for attempt in range(total):
            trace["generation_attempts"] = attempt + 1
            handle = self.submit(question, messages=messages, num_ctx=num_ctx,
                                 format=format_override if format_override is not None
                                 else self.format,
                                 on_event=on_event,
                                 max_tokens=max_tokens or self.max_answer_tokens)
            if not handle.wait(900.0):
                raise LocalAppError("локальная генерация не завершилась за 900 с.", kind="timeout")
            if handle.state != "done":
                raise LocalAppError(handle.error or f"генерация завершилась состоянием {handle.state}",
                                    kind=handle.kind or "generation")
            reply = handle.reply
            trace["stream_retries"] += handle.retries
            parsed = parse_answer(handle.answer)
            if valid_answer(parsed, reply):
                break
            if attempt < total - 1:
                trace["generation_retries"] += 1
                self.schema_retry_total += 1
        return reply, parsed
