"""Выводы Дня 30 и итог блока Дней 26–30 по payload прогона.

Модуль не печатает и не вызывает модель: числа Дня 30 берутся из payload,
итог блока опирается на зафиксированные в §9 договора метрики Дней 26–29.
`--demo --only report` пересобирает файл выводов из JSON вместе с Markdown.
"""
from __future__ import annotations

from .hybrid_summary import duration_text, money, share
from .report import fmt

BLOCK_DAYS = (
    ("26", "локальная LLM запущена и измерена",
     "Ollama + `qwen2.5:7b-instruct-q4_K_M`, база 84,8 tok/s при TTFT 0,5 с; "
     "32k контекста держится (81,2 tok/s, VRAM 6,2 ГБ), 32B загружается, но "
     "даёт 2,4 tok/s при 4k (на 32k — 2,0) — практический предел 7B"),
    ("27", "приложение переживает lifecycle и отказы",
     "очередь второго запроса ждала 1,01 с без пересечений генераций, отмена "
     "отпускает стрим за 0,009 с и раннер за 0,342 с; загрузка 4,9 с, TTFT "
     "0,65 с, 83,5 tok/s; 5/5 реальных сценариев и 3/3 инжекции отказов"),
    ("28", "полностью локальный RAG и сравнение с облаком",
     "локально 6/10 без бюджета и 5/10 с бюджетом 1200/`drop`, облако 10/10, "
     "абляция «локальная генерация + облачный retrieval» 8/10; ловушки 5/5, "
     "сочинённых 0; разрыв — `data`/`table`/`design`"),
    ("29", "выбранная конфигурация",
     "7B Q8, 4k, шаблон `base` — 7/10 против 6/10 у Q4 (вылечен q09), 3B 5/10; "
     "RAM 10,8 ГБ, VRAM 7,4 ГБ, offload 0,2 ГБ, 53,3 tok/s; жёсткий потолок "
     "локального кэша — 7/10"),
)


def build_conclusions(payload: dict) -> str:
    """Выводы Дня 30 и итог блока Дней 26–30 по payload прогона."""
    totals = payload.get("totals") or {}
    validation = totals.get("validation") or {}
    judge = totals.get("judge") or {}
    offline = (payload.get("offline") or {}).get("totals") or {}
    offline_rows = (payload.get("offline") or {}).get("rows") or []
    offline_ids = [row.get("id") for row in offline_rows]
    config = payload.get("config") or {}
    vram = payload.get("vram") or {}
    timing = payload.get("timing") or {}
    cost = payload.get("cost") or {}
    modes = totals.get("modes") or {}
    lines = [
        "# День 30 — гибрид локально + облако — выводы",
        "",
        f"Прогон {payload.get('stamp', '—')}: {fmt(totals.get('requests'))} "
        f"запросов `local_eval/requests_v2.json`, судья "
        f"`{config.get('judge_model')}` через прокси, локальная конфигурация "
        f"`{config.get('local_model')}` ({fmt(config.get('local_num_ctx'))} "
        f"контекста, реранк {fmt(config.get('rerank_num_ctx'))}). Режимы: "
        f"{', '.join(f'{name} — {value}' for name, value in sorted(modes.items())) or '—'}.",
        "",
        "## Что получилось",
        "",
        f"- Доля локальных: **{share(totals.get('local_share'))}** "
        f"({fmt(totals.get('local'))}/{fmt(totals.get('requests'))}); в облако "
        f"ушли прямые маршруты по правилу и эскалации после провала проверки "
        f"({fmt(len(totals.get('escalated') or []))}).",
        f"- Правило в коде совпало с эталоном набора "
        f"{fmt(totals.get('route_matches'))}/{fmt(totals.get('requests'))}."
        + _mismatch_note(totals),
        f"- Local-first: попыток {fmt(totals.get('local_first'))}, успешных "
        f"{fmt(totals.get('local_first_ok'))}; сложный публичный запрос сначала "
        f"идёт в локальную модель и только при провале — в облако.",
        f"- Проверка локального ответа (схема+порог+цитаты либо обычный текст): "
        f"прошли {fmt(validation.get('validated'))}, корректных отказов "
        f"{fmt(validation.get('refused'))}, провалов "
        f"{fmt(validation.get('failed'))}."
        + (f" Провалы: {', '.join(validation.get('failed_ids') or [])}."
           if validation.get("failed") else ""),
        f"- Судья по эталону набора: содержательный ответ "
        f"{fmt(judge.get('answered'))}, не решено "
        f"{fmt((judge.get('verdicts') or {}).get('wrong'))}, уверенно неверных "
        f"при `known=true` — {fmt(judge.get('confidently_wrong'))}; расхождений "
        f"проверки кодом и судьи — {fmt(len(totals.get('discrepancies') or []))}.",
        (f"- Реранк корпуса: {fmt((totals.get('rerank') or {}).get('performed'))} "
         f"живых вызовов, среднее "
         f"{fmt((totals.get('rerank') or {}).get('mean'), 1)} с на выполнявшийся "
         f"({fmt((totals.get('rerank') or {}).get('per_request'), 1)} с в расчёте "
         f"на все 20), из кэша "
         f"{(totals.get('rerank') or {}).get('cached', 0)}."
         if (totals.get("rerank") or {}).get("mean") is not None else
         f"- Реранк корпуса: живых вызовов не было (все из кэша: "
         f"{(totals.get('rerank') or {}).get('cached', 0)})."),
        "",
        "## Приватность и экономия",
        "",
        f"- Приватных запросов {fmt(totals.get('private'))}, в облако от них "
        f"ушло **{fmt(totals.get('private_bytes_sent'))} байт**; их вход "
        f"({fmt(totals.get('private_bytes_kept'))} байт текста и вложений) "
        f"остался на устройстве. Это уже не только текст вопроса: вложения "
        f"r01–r08 входят в набор и обрабатываются локально.",
        f"- Всего входа {fmt(totals.get('bytes_input'))} байт, в облако ушло "
        f"{fmt(totals.get('bytes_sent_cloud'))} байт, не отправлено "
        f"{fmt(totals.get('bytes_kept_device'))} байт.",
        f"- Оценка «всё в облако» {money(totals.get('cost_all_cloud'))} "
        f"(включает полные вложения), фактическая облачная стоимость "
        f"{money(totals.get('cost_actual'))} (с кэшем префиксов), экономия "
        f"**{money(totals.get('savings_usd'))}** "
        f"({share(totals.get('savings_share'))}). Судья — измерение агента, "
        f"{money(cost.get('judge'))} ({share(_judge_share(cost))} прогона), "
        f"в экономию приложения не входит.",
        "",
        "## Офлайн",
        "",
        f"- Облачный эндпоинт сделан недоступным (подменённый `base_url`), "
        f"сеть физически не отключалась: {fmt(offline.get('local'))}/"
        f"{fmt(offline.get('requests'))} запросов "
        f"({', '.join(offline_ids) or '—'}) обработаны local-only, "
        f"в облако {fmt(offline.get('bytes_sent_cloud'))} байт, пользователь "
        f"видит режим «{offline.get('mode_text') or '—'}». Полноценных "
        f"локальных ответов без облака: {fmt(offline.get('known'))}.",
        "- Режим показан в интерактивном CLI и в трассе каждого запроса; "
        "приложение не падает и не зависает.",
        "",
        "## Что осталось ограничением",
        "",
        "- **Физическое отключение сети** в прогоне не выполняется: это рвёт "
        "сессию агента (§8, п. 6). Офлайн проверен недоступностью прокси; "
        "реальное отключение Wi-Fi остаётся для видео, вручную.",
        "- **Локальное окно 4 096** (3 072 промпта + 1 024 ответа): длинные "
        "публичные вложения уходят в облако, приватные — режутся локально "
        "на 2 400/`drop`. Это осознанная граница, а не скрытая потеря.",
        "- **Судья** — облачное измерение, не часть приложения; его стоимость "
        "входит в прогон, но не в экономию.",
        "- **Прокси** требует `PROXY_TOKEN`, если он задан; без токена "
        "остаётся учебное допущение «доверяем локальному процессу». "
        "Ключ облака читает только прокси, клиентский `day30_hybrid.py` "
        "запускается без `OPENCODE_API_KEY`.",
        "",
        "## Итог блока Дней 26–30",
        "",
        "- **Где локальной модели достаточно.** Простые и средние вопросы по "
        "корпусу, короткий контекст, приватные документы: ответ с цитатами при "
        "полном контексте или бюджете `1200/drop` (`world`), canon — полный "
        "контекст. Где нужно облако: `data`/`table`/`design`, длинный контекст "
        "и многошаговые сравнения — разрыв Дня 28 (локально 6/10 против "
        "облачных 10/10) и Дня 29 (7/10) оправдывает эскалацию.",
    ]
    lines += [f"- **{day}. {title}.** {text}." for day, title, text in BLOCK_DAYS]
    lines += [
        f"- **30. Гибрид с режимами, local-first и приватностью.** "
        f"{share(totals.get('local_share'))} запросов локально, экономия "
        f"{share(totals.get('savings_share'))} от «всё в облако», приватные — "
        f"{fmt(totals.get('private_bytes_sent'))} байт в облако, офлайн — "
        f"local-only с показом режима; правило и режимы живут в коде, ключ — "
        f"на прокси.",
        "",
        "## Бюджет железа",
        "",
        f"- RTX 4070 SUPER 12 ГБ: Q8 4k занимает "
        f"{fmt(vram.get('size_vram_gb'), 2)} ГБ VRAM при размере файла "
        f"{fmt(vram.get('file_gb'), 2)} ГБ (offload "
        f"{fmt(vram.get('offload_gb'), 2)} ГБ), bge-m3 добавляет ~1,1 ГБ; "
        f"реранк 8k и генерация 4k по очереди перезагружают раннер.",
        "- Практический предел без заметного торможения — 7B (14B на границе, "
        "32B только как демонстрация offload); 32k контекста у 7B помещается, "
        "у 14B/32B вытесняет слои в CPU.",
        "",
        "## Время и стоимость прогона",
        "",
        f"- Время: {duration_text(timing.get('total'))}, из них прогон "
        f"{duration_text(timing.get('run'))}, офлайн-тест "
        f"{duration_text(timing.get('offline'))}; облако и судья — "
        f"{money(cost.get('total'))}.",
        "",
    ]
    return "\n".join(lines)


def _judge_share(cost: dict) -> float:
    """Доля судьи в стоимости прогона (измерение, а не приложение)."""
    total = float(cost.get("total") or 0.0)
    return float(cost.get("judge") or 0.0) / total if total else 0.0


def _mismatch_note(totals: dict) -> str:
    """Перечислить расхождения маршрута, если они есть."""
    mismatches = totals.get("route_mismatches") or []
    if not mismatches:
        return ""
    parts = [f"{item['id']}: {item['expected']} → {item['used']}" for item in mismatches]
    return " — расхождения: " + ", ".join(parts)
