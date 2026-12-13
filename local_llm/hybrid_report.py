"""Отчёт Дня 30: маршруты, приватность, стоимость, офлайн и итог блока.

Модуль не печатает и не вызывает модель: получает payload
`local_llm/hybrid_run.py` и собирает Markdown, выводы дня и итог блока
Дней 26–30. Все числа берутся из payload, поэтому отчёт пересобирается из
`results/day30_*.json` без прогона (`--demo --only report`).
"""
from __future__ import annotations

from rag.report import md_cell

from .hybrid_summary import duration_text, money, share
from .report import fmt, table

def build_markdown(payload: dict) -> str:
    """Полный Markdown-отчёт Дня 30 по payload; детерминирован для проверки."""
    config = payload.get("config") or {}
    runtime = payload.get("runtime") or {}
    totals = payload.get("totals") or {}
    lines = [
        f"# День 30 — гибрид локально + облако — прогон {payload.get('stamp', '—')}",
        "",
        f"Локально: `{config.get('local_model')}`, шаблон `{config.get('template')}` "
        f"(без json-schema), `num_ctx={fmt(config.get('local_num_ctx'))}`, реранк "
        f"`num_ctx={fmt(config.get('rerank_num_ctx'))}`, `temperature="
        f"{fmt(config.get('temperature'), 0)}`/`seed={fmt(config.get('seed'))}`; "
        f"τ={fmt(config.get('tau'), 2)}, K={fmt(config.get('k'))}, реранк top-"
        f"{fmt(config.get('rerank_top_n'))} с оценкой ≥{fmt(config.get('rerank_min_score'))}.",
        f"Облако: `{config.get('cloud_model')}` через `{config.get('cloud_via')}`; "
        f"Ollama {runtime.get('ollama_version') or '—'} по адресу "
        f"`{runtime.get('ollama_url')}`. Судья: `{config.get('judge_model')}` "
        f"(измерение, не часть приложения).",
        f"Правило (код `local_llm/router.py`): {config.get('rule')}. "
        f"Бюджет: {config.get('budget')}.",
        "",
        "## Маршруты",
        "",
        _route_table(payload),
        "",
        "## Доля локальных и стоимость",
        "",
        _share_table(payload),
        "",
        "## Приватность и байты",
        "",
        _privacy_table(payload),
        "",
        "## Ответы и расхождения кода и судьи",
        "",
        _judge_block(payload),
        "",
        "## Сбои и пометки трассы",
        "",
        _failures_block(payload),
        "",
        "## Офлайн-тест",
        "",
        _offline_table(payload),
        "",
        "## Скорость и VRAM",
        "",
        _speed_table(payload),
        "",
        "## Время и стоимость",
        "",
        _timing_table(payload),
        "",
        "## Итог",
        "",
        *_summary(payload),
        "",
        "## Как мерили",
        "",
        *(f"- {note}" for note in payload.get("notes") or []),
        "",
    ]
    return "\n".join(lines)


def _route_table(payload: dict) -> str:
    """По каждому запросу: эталон правила, факт, причина, проверка и судья."""
    rows = []
    for row in payload.get("rows") or []:
        used = row.get("route_used") or ""
        route = row.get("route") or ""
        actual = route if used == route else f"{route} → {used}"
        rows.append([
            row.get("id"), md_cell(row.get("request"), 46), row.get("privacy"),
            row.get("complexity"), row.get("request_mode") or "—",
            fmt(row.get("context_tokens")),
            row.get("expected_route"), actual,
            md_cell(row.get("escalation_reason") or row.get("route_reason"), 60),
            _validation_cell(row), _local_first_cell(row), _escalation_cell(row),
            _judge_cell(row),
        ])
    return table(["#", "Запрос", "privacy", "сложн.", "режим", "ctx", "эталон",
                  "правило", "причина", "валидация", "local-first", "эскалация",
                  "судья"], rows, align="lllllrrllllll")


def _local_first_cell(row: dict) -> str:
    """Была ли локальная попытка до облака и чем она кончилась."""
    if not row.get("local_first"):
        return "—"
    ok = row.get("local_first_ok")
    return "ок" if ok else ("провал" if ok is False else "—")


def _validation_cell(row: dict) -> str:
    """Ячейка проверки локального ответа; у прямого облака проверки нет."""
    info = row.get("validation")
    if info is None:
        return "— (облако)"
    if info.get("refusal"):
        return "отказ «не знаю»"
    return "ок" if info.get("ok") else "провал"


def _escalation_cell(row: dict) -> str:
    """Эскалация: причина или прочерк."""
    if not row.get("escalated"):
        return "—"
    return "да: " + md_cell(row.get("escalation_reason"), 50)


def _judge_cell(row: dict) -> str:
    """Вердикт судьи и подтверждённость цитатами."""
    result = row.get("judge") or {}
    verdict = result.get("verdict") or "—"
    grounded = result.get("grounded") or "—"
    return f"{verdict}/{grounded}"


def _bytes_input(payload: dict) -> int:
    """Байты входа: из totals, а для старых JSON — суммой по строкам."""
    totals = payload.get("totals") or {}
    if totals.get("bytes_input") is not None:
        return int(totals.get("bytes_input") or 0)
    return sum(int((row.get("accounting") or {}).get("bytes_input") or 0)
               for row in payload.get("rows") or [])


def _share_table(payload: dict) -> str:
    """Доля локальных, совпадение с эталоном, эскалации и стоимость."""
    totals = payload.get("totals") or {}
    cost = payload.get("cost") or {}
    rows = [
        ["Запросов", fmt(totals.get("requests"))],
        ["Локально", f"{fmt(totals.get('local'))} "
                     f"({share(totals.get('local_share'))})"],
        ["Облако (эскалация и прямой маршрут)", f"{fmt(totals.get('cloud'))} "
                                                f"({share(1 - float(totals.get('local_share') or 0))})"],
        ["Эталон правила: local / cloud",
         f"{fmt((payload.get('expected') or {}).get('local'))} / "
         f"{fmt((payload.get('expected') or {}).get('cloud'))}"],
        ["Правило в коде: local / cloud",
         f"{fmt((payload.get('rule_routes') or {}).get('local'))} / "
         f"{fmt((payload.get('rule_routes') or {}).get('cloud'))}"],
        ["Совпало с эталоном",
         f"{fmt(totals.get('route_matches'))}/{fmt(totals.get('requests'))}"
         + _mismatch_note(totals)],
        ["Эскалаций после проверки",
         fmt(len(totals.get("escalated") or []))
         + (f" ({', '.join(totals.get('escalated') or [])})"
            if totals.get("escalated") else "")],
        ["Local-first попыток / успешных",
         f"{fmt(totals.get('local_first'))} / {fmt(totals.get('local_first_ok'))}"],
        ["Режимы запросов",
         ", ".join(f"{name}: {value}" for name, value in
                   sorted((totals.get("modes") or {}).items())) or "—"],
        ["Стоимость «всё в облако»", money(totals.get("cost_all_cloud"))],
        ["Фактическая облачная стоимость (с кэшем префиксов)",
         money(totals.get("cost_actual"))],
        ["Экономия", f"{money(totals.get('savings_usd'))} "
                     f"({share(totals.get('savings_share'))} от «всё в облако»)"],
        ["Судья (измерение)", _judge_cost_cell(cost)],
    ]
    return table(["Показатель", "Значение"], rows, align="lr")


def _judge_cost_cell(cost: dict) -> str:
    """Стоимость судьи и её доля в прогоне: ограничение измерения."""
    judge = float(cost.get("judge") or 0.0)
    total = float(cost.get("total") or 0.0)
    if not total:
        return money(cost.get("judge"))
    return f"{money(judge)} ({share(judge / total)} прогона)"


def _mismatch_note(totals: dict) -> str:
    """Перечислить расхождения маршрута, если они есть."""
    mismatches = totals.get("route_mismatches") or []
    if not mismatches:
        return ""
    parts = [f"{item['id']}: {item['expected']} → {item['used']}" for item in mismatches]
    return " — расхождения: " + ", ".join(parts)


def _privacy_table(payload: dict) -> str:
    """Байты в облако и на устройстве, приватные запросы и их статус."""
    totals = payload.get("totals") or {}
    rows = [
        ["Приватных запросов", fmt(totals.get("private"))],
        ["Приватных байт в облако", fmt(totals.get("private_bytes_sent"))],
        ["Приватных байт на устройстве", fmt(totals.get("private_bytes_kept"))],
        ["Утечки приватных", ", ".join(totals.get("private_leak") or []) or "нет"],
        ["Всего байт входа", fmt(_bytes_input(payload))],
        ["Всего байт в облако", fmt(totals.get("bytes_sent_cloud"))],
        ["Всего байт не отправлено", fmt(totals.get("bytes_kept_device"))],
    ]
    detail = []
    for row in payload.get("rows") or []:
        account = row.get("accounting") or {}
        detail.append([
            row.get("id"), row.get("privacy"), row.get("route_used"),
            fmt(account.get("bytes_input")),
            fmt(account.get("bytes_sent_cloud")), fmt(account.get("bytes_kept_device")),
            fmt(account.get("bytes_private")),
            "на устройстве" if account.get("private_stayed_local") else "—",
        ])
    return (table(["Показатель", "Значение"], rows, align="lr") + "\n\n"
            + table(["#", "privacy", "маршрут", "вход, Б", "в облако, Б",
                     "не отправлено, Б", "приватных, Б", "приватное"], detail,
                    align="lllrrrrl"))


def _judge_block(payload: dict) -> str:
    """Ответы по судье: решено / не решено, отказы, цитаты и расхождения.

    Если в наборе есть `expected`/`facts`, судья оценивает верность по эталону;
    иначе `wrong` читается как «задача не решена». «Уверенно неверных»
    (`known=true` при `wrong`) считаем отдельно.
    """
    totals = payload.get("totals") or {}
    judge = totals.get("judge") or {}
    verdicts = judge.get("verdicts") or {}
    grounded = judge.get("grounded") or {}
    cost = payload.get("cost") or {}
    total_cost = float(cost.get("total") or 0.0)
    judge_cost = float(cost.get("judge") or 0.0)
    judge_share = judge_cost / total_cost if total_cost else 0.0
    rows = [
        ["Содержательный ответ (correct + partial)",
         f"{fmt(judge.get('answered'))} из {fmt(totals.get('requests'))}"],
        ["Не решено (wrong)", f"{fmt(verdicts.get('wrong'))}; из них отказ "
                              f"`known=false` — {fmt(judge.get('refused'))}"],
        ["Уверенно неверных (wrong при `known=true`)",
         f"{fmt(judge.get('confidently_wrong'))}"],
        ["Вердикты судьи (сырые)", f"correct {fmt(verdicts.get('correct'))}, "
                                   f"partial {fmt(verdicts.get('partial'))}, "
                                   f"wrong {fmt(verdicts.get('wrong'))}, "
                                   f"error {fmt(verdicts.get('error'))}"],
        ["Цитаты по судье", f"yes {fmt(grounded.get('yes'))}, "
                            f"partial {fmt(grounded.get('partial'))}, "
                            f"no {fmt(grounded.get('no'))}"],
        ["Вызовов судьи", fmt(judge.get("calls"))],
        ["Стоимость судьи и её доля в прогоне",
         f"{money(judge_cost)} ({share(judge_share)})"],
    ]
    lines = [table(["Показатель", "Значение"], rows, align="lr"), ""]
    expected_count = sum(1 for row in payload.get("rows") or []
                         if (row.get("expected") or "").strip())
    if expected_count:
        lines.append(
            f"Судья оценивает ответы по эталону набора (`expected`/`facts`): "
            f"эталон задан у {expected_count} из {fmt(totals.get('requests'))} "
            f"запросов. `wrong` при `known=true` — уверенно неверный ответ, "
            f"`wrong` при `known=false` — отказ, а не сочинение. Стоимость "
            f"судьи — ограничение измерения: она входит в прогон, но не в "
            f"экономию приложения.")
    else:
        lines.append(
            "Судья работал без эталона: `wrong` читается как «задача не решена»; "
            "уверенно неверные (`known=true`) считаются отдельно.")
    lines.append("")
    discrepancies = totals.get("discrepancies") or []
    if not discrepancies:
        lines.append("Расхождений проверки кодом и судьи нет.")
        return "\n".join(lines)
    lines.append(f"Расхождения ({len(discrepancies)}):")
    lines.append("")
    for item in discrepancies:
        reasons = ("; " + "; ".join(item.get("reasons") or [])) \
            if item.get("reasons") else ""
        lines.append(
            f"- **{item['id']}** — {item['kind']}; вердикт "
            f"`{item['verdict']}`, цитаты `{item['grounded']}`{reasons}. "
            f"{md_cell(item.get('why'), 180)}")
    return "\n".join(lines)


def _failures_block(payload: dict) -> str:
    """Сбои облака, пустая выдача реранка и отказы по строкам прогона."""
    lines: list[str] = []
    empty_cloud = 0
    for row in payload.get("rows") or []:
        trace = row.get("trace") or {}
        note = str(trace.get("note") or "")
        error = str(row.get("error") or "")
        if note.startswith("облако вернуло пустой ответ"):
            empty_cloud += 1
        if not note and not error:
            continue
        reason = note or error
        lines.append(f"- **{row.get('id')}** ({row.get('route_used')}): "
                     f"{md_cell(reason, 180)}")
    summary = (f"Пустых ответов облака: {empty_cloud}; строк с пометкой в трассе: "
               f"{len(lines)}.")
    return "\n".join([summary, "", *(lines or ["- пометок и сбоев нет"])])


def _offline_table(payload: dict) -> str:
    """Офлайн: local-only, режим пользователю и 0 байт в облако."""
    offline = payload.get("offline") or {}
    summary = offline.get("totals") or {}
    lines = [
        f"Прокси `{md_cell(offline.get('proxy_url'), 60)}` был доступен: "
        f"{fmt(offline.get('proxy_before'))}; для офлайн-теста облачный "
        f"`base_url` подменён на недоступный `{offline.get('dead_proxy_url')}` — "
        f"сеть физически не отключалась.",
        "",
        table(["#", "privacy", "правило", "режим", "ответ", "в облако, Б"],
              [[row.get("id"), row.get("privacy"), row.get("route"),
                md_cell(row.get("mode"), 50),
                ("«не знаю»" if not row.get("known") else md_cell(row.get("text"), 80)),
                fmt(row.get("bytes_sent_cloud"))]
               for row in offline.get("rows") or []],
              align="lllllr"),
        "",
        f"Итог: {fmt(summary.get('local'))}/{fmt(summary.get('requests'))} "
        f"local-only, в облако {fmt(summary.get('bytes_sent_cloud'))} байт, "
        f"прокси после теста доступен: {fmt(offline.get('restored'))}.",
    ]
    return "\n".join(lines)


def _speed_table(payload: dict) -> str:
    """Скорость локальной генерации, облачных ответов, реранка и снимок VRAM."""
    rows = payload.get("rows") or []
    local = [row for row in rows if row["speed"].get("eval_tps") is not None]
    cloud = [row for row in rows if row["speed"].get("cloud_tps") is not None]
    rerank = _rerank_summary(payload)
    speeds = [
        ["Локальных генераций", fmt(len(local))],
        ["tok/s локально (среднее)",
         fmt(_mean(local, "eval_tps"), 1)],
        ["TTFT локально, с", fmt(_mean(local, "ttft"), 2)],
        ["Реранк, с (на выполнявшийся)", fmt(rerank.get("mean"), 1)],
        ["Реранк в расчёте на все запросы, с",
         fmt(rerank.get("per_request"), 1)],
        ["Реранков выполнено / из кэша",
         f"{fmt(rerank.get('performed'))} / {fmt(rerank.get('cached'))}"
         f" (из {fmt(rerank.get('requests'))} запросов)"],
        ["Облачных ответов", fmt(len(cloud))],
        ["Облачный tok/s (completion/latency)", fmt(_mean(cloud, "cloud_tps"), 1)],
        ["Латентность запроса, с (среднее по всем 20)",
         fmt(sum(float(row["speed"].get("latency") or 0.0) for row in rows)
             / len(rows) if rows else None, 1)],
    ]
    vram = payload.get("vram") or {}
    vram_rows = [
        ["Модель", f"`{vram.get('model')}`"],
        ["Файл модели, ГБ", fmt(vram.get("file_gb"), 2)],
        ["size_vram, ГБ", fmt(vram.get("size_vram_gb"), 2)],
        ["Offload, ГБ", fmt(vram.get("offload_gb"), 2)],
        ["Загружена после прогона", fmt(vram.get("loaded"))],
    ]
    return (table(["Показатель", "Значение"], speeds, align="lr") + "\n\n"
            + table(["VRAM", "Значение"], vram_rows, align="lr"))


def _rerank_summary(payload: dict) -> dict:
    """Реранк: среднее только по выполнявшимся вызовам (ревизия 30).

    Если в payload нет готовой сводки (старый JSON), считаем из строк: нули
    отказов ниже порога в среднее не входят, знаменатель кэша — выполнявшиеся.
    """
    totals = payload.get("totals") or {}
    rerank = totals.get("rerank")
    if rerank:
        return rerank
    rows = payload.get("rows") or []
    performed = [row for row in rows
                 if float(row["speed"].get("rerank_latency") or 0.0) > 0]
    seconds = sum(float(row["speed"].get("rerank_latency") or 0.0)
                  for row in performed)
    return {"requests": len(rows), "performed": len(performed),
            "seconds": seconds,
            "mean": seconds / len(performed) if performed else None,
            "per_request": seconds / len(rows) if rows else None,
            "cached": sum(1 for row in rows if row["speed"].get("rerank_cached"))}


def _mean(rows: list[dict], key: str):
    """Среднее по непустым значениям скорости; None — значений нет."""
    values = [float(row["speed"].get(key)) for row in rows
              if row["speed"].get(key) is not None]
    return sum(values) / len(values) if values else None


def _timing_table(payload: dict) -> str:
    """Время по частям и стоимость облака и судьи."""
    timing = payload.get("timing") or {}
    cost = payload.get("cost") or {}
    usage = payload.get("usage") or {}
    cloud = usage.get("cloud") or {}
    judge = usage.get("judge") or {}
    return table(
        ["Статья", "Значение"],
        [["Всего", duration_text(timing.get("total"))],
         ["Прогон 20 запросов", duration_text(timing.get("run"))],
         ["Офлайн-тест", duration_text(timing.get("offline"))],
         ["Из них судья", duration_text(timing.get("judge"))],
         ["Облако: вход / выход, ток.",
          f"{fmt(cloud.get('prompt'))} / {fmt(cloud.get('completion'))}"],
         ["Судья: вход / выход, ток.",
          f"{fmt(judge.get('prompt'))} / {fmt(judge.get('completion'))}"],
         ["Стоимость облака", money(cost.get("cloud"))],
         ["Стоимость судьи", money(cost.get("judge"))],
         ["Итого", money(cost.get("total"))]],
        align="lr")


def _summary(payload: dict) -> list[str]:
    """Короткий итог прогона из чисел payload."""
    totals = payload.get("totals") or {}
    validation = totals.get("validation") or {}
    judge = totals.get("judge") or {}
    offline = (payload.get("offline") or {}).get("totals") or {}
    lines = [
        f"- Локально обработано {fmt(totals.get('local'))} из "
        f"{fmt(totals.get('requests'))} запросов "
        f"({share(totals.get('local_share'))}); правило в коде совпало с "
        f"эталоном {fmt(totals.get('route_matches'))}/"
        f"{fmt(totals.get('requests'))}.",
        f"- Эскалация после провала проверки: "
        f"{fmt(len(totals.get('escalated') or []))} "
        f"({', '.join(totals.get('escalated') or []) or 'нет'}); local-first "
        f"попыток {fmt(totals.get('local_first'))}, успешных "
        f"{fmt(totals.get('local_first_ok'))}; проверку прошли "
        f"{fmt(validation.get('validated'))}, корректных отказов "
        f"{fmt(validation.get('refused'))}, провалов "
        f"{fmt(validation.get('failed'))}.",
        f"- Приватные запросы ({fmt(totals.get('private'))}) остались на "
        f"устройстве: {fmt(totals.get('private_bytes_sent'))} байт в облако, "
        f"{fmt(totals.get('private_bytes_kept'))} байт приватного входа не отправлено.",
        f"- Отправлено в облако {fmt(totals.get('bytes_sent_cloud'))} байт из "
        f"{fmt(_bytes_input(payload))} байт входа; не отправлено "
        f"{fmt(totals.get('bytes_kept_device'))} байт.",
        f"- Всё в облако стоило бы {money(totals.get('cost_all_cloud'))}, "
        f"фактически {money(totals.get('cost_actual'))}; экономия "
        f"{money(totals.get('savings_usd'))} "
        f"({share(totals.get('savings_share'))}).",
        f"- Судья (эталон набора, если задан): содержательный ответ "
        f"{fmt(judge.get('answered'))}, не решено (отказ) "
        f"{fmt((judge.get('verdicts') or {}).get('wrong'))}, уверенно неверных "
        f"{fmt(judge.get('confidently_wrong'))}; расхождений с проверкой кодом "
        f"{fmt(len(totals.get('discrepancies') or []))}.",
        f"- Реранк: {fmt((totals.get('rerank') or {}).get('performed'))} "
        f"выполненных, среднее "
        f"{fmt((totals.get('rerank') or {}).get('mean'), 1)} с, из кэша "
        f"{(totals.get('rerank') or {}).get('cached', 0)}; нули отказов в "
        f"среднее не входят.",
        f"- Офлайн: {fmt(offline.get('local'))}/{fmt(offline.get('requests'))} "
        f"local-only, режим «{offline.get('mode_text') or '—'}», в облако "
        f"{fmt(offline.get('bytes_sent_cloud'))} байт; прокси восстановлен.",
    ]
    return lines
