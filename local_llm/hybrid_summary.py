"""Консольная сводка и сверка отчёта Дня 30.

Модуль не печатает и не вызывает модель: получает payload прогона
(`local_llm/hybrid_run.py`), отдаёт короткую сводку для консоли и список
расхождений для `--only report`. Markdown и выводы собирает
`local_llm/hybrid_report.py`.
"""
from __future__ import annotations

from .report import fmt

TOLERANCE_USD = 1e-9


def duration_text(seconds) -> str:
    """Секунды в «X мин Y с»; None — прочерк."""
    if seconds is None:
        return "—"
    total = int(round(float(seconds)))
    if total < 60:
        return f"{total} с"
    return f"{total // 60} мин {total % 60} с"


def money(value) -> str:
    """Стоимость в долларах; None — прочерк."""
    return "—" if value is None else f"${value:.6f}"


def share(value) -> str:
    """Доля в процентах с запятой."""
    return "—" if value is None else f"{float(value) * 100:.0f}%".replace(".", ",")


def _bytes_input(payload: dict) -> int:
    """Байты входа: из totals, а для старых JSON — суммой по строкам."""
    totals = payload.get("totals") or {}
    if totals.get("bytes_input") is not None:
        return int(totals.get("bytes_input") or 0)
    return sum(int((row.get("accounting") or {}).get("bytes_input") or 0)
               for row in payload.get("rows") or [])


def summary_lines(payload: dict) -> list[str]:
    """Короткая консольная сводка прогона (до ~20 строк)."""
    totals = payload.get("totals") or {}
    offline = payload.get("offline") or {}
    offline_totals = offline.get("totals") or {}
    judge = totals.get("judge") or {}
    validation = totals.get("validation") or {}
    timing = payload.get("timing") or {}
    lines = [
        f"  маршруты: локально {fmt(totals.get('local'))}/{fmt(totals.get('requests'))} "
        f"({share(totals.get('local_share'))}), облако {fmt(totals.get('cloud'))}; "
        f"правило совпало с эталоном {fmt(totals.get('route_matches'))}/"
        f"{fmt(totals.get('requests'))}",
        f"  эскалации по проверке: {len(totals.get('escalated') or [])} "
        f"({', '.join(totals.get('escalated') or []) or 'нет'}); local-first "
        f"{fmt(totals.get('local_first_ok'))}/{fmt(totals.get('local_first'))}",
        f"  приватность: {fmt(totals.get('private'))} private, в облако "
        f"{fmt(totals.get('private_bytes_sent'))} Б; приватного входа не "
        f"отправлено {fmt(totals.get('private_bytes_kept'))} Б",
        f"  байты: вход {fmt(_bytes_input(payload))} Б, в облако "
        f"{fmt(totals.get('bytes_sent_cloud'))} Б, не отправлено "
        f"{fmt(totals.get('bytes_kept_device'))} Б",
        f"  стоимость: всё в облако {money(totals.get('cost_all_cloud'))}, "
        f"фактически {money(totals.get('cost_actual'))}, экономия "
        f"{money(totals.get('savings_usd'))} ({share(totals.get('savings_share'))})",
        f"  проверка локальных: прошли {fmt(validation.get('validated'))}, "
        f"корректных отказов {fmt(validation.get('refused'))}, провалов "
        f"{fmt(validation.get('failed'))} "
        f"({', '.join(validation.get('failed_ids') or []) or 'нет'})",
        f"  судья (эталон набора, если задан): содержательный ответ "
        f"{fmt(judge.get('answered'))}, не решено (отказ) "
        f"{fmt((judge.get('verdicts') or {}).get('wrong'))}, уверенно неверных "
        f"{fmt(judge.get('confidently_wrong'))}; расхождений кода и судьи "
        f"{fmt(len(totals.get('discrepancies') or []))}"
        + (f" ({', '.join(item['id'] for item in totals.get('discrepancies') or [])})"
           if totals.get("discrepancies") else ""),
        f"  офлайн: {fmt(offline_totals.get('local'))}/"
        f"{fmt(offline_totals.get('requests'))} local-only, "
        f"{fmt(offline_totals.get('bytes_sent_cloud'))} Б в облако, режим "
        f"«{offline_totals.get('mode_text') or '—'}», прокси восстановлен: "
        f"{fmt(offline.get('restored'))}",
        f"  VRAM: {fmt((payload.get('vram') or {}).get('size_vram_gb'), 2)} ГБ, "
        f"offload {fmt((payload.get('vram') or {}).get('offload_gb'), 2)} ГБ",
        f"  реранк: {fmt((totals.get('rerank') or {}).get('performed'))} "
        f"выполненных, "
        + (f"среднее {fmt((totals.get('rerank') or {}).get('mean'), 1)} с, "
           if (totals.get("rerank") or {}).get("mean") is not None else "живых нет, ")
        + f"из кэша {(totals.get('rerank') or {}).get('cached', 0)}",
        f"  время: {duration_text(timing.get('total'))} (прогон "
        f"{duration_text(timing.get('run'))}, офлайн {duration_text(timing.get('offline'))}); "
        f"облако и судья — {money((payload.get('cost') or {}).get('total'))}",
    ]
    return lines


def validate(payload: dict) -> list[str]:
    """Проверить, что 20 запросов покрыты и все сводки сходятся с JSON."""
    problems: list[str] = []
    rows = payload.get("rows") or []
    expected = int(payload.get("requests") or 0)
    if expected != 20:
        problems.append(f"запросов в payload {expected}, ожидалось 20")
    if len(rows) != expected:
        problems.append(f"строк {len(rows)}, ожидалось {expected}")
    ids = [row.get("id") for row in rows]
    if len(set(ids)) != len(ids):
        problems.append("идентификаторы запросов повторяются")
    totals = payload.get("totals") or {}
    local = sum(1 for row in rows if row.get("route_used") == "local")
    cloud = sum(1 for row in rows if row.get("route_used") == "cloud")
    if local != int(totals.get("local") or 0) or cloud != int(totals.get("cloud") or 0):
        problems.append(f"маршруты: локально {local} != {totals.get('local')}, "
                        f"облако {cloud} != {totals.get('cloud')}")
    if local + cloud != len(rows):
        problems.append("каждый запрос должен иметь ровно один фактический маршрут")
    sent = sum(int((row.get("accounting") or {}).get("bytes_sent_cloud") or 0)
               for row in rows)
    kept = sum(int((row.get("accounting") or {}).get("bytes_kept_device") or 0)
               for row in rows)
    if sent != int(totals.get("bytes_sent_cloud") or 0):
        problems.append(f"байты в облако: {totals.get('bytes_sent_cloud')} != {sent}")
    if kept != int(totals.get("bytes_kept_device") or 0):
        problems.append(f"байты на устройстве: {totals.get('bytes_kept_device')} != {kept}")
    all_cloud = sum(float(((row.get("accounting") or {}).get("cost_all_cloud") or {})
                          .get("usd") or 0.0) for row in rows)
    actual = sum(float(((row.get("accounting") or {}).get("cost_actual") or {})
                       .get("usd") or 0.0) for row in rows)
    savings = sum(float((row.get("accounting") or {}).get("savings_usd") or 0.0)
                  for row in rows)
    for name, recomputed in (("cost_all_cloud", all_cloud), ("cost_actual", actual),
                             ("savings_usd", savings)):
        if abs(recomputed - float(totals.get(name) or 0.0)) > TOLERANCE_USD:
            problems.append(f"{name}: {totals.get(name)} != {recomputed:.9f}")
    if abs(float(totals.get("cost_all_cloud") or 0.0)
           - float(totals.get("cost_actual") or 0.0)
           - float(totals.get("savings_usd") or 0.0)) > TOLERANCE_USD:
        problems.append("экономия не равна «всё в облако» минус факт")
    if int(totals.get("private_bytes_sent") or 0) != 0:
        problems.append("приватные запросы отправили байты в облако")
    leak = [row.get("id") for row in rows
            if row.get("privacy") == "private"
            and int((row.get("accounting") or {}).get("bytes_sent_cloud") or 0) > 0]
    if leak:
        problems.append("утечка приватных: " + ", ".join(leak))
    if any((row.get("accounting") or {}).get("privacy_violation") for row in rows):
        problems.append("учёт отметил нарушение приватности")
    matches = sum(1 for row in rows
                  if row.get("route") == row.get("expected_route"))
    if matches != int(totals.get("route_matches") or 0):
        problems.append(f"совпадений маршрута {totals.get('route_matches')} != {matches}")
    escalated = [row.get("id") for row in rows if row.get("escalated")]
    if escalated != list(totals.get("escalated") or []):
        problems.append("список эскалаций не сходится")
    validation = totals.get("validation") or {}
    checked = sum(1 for row in rows if row.get("validation") is not None)
    if checked != int(validation.get("checked") or 0):
        problems.append(f"проверкой покрыто {checked}, сводка считает "
                        f"{validation.get('checked')}")
    judged = sum(1 for row in rows if (row.get("judge") or {}).get("verdict"))
    if judged != len(rows):
        problems.append(f"судья оценил {judged} ответов из {len(rows)}")
    verdicts = (totals.get("judge") or {}).get("verdicts") or {}
    if sum(int(value or 0) for value in verdicts.values()) != len(rows):
        problems.append("сумма вердиктов судьи не равна числу запросов")
    computed = _discrepancies(rows)
    if computed != list(totals.get("discrepancies") or []):
        problems.append("расхождения кода и судьи не сходятся")
    rerank = totals.get("rerank") or {}
    performed = [row for row in rows
                 if float((row.get("speed") or {}).get("rerank_latency") or 0.0) > 0]
    if int(rerank.get("performed") or 0) != len(performed):
        problems.append(f"реранков выполнено {len(performed)}, сводка считает "
                        f"{rerank.get('performed')}")
    mean = (sum(float((row.get("speed") or {}).get("rerank_latency") or 0.0)
                for row in performed) / len(performed)) if performed else None
    if mean is not None and rerank.get("mean") is not None \
            and abs(mean - float(rerank["mean"])) > 0.01:
        problems.append(f"среднее реранка {rerank.get('mean')} != {mean:.3f}")
    offline = payload.get("offline") or {}
    offline_rows = offline.get("rows") or []
    offline_summary = offline.get("totals") or {}
    if len(offline_rows) not in (3, 4):
        problems.append(f"офлайн-строк {len(offline_rows)}, ожидалось 3–4")
    if not offline_summary.get("all_local"):
        problems.append("офлайн: не все запросы остались локальными")
    if int(offline_summary.get("bytes_sent_cloud") or 0) != 0:
        problems.append("офлайн: в облако ушли байты")
    if not offline_summary.get("offline_mode"):
        problems.append("офлайн: режим не показан пользователю")
    if not offline.get("restored"):
        problems.append("прокси не восстановлен после офлайн-теста")
    if int(offline_summary.get("requests") or 0) != len(offline_rows):
        problems.append("офлайн-сводка не сходится по числу запросов")
    return problems


def _discrepancies(rows: list[dict]) -> list[dict]:
    """Пересчёт расхождений кода и судьи прямо из строк отчёта."""
    found: list[dict] = []
    for row in rows:
        code_ok = row.get("code_ok")
        if code_ok is None or row.get("request_mode") == "plain":
            continue
        result = row.get("judge") or {}
        grounded = result.get("grounded") or "no"
        if code_ok and grounded != "yes":
            kind = "код ок, судья не подтвердил цитатами"
        elif not code_ok and grounded == "yes":
            kind = "код отказал, судья подтвердил"
        else:
            continue
        found.append({"id": row.get("id"), "kind": kind, "code_ok": code_ok,
                      "verdict": result.get("verdict") or "error",
                      "grounded": grounded, "why": result.get("why") or "",
                      "refusal": bool((row.get("validation") or {}).get("refusal")),
                      "reasons": list((row.get("validation") or {}).get("reasons") or [])})
    return found
