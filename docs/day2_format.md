# День 2: формат ответа

[← Назад в README](../README.md)

`day2_format.py` отправляет один и тот же запрос с разным уровнем контроля
и проверяет, может ли код распарсить ответ.

```powershell
python day2_format.py                        # все 7 вариантов × 3 прогона
python day2_format.py --runs 5 --max-tokens 40
python day2_format.py --variants format,schema --runs 2
python day2_format.py --timeout 120 --temperature 0.7 --model <id>
```

| Параметр | По умолчанию | Что делает |
|---|---|---|
| `--runs` | 3 | прогонов на каждый вариант |
| `--variants` | все | список через запятую из таблицы ниже |
| `--max-tokens` | 60 | лимит для `max_tokens` и `schema_max_tokens` |
| `--timeout` | `LLM_TIMEOUT` из `.env` | таймаут одного запроса, с |
| `--temperature` | как у модели | температура для всех вариантов |
| `--model` | `LLM_MODEL` из `.env` | id модели |

| Вариант | Что меняется в запросе |
|---|---|
| `plain` | только вопрос, без системного промта |
| `format` | формат JSON описан словами в системном промте |
| `max_tokens` | `format` + `max_tokens` (по умолчанию 60) |
| `stop` | `format` + просьба закончить маркером `<END>` + `stop=["<END>"]` |
| `json_mode` | `format` + `response_format={"type": "json_object"}` |
| `schema` | `format` + `response_format` со строгой JSON Schema (`strict: true`) |
| `schema_max_tokens` | строгая схема + `max_tokens` |

Каждый ответ проверяется тремя способами: `json.loads` как есть, JSON после чистки
(срезать ```-обёртку и текст вокруг `{...}`) и соответствие схеме (поля, типы, ровно 3 языка).
Для каждого прогона печатаются токены (сколько из них ушло на скрытое рассуждение),
время и `finish_reason`, а для сломанных ответов — причина: например, «лимит max_tokens
съело рассуждение» или «обрезан по лимиту». В конце — итоговая таблица по вариантам.
В `results/` пишутся сырые ответы вместе с рассуждением (`.json`) и отчёт (`.md`),
где для пустого ответа показан хвост рассуждения.
Если провайдер не поддерживает `response_format` или запрос упал по таймауту,
вариант покажет ошибку API, а не уронит скрипт.

Выводы по прогонам на `deepseek-v4.1-flash` — в [`results/day2_conclusions.md`](../results/day2_conclusions.md).
