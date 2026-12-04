---
title: "Контракты вывода для агентов"
version: "1.0"
updated: "2026-11-26"
audience: ["llm-agent", "engineer"]
format: "Markdown + JSON"
---

# Контракты вывода

> **Зачем.** Чтобы результат агента можно было сохранить, проверить и использовать в другом промпте/движке. Человекочитаемый текст + машиночитаемый блок.

---

## 1. Общие правила

- Каждый объект имеет `id` (латиница, `snake_case`).
- Каждый объект имеет `canon_level` (`A/B/C/D/E`).
- Текстовые поля — краткие, без «воды».
- JSON — валидный, без комментариев.
- Если поле неизвестно — `null`, не выдумывать.
- Все ID уникальны в пределах документа.

---

## 2. Сценарий (Scenario Brief)

### 2.1. Markdown

```markdown
## Бриф
- Название:
- Регион/Пояс:
- Этап:
- Тон:
- Длина:
- Канон:

## Логлайн
Одно предложение.

## Ставка
Что потеряют герои, если не вмешаются.

## Фракции
| Фракция | Интерес | Метод | Слабость |

## Сцены
| # | Сцена | Цель | Конфликт | Выбор | Цена |

## Часы
| Часы | Сегменты | Триггер |

## Финал
1. Победа:
2. Цена:
3. Провал:

## Канон
- [A]:
- [B]:
- [D]:

## Вопросы
1.
```

### 2.2. JSON

```json
{
  "id": "scenario_ash_over_arroyo",
  "title": "Пепел над Арройо",
  "canon_level": "B",
  "region": "Нулевой Пояс",
  "tier": "Закалка 6–10",
  "tone": "grim",
  "length_sessions": 1,
  "logline": "Караван привозит в деревню печать, которая обвиняет семью героя в краже, и до рассвета деревня должна решить, кого выдать.",
  "stakes": "Семья будет изгнана/казнена, если правда не всплывёт.",
  "factions": [
    {"id": "faction_village", "interest": "Выжить", "method": "Страх", "weakness": "Раскол"}
  ],
  "scenes": [
    {"id": "scene_1", "title": "Прибытие", "goal": "Понять, что происходит", "conflict": "Стража", "choice": "Вмешаться/ждать", "cost": "Лицо/время"}
  ],
  "clocks": [
    {"id": "clock_dawn", "name": "До рассвета", "segments": 4, "trigger": "Семью изгоняют"}
  ],
  "endings": [
    {"type": "victory", "text": "Правда раскрыта"},
    {"type": "cost", "text": "Семья спасена, но деревня разрушена"},
    {"type": "failure", "text": "Семья изгнана"}
  ],
  "canon": {"A": ["Пояса", "Стражи"], "B": ["печать"], "D": ["имена"]}
}
```

---

## 3. Сессия (Session Plan)

```json
{
  "id": "session_01",
  "title": "Долг",
  "goal": "Показать цену долга",
  "scenes": [
    {
      "id": "scene_01_01",
      "title": "Рынок",
      "type": "social",
      "goal": "Найти торговца",
      "obstacle": "Стража",
      "stakes": "Деньги/лицо",
      "clock": "clock_caravan",
      "outcomes": ["success", "partial", "failure"]
    }
  ],
  "npcs": ["npc_cardo"],
  "rewards": ["информация", "долг"],
  "consequences": ["Кардо знает"],
  "cliffhanger": "Печать поддельная"
}
```

---

## 4. NPC

```json
{
  "id": "npc_cardo",
  "name": "Кардо",
  "canon_level": "A",
  "role": "Глава деревни",
  "age": 50,
  "appearance": ["борода", "чистый халат"],
  "goal": "Удержать власть",
  "fear": "Потерять лицо",
  "secret": "Связан с торговцем",
  "faction_id": "faction_village",
  "attitude": -4,
  "speech": "Сладко, с угрозой",
  "statblock": {"tier": "Закалка 9", "hp": 16, "attack": "+5", "defense": 14},
  "hooks": ["Долг", "Поддельная печать", "Свидетель"],
  "betrayal": "Продаст героев Стражам"
}
```

---

## 5. Фракция

```json
{
  "id": "faction_heavenly_sword",
  "name": "Орден Небесного Меча",
  "canon_level": "A",
  "type": "орден",
  "goal": "Выжить и сохранить земли",
  "method": "Дисциплина, турниры, союзы",
  "stats": {"power": 6, "wealth": 5, "influence": 6, "cohesion": 4, "secrets": 5, "land": 6, "talent": 6},
  "assets": ["Академия", "Меч основателя", "Комтуры"],
  "liabilities": ["Раскол", "Долг Стражам", "Дизир"],
  "inner_factions": ["Традиционалисты", "Реформаторы", "Молодёжь"],
  "clocks": ["clock_split", "clock_tournament"],
  "hooks": ["Турнир", "Пропавший ученик", "Наследие"]
}
```

---

## 6. Локация

```json
{
  "id": "loc_thousand_floors",
  "name": "Город Тысячи Этажей",
  "canon_level": "A",
  "type": "город Древних",
  "region": "Первый Пояс",
  "sensory": ["пыль", "гул формации", "холод камня"],
  "zones": ["Вход", "Павильон Здоровья", "Этаж-ловушка", "Зал Стражи", "Выход"],
  "dangers": ["ловушки", "дух", "конкуренты"],
  "treasures": ["зелья", "техники", "артефакты"],
  "factions": ["искатели", "Орден", "сектанты"],
  "rule": "Вход/выход контролируются; этажи меняются",
  "hooks": ["Пропавший отряд", "Дух просит свободу", "Ключ"]
}
```

---

## 7. Квест

```json
{
  "id": "quest_key",
  "title": "Ключ",
  "canon_level": "B",
  "status": "active",
  "stakes": "Без Ключа Клинок не перековать",
  "objectives": ["Найти карту", "Пройти Лабиринт", "Взять Ключ"],
  "clocks": ["clock_labyrinth"],
  "rewards": ["Ключ", "союзник"],
  "consequences": ["Потери", "внимание Империи"]
}
```

---

## 8. Энкаунтер

```json
{
  "id": "enc_raukh_flock",
  "title": "Стая Раух",
  "canon_level": "A",
  "goal": "Пройти к лесу",
  "opposition": "Стая Раух (Воин 2–5)",
  "environment": "Утёс, высокая трава",
  "complication": "Вожак (Мастер)",
  "clock": {"name": "Стая собирается", "segments": 4},
  "tactics": ["Атака с воздуха", "Вихрь", "Отступление"],
  "solutions": ["Бой", "Указ Сон", "Обход", "Приманка"],
  "twist": "Стая бежит от более сильного зверя",
  "reward": "Перья/мясо/яд",
  "cost": "Травмы/время"
}
```

---

## 9. Text RPG Turn

```json
{
  "turn": 7,
  "player_input": "Вмешиваюсь, но не бью.",
  "check": {"stat": "presence", "skill": "etiquette", "tn": 15, "result": 18},
  "outcome": "success_with_cost",
  "prose": "…",
  "state_patch": {
    "player.face": 1,
    "player.debts": [{"id": "debt_boy", "to": "npc_boy", "amount": "услуга"}],
    "player.flags.strazhnik_remembers": true
  },
  "choices": [
    {"text": "Расспросить мальчика", "risk": "стража", "cost": "время"},
    {"text": "Уйти", "risk": "потеря лица", "cost": "лицо"}
  ],
  "scene": {"location": "loc_market", "time": "день", "npc": "npc_boy"}
}
```

---

## 10. Симулятор: дизайн-док

```json
{
  "id": "sim_broken_blade",
  "title": "Сломанный Клинок",
  "role": "глава ордена",
  "horizon_turns": 12,
  "resources": ["камни", "ученики", "репутация", "земля", "тайны"],
  "actions": ["набор", "обучение", "строительство", "торговля", "шпионаж", "дипломатия", "война", "исследование"],
  "events": ["кризис", "возможность", "война", "раскол", "дар", "долг"],
  "victory": ["Клинок перекован", "Исток защищён"],
  "defeat": ["Орден уничтожен", "Вассалитет"],
  "formulas": {
    "income": "land*2 + wealth*3 + talent*1 + influence*2",
    "upkeep": "talent*1 + land*1 + power*2 + debts*1"
  }
}
```

---

## 11. Кэнон-факт

```json
{
  "id": "fact_shen_rank",
  "statement": "Шэн — низший ранг Ордена Стражей, а не «смертный».",
  "canon_level": "A",
  "source": "книги 5–12; VERIFICATION.md",
  "related": ["strazhi", "shén", "éрий"],
  "notes": "1 перо на гербе; не полноправный Страж."
}
```

---

## 12. ID-конвенции

| Тип | Префикс | Пример |
|---|---|---|
| Сценарий | `scenario_` | `scenario_ash_over_arroyo` |
| Сессия | `session_` | `session_01` |
| Сцена | `scene_` | `scene_01_01` |
| NPC | `npc_` | `npc_cardo` |
| Фракция | `faction_` | `faction_heavenly_sword` |
| Локация | `loc_` | `loc_thousand_floors` |
| Квест | `quest_` | `quest_key` |
| Энкаунтер | `enc_` | `enc_raukh_flock` |
| Часы | `clock_` | `clock_dawn` |
| Техника | `tech_` | `tech_stone_skin` |
| Предмет | `item_` | `item_knife` |
| Долг | `debt_` | `debt_cardo` |

---

## 13. Валидация

- Все ID уникальны.
- Все ссылки существуют.
- `canon_level` заполнен.
- JSON парсится.
- Нет полей `undefined`.
- Числа в диапазонах.

---

## 14. Что читать дальше

- Схема состояния: `03_game_design/06_state_schema.md`
- Чек-лист: `04_agents/05_quality_checklist.md`
- Примеры: `05_examples/`
