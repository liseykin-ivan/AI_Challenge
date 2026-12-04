---
title: "Схема состояния для текстовой РПГ"
version: "1.0"
updated: "2026-11-26"
audience: ["engineer", "llm-agent", "game-designer"]
format: "TypeScript + JSON"
---

# Схема состояния

> **Принцип:** состояние должно быть достаточно малым, чтобы LLM мог его держать, и достаточно полным, чтобы мир реагировал.

---

## 1. TypeScript-интерфейсы

```ts
type ID = string;

interface GameState {
  version: "1.0";
  meta: Meta;
  player: Player;
  world: World;
  entities: Entities;
  clocks: Clock[];
  quests: Quest[];
  memory: Memory;
  log: LogEntry[];
}

interface Meta {
  saveId: ID;
  createdAt: string;   // ISO
  updatedAt: string;   // ISO
  turn: number;
  chapter: string;
  canonMode: "strict" | "compatible" | "inspired";
  tone: "grim" | "heroic" | "ironic" | "tragic";
}

interface Player {
  id: ID;
  name: string;
  age: number;
  origin: string;          // Арройо, Нулевой Пояс...
  realm: Realm;            // Закалка, Воин, Мастер...
  stars: number;           // 0–10
  attributes: Attributes;
  resources: Resources;
  techniques: TechniqueRef[];
  inventory: ItemRef[];
  titles: string[];
  conditions: Condition[];
  debts: Debt[];
  relationships: Record<ID, number>; // -5..+5
  face: number;            // 0..10
  reputation: number;      // -5..+5
  flags: Record<string, boolean | number | string>;
}

type Realm =
  | "Закалка"
  | "Воин Развития Духа"
  | "Мастер Духовной Силы"
  | "Предводитель Воинов"
  | "Властелин Духа"
  | "Повелитель Стихии"
  | "Небесный Воин";

interface Attributes {
  body: number;    // Тело
  spirit: number;  // Дух
  will: number;    // Воля
  insight: number; // Чутьё
  presence: number;// Влияние
}

interface Resources {
  hp: number;
  hpMax: number;
  qi: number;
  qiMax: number;
  spirit: number;
  spiritMax: number;
  money: number;        // серебро
  spiritStones: number; // камни
}

interface TechniqueRef {
  id: ID;
  name: string;
  cost: string;
  effect: string;
  tags: string[];
  cooldown?: number;
}

interface ItemRef {
  id: ID;
  name: string;
  qty: number;
  tags: string[];
  description?: string;
}

interface Condition {
  id: ID;
  name: string;
  effect: string;
  duration: "scene" | "day" | "story" | "permanent";
}

interface Debt {
  id: ID;
  to: ID;
  amount: string;
  description: string;
  due?: string;
}

interface World {
  locationId: ID;
  region: string;
  belt: "Нулевой" | "Первый" | "Второй" | "Третий" | "Четвёртый" | "Пятый" | "Империя" | "Иное";
  time: string;     // "утро", "день", "вечер", "ночь"
  weather: string;
  danger: number;   // 0..10
  factionControl: Record<ID, number>; // 0..10
  rumors: string[];
  events: string[];
}

interface Entities {
  npcs: Record<ID, NPC>;
  factions: Record<ID, Faction>;
  locations: Record<ID, Location>;
}

interface NPC {
  id: ID;
  name: string;
  role: string;
  factionId?: ID;
  attitude: number; // -5..+5
  goals: string[];
  secrets: string[];
  tags: string[];
  statBlock?: string;
}

interface Faction {
  id: ID;
  name: string;
  type: string;
  stats: {
    power: number;      // 1..10
    wealth: number;
    influence: number;
    cohesion: number;
    secrets: number;
    land: number;
    talent: number;
  };
  goals: string[];
  assets: string[];
  liabilities: string[];
  clocks: ID[];
}

interface Location {
  id: ID;
  name: string;
  region: string;
  description: string;
  dangers: string[];
  hooks: string[];
}

interface Clock {
  id: ID;
  name: string;
  segments: number; // 4/6/8/12
  filled: number;
  trigger: string;
  visible: boolean;
}

interface Quest {
  id: ID;
  title: string;
  status: "active" | "done" | "failed" | "abandoned";
  stakes: string;
  objectives: string[];
  clocks: ID[];
  rewards: string[];
  consequences: string[];
}

interface Memory {
  summary: string;          // сжатие последних 10–20 ходов
  facts: string[];          // "не противоречить"
  openThreads: string[];    // крючки
  recentTurns: LogEntry[];  // последние 6–10
}

interface LogEntry {
  turn: number;
  playerInput: string;
  outcome: "success" | "partial" | "failure" | "crit";
  statePatch: Record<string, unknown>;
  summary: string;
}
```

---

## 2. Пример состояния

```json
{
  "version": "1.0",
  "meta": {
    "saveId": "save_001",
    "createdAt": "2026-11-26T10:00:00Z",
    "updatedAt": "2026-11-26T10:12:00Z",
    "turn": 7,
    "chapter": "Нулевой Пояс",
    "canonMode": "compatible",
    "tone": "grim"
  },
  "player": {
    "id": "pc_legrad_like",
    "name": "Кайр",
    "age": 15,
    "origin": "Деревня на краю Белой пустоши",
    "realm": "Закалка",
    "stars": 8,
    "attributes": { "body": 3, "spirit": 2, "will": 3, "insight": 2, "presence": 1 },
    "resources": { "hp": 14, "hpMax": 16, "qi": 8, "qiMax": 9, "spirit": 8, "spiritMax": 11, "money": 3, "spiritStones": 0 },
    "techniques": [
      { "id": "tech_stone_skin", "name": "Кожа камня", "cost": "2 ци", "effect": "+2 защиты на сцену", "tags": ["защита"] }
    ],
    "inventory": [
      { "id": "item_knife", "name": "Нож", "qty": 1, "tags": ["оружие"] },
      { "id": "item_water", "name": "Фляга воды", "qty": 1, "tags": ["припас"] }
    ],
    "titles": [],
    "conditions": [],
    "debts": [
      { "id": "debt_cardo", "to": "npc_cardo", "amount": "2 серебра", "description": "Плата за кров" }
    ],
    "relationships": { "npc_eri": 4, "npc_leila": 5, "npc_cardo": -4 },
    "face": 2,
    "reputation": 0,
    "flags": { "father_dead": true, "knows_fake_potion": true }
  },
  "world": {
    "locationId": "loc_village",
    "region": "Нулевой Пояс",
    "belt": "Нулевой",
    "time": "вечер",
    "weather": "сухой ветер",
    "danger": 4,
    "factionControl": { "faction_cardo": 6 },
    "rumors": ["Караван задерживается", "В пустоши видели зверя"],
    "events": []
  },
  "entities": {
    "npcs": {
      "npc_cardo": {
        "id": "npc_cardo",
        "name": "Кардо",
        "role": "Глава деревни",
        "factionId": "faction_cardo",
        "attitude": -4,
        "goals": ["Удержать власть", "Разбогатеть"],
        "secrets": ["Связан с торговцем"],
        "tags": ["тиран", "трус"]
      }
    },
    "factions": {
      "faction_cardo": {
        "id": "faction_cardo",
        "name": "Люди Кардо",
        "type": "деревенская верхушка",
        "stats": { "power": 3, "wealth": 3, "influence": 2, "cohesion": 3, "secrets": 2, "land": 2, "talent": 1 },
        "goals": ["Удержать деревню"],
        "assets": ["Стража", "Дом"],
        "liabilities": ["Ненависть жителей"],
        "clocks": ["clock_caravan"]
      }
    },
    "locations": {
      "loc_village": {
        "id": "loc_village",
        "name": "Деревня",
        "region": "Нулевой Пояс",
        "description": "Хижины из глины, колодец, площадь.",
        "dangers": ["Голод", "Стража"],
        "hooks": ["Пропавший караван", "Слух о звере"]
      }
    }
  },
  "clocks": [
    { "id": "clock_caravan", "name": "Караван уходит", "segments": 4, "filled": 1, "trigger": "Караван покидает деревню", "visible": true }
  ],
  "quests": [
    {
      "id": "quest_father",
      "title": "Смерть отца",
      "status": "active",
      "stakes": "Правда о поддельном зелье",
      "objectives": ["Найти торговца", "Допросить свидетеля"],
      "clocks": ["clock_caravan"],
      "rewards": ["Правда", "Долг Кардо"],
      "consequences": ["Кардо станет врагом"]
    }
  ],
  "memory": {
    "summary": "Кайр — сын погибшего Воина, живёт в деревне Нулевого Пояса. Он узнал, что отец умер из-за поддельного зелья, и подозревает Кардо.",
    "facts": ["Кардо — глава деревни", "Отец Кайра был Воином 10 звёзд", "Караван уходит через 3 дня"],
    "openThreads": ["Найти торговца", "Проверить печать зелья"],
    "recentTurns": []
  },
  "log": []
}
```

---

## 3. Patch-формат

Вместо полного состояния LLM возвращает **патч**:

```json
{
  "state_patch": {
    "player.hp": -3,
    "player.qi": -2,
    "player.face": 1,
    "player.flags.met_klatir": true,
    "clocks.clock_caravan.filled": 2,
    "entities.npcs.npc_cardo.attitude": -5
  }
}
```

**Правила:**
- Только изменённые поля.
- Числа — дельты, если указано `delta: true`; иначе абсолютные.
- Массивы — добавление/удаление по id.
- Нельзя менять `meta.turn` вручную; движок увеличивает.

---

## 4. Валидация

### 4.1. Обязательные поля

- `version`, `meta`, `player`, `world`, `entities`, `clocks`, `quests`, `memory`.

### 4.2. Инварианты

- `hp` 0…`hpMax`; `qi` 0…`qiMax`; `spirit` 0…`spiritMax`.
- `stars` 0…10.
- `face` 0…10.
- `reputation` −5…+5.
- `attitude` −5…+5.
- `clocks.filled` ≤ `segments`.
- `quests.status` ∈ enum.
- `meta.canonMode` ∈ enum.

### 4.3. Ошибки

- Неизвестный ID → создать/пометить.
- Отрицательный ресурс → 0 + условие «истощение».
- Превышение max → max + условие «перегрузка».

---

## 5. Память

### 5.1. Сжатие

Каждые 10 ходов:
- 3–5 предложений summary;
- 5–10 facts;
- 3–5 open threads;
- последние 6 ходов в `recentTurns`.

### 5.2. Facts

Только то, что **нельзя противоречить**:
- имена/титулы;
- локации;
- обещания;
- смерти;
- долги.

### 5.3. Open threads

Крючки, которые должны вернуться:
- «Кардо знает о печати»;
- «Караван уходит»;
- «Страж ищет героя».

---

## 6. Сохранения

- JSON-файл на слот.
- Версия схемы.
- Миграции: `migrations/1.0_to_1.1.ts`.
- Резервные копии.
- Экспорт в Markdown (журнал).

---

## 7. Что читать дальше

- Текстовая РПГ: `03_game_design/05_text_rpg_and_sim_design.md`
- Пример арки: `05_examples/02_text_rpg_arc.md`
- Промпты: `04_agents/02_prompt_templates.md`
- JSON-схема: `06_data/state.schema.json`
