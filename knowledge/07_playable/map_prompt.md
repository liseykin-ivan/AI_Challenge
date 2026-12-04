---
title: "Промпт для карты «Путь Звёзд»"
version: "1.0"
updated: "2026-11-26"
audience: ["image-agent", "human"]
---

# Промпт для карты

> **Важно:** генерируйте **оригинальную** сянься-долину, а не копию Root. Не просите логотипы, фракции и персонажей Root. Для домашней игры это допустимо, для публикации — нет.

---

## 1. Основной промпт (копировать целиком)

```text
Top-down hand-painted xianxia fantasy valley map for a children's cooperative board game.
Exactly 12 round clearings connected by winding stone footpaths, arranged in a balanced organic layout.
A large ancient heart-shaped Heaven Tree in the central clearing, with soft golden light.
Three glowing golden star sparks in three corner clearings: top-left, top-right, bottom-left.
A small friendly gray fog spirit with sleepy eyes at the bottom-right edge (the Fog start).
Clearings numbered 1–12 in small circular badges.
Bamboo, pines, mossy stones, small stone lanterns, gentle mist, distant mountains.
Soft jade green, warm cream, honey gold, muted teal palette.
Gentle watercolor texture, clean bold outlines, high contrast, print-friendly.
A3 landscape, 300 dpi, 3–5 mm bleed, safe margins, no crop marks.
Legend at the bottom with simple icons: star = spark, gray drop = withering, heart = tree, dotted line = path.
No text except numbers 1–12 and the legend labels.
No logos, no branding, no Root characters, no factions, no buildings, no scary monsters, no horror, no clutter.
```

---

## 2. Negative prompt

```text
text, letters, words, logos, watermarks, Root logo, Root factions, Marquise, Eyrie, Woodland Alliance, Vagabond,
photorealistic, 3D render, dark horror, scary monster, blood, weapons, clutter, tiny unreadable details,
perspective view, isometric view, modern buildings, city, modern objects, pseudo-Chinese characters
```

---

## 3. Параметры

| Параметр | Значение |
|---|---|
| Формат | A3 landscape (3:2 или 16:9) |
| Разрешение | 300 dpi (3508×2480 для A3) |
| Стиль | watercolor + clean line art, children's book map, xianxia |
| Цвета | jade green, cream, honey gold, muted teal |
| Вариации | 3–4 варианта, выбрать самый читаемый |
| Печать | A3/A2, матовая бумага 200–300 г/м² |

---

## 4. Варианты промпта

### 4.1. Без номеров (для малышей)

Замените строку:

```text
Clearings numbered 1–12 in small circular badges.
```

на:

```text
No numbers. Use small paw prints for ordinary clearings, golden stars for sparks, a heart-tree for the center, and a sleepy fog creature for the Fog.
```

### 4.2. С русскими подписями

Добавьте:

```text
Legend labels in Russian: «Искра», «Увядание», «Древо», «Тропа», «Туман».
```

### 4.3. Большая карта A2

```text
A2 landscape, 300 dpi, 5 mm bleed, extra-large clearings and paths, thick readable lines for children.
```

### 4.4. Более «сказочная» долина

```text
Add gentle xianxia details: bamboo groves, small stone lanterns, floating fireflies, soft mist between pines, distant jade mountains.
Keep the map readable; decorations must not cover clearings, paths, numbers, or icons.
```

---

## 5. Что проверить на результате

- [ ] Ровно **12 полян**.
- [ ] Все поляны соединены тропами; нет изолированных.
- [ ] Есть **центральная** поляна с большим деревом.
- [ ] Есть **три** поляны со звездой в разных концах.
- [ ] Есть **старт Тумана** в дальнем углу.
- [ ] Номера читаются (если нужны).
- [ ] Нет лишнего текста/логотипов.
- [ ] Нет страшных монстров.
- [ ] Печать не съедает края (3–5 мм поля).
- [ ] Легенда не налезает на поляны.

---

## 6. Если генератор ошибся

| Проблема | Что добавить |
|---|---|
| 11 или 13 полян | `exactly 12 clearings, no extra clearings` |
| Поляны не соединены | `all clearings connected by paths, no isolated clearings` |
| Нет центрального дерева | `one large heart-shaped tree in the exact center` |
| Нет трёх Искр | `exactly three golden star symbols in three different corners` |
| Слишком страшно | `friendly, cozy, children's book, not scary` |
| Много текста | `no text except numbers and short legend labels` |
| Мелкие детали | `large simple shapes, thick outlines, high contrast` |

---

## 7. Печать

- A3, альбомная, 100%.
- A2 — 141%.
- Без полей.
- Матовая бумага 200–300 г/м².
- Цветная печать.
- Если в центре печати просят PDF — откройте `map_path_of_stars.html` и сохраните в PDF.

---

## 8. Что дальше

- `02_map_and_print.md` — использование карты Root и печать.
- `01_rules.md` — правила.
- `cards_and_tokens.html` — карточки и фишки.
