"""День 20. Оркестрация MCP: сервер «Чайная Девяти Рек» — слухи из чайных и с переправ.

Чайная — второй источник о мире рядом с Павильоном Тысячи Свитков (День 19). Слухи не проверены: Мастер передаёт
их как слухи, а не как факты. Инструмент `search` называется так же, как у Павильона (`search` в archive_server.py):
поэтому оркестратор Дня 20 разводит одинаковые имена по серверам — в модели он виден как `mcp__rumors__search`.

    search — ищет слухи по запросу; пустой результат (status empty) значит, что об этом не говорят.

Сервер говорит по stdio. Его запускает оркестратор (`day20_orchestration.py`), вручную запускать не нужно.
Сбой посреди игры задаётся запуском: --die-after N — сервер отвечает N раз, а на следующем вызове завершается
без ответа (имитация падения процесса).
"""
import argparse
import os
from pathlib import Path
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from archive_server import MAX_HITS, SearchResult, norm, passages, stems

SERVER_NAME = "rumors"
ROOT = Path(__file__).resolve().parent
DEFAULT_RUMORS = ROOT / "rumors"
rumors_dir = DEFAULT_RUMORS  # задаётся при запуске аргументом --rumors
die_after = 0  # сколько вызовов отвечать до падения; 0 — не падать
served = 0  # сколько вызовов уже получено

mcp = FastMCP(SERVER_NAME)


@mcp.tool()
def search(
    query: Annotated[str, Field(description="О чём слухи: место, человек, зверь или предмет, например "
                                            "«Долина Нефритового Лотоса» или «Седая ива».")],
    limit: Annotated[int, Field(ge=1, le=MAX_HITS,
                                description="Сколько слухов вернуть, от 1 до 5. По умолчанию 3.")] = 3,
) -> SearchResult:
    """Ищет слухи, которые говорят в чайных и на переправах. Слухи не проверены: их передают как слухи.
    Пустой результат (status empty) значит, что об этом не говорят."""
    global served
    served += 1
    if die_after and served > die_after:
        os._exit(3)  # процесс исчезает, не отвечая на вызов
    words = stems(query)
    if not words:
        raise ValueError("запрос без значащих слов: укажи место, человека, зверя или предмет")
    pool = passages(rumors_dir, "rumors")
    scored = [(sum(s in norm(hit.title + " " + hit.text) for s in words), hit) for hit in pool]
    ranked = [(score, hit) for score, hit in scored if score]
    ranked.sort(key=lambda pair: -pair[0])
    if not ranked:
        return SearchResult(status="empty", query=query, scope="rumors", total=0, hits=[],
                            reason=f"в Чайной о запросе «{query.strip()}» не говорят")
    return SearchResult(status="ok", query=query, scope="rumors", total=len(ranked),
                        hits=[hit for _, hit in ranked[:limit]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MCP-сервер «Чайная Девяти Рек»: слухи из чайных и с переправ.")
    parser.add_argument("--rumors", type=Path, default=DEFAULT_RUMORS, help="папка слухов (*.md)")
    parser.add_argument("--die-after", type=int, default=0,
                        help="отвечать N вызовов, а на следующем завершиться (имитация сбоя посреди игры)")
    args = parser.parse_args()
    rumors_dir, die_after = args.rumors, args.die_after
    mcp.run()
