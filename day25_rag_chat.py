"""День 25 — мини-чат с RAG и памятью задачи: история, восстановление вопроса.

Чат в консоли (роль `pavilion` — Бай Шу, `master` — Мастер игры):
    .\\.venv\\Scripts\\python.exe day25_rag_chat.py --role pavilion --session caravan

Проверки без модели и калибровка порога:
    .\\.venv\\Scripts\\python.exe day25_rag_chat.py --demo --only memory
    .\\.venv\\Scripts\\python.exe day25_rag_chat.py --demo --only tau

Полный прогон окна 25.2 по двум сценариям с отчётом в `results/`:
    .\\.venv\\Scripts\\python.exe day25_rag_chat.py --demo

Скрипт тонкий: агент и помощники живут в `rag/day25_agent.py` и `rag/chat.py`,
проверки — в `rag/day25_check.py`, прогон диалогов и отчёт — в
`rag/day25_demo.py` и `rag/day25_report.py`. Агент на каждой реплике одним вспомогательным
вызовом восстанавливает полный вопрос из истории (`rag.rewrite.restore_question`)
и достаёт факты задачи, затем ищет итоговой конфигурацией §10. Гейт ветки
`knowledge` — LLM-реранкер: он запускается на каждой реплике, ответ строится
при оценках ≥ 2, пустой результат — отказ «не знаю» (окно 25.3); косинус top-1
и τ роли (0,55 / 0,59) остаются для диагностики и Дня 24. Ветка `memory`
отвечает из фактов и истории без гейта, источник — «память задачи».

Сессия — `memory/day25/<сессия>/`: `history.json`, а также `facts.json` и
`conflicts.jsonl` — файлы `FactStore` Дня 15. Команды: `/sources`, `/facts`,
`/goal`, `/done`, `/new`, `/exit`. `/sources` дедуплицирует источники по файлу,
сохраняя `chunk_id`: один файл с двумя фрагментами — не дубль (ревизия 24).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag.chat import (
    COMMANDS,
    DEFAULT_SESSION,
    ROLE_COLLECTIONS,
    format_answer,
)
from rag.day25_agent import PavilionAgent

ROOT = Path(__file__).resolve().parent


def run_chat(args: argparse.Namespace) -> int:
    """Чат в консоли: реплики, ответы с источниками и команды."""
    agent = PavilionAgent(
        ROOT,
        role=args.role,
        session=args.session,
        tau=args.tau,
    )
    print("День 25 · мини-чат с RAG и памятью задачи")
    print(f"  роль: {agent.role}; сессия: {agent.session}; τ = {agent.tau:.2f}; "
          f"коллекции: {sorted(agent.collections) if agent.collections else 'все'}")
    print(f"  папка сессии: {agent.session_dir.relative_to(ROOT)}")
    print("  команды: " + ", ".join(COMMANDS))
    print()
    while True:
        try:
            line = input("вы> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        line = line.strip()
        if not line:
            continue
        if line.startswith("/"):
            result = agent.handle_command(line)
            print(result.text)
            print()
            if result.exit:
                break
            continue
        try:
            answer = agent.turn(line)
        except Exception as exc:  # сеть и разбор не должны закрывать чат
            print(f"Ошибка: {exc}")
            print()
            continue
        print(format_answer(answer))
        print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Аргументы запуска: роль, сессия, порог и проверки без модели."""
    parser = argparse.ArgumentParser(
        description="День 25: мини-чат с RAG и памятью задачи.")
    parser.add_argument("--role", choices=sorted(ROLE_COLLECTIONS),
                        default="pavilion", help="роль §2.3")
    parser.add_argument("--session", default=DEFAULT_SESSION,
                        help="папка сессии в memory/day25/")
    parser.add_argument("--tau", type=float, default=None,
                        help="порог косинуса top-1; по умолчанию — по роли")
    parser.add_argument("--demo", action="store_true", help="проверка или прогон")
    parser.add_argument("--only", choices=("memory", "tau"),
                        help="проверка без модели или калибровка порога")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Разбор аргументов и запуск проверки или чата."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.demo:
        from rag.day25_check import report_memory, report_tau

        if args.only == "memory":
            return report_memory(log=print)
        if args.only == "tau":
            return report_tau(log=print)
        from rag.day25_demo import run_demo

        return run_demo(log=print)
    return run_chat(args)


if __name__ == "__main__":
    from run_timer import run_timed
    sys.exit(run_timed(main))
