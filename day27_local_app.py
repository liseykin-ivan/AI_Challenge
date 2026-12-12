"""День 27, окно 1 — CLI-приложение поверх локальной модели.

Ядро — `local_llm/app.py`: `LocalApp` с очередью, стримингом, отменой и отказами.
Этот скрипт — тонкий фронтенд: печатает события в консоль, показывает загрузку
модели и принимает команды.

    .\\.venv\\Scripts\\python.exe day27_local_app.py --demo --only lifecycle
    .\\.venv\\Scripts\\python.exe day27_local_app.py --demo --run
    .\\.venv\\Scripts\\python.exe day27_local_app.py --demo --only report
    .\\.venv\\Scripts\\python.exe day27_local_app.py --demo --only smoke
    .\\.venv\\Scripts\\python.exe day27_local_app.py --demo --only server
    .\\.venv\\Scripts\\python.exe day27_local_app.py --demo

`--only lifecycle` — без модели: все сценарии `local_eval/lifecycle.json` на
фейковом движке (медленная загрузка, стриминг, второй запрос, отмена, отказы).
`--demo --run` — неинтерактивный прогон: реальные сценарии на модели и инжекция
отказов, отчёт `results/day27_<время>.md` и `.json`. `--only report` — пересборка
отчёта из JSON без модели. `--only smoke` и `--only server` — живые проверки:
короткий потоковый ответ и остановка генерации на сервере после отмены (`/api/ps`).
Проверки печатают в консоль и файлов в `results/` не пишут. `--demo` без флагов —
интерактивный CLI.
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from config import Settings, load_settings
from llm_client import LLMError
from local_llm import lifecycle, models, report
from local_llm.app import Handle, LocalApp, LocalAppError
from local_llm.runtime import OllamaClient

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
LIFECYCLE_FILE = ROOT / "local_eval" / "lifecycle.json"
EVENTS = lifecycle.EVENTS
REQUIRED_KINDS = ("slow_load", "stream", "concurrent", "cancel",
                  "missing_model", "oom", "broken_stream", "no_done")
SMOKE_PROMPT = "Одним абзацем объясни, зачем нужна очередь запросов у локальной модели."
SERVER_PROMPT = ("Подробно, на 400 слов, расскажи об устройстве локальных языковых моделей "
                 "и о том, как видеопамять влияет на скорость генерации.")
PS_WAIT_S = 15.0
_TOKEN_HANDLES: set = set()  # запросы, у которых уже стёрли строку индикатора


# --- проверка набора ---------------------------------------------------------

def load_lifecycle() -> list[dict]:
    """Прочитать и проверить `local_eval/lifecycle.json`; ошибки — понятным текстом."""
    if not LIFECYCLE_FILE.exists():
        raise SystemExit(f"нет файла {LIFECYCLE_FILE.relative_to(ROOT)} — его пишет субагент (§6.2).")
    data = json.loads(LIFECYCLE_FILE.read_text(encoding="utf-8"))
    entries = data.get("entries") or []
    problems: list[str] = []
    if data.get("day") != 27:
        problems.append(f"day={data.get('day')}, ожидалось 27")
    kinds = [entry.get("kind") for entry in entries]
    for kind in REQUIRED_KINDS:
        if kind not in kinds:
            problems.append(f"нет сценария kind={kind}")
    if len(entries) != len(REQUIRED_KINDS):
        problems.append(f"записей {len(entries)}, ожидалось {len(REQUIRED_KINDS)}")
    for entry in entries:
        ident = entry.get("id") or "?"
        if not (entry.get("title") or "").strip() or not (entry.get("description") or "").strip():
            problems.append(f"{ident}: пустой title или description")
        prompt = (entry.get("prompt") or "").strip()
        if len(prompt) < 40:
            problems.append(f"{ident}: prompt короче 40 знаков")
        if not any("а" <= char.lower() <= "я" or char.lower() == "ё" for char in prompt):
            problems.append(f"{ident}: prompt не похож на русский")
        if entry.get("kind") == "concurrent" and len((entry.get("second_prompt") or "").strip()) < 20:
            problems.append(f"{ident}: нет second_prompt")
        unknown = [name for name in entry.get("expect") or [] if name not in EVENTS]
        if unknown:
            problems.append(f"{ident}: неизвестные события {unknown}")
        if not isinstance(entry.get("params"), dict):
            problems.append(f"{ident}: params должен быть словарём")
    if problems:
        raise SystemExit("Набор lifecycle.json не прошёл проверку:\n  - " + "\n  - ".join(problems))
    return entries


# --- сценарии без модели -----------------------------------------------------

def run_lifecycle() -> int:
    """Все сценарии набора на фейковом движке; без модели и без файлов в results/."""
    entries = load_lifecycle()
    base = models.base()
    print("День 27: жизненный цикл приложения (фейковый движок, без модели)")
    print(f"Набор: {LIFECYCLE_FILE.relative_to(ROOT)}, сценариев {len(entries)}\n")
    passed = 0
    for number, entry in enumerate(entries, start=1):
        client = lifecycle.FakeClient(entry)
        spec = lifecycle.spec_for(entry, base)
        result = lifecycle.run_scenario(entry, client, spec, num_ctx=4096,
                                        source="injection")
        passed += int(result["ok"])
        mark = "ок  " if result["ok"] else "ОШИБКА"
        print(f"[{number}/{len(entries)}] {mark} {entry.get('kind'):15s} {entry.get('title')}")
        print(f"        события: {result['events']}")
        for problem in result["problems"]:
            print(f"        - {problem}")
    print(f"\nИтог: {passed}/{len(entries)} сценариев прошли.")
    return 0 if passed == len(entries) else 1


# --- прогон с отчётом --------------------------------------------------------

def _print_result(number: int, total: int, result: dict) -> None:
    """Строка прогресса прогона: сценарий, источник, поведение и метрики."""
    source = "реальная " if result["source"] == "real" else "инжекция"
    mark = "ок  " if result["ok"] else "ОШИБКА"
    print(f"[{number}/{total}] {mark} {source} {result['kind']:15s} "
          f"{result['title']}")
    print(f"        {result['message']}")
    metrics = result["metrics"]
    parts = []
    if metrics.get("load_s"):
        parts.append(f"загрузка {metrics['load_s']:.2f} с")
    if metrics.get("ttft"):
        parts.append(f"TTFT {metrics['ttft']:.2f} с")
    if metrics.get("eval_tps"):
        parts.append(f"{metrics['eval_tps']:.1f} tok/s")
    if metrics.get("queue_wait_s") is not None:
        parts.append(f"очередь {metrics['queue_wait_s']:.2f} с")
    if metrics.get("cancel_release_s") is not None:
        parts.append(f"отмена {metrics['cancel_release_s']:.2f} с")
    if metrics.get("server_release_s") is not None:
        parts.append(f"раннер {metrics['server_release_s']:.2f} с")
    if parts:
        print(f"        метрики: {', '.join(parts)}")
    for problem in result["problems"]:
        print(f"        - {problem}")


def run_demo(settings: Settings) -> int:
    """Неинтерактивный прогон всех сценариев с отчётом и JSON в results/."""
    started = time.perf_counter()
    client = OllamaClient(settings.ollama_url, timeout=900.0)
    if not client.health():
        print(f"Ollama не отвечает по адресу {settings.ollama_url}. Запустите сервер.")
        return 1
    tags = client.tags()
    spec = models.with_sizes([models.base()], tags)[0]
    if not models.is_installed(spec, tags):
        print(f"Нет модели {spec.tag}: сделайте ollama pull {spec.tag}.")
        return 1
    entries = load_lifecycle()
    print(f"День 27: прогон сценариев жизненного цикла. Модель: {spec.tag}, "
          f"num_ctx={settings.local_num_ctx}")
    print("Реальные сценарии — на Ollama; oom/broken_stream/no_done — инжекция.\n")
    scenarios: list[dict] = []
    for number, entry in enumerate(entries, start=1):
        kind = entry.get("kind")
        if kind in lifecycle.REAL_KINDS:
            run_client, run_spec = client, lifecycle.spec_for(entry, spec)
            source = "real"
        else:
            run_client = lifecycle.FakeClient(entry)
            run_spec = lifecycle.spec_for(entry, spec)
            source = "injection"
        result = lifecycle.run_scenario(entry, run_client, run_spec,
                                        num_ctx=settings.local_num_ctx, source=source)
        scenarios.append(result)
        _print_result(number, len(entries), result)
        print()
    try:
        client.unload(spec.tag)
    except LLMError:
        pass
    payload = lifecycle.build_payload(
        scenarios=scenarios,
        runtime={"url": settings.ollama_url, "version": client.version()},
        model=spec.tag, num_ctx=settings.local_num_ctx,
        generated_at=datetime.now().isoformat(timespec="seconds"),
        injection="фейковый клиент: OOM, обрыв посреди ответа, стрим без done",
        total_s=time.perf_counter() - started)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload["stamp"] = stamp
    RESULTS.mkdir(exist_ok=True)
    md_path = RESULTS / f"day27_{stamp}.md"
    json_path = RESULTS / f"day27_{stamp}.json"
    md_path.write_text(report.build_lifecycle_markdown(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== Итог ===")
    for line in payload["summary"]:
        print(f"  - {line}")
    print(f"  отчёт: {md_path.relative_to(ROOT)}")
    print(f"  JSON:  {json_path.relative_to(ROOT)}")
    return 0 if all(item["ok"] for item in scenarios) else 1


def run_report_check(path: str | None) -> int:
    """Пересборка отчёта из JSON и сверка: цифры воспроизводятся без модели."""
    json_path = Path(path) if path else report.latest_run(RESULTS, "day27_")
    if not json_path or not json_path.exists():
        print("Нет JSON прогона в results/: сначала выполните --demo --run.")
        return 1
    payload = report.load_json(json_path)
    md_path = json_path.with_suffix(".md")
    if report.build_summary(payload) != payload.get("summary"):
        print("Итог пересчитался из JSON иначе, чем в прогоне — проверьте data.")
        return 1
    built = report.build_lifecycle_markdown(payload)
    if not md_path.exists():
        md_path.write_text(built, encoding="utf-8")
        print(f"Отчёт восстановлен из JSON: {md_path.relative_to(ROOT)}")
        return 0
    current = md_path.read_text(encoding="utf-8")
    if report.normalise(current) == report.normalise(built):
        print(f"Отчёт сходится с JSON: {md_path.name} ({len(built.splitlines())} строк).")
        for item in payload.get("scenarios") or []:
            print(f"  {item.get('kind'):15s} {item.get('source'):9s} "
                  f"{'ок' if item.get('ok') else 'ОШИБКА'}")
        return 0
    print(f"Отчёт {md_path.name} расходится с JSON: пересоберите его заново из payload.")
    return 1


# --- живой CLI ---------------------------------------------------------------

def _load_with_spinner(app: LocalApp) -> None:
    """Загрузить модель, показывая, сколько секунд идёт загрузка (в терминале)."""
    done = threading.Event()
    box: dict = {}

    def work() -> None:
        try:
            app.load()
        except Exception as error:  # ошибку покажет вызывающий
            box["error"] = error
        finally:
            done.set()

    thread = threading.Thread(target=work, name="load", daemon=True)
    started = time.perf_counter()
    thread.start()
    while not done.wait(0.2):
        if sys.stdout.isatty() and app.state == "loading":
            print(f"\r  ⏳ загружаю модель… {time.perf_counter() - started:.1f} с",
                  end="", flush=True)
    if sys.stdout.isatty():
        print("\r" + " " * 56 + "\r", end="")
    if "error" in box:
        raise box["error"]
    print(f"  ✔ модель готова за {app.load_s:.1f} с")


def _print_event(event: dict) -> None:
    """События для живого прогона: поток текста и короткие статусы."""
    kind = event.get("type")
    if kind == "loading":
        print(f"  ⏳ {event.get('message')}")
    elif kind == "token":
        if event.get("handle") not in _TOKEN_HANDLES:
            _TOKEN_HANDLES.add(event.get("handle"))
            if sys.stdout.isatty():
                print("\r" + " " * 56 + "\r", end="")  # стереть строку индикатора
            print("Модель: ", end="")
        print(event.get("text") or "", end="", flush=True)
    elif kind == "done":
        metrics = event.get("metrics") or {}
        tail = " (отменено)" if event.get("cancelled") else ""
        print(f"\n  [готово{tail}; токенов {metrics.get('completion_tokens', 0)}, "
              f"{metrics.get('eval_tps', 0)} tok/s, "
              f"TTFT {metrics.get('ttft', 0)} с]")
    elif kind == "error":
        print(f"\n  ✖ отказ ({event.get('kind')}): {event.get('message')}")
        partial = (event.get("partial") or "").strip()
        if partial:
            print(f"    успело прийти: {partial[:120]}")


def _wait_handle(app: LocalApp, handle: Handle, commands: queue.Queue | None = None) -> bool:
    """Ждать ответ, показывая загрузку; False — пользователь попросил выйти."""
    spinning = False
    while not handle.wait(0.1):
        if handle.answer:
            if spinning:
                print("\r" + " " * 56 + "\r", end="")
                spinning = False
        elif handle.state == "loading" and sys.stdout.isatty():
            print(f"\r  ⏳ подготовка… {handle.elapsed:.1f} с", end="", flush=True)
            spinning = True
        if commands is not None:
            try:
                command = commands.get_nowait()
            except queue.Empty:
                continue
            if command == "/cancel":
                app.cancel(handle)
                print("\n  [отмена запроса]")
            elif command == "/exit":
                app.cancel(handle)
                print("\n  [выход: запрос отменён]")
                return False
    if spinning:
        print("\r" + " " * 56 + "\r", end="")
    print()
    return True


def run_smoke(settings: Settings) -> int:
    """Живой короткий прогон: загрузка с индикатором, поток, метрики."""
    client = OllamaClient(settings.ollama_url, timeout=900.0)
    if not client.health():
        print(f"Ollama не отвечает по адресу {settings.ollama_url}. Запустите сервер.")
        return 1
    spec = models.base()
    if not models.is_installed(spec, client.tags()):
        print(f"Нет модели {spec.tag}: сделайте ollama pull {spec.tag}.")
        return 1
    print(f"Живой smoke: {spec.tag}, num_ctx={settings.local_num_ctx}")
    app = LocalApp(client, spec, num_ctx=settings.local_num_ctx, max_tokens=64,
                   on_event=_print_event)
    try:
        _load_with_spinner(app)
        handle = app.submit(SMOKE_PROMPT, on_event=_print_event)
        _wait_handle(app, handle)
        if handle.state != "done":
            print(f"  запрос завершился состоянием {handle.state}: {handle.error}")
            return 1
        metrics = handle.reply.raw if handle.reply else {}
        print(f"  длина ответа: {len(handle.answer)} знаков, метрики Ollama: "
              f"{'есть' if metrics else 'нет'}")
        return 0
    finally:
        app.close(unload=True)


def run_server_check(settings: Settings) -> int:
    """Живая проверка §3.5: после отмены освобождается ли раннер (по `/api/ps`)."""
    client = OllamaClient(settings.ollama_url, timeout=900.0)
    if not client.health():
        print(f"Ollama не отвечает по адресу {settings.ollama_url}. Запустите сервер.")
        return 1
    spec = models.base()
    if not models.is_installed(spec, client.tags()):
        print(f"Нет модели {spec.tag}: сделайте ollama pull {spec.tag}.")
        return 1
    client.unload(spec.tag)
    print(f"Остановка генерации на сервере: {spec.tag}")
    started = time.perf_counter()
    client.load(spec.tag, keep_alive="5m")
    print(f"  загрузка перед проверкой: {time.perf_counter() - started:.1f} с")
    app = LocalApp(client, spec, num_ctx=settings.local_num_ctx, max_tokens=256,
                   keep_alive=0, on_event=_print_event)
    first = threading.Event()
    tokens = {"count": 0}

    def on_event(event: dict) -> None:
        if event.get("type") == "token":
            tokens["count"] += 1
            if tokens["count"] >= 5:
                first.set()
        elif event.get("type") == "error":
            print(f"\n  ✖ отказ: {event.get('message')}")
            first.set()

    try:
        handle = app.submit(SERVER_PROMPT, on_event=on_event)
        if not first.wait(60.0):
            print("  первый токен не пришёл за 60 с — проверка прервана.")
            return 1
        if handle.state == "error":
            print("  генерация не началась: проверка отмены невозможна.")
            return 1
        token_at = time.perf_counter()
        print(f"  первый токен получен; отменяю после {tokens['count']} токенов…")
        app.cancel(handle)
        handle.wait(30.0)
        stopped = time.perf_counter() - token_at
        print(f"  клиент отпустил стрим через {stopped:.2f} с; токенов до отмены: {tokens['count']}")

        deadline = time.perf_counter() + PS_WAIT_S
        emptied_after = None
        while time.perf_counter() < deadline:
            if not _loaded_now(client, spec.tag):
                emptied_after = PS_WAIT_S - max(deadline - time.perf_counter(), 0.0)
                break
            time.sleep(0.5)
        if emptied_after is not None:
            print(f"  /api/ps: модель выгружена через {emptied_after:.1f} с после отмены — "
                  f"генерация на сервере остановилась.")
            return 0
        print(f"  /api/ps: модель всё ещё загружена через {PS_WAIT_S:.0f} с после отмены.")
        print("  похоже на баг Ollama #11889: генерация могла продолжиться после ухода клиента.")
        print("  страховка: num_predict=256 (лимит токенов) и keep_alive=0; выгружаю принудительно.")
        client.unload(spec.tag)
        time.sleep(1.0)
        empty = not _loaded_now(client, spec.tag)
        print(f"  после принудительной выгрузки: {'пусто' if empty else 'модель ещё в памяти'}")
        return 0 if empty else 1
    finally:
        app.close(unload=True)


def _loaded_now(client: OllamaClient, tag: str) -> bool:
    """Загружена ли модель прямо сейчас (`/api/ps`); ошибку сервера считаем «нет»."""
    try:
        return any((item.get("name") or item.get("model")) == tag for item in client.ps())
    except LLMError:
        return False


def _command_reader(commands: queue.Queue) -> None:
    """Фоновое чтение строк: команда приходит, даже пока модель генерирует."""
    while True:
        try:
            line = input()
        except (EOFError, KeyboardInterrupt):
            commands.put("/exit")
            return
        commands.put(line.strip())


def run_interactive(settings: Settings) -> int:
    """Интерактивный CLI: вопрос — потоковый ответ; /cancel, /exit."""
    client = OllamaClient(settings.ollama_url, timeout=900.0)
    if not client.health():
        print(f"Ollama не отвечает по адресу {settings.ollama_url}. Запустите сервер.")
        return 1
    spec = models.base()
    if not models.is_installed(spec, client.tags()):
        print(f"Нет модели {spec.tag}: сделайте ollama pull {spec.tag}.")
        return 1
    print(f"День 27 — локальное приложение. Модель: {spec.tag}, num_ctx={settings.local_num_ctx}")
    print("Во время ответа: /cancel — отменить, /exit — выйти.")
    app = LocalApp(client, spec, num_ctx=settings.local_num_ctx, max_tokens=512,
                   on_event=_print_event)
    commands: queue.Queue = queue.Queue()
    threading.Thread(target=_command_reader, args=(commands,), name="input", daemon=True).start()
    try:
        _load_with_spinner(app)
    except (LocalAppError, LLMError) as error:
        print(f"  ✖ модель не загрузилась: {error}")
        app.close(unload=False)
        return 1
    try:
        while True:
            print("\nВы: ", end="", flush=True)
            command = commands.get()
            if command == "/exit":
                break
            if command == "/cancel":
                print("  сейчас нет активного запроса.")
                continue
            if not command:
                continue
            try:
                handle = app.submit(command, on_event=_print_event)
            except LocalAppError as error:
                print(f"  ✖ {error}")
                continue
            if not _wait_handle(app, handle, commands):
                break
    except KeyboardInterrupt:
        print("\n  [выход]")
    finally:
        app.close(unload=True)
    return 0


# --- запуск ------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Режимы Дня 27: сценарии без модели, прогон с отчётом, живые проверки, CLI."""
    parser = argparse.ArgumentParser(description="День 27: приложение поверх локальной модели.")
    parser.add_argument("--demo", action="store_true",
                        help="демо-режим: сценарии без модели или живой запуск приложения")
    parser.add_argument("--run", action="store_true",
                        help="неинтерактивный прогон сценариев с отчётом в results/")
    parser.add_argument("--only", choices=("lifecycle", "smoke", "server", "report"),
                        help="часть работы: lifecycle | smoke | server | report")
    parser.add_argument("--from", dest="from_path",
                        help="JSON прогона для --only report (по умолчанию самый свежий)")
    return parser


def main() -> int:
    """Без модели — сценарии или сверка отчёта; с моделью — прогон, smoke или CLI."""
    args = build_parser().parse_args()
    if not args.demo:
        print("Скрипт рассчитан на демо-режим: добавьте --demo.")
        return 2
    if args.only == "lifecycle":
        return run_lifecycle()
    if args.only == "report":
        return run_report_check(args.from_path)
    settings = load_settings()
    if args.only == "smoke":
        return run_smoke(settings)
    if args.only == "server":
        return run_server_check(settings)
    if args.run:
        return run_demo(settings)
    return run_interactive(settings)


if __name__ == "__main__":
    from run_timer import run_timed
    sys.exit(run_timed(main))
