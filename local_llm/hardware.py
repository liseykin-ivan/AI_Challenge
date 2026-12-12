"""Проба железа и сэмплирование RAM для замеров Дня 26.

VRAM берётся из `nvidia-smi`, а не из WMI: `Win32_VideoController.AdapterRAM` — 32-битное
поле и занижает 12 ГБ RTX 4070 SUPER до 4 ГБ (§5.1 договора). RAM-пик сэмплируется
по событиям токенов (`RamSampler.token_callback`), а не по таймеру: иначе пик можно
пропустить между замерами (§5.2).
"""
from __future__ import annotations

import platform
import shutil
import subprocess
import time
from pathlib import Path

import psutil

from .schema import HardwareInfo

GB = 1024 ** 3
DEFAULT_PORT = 11434
_PIDS_CACHE: dict = {"at": 0.0, "pids": ()}  # кэш PID сервера, чтобы сэмплинг был дешёвым


def probe() -> HardwareInfo:
    """Снимок железа: CPU, ядра, RAM, GPU/VRAM и свободный диск проекта."""
    vm = psutil.virtual_memory()
    gpu, vram_total, vram_free = _gpu()
    disk = Path(__file__).resolve().parents[1].drive or "C:"
    return HardwareInfo(
        cpu=_cpu_name(),
        cores=psutil.cpu_count(logical=False) or 0,
        threads=psutil.cpu_count(logical=True) or 0,
        ram_total_gb=round(vm.total / GB, 1),
        ram_free_gb=round(vm.available / GB, 1),
        gpu=gpu,
        vram_total_gb=round(vram_total, 2),
        vram_free_gb=round(vram_free, 2),
        disk_free_gb=round(psutil.disk_usage(disk).free / GB, 1),
    )


def ram_gb() -> float:
    """Текущая занятая RAM системы (не кэш), ГБ."""
    return psutil.virtual_memory().used / GB


def ram_free_gb() -> float:
    """Доступная RAM системы (available), ГБ — сколько ещё можно занять."""
    return psutil.virtual_memory().available / GB


def process_ram_gb(names: tuple[str, ...] = ("ollama",), port: int = DEFAULT_PORT) -> float:
    """Суммарная RAM дерева процессов рантайма Ollama, ГБ.

    Ollama на Windows — это `ollama.exe` (сервер) и `ollama_llama_server.exe` (раннер
    модели): суммы по обоим дают реальный расход при генерации. PID сервера находится
    по слушающему порту: в песочницах `psutil.process_iter` иногда видит лишь часть
    процессов, а `net_connections` и прямой `psutil.Process(pid)` работают.
    """
    total = 0
    seen: set[int] = set()
    for pid in ollama_pids(names, port):
        try:
            base = psutil.Process(pid)
            targets = [base, *base.children(recursive=True)]
        except psutil.Error:
            continue
        for item in targets:
            if item.pid in seen:
                continue
            seen.add(item.pid)
            try:
                total += item.memory_info().rss
            except psutil.Error:
                continue
    return total / GB


def ollama_pids(names: tuple[str, ...] = ("ollama",), port: int = DEFAULT_PORT,
                refresh_after: float = 2.0) -> list[int]:
    """PID сервера Ollama и его процессов: по порту и по имени, с кэшем на пару секунд.

    Кэш нужен для сэмплирования RAM на каждый токен: `net_connections` — дорогой вызов,
    а память процессов читается быстро.
    """
    now = time.monotonic()
    pids = _PIDS_CACHE["pids"]
    if pids and now - _PIDS_CACHE["at"] < refresh_after:
        return list(pids)
    found: set[int] = set()
    try:
        for conn in psutil.net_connections(kind="inet"):
            if conn.pid and conn.laddr and conn.laddr.port == port:
                found.add(conn.pid)
    except psutil.Error:
        pass
    try:
        for proc in psutil.process_iter(["name"]):
            name = (proc.info.get("name") or "").lower()
            if any(part in name for part in names):
                found.add(proc.pid)
    except psutil.Error:
        pass
    _PIDS_CACHE.update(at=now, pids=tuple(sorted(found)))
    return sorted(found)


class RamSampler:
    """Пик RAM системы и процессов Ollama по событиям токенов.

    `start()` снимает фон до запроса, `sample()` (или `token_callback`) — на каждый токен.
    `peak_*` — максимумы за время жизни сэмплера.
    """

    def __init__(self, names: tuple[str, ...] = ("ollama",)):
        self.names = names
        self.peak_system_gb = 0.0
        self.peak_process_gb = 0.0
        self.samples = 0

    def start(self) -> "RamSampler":
        """Фоновая точка отсчёта перед запросом."""
        self.peak_system_gb = ram_gb()
        self.peak_process_gb = process_ram_gb(self.names)
        self.samples = 1
        return self

    def sample(self) -> None:
        """Одна точка замера; вызывается на каждый токен стрима."""
        self.peak_system_gb = max(self.peak_system_gb, ram_gb())
        self.peak_process_gb = max(self.peak_process_gb, process_ram_gb(self.names))
        self.samples += 1

    def token_callback(self, token: str) -> None:
        """Колбэк для `OllamaClient.chat(on_token=…)`."""
        self.sample()


def _cpu_name() -> str:
    """Название процессора: реестр Windows, иначе platform.processor()."""
    try:
        import winreg

        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        with key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except (ImportError, OSError):
        return platform.processor() or platform.machine() or "CPU"


def _gpu() -> tuple[str, float, float]:
    """GPU, полный и свободный VRAM в ГБ по nvidia-smi; (пусто, 0, 0) без него."""
    if not shutil.which("nvidia-smi"):
        return "", 0.0, 0.0
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "", 0.0, 0.0
    line = (result.stdout or "").strip().splitlines()
    if not line:
        return "", 0.0, 0.0
    parts = [part.strip() for part in line[0].split(",")]
    if len(parts) < 3:
        return line[0], 0.0, 0.0
    try:
        return parts[0], float(parts[1]) / 1024, float(parts[2]) / 1024
    except ValueError:
        return parts[0], 0.0, 0.0
