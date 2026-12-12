"""Реестр лестницы моделей Дня 26: теги, размеры, лимиты контекста, наличие.

Семейство — `qwen2.5-instruct`: один токенизатор и шаблон на всю лестницу, поэтому
сравнения скорости честные. Лестница идёт до 32B (q4_K_M): 70B (~40 ГБ) не влезает
в 32 ГБ RAM и не скачивается. Эмбеддинги — `bge-m3` (День 28).

`ctx_max` у qwen2.5 — 32 768 обученных токенов; Ollama клампят `num_ctx` к обученному
контексту, поэтому лестница контекста идёт до 32k, а не до 128k (§5.3 договора).
"""
from __future__ import annotations

from dataclasses import replace

from .schema import ModelSpec

FAMILY = "qwen2.5-instruct"
CTX_QWEN = 32768  # обученный контекст qwen2.5
CTX_EMBED = 8192  # контекст bge-m3
BASE_TAG = "qwen2.5:7b-instruct-q4_K_M"
EMBED_TAG = "bge-m3"

_GB = 1024 ** 3

# Лестница Дня 26: размер, квант и ожидаемый размер файла (уточняется по /api/tags).
_LADDER: tuple[ModelSpec, ...] = (
    ModelSpec("qwen2.5:0.5b-instruct-q4_K_M", FAMILY, 0.5, "Q4_K_M", CTX_QWEN, "ladder", int(0.4 * _GB)),
    ModelSpec("qwen2.5:1.5b-instruct-q4_K_M", FAMILY, 1.5, "Q4_K_M", CTX_QWEN, "ladder", int(1.0 * _GB)),
    ModelSpec("qwen2.5:3b-instruct-q4_K_M", FAMILY, 3.0, "Q4_K_M", CTX_QWEN, "ladder", int(1.9 * _GB)),
    ModelSpec(BASE_TAG, FAMILY, 7.0, "Q4_K_M", CTX_QWEN, "base", int(4.7 * _GB)),
    ModelSpec("qwen2.5:14b-instruct-q4_K_M", FAMILY, 14.0, "Q4_K_M", CTX_QWEN, "ladder", int(9.0 * _GB)),
    ModelSpec("qwen2.5:32b-instruct-q4_K_M", FAMILY, 32.0, "Q4_K_M", CTX_QWEN, "ladder", int(19.8 * _GB)),
)

_EXTRAS: tuple[ModelSpec, ...] = (
    # День 29: точнее на том же 7B — q8_0, впритык к 12 ГБ VRAM
    ModelSpec("qwen2.5:7b-instruct-q8_0", FAMILY, 7.0, "Q8_0", CTX_QWEN, "ladder", int(8.5 * _GB)),
    ModelSpec(EMBED_TAG, "bge-m3", 0.57, "F16", CTX_EMBED, "embed", int(1.2 * _GB)),
)

# Шаги лестницы контекста из §7.1: 2k → 4k → 8k → 16k → 32k.
CONTEXT_STEPS: tuple[int, ...] = (2048, 4096, 8192, 16384, 32768)


def ladder() -> list[ModelSpec]:
    """Лестница 0.5 → 32B в порядке роста."""
    return list(_LADDER)


def all_specs() -> list[ModelSpec]:
    """Лестница плюс дополнительные варианты (q8_0 7B, bge-m3)."""
    return [*_LADDER, *_EXTRAS]


def base() -> ModelSpec:
    """Базовая модель блока — qwen2.5 7B q4_K_M."""
    return next(spec for spec in _LADDER if spec.tag == BASE_TAG)


def embed_spec() -> ModelSpec:
    """Модель локальных эмбеддингов bge-m3."""
    return next(spec for spec in _EXTRAS if spec.tag == EMBED_TAG)


def find(tag: str) -> ModelSpec | None:
    """Запись реестра по тегу (с точностью до `:latest`, если тег без двоеточия)."""
    for spec in all_specs():
        if spec.tag == tag or f"{spec.tag}:latest" == tag:
            return spec
    return None


def context_sizes(spec: ModelSpec, steps: tuple[int, ...] = CONTEXT_STEPS) -> list[int]:
    """Шаги лестницы контекста, не превышающие обученный лимит модели."""
    sizes = [size for size in steps if size <= spec.ctx_max]
    if not sizes or sizes[-1] != spec.ctx_max:
        sizes.append(spec.ctx_max)
    return sizes


def with_sizes(specs: list[ModelSpec], tags: list[dict]) -> list[ModelSpec]:
    """Проставляет фактический размер блоба из `/api/tags`; отсутствующие остаются с оценкой."""
    files = _files(tags)
    result = []
    for spec in specs:
        size = files.get(_canon(spec.tag)) or spec.file_bytes
        result.append(replace(spec, file_bytes=size))
    return result


def installed(tags: list[dict]) -> list[ModelSpec]:
    """Скачанные модели реестра с фактическими размерами."""
    names = _names(tags)
    return [spec for spec in with_sizes(all_specs(), tags) if _canon(spec.tag) in names]


def missing(tags: list[dict]) -> list[ModelSpec]:
    """Модели реестра, которых нет в `/api/tags`."""
    names = _names(tags)
    return [spec for spec in all_specs() if _canon(spec.tag) not in names]


def is_installed(spec: ModelSpec, tags: list[dict]) -> bool:
    """Модель действительно скачана (по `/api/tags`), а не только есть в реестре."""
    return _canon(spec.tag) in _names(tags)


def _canon(name: str) -> str:
    """Имя модели без `:latest`: Ollama отдаёт `bge-m3:latest`, а тег в реестре — `bge-m3`."""
    name = name or ""
    return name[:-7] if name.endswith(":latest") else name


def _names(tags: list[dict]) -> set[str]:
    """Имена моделей из `/api/tags` (Ollama может отдавать `name` или `model`)."""
    return {_canon(item.get("name") or item.get("model")) for item in tags}


def _files(tags: list[dict]) -> dict[str, int]:
    """Размеры блобов из `/api/tags` по имени модели."""
    return {_canon(item.get("name") or item.get("model")): int(item.get("size") or 0) for item in tags}
