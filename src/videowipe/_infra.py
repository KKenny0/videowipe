"""Internal file, command, and mask utilities."""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from typing import Any, BinaryIO

import cv2
import numpy as np


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_child_path(
    root: str | os.PathLike[str],
    child: str,
    *,
    bare_name_only: bool = False,
    reject_symlinks: bool = False,
    error_cls: type[Exception] = ValueError,
    message: str | None = None,
) -> Path:
    error = message if message is not None else f"unsafe child path: {child!r}"
    if not isinstance(child, str) or not child or "\x00" in child:
        raise error_cls(error)
    relative = Path(child)
    windows = PureWindowsPath(child)
    if (
        not relative.parts or relative.is_absolute() or windows.anchor or ".." in windows.parts
        or (bare_name_only and ("/" in child or "\\" in child))
    ):
        raise error_cls(error)
    parent = Path(root).resolve()
    joined = parent / relative
    try:
        resolved = joined.resolve()
    except RuntimeError as exc:
        raise error_cls(error) from exc
    if not resolved.is_relative_to(parent) or (reject_symlinks and joined != resolved):
        raise error_cls(error)
    return resolved


@contextmanager
def atomic_binary_writer(path: str | os.PathLike[str], *, fsync: bool = True) -> Iterator[BinaryIO]:
    """Publish a streamed binary write only after the writer succeeds."""
    destination = Path(path)
    if destination.is_symlink():
        raise ValueError(f"unsafe symlink destination: {destination}")
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    stream = temporary.open("xb")
    try:
        with stream:
            yield stream
            stream.flush()
            if fsync:
                os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes, *, fsync: bool = True) -> None:
    with atomic_binary_writer(path, fsync=fsync) as stream:
        stream.write(data)


def atomic_write_json(
    path: str | os.PathLike[str],
    data: Any,
    *,
    indent: int | None = None,
    sort_keys: bool = False,
    ensure_ascii: bool = False,
    allow_nan: bool = False,
    trailing_newline: bool = False,
) -> None:
    payload = json.dumps(data, indent=indent, sort_keys=sort_keys, ensure_ascii=ensure_ascii, allow_nan=allow_nan)
    if trailing_newline:
        payload += "\n"
    atomic_write_bytes(path, payload.encode("utf-8"))


def split_command(command: str) -> list[str]:
    if os.name != "nt":
        return shlex.split(command)
    return [
        part[1:-1] if len(part) >= 2 and part[0] == part[-1] == '"' else part
        for part in shlex.split(command, posix=False)
    ]


def feather_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Feather a 2-D or single-channel alpha mask while keeping its core opaque."""
    if radius <= 0:
        return np.clip(mask, 0, 1).astype(np.uint8)
    flat = mask.reshape(mask.shape[:2]).astype(np.float32, copy=False)
    kernel = max(3, radius * 2 + 1)
    blurred = cv2.GaussianBlur(flat, (kernel, kernel), radius / 2.0)
    return np.clip(np.where(flat >= 1.0, 1.0, blurred), 0.0, 1.0).reshape(mask.shape)
