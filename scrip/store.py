"""Atomic JSON state persistence."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


class StoreError(RuntimeError):
    """Raised when reading or writing a JSON state file fails."""


def read_json(path: str | Path, default: Any = None) -> Any:
    """Read JSON from disk, returning `default` if the file does not exist."""
    file_path = Path(path)
    if not file_path.exists():
        if default is not None:
            return default
        raise StoreError(f"State file not found: {file_path}")

    try:
        text = file_path.read_text(encoding="utf-8")
        return json.loads(text)
    except (OSError, json.JSONDecodeError) as exc:
        raise StoreError(f"Failed to read valid JSON from {file_path}: {exc}") from exc


def write_json_atomic(path: str | Path, data: Any) -> None:
    """Atomically write JSON to `path` via a temp file in the same directory."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, indent=2, ensure_ascii=False) + "\n"

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{file_path.name}.",
        suffix=".tmp",
        dir=str(file_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, file_path)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise StoreError(f"Failed to write JSON atomically to {file_path}: {exc}") from exc
