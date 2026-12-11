"""Независимая проверка пауз для тестов: `silencedetect` ffmpeg (peak, не огибающая харнеса).

Код харнеса паузы так не ищет (одно определение — `audio.pause_spans`); здесь это сторонний эталон.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

from harness import audio

_SIL_START = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SIL_END = re.compile(r"silence_end:\s*(-?[\d.]+)")


def silences(
    paths: dict[str, Any],
    media: Path,
    duration: float,
    noise_db: float = -40.0,
    min_s: float = 0.5,
    timeout: int = 600,
) -> list[tuple[float, float]] | None:
    """Тихие места (начало, конец) по `silencedetect`; None, если ffmpeg не отработал."""
    cmd = [
        *audio.ffmpeg_cmd(paths),
        "-i",
        str(media),
        "-vn",
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_s}",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    out: list[tuple[float, float]] = []
    open_start: float | None = None
    for line in proc.stderr.splitlines():
        if m := _SIL_START.search(line):
            open_start = max(float(m.group(1)), 0.0)
        elif (m := _SIL_END.search(line)) and open_start is not None:
            out.append((open_start, float(m.group(1))))
            open_start = None
    if open_start is not None:  # тишина тянется до конца файла
        out.append((open_start, duration))
    return out
