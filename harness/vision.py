"""Что видно на кадрах ролика: лицо и (для приёмки) текст на экране — через macOS Vision.

Vision берётся из venv TranscribeTool (`config/paths.yaml: transcribe_python`, там pyobjc), новых
зависимостей нет; код TranscribeTool не запускается. Считает `vision_worker.py` отдельным процессом:
на macOS 27 вызов Vision иногда не возвращается, поэтому у каждой попытки есть таймаут, а попыток
две. Первой попытке вызова дано больше: после чистки системных кэшей (macOS делает это, когда на
диске мало места) модель распознавания собирается заново около 26 с, под нагрузкой дольше, а
оборванная сборка оставляет брошенные файлы кэша. Кадры идут пачками, чтобы длинный ролик
укладывался в таймаут. Все рамки — доли кадра от левого верхнего угла.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from harness import audio

WORKER = Path(__file__).with_name("vision_worker.py")
FIRST_TIMEOUT_S = 120  # первая попытка первой пачки: с запасом на сборку модели
ATTEMPT_TIMEOUT_S = 30  # на остальные попытки и пачки
ATTEMPTS = 2
# Свободного места меньше — в отказе Vision и в `doctor` об этом сказано. По журналу macOS система
# чистит кэши при нехватке места: при 12 ГБ Vision отказывал, при 13 ГБ отвечал; сверху запас на то,
# что пишет один прогон ролика
LOW_DISK_GB = 15
BATCH = 16
EXTRACT_TIMEOUT_S = 600
TAIL_FRAMES = 3  # звук чуть длиннее видео: на столько от конца кадра может не быть


class VisionError(RuntimeError):
    """Vision не ответил или кадры не достались: проверить лицо нечем."""


def free_disk_gb() -> float:
    """Свободно на томе домашней папки (там кэши macOS), ГБ."""
    return shutil.disk_usage(Path.home()).free / 2**30


def _disk_note() -> str:
    free = free_disk_gb()
    if free >= LOW_DISK_GB:
        return ""
    return (
        f"; на диске свободно {free:.1f} ГБ (меньше {LOW_DISK_GB}): в такой тесноте macOS чистит "
        "кэши, в том числе модель распознавания — освободите место"
    )


def _attempt(
    paths: dict[str, Any], images: list[str], text: bool, words: bool, timeout: float
) -> list[dict[str, Any]]:
    flags = [*(["--text"] if text else []), *(["--words"] if words else [])]
    cmd = [paths["transcribe_python"], "-I", str(WORKER), *flags]
    try:
        proc = subprocess.run(
            cmd,
            input=json.dumps(images),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise VisionError(f"Vision не ответил за {timeout:g} с") from exc
    except OSError as exc:
        raise VisionError(f"Vision не запустился: {exc}") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [""]
        raise VisionError(f"Vision: код {proc.returncode}: {tail[0][:200]}")
    try:
        found = json.loads(proc.stdout)
    except ValueError as exc:
        raise VisionError("Vision: ответ не JSON") from exc
    if not isinstance(found, list) or len(found) != len(images):
        raise VisionError("Vision: ответ не на все кадры")
    return found


def analyze(
    paths: dict[str, Any], images: list[Path], *, text: bool = False, words: bool = False
) -> list[dict[str, Any]]:
    """[{"face": {"box", "chin", "lips"} | None, "others": [такие же], "lines": [{"text", "box"}]}]
    по картинкам, по порядку. `face` — главное (самое крупное) лицо. С `words` у строк есть ещё
    `words`: [{"text", "box"}] по словам."""
    out: list[dict[str, Any]] = []
    names = [str(p) for p in images]
    for at in range(0, len(names), BATCH):
        for attempt in range(1, ATTEMPTS + 1):
            limit = FIRST_TIMEOUT_S if at == 0 and attempt == 1 else ATTEMPT_TIMEOUT_S
            try:
                out += _attempt(paths, names[at : at + BATCH], text, words, limit)
                break
            except VisionError as exc:
                if attempt == ATTEMPTS:
                    raise VisionError(f"{exc} (попыток {ATTEMPTS}){_disk_note()}") from exc
    return out


def sample_numbers(total: int, step: int, extra: tuple[int, ...] | list[int] = ()) -> list[int]:
    """Номера кадров под проверку: каждый `step`-й и `extra` (края клипов)."""
    return sorted(set(range(0, total, step)) | {n for n in extra if 0 <= n < total})


def _any_of(terms: list[str]) -> str:
    """Сумма скобками пополам: плоскую цепочку длиннее сотни слагаемых ffmpeg не разбирает."""
    if len(terms) == 1:
        return terms[0]
    half = len(terms) // 2
    return f"({_any_of(terms[:half])}+{_any_of(terms[half:])})"


def extract(paths: dict[str, Any], video: Path, numbers: list[int], out_dir: Path) -> list[Path]:
    """Кадры `numbers` в `out_dir`; файлы — по порядку номеров."""
    out_dir.mkdir(parents=True, exist_ok=True)
    picked = _any_of([f"eq(n,{n})" for n in numbers])
    script = out_dir / "select.txt"
    script.write_text(f"select='{picked}'", encoding="utf-8")
    cmd = [*audio.ffmpeg_cmd(paths), "-y", "-i", str(video), "-an", "-/filter:v", str(script),
           "-fps_mode", "passthrough", "-q:v", "3", audio.sequence_path(out_dir, "f%05d.jpg")]  # fmt: skip
    try:
        audio.run_ffmpeg(cmd, EXTRACT_TIMEOUT_S, "кадры для Vision")
    except audio.FfmpegError as exc:
        raise VisionError(str(exc)) from exc
    images = sorted(out_dir.glob("f*.jpg"))
    # `select` не находит только кадры за концом видео: потеряны всегда последние номера
    lost = numbers[len(images) :]
    if lost and (not images or lost[0] < numbers[-1] - TAIL_FRAMES):
        raise VisionError(f"кадры для Vision: получено {len(images)} из {len(numbers)}, видео обрывается")
    return images


def video_frames(
    paths: dict[str, Any], video: Path, numbers: list[int], work: Path, *, text: bool = False
) -> list[dict[str, Any]]:
    """`analyze` по кадрам ролика: [{"frame", "face", "lines"}]. Картинки живут только на время вызова.

    С `text` текст читается только на кадрах, где есть лицо: без лица закрывать нечего.
    """
    if not numbers:
        return []
    with tempfile.TemporaryDirectory(prefix="vision-", dir=work) as tmp:
        images = extract(paths, video, numbers, Path(tmp))
        found = analyze(paths, images)
        if text:
            faced = [i for i, f in enumerate(found) if f["face"]]
            for i, read in zip(faced, analyze(paths, [images[i] for i in faced], text=True), strict=True):
                found[i] = {**found[i], "lines": read["lines"]}
    return [{"frame": n, **f} for n, f in zip(numbers, found)]
