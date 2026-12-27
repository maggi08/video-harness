"""Звуки появления вставок: четыре коротких wav, сгенерированные ffmpeg (без чужих файлов), и их
громкость в ролике.

Файлы лежат в `remotion/public/sounds/` и пересоздаются командой `uv run python -m harness.sounds`;
повторный запуск даёт те же байты. Уровень считается от громкости голоса: самое громкое окно звука
в 50 мс на `BELOW_VOICE_DB` тише интегральной громкости записи.
"""

from __future__ import annotations

import array
import math
import sys
import wave
from pathlib import Path
from typing import Any

from harness import audio, config, timeline

SOUNDS_DIR = config.REPO_ROOT / "remotion" / "public" / "sounds"
RATE = 48000
BELOW_VOICE_DB = 13.0  # D12: не меньше 12 дБ; децибел запаса на кодирование AAC
WINDOW_S = 0.05
# (имя файла, длина с, выражение `aevalsrc`, фильтры после него); random(0) — с постоянным зерном
_NOISE = "(random(0)*2-1)"
RECIPES: dict[str, tuple[float, str, str]] = {
    # мягкий свист перебивки
    "swish": (0.36, f"0.9*{_NOISE}*pow(sin(PI*min(1,t/0.36)),2)", "highpass=f=400,lowpass=f=2600"),
    # затвор скриншота: два коротких щелчка
    "shutter": (
        0.18,
        f"0.8*{_NOISE}*(exp(-t*80)+0.8*gte(t,0.09)*exp(-(t-0.09)*70))",
        "highpass=f=1200",
    ),
    # щелчок плашки
    "click": (0.09, "0.7*sin(2*PI*1500*t)*exp(-t*80)+0.3*sin(2*PI*750*t)*exp(-t*55)", ""),
    # тиканье счёта: обрезается по кадру, на котором цифра остановилась
    "ticks": (2.0, "0.8*sin(2*PI*2400*mod(t,0.09))*exp(-mod(t,0.09)*300)", ""),
}
# звук вида вставки; у наездов звука нет
BY_KIND = {
    "перебивка": "swish",
    "скриншот": "shutter",
    timeline.PLATE: "click",
    timeline.DIGIT: "ticks",
}


def make(paths: dict[str, Any], folder: Path = SOUNDS_DIR) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, (length, expr, filters) in RECIPES.items():
        dest = folder / f"{name}.wav"
        source = f"aevalsrc=exprs='{expr}':s={RATE}:d={length}"
        cmd = [*audio.ffmpeg_cmd(paths), "-y", "-f", "lavfi", "-i", source,
               *(["-af", filters] if filters else []), "-ac", "1", "-c:a", "pcm_s16le",
               "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact", str(dest)]  # fmt: skip
        audio.run_ffmpeg(cmd, 120, f"звук {name}")
        out.append(dest)
    return out


def _samples(path: Path) -> array.array:
    with wave.open(str(path), "rb") as f:
        data = array.array("h", f.readframes(f.getnframes()))
    if sys.byteorder == "big":
        data.byteswap()
    return data


def peak_window_db(path: Path) -> float:
    """RMS самого громкого окна файла, дБ от полной шкалы."""
    data = _samples(path)
    size, step = int(WINDOW_S * RATE), int(WINDOW_S * RATE / 5)
    best = 0.0
    for at in range(0, max(1, len(data) - size + 1), step):
        chunk = data[at : at + size]
        best = max(best, sum(x * x for x in chunk) / len(chunk))
    return 10 * math.log10(best / 32768**2)


def gain(path: Path, voice_lufs: float) -> float:
    """Множитель амплитуды для Remotion: звук на `BELOW_VOICE_DB` тише голоса."""
    return min(1.0, 10 ** ((voice_lufs - BELOW_VOICE_DB - peak_window_db(path)) / 20))


def layer(
    items: list[tuple[str, int, int | None]], fps: int, total: int, voice_lufs: float
) -> list[dict[str, Any]]:
    """Слой `sounds` таймлайна. `items` — (вид, кадр появления, сколько кадров идёт счёт или None:
    звук целиком)."""
    out = []
    for kind, start, frames in items:
        file = SOUNDS_DIR / f"{BY_KIND[kind]}.wav"
        if frames is None:
            frames = math.ceil(len(_samples(file)) / RATE * fps)
        frames = min(frames, total - start)
        if frames > 0:
            out.append(
                {"startFrame": start, "endFrame": start + frames, "kind": kind, "file": str(file),
                 "gain": round(gain(file, voice_lufs), 4)}
            )  # fmt: skip
    return out


if __name__ == "__main__":
    for path in make(config.load_paths()):
        print(path)
