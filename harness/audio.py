"""Громкость по EBU R128 (`ebur128` ffmpeg из `paths.yaml`, ffmpeg-full, D12), в целом и по отрезкам."""

from __future__ import annotations

import math
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from harness import config

SILENCE_LUFS = -69.9  # ebur128 пишет -70.0, когда слышать нечего
MIN_SEGMENT_S = 0.4  # меньше одного блока ebur128 (400 мс) громкость не определена
WINDOW_S = 5.0
_I_RE = re.compile(r"Integrated loudness:\s*\n\s*I:\s*(-?[\d.]+|-inf)\s*LUFS")
_LRA_RE = re.compile(r"LRA:\s*(-?[\d.]+)\s*LU")
_PEAK_RE = re.compile(r"True peak:\s*\n\s*Peak:\s*(-?[\d.]+|-inf)\s*dBFS")


def _num(text: str | None) -> float | None:
    try:
        value = float(text) if text is not None else None
    except ValueError:
        return None
    return value if value is not None and value > -1000 else None


# Кодирование звука во всех роликах харнеса. 128k, не 192k: нативный aac ffmpeg на моно при 192k
# зависает (проверено на записях с телефона).
AAC_BITRATE = "128k"
SAMPLE_RATE = "48000"
AAC_ARGS = ["-c:a", "aac", "-b:a", AAC_BITRATE, "-ar", SAMPLE_RATE]


def ffmpeg_env(paths: dict[str, Any]) -> dict[str, str]:
    """Окружение для программ, которые зовут ffmpeg по PATH (TranscribeTool, скрипты ffmpeg-skill, Remotion):
    папка ffmpeg-full из `paths.yaml` идёт первой (D12)."""
    env = os.environ.copy()
    if paths.get("ffmpeg"):
        env["PATH"] = f"{Path(paths['ffmpeg']).parent}{os.pathsep}{env.get('PATH', '')}"
    return env


def sequence_path(folder: Path, name: str) -> str:
    """Выход ffmpeg последовательностью кадров `name` в `folder`: `%` в имени папки — буква."""
    return str(folder).replace("%", "%%") + os.sep + name


def ffmpeg_cmd(paths: dict[str, Any]) -> list[str]:
    """Начало любой команды ffmpeg замерщика: ffmpeg из `paths.yaml` (ffmpeg-full, D12), лог с итогами без прогресса."""
    return [paths["ffmpeg"], "-nostats", "-hide_banner", "-v", "info"]


class FfmpegError(RuntimeError):
    """ffmpeg не запустился, не уложился во время или вернул ошибку."""


def run_ffmpeg(cmd: list[str], timeout: int, label: str) -> None:
    """Запускает команду ffmpeg без ввода; `label` — что собирали, он идёт в начало сообщения."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FfmpegError(f"{label}: ffmpeg не отработал: {exc}") from exc
    if proc.returncode != 0:
        tail = proc.stderr.strip().splitlines()[-1:] or [""]
        raise FfmpegError(f"{label}: ffmpeg код {proc.returncode}: {tail[0][:300]}")


def loudness(
    paths: dict[str, Any],
    media: Path,
    start: float | None = None,
    length: float | None = None,
    timeout: int = 600,
) -> dict[str, Any]:
    """{"lufs", "lra", "true_peak", "reason"} всего файла или отрезка [start, start+length].

    Числа None: отрезок короче 0,4 с или тишина (`reason` None), либо ffmpeg не отработал
    (`reason` — почему: «не отработал: ...»).
    """
    empty: dict[str, Any] = {"lufs": None, "lra": None, "true_peak": None, "reason": None}
    if length is not None and length < MIN_SEGMENT_S:
        return empty
    cmd = ffmpeg_cmd(paths)
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if length is not None:
        cmd += ["-t", f"{length:.3f}"]
    cmd += ["-i", str(media), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return {**empty, "reason": f"не отработал: ebur128 не уложился в {timeout} с"}
    except OSError as exc:
        return {**empty, "reason": f"не отработал: ffmpeg не запустился: {exc}"}
    if proc.returncode != 0:
        tail = proc.stderr.strip().splitlines()[-1:] or [""]
        return {**empty, "reason": f"не отработал: ffmpeg код {proc.returncode}: {tail[0][:200]}"}
    summary = proc.stderr.rsplit("Summary:", 1)[-1] if "Summary:" in proc.stderr else ""
    i_match = _I_RE.search(summary)
    if i_match is None:
        return {**empty, "reason": "не отработал: ebur128 не вывел итог (фильтра нет в ffmpeg?)"}
    lufs = _num(i_match.group(1))
    if lufs is None or lufs <= SILENCE_LUFS:
        return empty  # тишина: ebur128 отработал, слышать нечего
    lra = _num(m.group(1)) if (m := _LRA_RE.search(summary)) else None
    peak = _num(m.group(1)) if (m := _PEAK_RE.search(summary)) else None
    return {"lufs": lufs, "lra": lra, "true_peak": peak, "reason": None}


def windows(duration: float, size: float = WINDOW_S) -> list[tuple[float, float]]:
    """Окна по `size` с; хвост короче половины окна присоединяется к последнему."""
    out: list[tuple[float, float]] = []
    t = 0.0
    while t < duration - 1e-9:
        out.append((t, min(t + size, duration)))
        t += size
    if len(out) > 1 and out[-1][1] - out[-1][0] < size / 2:
        tail = out.pop()
        out[-1] = (out[-1][0], tail[1])
    return out


def segment_loudness(
    paths: dict[str, Any], media: Path, segments: list[tuple[float, float]], workers: int = 4
) -> list[float | None]:
    """Интегральная громкость каждого отрезка (start, end); порядок сохраняется."""

    def one(seg: tuple[float, float]) -> float | None:
        return loudness(paths, media, seg[0], seg[1] - seg[0])["lufs"]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, segments))


ENVELOPE_RATE = 16000  # частота, к которой приводится звук перед замером огибающей
ENVELOPE_BAND_HZ = (120, 4000)  # полоса речи: гул и шипение за её пределами порог не двигают
_RMS_RE = re.compile(r"lavfi\.astats\.Overall\.RMS_level=(-?[\d.]+|-inf|inf|nan)")
FLOOR_DB = -120.0  # цифровая тишина (-inf) в огибающей


def rms_envelope(
    paths: dict[str, Any], media: Path, window_s: float = 0.05, timeout: int = 600
) -> list[float] | None:
    """RMS в дБ по окнам `window_s` (в полосе речи); None, если ffmpeg не отработал."""
    n = max(int(ENVELOPE_RATE * window_s), 1)
    lo, hi = ENVELOPE_BAND_HZ
    chain = (
        f"aresample={ENVELOPE_RATE},aformat=channel_layouts=mono,highpass=f={lo},lowpass=f={hi},"
        f"asetnsamples=n={n}:p=0,astats=metadata=1:reset=1,"
        "ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-"
    )
    cmd = [*ffmpeg_cmd(paths), "-i", str(media), "-vn", "-af", chain, "-f", "null", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    out = []
    for m in _RMS_RE.finditer(proc.stdout):
        try:
            v = float(m.group(1))
        except ValueError:
            v = FLOOR_DB
        out.append(FLOOR_DB if math.isnan(v) else max(v, FLOOR_DB))
    return out or None


def percentile(values: list[float], q: float) -> float:
    """Перцентиль `q` (0–100) с линейной интерполяцией."""
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def quiet_spans(
    paths: dict[str, Any],
    media: Path,
    duration: float,
    *,
    floor_db: float,
    margin_db: float,
    speech_gap_db: float,
    window_s: float,
    min_s: float,
) -> dict[str, Any] | None:
    """Паузы по огибающей громкости: тише порога дольше `min_s`. Порог = уровень шума (10-й
    перцентиль окон) + `margin_db`, но не ниже `floor_db` и не выше уровня речи (90-й перцентиль)
    минус `speech_gap_db`. Peak-детектор `silencedetect` на шумной записи пауз не видит: шум
    выше любого разумного порога. Возвращает {spans, noise_db, speech_db, threshold_db, bound} или None."""
    env = rms_envelope(paths, media, window_s)
    if env is None:
        return None
    noise = percentile(env, 10)
    speech = percentile(env, 90)
    lower = max(noise + margin_db, floor_db)
    threshold = min(lower, speech - speech_gap_db)
    if lower > speech - speech_gap_db:
        bound = "speech_gap"
    elif noise + margin_db >= floor_db:
        bound = "noise"
    else:
        bound = "floor"
    spans: list[tuple[float, float]] = []
    start: int | None = None
    for i, level in enumerate([*env, 0.0]):  # последний «громкий» элемент закрывает хвост
        if level < threshold and i < len(env):
            if start is None:
                start = i
            continue
        if start is not None:
            a, b = start * window_s, min(i * window_s, duration)
            if b - a >= min_s - 1e-9:
                spans.append((a, b))
            start = None
    return {
        "spans": spans,
        "noise_db": round(noise, 1),
        "speech_db": round(speech, 1),
        "threshold_db": round(threshold, 1),
        "bound": bound,  # что решило порог: noise (шум + запас) | floor (silence_db) | speech_gap
    }


# ключ `config/cut.yaml`, которым определяется пауза → параметр `quiet_spans`: единственная таблица
PAUSE_PARAMS = {
    "silence_db": "floor_db",
    "silence_min_s": "min_s",
    "silence_margin_db": "margin_db",
    "silence_window_s": "window_s",
    "silence_speech_gap_db": "speech_gap_db",
}
PAUSE_KEYS = tuple(PAUSE_PARAMS)  # их же пишет профиль


def pause_spans(
    paths: dict[str, Any], media: Path, duration: float, cfg: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """Паузы по порогам `config/cut.yaml` (или `cfg` с `--set`): единственное определение паузы
    для `cut` и `measure` (а через него `qa`, образцов и профиля)."""
    cfg = cfg if cfg is not None else config.load_cut()
    return quiet_spans(paths, media, duration, **{p: cfg[k] for k, p in PAUSE_PARAMS.items()})


def subtract(
    span: tuple[float, float], cuts: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Отрезок без тихих мест: [(от, до), ...]."""
    pieces = [span]
    for c_start, c_end in cuts:
        nxt: list[tuple[float, float]] = []
        for a, b in pieces:
            if c_end <= a or c_start >= b:
                nxt.append((a, b))
                continue
            if c_start > a:
                nxt.append((a, c_start))
            if c_end < b:
                nxt.append((c_end, b))
        pieces = nxt
    return pieces
