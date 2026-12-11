"""Замерщик: числа о ролике — планы, речь, громкость, текст с экрана, первые 3 секунды.

Схема JSON — `SCHEMA_VERSION`; её читают `qa` (этап 4) и `report` (этап 7). Поле, которое
не удалось измерить, — `null`, а причина лежит в `reason` своего раздела.
"""

from __future__ import annotations

import re
import statistics
import subprocess
from itertools import pairwise
from pathlib import Path
from typing import Any

from harness import audio, probe, transcribe

SCHEMA_VERSION = 1
SCDET_THRESHOLD = (
    4  # порог scdet (0..100): у рилсов архива переходы-растворы дают 4–7, жёсткие — 13+
)
SCDET_WIDTH = 320  # кадр для scdet уменьшается: так в разы быстрее, а склейки видны
MIN_SHOT_S = 0.25  # две склейки ближе друг к другу — одна
PAUSE_S = 1.0  # пауза больше этой делит речь на блоки
HOOK_S = 3.0
SENTENCE_END = (".", "!", "?", "…")  # знаки конца фразы
_CLOSERS = " \t\r\n»”\"')"  # пробелы и закрывающие кавычки/скобки после знака конца
_SCD_RE = re.compile(r"lavfi\.scd\.score:\s*([\d.]+),\s*lavfi\.scd\.time:\s*([\d.]+)")
WORD_RE = re.compile(r"\w+(?:[-’']\w+)*")


def fold(word: str) -> str:
    """Слово для сравнения: нижний регистр, ё как е (одна свёртка для `cut` и `qa`)."""
    return word.lower().replace("ё", "е")


def ends_sentence(text: str) -> bool:
    """Текст заканчивается знаком конца фразы (за ним допустимы закрывающие кавычки и скобки)."""
    return text.rstrip(_CLOSERS).endswith(SENTENCE_END)


def _r(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


# --- планы ---------------------------------------------------------------------------------


def detect_cuts(paths: dict[str, Any], video: Path, timeout: int = 1800) -> list[float]:
    vf = f"scale={SCDET_WIDTH}:-2,format=yuv420p,scdet=t={SCDET_THRESHOLD}"
    cmd = [*audio.ffmpeg_cmd(paths), "-i", str(video), "-vf", vf, "-an", "-f", "null", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffmpeg scdet: не уложился в {timeout} с") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg scdet: код {proc.returncode}: {proc.stderr.strip()[-200:]}")
    cuts: list[float] = []
    for m in _SCD_RE.finditer(proc.stderr):
        t = float(m.group(2))
        if t > MIN_SHOT_S and (not cuts or t - cuts[-1] >= MIN_SHOT_S):
            cuts.append(t)
    return cuts


def shots_section(cuts: list[float], duration: float) -> dict[str, Any]:
    edges = [0.0, *[c for c in cuts if c < duration - MIN_SHOT_S], duration]
    lengths = [b - a for a, b in pairwise(edges)]
    return {
        "count": len(lengths),
        "median_s": _r(statistics.median(lengths)),
        "mean_s": _r(statistics.fmean(lengths)),
        "per_minute": _r(len(lengths) / duration * 60, 2) if duration > 0 else None,
        "cuts_s": [_r(c) for c in edges[1:-1]],
        "reason": None,
    }


# --- речь ----------------------------------------------------------------------------------


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text))


def speech_blocks(units: list[tuple[float, float, float]]) -> list[dict[str, Any]]:
    """Единицы речи (начало, конец, слов) → блоки: речь между паузами длиннее PAUSE_S."""
    blocks: list[dict[str, Any]] = []
    for start, end, n in sorted(units):
        if blocks and start - blocks[-1]["end"] <= PAUSE_S:
            blocks[-1]["end"] = max(blocks[-1]["end"], end)
            blocks[-1]["words"] += n
        else:
            blocks.append({"start": start, "end": end, "words": n})
    return blocks


# «Где звучит речь» для доли речи в окне громкости считается по самим словам, без вычитания пауз
# огибающей: порог огибающей отсчитывается от шума записи, и провал громкости внутри речи сам
# уходил бы под него и прятал окно. Слова склеиваются, если зазор между ними не больше этого
# значения; полутихие окна отсекает относительный порог `ebur128` (−10 LU) в самом замере окна.
VOICED_GAP_S = 0.5


def merge_spans(spans: list[tuple[float, float]], gap: float = 0.25) -> list[tuple[float, float]]:
    """Отрезки по возрастанию; соседние, между которыми зазор не больше `gap` с, сливаются."""
    out: list[tuple[float, float]] = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def speech_share(window: tuple[float, float], voiced: list[Any]) -> float:
    """Доля окна (0..1), на которую приходятся слова."""
    start, end = window
    if end <= start:
        return 0.0
    covered = sum(max(0.0, min(end, float(b)) - max(start, float(a))) for a, b in voiced)
    return min(1.0, covered / (end - start))


def _empty_speech(reason: str) -> dict[str, Any]:
    return {
        "source": None,
        "language": None,
        "words": None,
        "wpm_total": None,
        "wpm_speech": None,
        "speech_s": None,
        "start_s": None,
        "end_s": None,
        "blocks": [],
        "voiced": [],
        "reason": reason,
    }


def _without_silence(
    units: list[tuple[float, float, float]], quiet: list[tuple[float, float]]
) -> list[tuple[float, float, float]]:
    """Whisper растягивает слова через паузы: из каждой единицы вычитаются тихие места звука.

    Слова считаются по длине оставшихся кусков; единица целиком в тишине (галлюцинация) отпадает.
    """
    out: list[tuple[float, float, float]] = []
    for start, end, n in units:
        pieces = audio.subtract((start, end), quiet)
        total = sum(b - a for a, b in pieces)
        out += [(a, b, n * (b - a) / total) for a, b in pieces if total > 0 and b > a]
    return out


def speech_section(
    sidecars: transcribe.Sidecars,
    duration: float,
    quiet: list[tuple[float, float]] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    notes: list[str] = []
    units: list[tuple[float, float, float]] = []
    language = None
    try:
        if sidecars.words is not None:
            doc = transcribe.read_words(sidecars.words)
            language = doc.get("language")
            source = "words.json"
            units = [
                (float(w["start"]), float(w["end"]), 1)
                for w in doc["words"]
                if WORD_RE.search(str(w.get("w", ""))) and w.get("end") is not None
            ]
        elif sidecars.srt is not None:
            source = "srt"
            units = [
                (c["start"], c["end"], count_words(c["text"]))
                for c in transcribe.read_srt(sidecars.srt)
            ]
            units = [u for u in units if u[2] > 0]
        else:
            return _empty_speech("нет ни .words.json, ни .srt"), notes
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return _empty_speech(f"слова не прочитались: {exc}"), notes
    if not units:
        return _empty_speech("речи в записи не найдено"), notes
    heard = units  # слова до вычитания пауз огибающей: по ним считается `voiced`
    if quiet:
        units = _without_silence(units, quiet)
        if not units:
            return _empty_speech("все слова пришлись на тишину"), notes
    elif quiet is None:
        notes.append("тихие места не определились: время речи взято по таймкодам слов")
    blocks = speech_blocks(units)
    words = round(sum(n for _, _, n in units))
    speech_s = sum(b["end"] - b["start"] for b in blocks)
    covered = duration * sidecars.coverage
    if sidecars.coverage < 1:
        notes.append("слова посчитаны не по всему файлу: темп считается по покрытой части")
    section = {
        "source": source,
        "language": language,
        "words": words,
        "wpm_total": _r(words / covered * 60, 1) if covered > 0 else None,
        "wpm_speech": _r(words / speech_s * 60, 1) if speech_s > 0 else None,
        "speech_s": _r(speech_s),
        "start_s": _r(blocks[0]["start"]),
        "end_s": _r(blocks[-1]["end"]),
        "blocks": [
            {"start": _r(b["start"]), "end": _r(b["end"]), "words": round(b["words"], 1)}
            for b in blocks
        ],
        # где звучат слова (по таймкодам, паузы огибающей не вычитаются): доля речи в окне громкости
        "voiced": [
            [_r(a), _r(b)] for a, b in merge_spans([(u[0], u[1]) for u in heard], VOICED_GAP_S)
        ],
        "reason": None,
    }
    return section, notes


# --- громкость -----------------------------------------------------------------------------


def _spread(levels: list[float | None]) -> float | None:
    valid = [v for v in levels if v is not None]
    return _r(max(valid) - min(valid), 1) if len(valid) >= 2 else None


def loudness_section(
    paths: dict[str, Any], video: Path, duration: float, speech: dict[str, Any], has_audio: bool
) -> dict[str, Any]:
    if not has_audio:
        return {
            "integrated_lufs": None,
            "true_peak_dbtp": None,
            "lra_lu": None,
            "blocks": [],
            "block_spread_lu": None,
            "windows": [],
            "window_spread_lu": None,
            "reason": "у видео нет звуковой дорожки",
        }
    whole = audio.loudness(paths, video)
    if whole["reason"]:
        reason = f"громкость не измерена, {whole['reason']}"
    else:
        reason = None if whole["lufs"] is not None else "звук есть, но это тишина"
    blocks = [(b["start"], b["end"]) for b in speech["blocks"]]
    wins = audio.windows(duration)
    levels = (
        audio.segment_loudness(paths, video, blocks + wins) if whole["lufs"] is not None else []
    )
    block_levels, win_levels = levels[: len(blocks)], levels[len(blocks) :]
    voiced = speech.get("voiced") or [[b["start"], b["end"]] for b in speech["blocks"]]
    return {
        "integrated_lufs": _r(whole["lufs"], 1),
        "true_peak_dbtp": _r(whole["true_peak"], 1),
        "lra_lu": _r(whole["lra"], 1),
        "blocks": [
            {"start": s, "end": e, "lufs": _r(v, 1)} for (s, e), v in zip(blocks, block_levels)
        ],
        "block_spread_lu": _spread(block_levels),
        "windows": [
            {
                "start": _r(s),
                "end": _r(e),
                "lufs": _r(v, 1),
                "speech_share": _r(speech_share((s, e), voiced), 2),
            }
            for (s, e), v in zip(wins, win_levels)
        ],
        "window_spread_lu": _spread(win_levels),
        "reason": reason,
    }


# --- текст с экрана ------------------------------------------------------------------------


def _weighted_median(pairs: list[tuple[float, float]]) -> float | None:
    """Медиана значений с весами (значение, вес)."""
    if not pairs:
        return None
    pairs = sorted(pairs)
    half = sum(w for _, w in pairs) / 2
    acc = 0.0
    for value, weight in pairs:
        acc += weight
        if acc >= half:
            return value
    return pairs[-1][0]


def _zone(y: float) -> str:
    return "верх" if y < 1 / 3 else "середина" if y < 2 / 3 else "низ"


def text_intervals(doc: dict[str, Any], duration: float) -> list[tuple[float, float, list[float]]]:
    """(от, до, высоты центров строк) на каждый кадр с текстом; кадр держится до следующего."""
    frames = sorted(doc["frames"], key=lambda f: float(f["t"]))
    out = []
    for i, frame in enumerate(frames):
        start = 0.0 if i == 0 else float(frame["t"])
        end = float(frames[i + 1]["t"]) if i + 1 < len(frames) else duration
        centers = [
            (line["box"][1] + line["box"][3]) / 2
            for line in frame.get("lines") or []
            if str(line.get("text", "")).strip()
        ]
        if end > start and centers:
            out.append((start, min(end, duration), centers))
    return out


def text_section(
    sidecars: transcribe.Sidecars, duration: float
) -> tuple[dict[str, Any], list[tuple[float, float, list[float]]]]:
    def empty(reason: str) -> dict[str, Any]:
        return {"share": None, "zone": None, "center_y": None, "reason": reason}

    if sidecars.frames is None:
        return empty("нет .frames.json"), []
    try:
        doc = transcribe.read_frames(sidecars.frames)
        intervals = text_intervals(doc, duration)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        return empty(f".frames.json не прочитался: {exc}"), []
    if not doc.get("ocr", True):
        return empty("текст на экране не распознавался (кадры без OCR)"), []
    covered = sum(b - a for a, b, _ in intervals)
    weighted = [(y, (b - a) / len(c)) for a, b, c in intervals for y in c]
    center = _weighted_median(weighted)
    return {
        "share": _r(covered / duration, 3) if duration > 0 else None,
        "zone": _zone(center) if center is not None else None,
        "center_y": _r(center, 3),
        "reason": None,
    }, intervals


# --- первые 3 секунды ----------------------------------------------------------------------


def hook_section(
    cuts: list[float],
    speech: dict[str, Any],
    text: dict[str, Any],
    intervals: list[tuple[float, float, list[float]]],
    window_s: float = HOOK_S,
) -> dict[str, Any]:
    start = speech["start_s"]
    return {
        "window_s": window_s,
        "shot_changes": sum(1 for c in cuts if c < window_s),
        "has_text": (
            None if text["share"] is None else any(a < window_s and b > 0 for a, b, _ in intervals)
        ),
        "speech_start_s": start,
        "speech_in_window": None if speech["reason"] else (start is not None and start < window_s),
    }


# --- один ролик ----------------------------------------------------------------------------


def measure_video(
    paths: dict[str, Any],
    video: Path,
    *,
    work_dir: Path,
    language: str | None = None,
    use_speech: bool = True,
    use_ocr: bool = True,
    hook_window_s: float = HOOK_S,
    sidecars: transcribe.Sidecars | None = None,
) -> dict[str, Any]:
    """Замер одного видео. Рядом с `video` ничего не пишется (работа — в `work_dir`).

    `sidecars` — уже найденные слова и кадры (их готовит вызывающий, например `qa`): тогда
    расшифровка и кадры не запускаются второй раз.
    """
    info = probe.probe(paths, video)
    duration = info["duration_s"]
    if sidecars is None:
        sidecars = transcribe.prepare(
            paths,
            video,
            work_dir,
            language=language,
            want_words=use_speech and info["has_audio"],
            want_frames=use_ocr,
        )
    notes = list(sidecars.notes)
    cuts = detect_cuts(paths, video)
    if not info["has_audio"]:
        speech = _empty_speech("у видео нет звуковой дорожки")
    elif not use_speech:
        speech = _empty_speech("речь не замерялась (--no-speech)")
    else:
        found = audio.pause_spans(paths, video, duration)  # то же определение паузы, что у cut
        quiet = None if found is None else found["spans"]
        speech, speech_notes = speech_section(sidecars, duration, quiet)
        notes += speech_notes
        if speech["reason"] and any("расшифровка не получилась" in n for n in notes):
            speech["reason"] += " (см. notes)"
    if use_ocr:
        text, intervals = text_section(sidecars, duration)
    else:
        text, intervals = (
            {
                "share": None,
                "zone": None,
                "center_y": None,
                "reason": "текст не замерялся (--no-ocr)",
            },
            [],
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "source": video.name,
        "duration_s": duration,
        "width": info["width"],
        "height": info["height"],
        "fps": info["fps"],
        "has_audio": info["has_audio"],
        "shots": shots_section(cuts, duration),
        "speech": speech,
        "loudness": loudness_section(paths, video, duration, speech, info["has_audio"]),
        "text": text,
        "hook": hook_section(cuts, speech, text, intervals, hook_window_s),
        "notes": notes,
    }
