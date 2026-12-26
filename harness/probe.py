"""ffprobe: длительность, размер кадра (с учётом поворота), fps, наличие дорожек."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


class ProbeError(RuntimeError):
    pass


def _fps(stream: dict[str, Any]) -> float | None:
    for key in ("avg_frame_rate", "r_frame_rate"):
        num, _, den = str(stream.get(key) or "0/0").partition("/")
        try:
            if float(den or 1) and float(num) > 0:
                return round(float(num) / float(den or 1), 3)
        except ValueError:
            continue
    return None


def _rotation(stream: dict[str, Any]) -> int:
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            return round(float(side["rotation"])) % 360
    return 0


def _tag(stream: dict[str, Any], key: str) -> str | None:
    value = stream.get(key)
    return None if value in (None, "", "unknown") else str(value)


def probe(paths: dict[str, Any], video: Path, timeout: int = 120) -> dict[str, Any]:
    """Поля: duration_s, video_duration_s (None, если поток её не знает), video_offset_s (на сколько
    картинка начинается позже файла), width/height (как видит зритель, после поворота), fps,
    rotation, has_audio.

    Для `ingest`: video_codec, pix_fmt, color_transfer/color_primaries/color_space (None, если не
    размечены), audio_codec (None, если дорожки нет).
    """
    cmd = [
        paths["ffprobe"],
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(video),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ProbeError(f"ffprobe не отработал: {exc}") from exc
    if proc.returncode != 0:
        raise ProbeError(f"ffprobe код {proc.returncode}: {proc.stderr.strip()[:200]}")
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ProbeError("ffprobe вернул не JSON") from exc
    streams = data.get("streams") or []
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise ProbeError("в файле нет видеодорожки")
    width, height = int(video_stream["width"]), int(video_stream["height"])
    rotation = _rotation(video_stream)
    if rotation in (90, 270):
        width, height = height, width
    container = data.get("format") or {}
    duration = container.get("duration") or video_stream.get("duration")
    if duration is None:
        raise ProbeError("ffprobe не знает длительность")
    # ffmpeg отсчитывает время от старта файла — самой ранней из дорожек
    offset = float(video_stream.get("start_time") or 0) - float(container.get("start_time") or 0)
    return {
        "duration_s": round(float(duration), 3),
        # длина именно картинки: `duration_s` — по самой длинной дорожке
        "video_duration_s": float(video_stream["duration"]) if video_stream.get("duration") else None,
        "video_offset_s": offset,
        "width": width,
        "height": height,
        "fps": _fps(video_stream),
        "rotation": rotation,
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
        "video_codec": video_stream.get("codec_name"),
        "pix_fmt": video_stream.get("pix_fmt"),
        "color_transfer": _tag(video_stream, "color_transfer"),
        "color_primaries": _tag(video_stream, "color_primaries"),
        "color_space": _tag(video_stream, "color_space"),
        "audio_codec": next(
            (s.get("codec_name") for s in streams if s.get("codec_type") == "audio"), None
        ),
    }
