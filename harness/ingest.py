"""`harness ingest`: запись с телефона → `source.mp4` (вертикальный SDR BT.709, 30 кадров/с, H.264 + AAC).

Поворот из метаданных применяется (ffmpeg поворачивает сам при перекодировании), HDR (HLG, PQ,
Dolby Vision по базовому слою HLG) переводится в SDR фильтрами `zscale` + `tonemap` ffmpeg-full
(D6; `libplacebo` не нужен, ему требуется Vulkan), 59,94 кадра/с приводятся к 30. Запись, которая
уже SDR, 30 кадров/с, без поворота и в H.264, проходит без перекодирования картинки.
Рядом с записью ничего не пишется: результат — только в `dest`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from harness import audio, probe

TARGET_FPS = 30
FPS_TOLERANCE = 0.01
HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}
# HLG/PQ → линейный свет → BT.709 → tonemap → BT.709 SDR. npl=100: белый SDR = 100 нит.
# SDR с метками BT.2020 (передача bt709/2020_10): только смена основных цветов, без tonemap.
PRIMARIES_CHAIN = "zscale=primaries=bt709:matrix=bt709:transfer=bt709,format=yuv420p"
TONEMAP_CHAIN = (
    "zscale=transfer=linear:npl=100,format=gbrpf32le,zscale=primaries=bt709,"
    "tonemap=tonemap=hable:desat=0,"
    "zscale=transfer=bt709:matrix=bt709:primaries=bt709:range=tv,format=yuv420p"
)


def is_hdr(info: dict[str, Any]) -> bool:
    """HDR — только по передаче (HLG, PQ); метка основных цветов bt2020 одна его не делает."""
    return info.get("color_transfer") in HDR_TRANSFERS


def is_wide_sdr(info: dict[str, Any]) -> bool:
    return not is_hdr(info) and info.get("color_primaries") == "bt2020"


def needs_video_encode(info: dict[str, Any]) -> list[str]:
    """Почему картинку нельзя пропустить как есть (пустой список — можно)."""
    reasons: list[str] = []
    if is_hdr(info):
        reasons.append("HDR → SDR BT.709")
    elif is_wide_sdr(info):
        reasons.append("SDR BT.2020 → BT.709")
    fps = info.get("fps")
    if fps is None or abs(fps - TARGET_FPS) > FPS_TOLERANCE:
        reasons.append(f"{fps} → {TARGET_FPS} кадров/с")
    if info.get("rotation"):
        reasons.append(f"поворот {info['rotation']}°")
    if info.get("video_codec") != "h264" or info.get("pix_fmt") != "yuv420p":
        reasons.append(f"{info.get('video_codec')}/{info.get('pix_fmt')} → h264/yuv420p")
    return reasons


def video_filter(info: dict[str, Any]) -> str:
    chain: list[str] = []
    if is_hdr(info):
        chain.append(TONEMAP_CHAIN)
    elif is_wide_sdr(info):
        chain.append(PRIMARIES_CHAIN)
    chain.append(f"fps={TARGET_FPS}")
    chain.append("format=yuv420p")
    return ",".join(chain)


def build_cmd(paths: dict[str, Any], src: Path, dest: Path, info: dict[str, Any]) -> list[str]:
    reasons = needs_video_encode(info)
    cmd = [*audio.ffmpeg_cmd(paths), "-y", "-i", str(src), "-map", "0:v:0"]
    if info.get("has_audio"):
        cmd += ["-map", "0:a:0"]
    if reasons:
        cmd += [
            "-vf", video_filter(info),
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv", "-r", str(TARGET_FPS),
        ]  # fmt: skip
    else:
        cmd += ["-c:v", "copy"]
    if info.get("has_audio"):
        cmd += audio.AAC_ARGS
    cmd += ["-movflags", "+faststart", "-map_metadata", "-1", "-map_chapters", "-1", str(dest)]
    return cmd


def ingest(paths: dict[str, Any], src: Path, dest: Path, timeout: int = 3600) -> dict[str, Any]:
    """Пишет `dest` (файл `.mp4`); возвращает {"info": как у probe, "reencoded": [причины]}."""
    info = probe.probe(paths, src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(paths, src, dest, info)
    audio.run_ffmpeg(cmd, timeout, "ingest")
    return {"info": info, "reencoded": needs_video_encode(info)}
