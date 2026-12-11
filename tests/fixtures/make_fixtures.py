"""Синтетические фикстуры: `talk_raw.mp4` (говорящая голова) и `reel_ref.mp4` (образец).

Голос — `say -v Milena`. Аудио собирается сэмпл в сэмпл из кусков, выровненных по кадрам
(30 fps), поэтому паузы и границы планов в `fixtures.json` — построенные, а не измеренные.
Тяжёлые mp4 пишутся в `tests/fixtures/out/` (в .gitignore); в git — скрипт и `fixtures.json`.

    uv run python tests/fixtures/make_fixtures.py [--out-dir DIR] [--json PATH]
"""

from __future__ import annotations

import argparse
import array
import json
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from harness import config

FPS = 30
WIDTH, HEIGHT = 1080, 1920
RATE = 48000
SPF = RATE // FPS  # сэмплов в кадре
VOICE = "Milena"
SILENCE_THRESHOLD = 300  # ~ -40 dBFS: обрезка тишины по краям речи от say
LEAD_FRAMES = 9
GAP_FRAMES = 9
PAUSE_FRAMES = 36  # 1,2 с
FILLER_FRAMES = 15  # 0,5 с
TAKE1_FRAMES = 30  # первый дубль оборван на 1,0 с
TAKE_TEXT = "Это очень важная короткая фраза"
FILLER_CANDIDATES = ("э-э", "э-э-э", "эээ")
INTRO_TEXT = "Привет друзья сегодня покажу монтаж"
OUTRO_TEXT = "Спасибо за внимание"
PLANS = (("red", "0xE02020", 60), ("green", "0x20C040", 90), ("blue", "0x2040E0", 45))
REF_TARGET_LUFS = -14.0
TALK_BG = "0x203040"


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:3])}… код {proc.returncode}: {proc.stderr[-400:]}")
    return proc


def read_wav(path: Path) -> array.array:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2
        samples = array.array("h")
        samples.frombytes(w.readframes(w.getnframes()))
    return samples


def write_wav(path: Path, samples: array.array) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.tobytes())


def synth(ffmpeg: str, text: str, tmp: Path, name: str) -> array.array:
    """Речь Milena → моно 48 кГц, без тишины по краям, длина — целое число кадров (с добивкой)."""
    aiff, wav = tmp / f"{name}.aiff", tmp / f"{name}.wav"
    run(["say", "-v", VOICE, "-o", str(aiff), text])
    run([ffmpeg, "-v", "error", "-y", "-i", str(aiff), "-ar", str(RATE), "-ac", "1", str(wav)])
    s = read_wav(wav)
    start = next(i for i, v in enumerate(s) if abs(v) >= SILENCE_THRESHOLD)
    end = len(s) - next(i for i, v in enumerate(reversed(s)) if abs(v) >= SILENCE_THRESHOLD)
    s = s[start:end]
    frames = -(-len(s) // SPF)
    s.extend([0] * (frames * SPF - len(s)))
    return s


def silence(frames: int) -> array.array:
    return array.array("h", [0] * (frames * SPF))


def t(frames: int) -> float:
    return round(frames / FPS, 4)


def build_talk(ffmpeg: str, out_dir: Path, tmp: Path) -> dict:
    intro = synth(ffmpeg, INTRO_TEXT, tmp, "intro")
    outro = synth(ffmpeg, OUTRO_TEXT, tmp, "outro")
    take = synth(ffmpeg, TAKE_TEXT, tmp, "take")
    filler = None
    for i, text in enumerate(FILLER_CANDIDATES):
        cand = synth(ffmpeg, text, tmp, f"filler{i}")
        if len(cand) >= FILLER_FRAMES * SPF:
            filler = cand[: FILLER_FRAMES * SPF]
            break
    if filler is None:
        raise RuntimeError("не нашлась вставка «э-э» длиной 0,5 с")
    take1 = take[: TAKE1_FRAMES * SPF]

    audio = array.array("h")
    parts = [
        ("lead", silence(LEAD_FRAMES), ""),
        ("intro", intro, INTRO_TEXT),
        ("pause1", silence(PAUSE_FRAMES), ""),
        ("filler", filler, "э-э"),
        ("take1", take1, TAKE_TEXT),
        ("gap", silence(GAP_FRAMES), ""),
        ("take2", take, TAKE_TEXT),
        ("pause2", silence(PAUSE_FRAMES), ""),
        ("outro", outro, OUTRO_TEXT),
        ("tail", silence(LEAD_FRAMES), ""),
    ]
    cursor = 0
    segments = {}
    for name, samples, text in parts:
        frames = len(samples) // SPF
        segments[name] = {"start": t(cursor), "end": t(cursor + frames), "text": text}
        audio.extend(samples)
        cursor += frames
    total_frames = cursor

    wav = tmp / "talk.wav"
    write_wav(wav, audio)
    out = out_dir / "talk_raw.mp4"
    run(
        [
            ffmpeg, "-v", "error", "-y",
            "-f", "lavfi", "-i", f"color=c={TALK_BG}:s={WIDTH}x{HEIGHT}:r={FPS}",
            "-i", str(wav),
            "-frames:v", str(total_frames),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
            "-g", str(FPS), "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
            str(out),
        ]
    )  # fmt: skip
    return {
        "file": "talk_raw.mp4",
        "voice": VOICE,
        "duration_s": t(total_frames),
        "pauses": [
            {
                "name": n,
                "start": segments[n]["start"],
                "end": segments[n]["end"],
                "duration": round(segments[n]["end"] - segments[n]["start"], 4),
            }
            for n in ("pause1", "pause2")
        ],
        "filler": segments["filler"],
        "takes": {
            "phrase": TAKE_TEXT,
            "words": len(TAKE_TEXT.split()),
            "first_aborted": segments["take1"],
            "second_full": segments["take2"],
        },
        "segments": segments,
        "silencedetect": {"noise_db": -40, "min_duration_s": 1.0},
    }


def measure_lufs(ffmpeg: str, wav_or_media: Path) -> float:
    proc = run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-i",
            str(wav_or_media),
            "-af",
            "ebur128",
            "-f",
            "null",
            "-",
        ]
    )
    last = re.findall(r"I:\s+(-?\d+\.\d+) LUFS", proc.stderr)
    return float(last[-1])


def build_ref(ffmpeg: str, out_dir: Path, tmp: Path) -> dict:
    total_frames = sum(n for _, _, n in PLANS)
    duration = total_frames / FPS
    unit = tmp / "unit.wav"
    run(
        [
            ffmpeg, "-v", "error", "-y",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={RATE}:duration={duration}",
            "-ac", "1", "-c:a", "pcm_s16le", str(unit),
        ]
    )  # fmt: skip
    gain = round(REF_TARGET_LUFS - measure_lufs(ffmpeg, unit), 2)
    inputs, labels = [], []
    for i, (_, color, frames) in enumerate(PLANS):
        inputs += [
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={WIDTH}x{HEIGHT}:r={FPS}:d={frames / FPS}",
        ]
        labels.append(f"[{i}:v]")
    inputs += ["-i", str(unit)]
    out = out_dir / "reel_ref.mp4"
    run(
        [
            ffmpeg, "-v", "error", "-y", *inputs,
            "-filter_complex",
            (
                f"{''.join(labels)}concat=n={len(PLANS)}:v=1:a=0,format=yuv420p[v];"
                f"[{len(PLANS)}:a]volume={gain}dB[a]"
            ),
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-g", str(FPS),
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out),
        ]
    )  # fmt: skip
    plans, cursor = [], 0
    for name, color, frames in PLANS:
        plans.append({"name": name, "color": color, "start": t(cursor), "end": t(cursor + frames)})
        cursor += frames
    return {
        "file": "reel_ref.mp4",
        "duration_s": t(total_frames),
        "plans": plans,
        "cuts": [p["start"] for p in plans[1:]],
        "tone_hz": 440,
        "loudness_lufs": REF_TARGET_LUFS,
        "loudness_tolerance_lu": 0.5,
    }


def build(out_dir: Path, json_path: Path) -> dict:
    ffmpeg = config.load_paths()["ffmpeg"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpname:
        tmp = Path(tmpname)
        data = {
            "fps": FPS,
            "width": WIDTH,
            "height": HEIGHT,
            "talk_raw": build_talk(ffmpeg, out_dir, tmp),
            "reel_ref": build_ref(ffmpeg, out_dir, tmp),
        }
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE / "out")
    parser.add_argument("--json", type=Path, default=HERE / "fixtures.json")
    args = parser.parse_args()
    data = build(args.out_dir, args.json)
    print(
        f"talk_raw.mp4 {data['talk_raw']['duration_s']} с, reel_ref.mp4 {data['reel_ref']['duration_s']} с -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
