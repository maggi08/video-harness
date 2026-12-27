"""Проверка на статику: какие смены картинки из таймлайна действительно видны в готовом ролике.

Таймлайну на слово не верят. Смена крупности подтверждается сравнением кадров ролика с теми же
кадрами базовой картинки (`rough.mp4`) при масштабе до и после смены: медленный наезд по соседним
кадрам не виден. Край вставки — тем же сравнением: по одну сторону кадр ролика похож на базовую
картинку, по другую нет; между двумя вставками, как и склейка, — скачком между соседними кадрами
ролика. Строки с нашим
текстом в сравнении не участвуют: смена субтитров сменой картинки не считается.
"""

from __future__ import annotations

import itertools
import statistics
import tempfile
from pathlib import Path
from typing import Any

from harness import audio, placement, timeline, vision, zoom

GRID = (108, 192)  # сетка сравнения
BASE_GRID = (270, 480)  # базовая картинка крупнее: из неё берётся увеличенный кадр
TRIM = 0.02  # доля самых разных пикселей, не идущих в сравнение с базой (сжатие краёв, тень текста)
NEIGHBOURS = 5  # кадров по обе стороны склейки: обычное движение, с которым сравнивается скачок
READ_TIMEOUT_S = 600


class MotionError(RuntimeError):
    pass


def gray_frames(
    paths: dict[str, Any],
    video: Path,
    numbers: list[int],
    size: tuple[int, int],
    work: Path,
    crop: dict[str, Any] | None = None,
) -> dict[int, bytes]:
    """Кадры `numbers` в оттенках серого размером `size`; `crop` — окно кропа из таймлайна."""
    numbers = sorted(set(numbers))
    if not numbers:
        return {}
    w, h = size
    chain = [f"select='{vision._any_of([f'eq(n,{n})' for n in numbers])}'"]
    if crop:
        chain.append(f"crop={crop['width']}:{crop['height']}:{crop['x']}:{crop['y']}")
    chain += [f"scale={w}:{h}:flags=area", "format=gray"]
    with tempfile.TemporaryDirectory(prefix="motion-", dir=work) as tmp:
        script, raw = Path(tmp) / "filter.txt", Path(tmp) / "frames.gray"
        script.write_text(",".join(chain), encoding="utf-8")
        cmd = [*audio.ffmpeg_cmd(paths), "-y", "-i", str(video), "-an", "-/filter:v", str(script),
               "-fps_mode", "passthrough", "-f", "rawvideo", str(raw)]  # fmt: skip
        try:
            audio.run_ffmpeg(cmd, READ_TIMEOUT_S, "кадры для проверки на статику")
        except audio.FfmpegError as exc:
            raise MotionError(str(exc)) from exc
        data = raw.read_bytes()
    if len(data) != len(numbers) * w * h:
        raise MotionError(f"{video.name}: получено {len(data) // (w * h)} кадров из {len(numbers)}")
    return {n: data[i * w * h : (i + 1) * w * h] for i, n in enumerate(numbers)}


def warp(base: bytes, t: zoom.Transform) -> bytes:
    """Базовый кадр (`BASE_GRID`) после преобразования `t` на сетке `GRID`."""
    s, tx, ty = t
    bw, bh = BASE_GRID

    def axis(count: int, frame: int, size: int, shift: float) -> list[tuple[int, int, float]]:
        out = []
        for i in range(count):
            at = ((i + 0.5) * frame / count - shift) / s * size / frame - 0.5
            at = min(max(at, 0.0), size - 1.0)
            low = int(at)
            out.append((low, min(low + 1, size - 1), at - low))
        return out

    xs = axis(GRID[0], placement.FRAME_W, bw, tx)
    out = bytearray()
    for y0, y1, fy in axis(GRID[1], placement.FRAME_H, bh, ty):
        top, bottom = base[y0 * bw : (y0 + 1) * bw], base[y1 * bw : (y1 + 1) * bw]
        for x0, x1, fx in xs:
            a = top[x0] + (top[x1] - top[x0]) * fx
            b = bottom[x0] + (bottom[x1] - bottom[x0]) * fx
            out.append(int(a + (b - a) * fy + 0.5))
    return bytes(out)


def text_rows(doc: dict[str, Any], frames: tuple[int, ...]) -> set[int]:
    """Строки сетки, где на этих кадрах стоит наш текст (титр и субтитры по таймлайну)."""
    spans: list[tuple[float, float]] = []
    for n in frames:
        for g in doc["layers"]["subtitles"]:
            if g["startFrame"] <= n < g["endFrame"]:
                size = g["fontSize"]
                lines = placement.count_lines(" ".join(w["text"] for w in g["words"]), size)
                top = placement.block_top(g["bottomPx"], size, lines)
                spans.append(placement.text_box(top, size, lines))
        title = doc["layers"]["title"]
        if title and n < title["endFrame"]:
            size = title["fontSize"]
            lines = placement.count_lines(title["text"], size)
            spans.append(placement.text_box(title["topPx"], size, lines))
    scale = GRID[1] / placement.FRAME_H
    return {
        row for a, b in spans for row in range(int(a * scale), int(b * scale) + 1) if 0 <= row < GRID[1]
    }


def difference(a: bytes, b: bytes, skip: set[int], trim: float = 0.0) -> float:
    """Средняя разница серых уровней вне строк `skip`; `trim` — доля самых разных пикселей долой."""
    w = GRID[0]
    diffs: list[int] = []
    for row in range(GRID[1]):
        if row not in skip:
            at = row * w
            diffs += [abs(p - q) for p, q in zip(a[at : at + w], b[at : at + w])]
    if not diffs:
        return 0.0
    if trim:
        diffs.sort()
        diffs = diffs[: max(1, int(len(diffs) * (1 - trim)))]
    return sum(diffs) / len(diffs)


def confirm(
    paths: dict[str, Any],
    reel: Path,
    doc: dict[str, Any],
    work: Path,
    limits: dict[str, float],
) -> list[dict[str, Any]]:
    """События таймлайна (`timeline.events`) с полем `seen`: видна ли смена в ролике `reel`."""
    events = timeline.events(doc, limits["min_scale_step"])
    total = doc["durationFrames"]
    shots = doc["layers"]["zooms"]
    base = Path(doc["base"]["file"])
    if not base.is_file():
        raise MotionError(f"нет базовой картинки {base.name}: сравнивать смены не с чем")
    spans = timeline.insert_spans(doc)

    def over_base(e: dict[str, Any]) -> bool:
        """Край вставки, по одну сторону которого голова."""
        before, after = (timeline.covered(spans, n) for n in (e["frame"] - 1, e["frame"]))
        return e["kind"] == timeline.INSERT and before != after

    wanted: list[int] = []
    checked: list[int] = []
    for e in events:
        f = e["frame"]
        if e["kind"] == timeline.ZOOM:
            e["pair"] = (f - 1, min(f + e["ramp"], total - 1))
            checked += e["pair"]
        elif over_base(e):
            checked += (f - 1, f)
        else:
            wanted += range(max(0, f - NEIGHBOURS - 1), min(total, f + NEIGHBOURS + 1))
    work.mkdir(parents=True, exist_ok=True)
    ours = gray_frames(paths, reel, wanted + checked, GRID, work)
    theirs = gray_frames(paths, base, checked, BASE_GRID, work, doc["base"].get("crop"))

    def jump(n: int) -> float:
        return difference(ours[n - 1], ours[n], text_rows(doc, (n - 1, n)))

    for e in events:
        f = e["frame"]
        if e["kind"] == timeline.ZOOM:
            seen = True
            sides = (zoom.transform_at(shots, e["pair"][0]), zoom.transform_at(shots, e["pair"][1]))
            for n, own, other in zip(e.pop("pair"), sides, sides[::-1]):
                skip = text_rows(doc, (n,))
                near = difference(ours[n], warp(theirs[n], own), skip, TRIM)
                far = difference(ours[n], warp(theirs[n], other), skip, TRIM)
                seen &= near <= limits["match_max"] and near < limits["match_ratio"] * far
            e["seen"] = seen
        elif over_base(e):
            head, other = (f - 1, f) if timeline.covered(spans, f) else (f, f - 1)
            skip = text_rows(doc, (head, other))
            near, far = (
                difference(ours[n], warp(theirs[n], zoom.transform_at(shots, n)), skip, TRIM)
                for n in (head, other)
            )
            e["seen"] = (
                near <= limits["match_max"]
                and far >= limits["cut_diff"]
                and near < limits["match_ratio"] * far
            )
        else:
            around = [
                jump(n)
                for n in range(max(1, f - NEIGHBOURS), min(total, f + NEIGHBOURS + 1))
                if n != f
            ]
            value = jump(f)
            e["seen"] = value >= limits["cut_diff"] and value >= limits["cut_ratio"] * (
                statistics.median(around) if around else 0.0
            )
    return events


def longest_still(events: list[dict[str, Any]], total: int) -> tuple[int, int]:
    """(начало, конец) самого длинного отрезка без подтверждённой смены, в кадрах."""
    marks = sorted({0, total, *(e["frame"] for e in events if e["seen"])})
    return max(itertools.pairwise(marks), key=lambda s: s[1] - s[0])
