"""План крупности режима «динамика»: когда меняется масштаб, насколько и вокруг какой точки.

Только числа: кадры и пиксели кадра 1080×1920. Преобразование кадра — `(масштаб, tx, ty)`:
точка `p` базовой картинки встаёт в `(tx, ty) + масштаб·p`; то же считает `BaseVideo.tsx`.
Пока масштаб не меньше 1, а опорная точка внутри кадра, пустых полей по краям нет.
"""

from __future__ import annotations

import itertools
import math
import statistics
from typing import Any

from harness import placement

MIN_GAP_S = 1.2  # D8в: чаще картинка дёргается
RUNGS = (1.0, 1.12, 1.2)  # D8б: ступени крупности
CYCLE = (1.0, 1.12, 1.0, 1.2)  # по кругу: каждый наезд идёт от общего плана и заметен
RAMP_FRAMES = 6  # быстрый наезд внутри клипа; на склейке — скачок
EDGE_FRAMES = 3  # столько первых и последних кадров плана замеряется: рамка лица гуляет по кадрам
FACE_MARGIN = 0.02  # запас вокруг лица, доля кадра: рамка Vision гуляет, лицо между замерами движется
NO_FACE_Y = 0.4  # опорная точка без лица, доля высоты кадра

# цена точки смены для выбора: склейки берутся все, что проходят по расстоянию; внутри клипа —
# граница фразы, затем слова, и только если слов нет — любой кадр
_CUT, _PHRASE, _WORD, _FRAME = -10.0, 3.0, 6.0, 100.0

Transform = tuple[float, float, float]  # (масштаб, tx, ty)
IDENTITY: Transform = (1.0, 0.0, 0.0)


def change_points(
    total: int,
    cuts: list[int],
    words: list[int],
    phrases: list[int],
    min_gap: int,
    max_gap: int,
) -> list[int]:
    """Кадры смены крупности. Между соседними сменами (и от начала, и до конца ролика) не меньше
    `min_gap` и не больше `max_gap` кадров. `cuts` — склейки, `words` и `phrases` — кадры начала
    слов и фраз. Ролик короче `2·min_gap` не меняется."""
    if total < 2 * min_gap:
        return []
    price = dict.fromkeys(range(1, total), _FRAME)
    for frames, value in ((words, _WORD), (phrases, _PHRASE), (cuts, _CUT)):
        price.update({n: value for n in frames if 0 < n < total})
    best: dict[int, tuple[float, int]] = {0: (0.0, 0)}
    for n in range(min_gap, total + 1):
        options = [
            (best[m][0] + ((n - m) / max_gap) ** 2, m)
            for m in range(max(0, n - max_gap), n - min_gap + 1)
            if m in best
        ]
        if options:
            cost, prev = min(options)
            best[n] = (cost + price.get(n, 0.0), prev)
    out: list[int] = []
    at = best[total][1] if total in best else 0
    while at:
        out.append(at)
        at = best[at][1]
    return out[::-1]


def edge_numbers(points: list[int], total: int) -> list[int]:
    """Кадры у краёв каждого плана при сменах в `points`: там замер лица нужен всегда."""
    out: set[int] = set()
    for a, b in itertools.pairwise([0, *points, total]):
        out.update(range(a, min(a + EDGE_FRAMES, b)))
        out.update(range(max(b - EDGE_FRAMES, a), b))
    return sorted(out)


def transform(shot: dict[str, Any]) -> Transform:
    s = shot["scale"]
    return s, shot["x"] * (1 - s), shot["y"] * (1 - s)


def transform_at(shots: list[dict[str, Any]], frame: int) -> Transform:
    """Преобразование кадра `frame`: внутри наезда — плавно от прошлого плана (как в `BaseVideo.tsx`)."""
    index = next((i for i in range(len(shots) - 1, -1, -1) if shots[i]["startFrame"] <= frame), None)
    if index is None:
        return IDENTITY
    shot = shots[index]
    target = transform(shot)
    ramp = shot["rampFrames"]
    done = frame - shot["startFrame"] + 1
    if not ramp or done >= ramp or index == 0:
        return target
    eased = 1 - (1 - done / ramp) ** 3
    start = transform(shots[index - 1])
    return tuple(a + (b - a) * eased for a, b in zip(start, target))  # type: ignore[return-value]


def _zoom_face(face: dict[str, Any], t: Transform) -> dict[str, Any]:
    s, tx, ty = t

    def x(v: float) -> float:
        return (tx + s * v * placement.FRAME_W) / placement.FRAME_W

    def y(v: float) -> float:
        return (ty + s * v * placement.FRAME_H) / placement.FRAME_H

    x0, y0, x1, y1 = face["box"]
    out = {**face, "box": [x(x0), y(y0), x(x1), y(y1)]}
    out.update({k: y(face[k]) for k in ("chin", "lips") if face.get(k) is not None})
    return out


def zoomed_faces(faces: list[dict[str, Any]], shots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ответ `vision` по кадрам базовой картинки → те же лица, где они окажутся в ролике (D8г)."""
    out = []
    for f in faces:
        t = transform_at(shots, f["frame"])
        if f["face"] and t != IDENTITY:
            others = [_zoom_face(x, t) for x in f.get("others") or []]
            f = {**f, "face": _zoom_face(f["face"], t), **({"others": others} if others else {})}
        out.append(f)
    return out


def _face_union(faces: list[dict[str, Any]]) -> tuple[float, float, float, float] | None:
    """(лево, верх, право, низ) всех рамок лица с подбородком в пикселях, с запасом, в пределах кадра."""
    if not faces:
        return None
    w, h = placement.FRAME_W, placement.FRAME_H
    x0 = min(f["box"][0] for f in faces) - FACE_MARGIN
    y0 = min(f["box"][1] for f in faces) - FACE_MARGIN
    x1 = max(f["box"][2] for f in faces) + FACE_MARGIN
    y1 = max(max(f["box"][3], f.get("chin") or 0.0) for f in faces) + FACE_MARGIN
    return max(x0, 0.0) * w, max(y0, 0.0) * h, min(x1, 1.0) * w, min(y1, 1.0) * h


def _anchor_y(faces: list[dict[str, Any]], under_chin: bool, headroom: float) -> float:
    """D8а: по вертикали верх волос (субтитры под подбородком — подбородок). Берётся крайнее по
    кадрам плана: закрытая область не заходит дальше прежнего."""
    if not faces:
        return placement.FRAME_H * NO_FACE_Y
    areas = [placement.closed_area(f, headroom) for f in faces]
    y = max(a.y1 for a in areas) if under_chin else min(a.y0 for a in areas)
    return min(max(y, 0.0), float(placement.FRAME_H))


def _face_cap(union: tuple[float, float, float, float] | None, y: float) -> float:
    """Наибольший масштаб, при котором лицо остаётся в кадре: по ширине — сколько раз оно в неё
    помещается, по высоте — вокруг опорной точки `y`."""
    if union is None:
        return math.inf
    left, top, right, bottom = union
    cap = placement.FRAME_W / (right - left)
    if top < y:
        cap = min(cap, y / (y - top))
    if bottom > y:
        cap = min(cap, (placement.FRAME_H - y) / (bottom - y))
    return max(1.0, math.floor(cap * 1000) / 1000)


def _anchor_x(
    faces: list[dict[str, Any]], union: tuple[float, float, float, float] | None, scale: float
) -> float:
    """Середина лица; у края кадра — ближайшая к ней точка, при которой лицо не уезжает за край."""
    w = float(placement.FRAME_W)
    if union is None:
        return w / 2
    x = statistics.median((f["box"][0] + f["box"][2]) / 2 for f in faces) * w
    if scale > 1:
        left, _, right, _ = union
        # tx + scale·left ≥ 0 и tx + scale·right ≤ w при tx = x·(1 − scale)
        x = min(max(x, (scale * right - w) / (scale - 1)), scale * left / (scale - 1))
    return min(max(x, 0.0), w)


def plan(
    total: int,
    points: list[int],
    cuts: list[int],
    faces: list[dict[str, Any]],
    places: list[placement.Place],
    headroom: float,
    max_scale: float,
    min_step: float,
    crowded: list[int] | None = None,
    flat: list[tuple[int, int]] | None = None,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Планы крупности по кадрам смены `points`: ([{"startFrame", "endFrame", "scale", "x", "y",
    "rampFrames"}], кадры смен, где сменить крупность не вышло). `places` — где стояли бы субтитры
    без наездов. В `crowded` попадают те из них, где одно главное лицо наезд бы позволило: мешает
    второе. Планы внутри `flat` (плашки) — общие, без наезда."""
    shots: list[dict[str, Any]] = []
    stuck: list[int] = []
    bounds = [0, *points, total]
    previous = 1.0
    for n, (start, end) in enumerate(itertools.pairwise(bounds)):
        seen = [f["face"] for f in faces if f["face"] and start <= f["frame"] < end]
        under_chin = any(
            p.name == placement.BOTTOM and not p.covers and p.start < end and p.end > start
            for p in places
        )
        # второе крупное лицо тоже не уезжает за кадр; опорная точка — по главному
        others = [
            x for f in faces if f["face"] and start <= f["frame"] < end for x in f.get("others") or []
        ]
        union = _face_union([*seen, *others])
        y = _anchor_y(seen, under_chin, headroom)
        cap = min(max_scale, _face_cap(union, y))
        if cap < 1 + min_step:  # наезд мельче смены не виден
            cap = 1.0
        level = any(a <= start < b for a, b in flat or [])
        scale = 1.0 if level else min(CYCLE[n % len(CYCLE)], cap)
        if not level and n and abs(scale - previous) < min_step - 1e-9:
            scale = max((min(r, cap) for r in RUNGS), key=lambda r: abs(r - previous))
            if abs(scale - previous) < min_step - 1e-9:
                stuck.append(start)
                alone = min(max_scale, _face_cap(_face_union(seen), y))
                if crowded is not None and others and alone >= 1 + min_step:
                    crowded.append(start)
        previous = scale
        x = _anchor_x(seen, union, scale)
        shots.append(
            {
                "startFrame": start,
                "endFrame": end,
                "scale": round(scale, 3),
                "x": round(x, 1),
                "y": round(y, 1),
                "rampFrames": 0 if not n or level or start in cuts else RAMP_FRAMES,
            }
        )
    return shots, stuck
