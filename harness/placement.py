"""Где стоять тексту, чтобы он не закрывал лицо. Только геометрия: пиксели кадра и номера кадров.

Закрытая область: верх рамки лица Vision поднят на долю её высоты (рамка начинается на лбу) — до
линии роста волос (`face.forehead`, закрыта для любого текста) или с волосами (`face.headroom`,
обходят, пока есть куда, субтитры и крупный титр); низ — ниже из рамки и контура лица.
Рамка текста — то, что читает Vision на готовом ролике: шире блока в Remotion на хвосты букв.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from harness.styles import CALM, Style

FRAME_W = 1080
FRAME_H = 1920
SIDE_PX = 80  # поля текста слева и справа (как в `theme.ts`)
TEXT_WIDTH_PX = FRAME_W - 2 * SIDE_PX
MARGIN_PX = 8  # зазор: лицо на перекодированном ролике гуляет на несколько пикселей

BOTTOM = "под подбородком"
OVER_INSERT = "внизу, поверх вставки"  # головы не видно: то же место внизу зоны, другое имя
TOP = "над головой"
TOP_HAIR = "над головой, на волосах"  # та же высота, что `TOP`: задевает волосы, лоб открыт
UNDER_TITLE = "под титром"
UNDER_TITLE_HAIR = "под титром, на волосах"


@dataclass(frozen=True)
class Area:
    x0: float
    y0: float
    x1: float
    y1: float


def closed_area(face: dict[str, Any], headroom: float) -> Area:
    """Область лица в пикселях кадра по ответу `vision` (доли кадра)."""
    x0, top, x1, bottom = face["box"]
    low = max(bottom, face.get("chin") or bottom)
    return Area(x0 * FRAME_W, (top - headroom * (bottom - top)) * FRAME_H, x1 * FRAME_W, low * FRAME_H)


def closed_areas(frame: dict[str, Any], headroom: float) -> list[Area]:
    """Закрытые области кадра: главное лицо (`face`) и другие крупные (`others`)."""
    if not frame["face"]:
        return []
    return [closed_area(f, headroom) for f in (frame["face"], *(frame.get("others") or []))]


def count_lines(
    text: str, size: float, width: float | None = None, style: Style = CALM
) -> int:
    """Число строк текста при переносе по словам; слово шире строки рвётся (`overflow-wrap`).
    Без `width` — ширина строки титра и субтитров: поля плашки стиля входят в `TEXT_WIDTH_PX`."""
    if width is None:
        width = TEXT_WIDTH_PX - 2 * style.spread_em() * size
    lines, cur = 1, 0.0
    space = style.em(" ") * size
    for word in text.split():
        w = sum(style.em(c) for c in word) * size
        if w > width:
            extra = math.ceil(w / width) - 1
            lines += extra + (1 if cur else 0)
            cur = w - extra * width
        elif cur and cur + space + w > width:
            lines += 1
            cur = w
        else:
            cur += (space if cur else 0.0) + w
    return lines


def text_box(top: float, size: float, lines: int, style: Style = CALM) -> tuple[float, float]:
    """(верх, низ) рамки текста блока с верхом `top` px — с плашкой, если она есть у стиля."""
    return (
        top - style.above_em * size,
        top + lines * style.line_height * size + style.below_em * size,
    )


def block_top(bottom_px: float, size: float, lines: int, style: Style = CALM) -> float:
    """Верх блока по отступу его низа от низа кадра (`bottomPx` в props)."""
    return FRAME_H - bottom_px - lines * style.line_height * size


def block_bottom_px(top: float, size: float, lines: int, style: Style = CALM) -> float:
    return FRAME_H - top - lines * style.line_height * size


def fits(box: tuple[float, float], areas: Iterable[Area]) -> bool:
    """Рамка целиком выше или целиком ниже лица на каждом кадре."""
    y0, y1 = box
    return all(y1 + MARGIN_PX <= a.y0 or y0 - MARGIN_PX >= a.y1 for a in areas)


@dataclass(frozen=True)
class Place:
    start: int
    end: int
    name: str
    covers: bool = False  # не помещается нигде: стоит на запасном месте и закрывает лицо


def choose(
    segments: list[tuple[int, int]],
    candidates: list[tuple[str, tuple[float, float], set[int], dict[int, list[Area]]]],
) -> list[Place]:
    """Место текста по ролику: одно на весь ролик, если годится для всех кадров, иначе по клипам —
    меняется только на склейке. `candidates` — [(имя, рамка, кадры, где это место не спрашивается,
    закрытые для него области по кадрам)] по убыванию предпочтения; первое из них — запасное. Кадры
    с лицом у всех кандидатов одни и те же."""
    areas = candidates[0][3]

    def pick(frames: list[int]) -> str | None:
        for name, box, skip, closed in candidates:
            if fits(box, [a for n in frames if n not in skip for a in closed[n]]):
                return name
        return None

    fallback = candidates[0][0]
    total = segments[-1][1]
    if not areas:
        return [Place(0, total, fallback)]
    if whole := pick(list(areas)):
        return [Place(0, total, whole)]
    picked: list[tuple[int, int, str | None, bool]] = []
    for start, end in segments:
        frames = [n for n in areas if start <= n < end]
        name = pick(frames) if frames else None
        picked.append((start, end, name, bool(frames) and name is None))
    known = [name for _, _, name, covers in picked if name and not covers]
    last = known[0] if known else fallback
    out: list[Place] = []
    for start, end, name, covers in picked:
        if covers:
            name = fallback
        elif name is None:  # лица в клипе нет: место не меняется без нужды
            name = last
        else:
            last = name
        if out and (out[-1].name, out[-1].covers) == (name, covers):
            out[-1] = Place(out[-1].start, end, name, covers)
        else:
            out.append(Place(start, end, name, covers))
    return out
