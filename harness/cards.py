"""Плашки и крупная цифра (режим «динамика»): перенос строк, кегли, счёт и место на кадре.

Только числа и строки: по ним рисует `remotion/src/Cards.tsx`, цвета и шрифт — в `theme.ts`.
Переносы делаются здесь: по ним известна высота блока, а значит — где он встанет и не заденет ли
лицо. Ширины знаков — под Helvetica Neue (`placement.char_em`).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from harness import placement

SIZE_STEP = 4
MIN_SIZE = 48  # мельче с телефона не читается
PLATE_SIZE = 72
PLATE_MAX_LINES = 3
PLATE_PAD_X = 44
PLATE_PAD_Y = 30
PLATE_LINE = 1.2
PLATE_TEXT_W = placement.FRAME_W - 2 * placement.SIDE_PX - 2 * PLATE_PAD_X
# от границы безопасной зоны: плашка въезжает снизу на 24 px и отбрасывает тень
PLATE_GAP_PX = 36
NUMBER_SIZE = 340
NUMBER_MIN = 130  # мельче — уже не «крупная цифра»
AFFIX_SHARE = 0.55  # единица и знаки вокруг числа мельче самого числа
NUMBER_LINE = 1.1
DIGIT_WIDTH = 920
DIGIT_GAP = 40
DIGIT_CAPTION_SIZE = 68
DIGIT_CAPTION_LINES = 3
DIGIT_LINE = 1.2
COUNT_S = 1.5  # дольше счёт не идёт
HOLD_S = 0.5  # столько в конце стоит значение из файла (AC-5.2)

_WIDE_SIGNS = set("%@‰№")
_SIGNS = set("$₸€£¥₽+−-=<>~#&—–")
# число: знак, целая часть (разряды пробелом, апострофом, «,» или «.») и дробная
_NUMBER_RE = re.compile(
    r"(?P<sign>(?<![\w.,])[-−–](?=[0-9]))?"
    r"(?P<int>[0-9]{1,3}(?:(?P<space>[ \u00a0\u2009\u202f'’])[0-9]{3})(?:(?P=space)[0-9]{3})*(?![0-9])"
    r"|[1-9][0-9]{0,2}(?:(?P<mark>[.,])[0-9]{3})(?:(?P=mark)[0-9]{3})*(?![0-9])"
    r"|[0-9]+)"
    r"(?:(?P<point>[.,])(?P<frac>[0-9]+))?"
)
# знак диапазона: тире и второе число сразу за первым («10-15», «10 – 15»)
_RANGE_RE = re.compile(rf"\s*[-−–—]\s*(?:{_NUMBER_RE.pattern})")


class CardError(ValueError):
    pass


def text_width(text: str, size: float) -> float:
    """Ширина строки, px: как у субтитров, но знаки валют, процента и минуса — по факту шире."""
    return size * sum(
        1.0 if c in _WIDE_SIGNS else 0.75 if c in _SIGNS else placement.char_em(c) for c in text
    )


def wrap(text: str, size: float, width: float) -> list[str] | None:
    """Строки текста при переносе по словам; None — слово шире строки."""
    lines: list[str] = []
    for word in text.split():
        if text_width(word, size) > width:
            return None
        if lines and text_width(f"{lines[-1]} {word}", size) <= width:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return lines


def _balanced(text: str, size: float, width: float) -> list[str] | None:
    """Те же строки числом, но ровнее: без одного слова на последней строке."""
    lines = wrap(text, size, width)
    if not lines:
        return lines
    best = lines
    narrow = width - 20
    while narrow > 0 and (found := wrap(text, size, narrow)) and len(found) == len(lines):
        best, narrow = found, narrow - 20
    return best


def _sizes(base: int, low: int) -> range:
    return range(base, low - 1, -SIZE_STEP)


def plate_fits(text: str) -> list[tuple[int, list[str]]]:
    """(кегль, строки) от крупного к мелкому, в которых текст входит в плашку. Пусто не бывает:
    не входит и самым мелким — `CardError`."""
    out = []
    for size in _sizes(PLATE_SIZE, MIN_SIZE):
        lines = _balanced(text, size, PLATE_TEXT_W)
        if lines and len(lines) <= PLATE_MAX_LINES:
            out.append((size, lines))
    if not out:
        raise CardError(
            f"текст не входит в плашку и самым мелким кеглем ({PLATE_MAX_LINES} строки по "
            f"{MIN_SIZE} px): сократите"
        )
    return out


def plate_height(lines: int, size: int) -> int:
    return math.ceil(lines * size * PLATE_LINE) + 2 * PLATE_PAD_Y


# --- цифра -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Value:
    """«5 трлн $» → `prefix` «», `number` «5», `suffix` « трлн $»."""

    prefix: str
    number: str
    suffix: str
    negative: bool
    units: int  # модуль числа в единицах последнего знака
    decimals: int
    point: str  # знак дробной части
    group: str  # разделитель разрядов; пусто — нет
    counted: bool = True  # диапазон («10-15») не считается: он стоит целиком


def parse_value(value: str) -> Value:
    """Первое число значения; всё вокруг стоит на месте. Одна «,» или «.» и ровно три цифры после
    («1,250») — разряды, а не дробь. Диапазон («10-15») — число целиком, без счёта."""
    m = _NUMBER_RE.search(value)
    if m is None:
        raise CardError("в поле «значение» нет числа")
    if tail := _RANGE_RE.match(value, m.end()):
        whole = value[m.start() : tail.end()]
        return Value(value[: m.start()], whole, value[tail.end() :], False, 0, 0, "", "", False)
    group = m.group("space") or m.group("mark") or ""
    frac = m.group("frac") or ""
    digits = re.sub(r"[^0-9]", "", m.group("int")) + frac
    return Value(
        value[: m.start()], m.group(0), value[m.end() :], bool(m.group("sign")),
        int(digits), len(frac), m.group("point") or "", group,
    )  # fmt: skip


def _format(v: Value, units: int) -> str:
    whole, frac = divmod(units, 10**v.decimals)
    text = f"{whole:,}".replace(",", v.group) if v.group else str(whole)
    if v.decimals:
        text += f"{v.point}{frac:0{v.decimals}d}"
    sign = v.number[0] if v.negative and units else ""
    return sign + text


def count_steps(v: Value, length: int, fps: int) -> list[str]:
    """Числа счёта по кадрам (от нуля, с торможением). Счёт кончается не позже чем за `HOLD_S` до
    конца вставки из `length` кадров: дальше стоит значение из файла. У диапазона счёта нет."""
    if not v.counted:
        return []
    frames = max(0, min(round(COUNT_S * fps), length - math.ceil(HOLD_S * fps)))
    return [_format(v, round(v.units * (1 - (1 - n / frames) ** 3))) for n in range(frames)]


def _split_tail(tail: str) -> tuple[str, str]:
    """(остаётся у числа, уходит строкой вниз). У числа — слитное с ним («10x», «%-ный») и знаки без
    букв и цифр следом («99,9 %», «5 $»); с первого слова — вниз («трлн $», «людей»)."""
    end = re.match(r"\S*", tail).end()
    while (token := re.compile(r"\s+(\S+)").match(tail, end)) and not any(c.isalnum() for c in token[1]):
        end = token.end()
    return tail[:end], tail[end:].strip()


def digit_fit(value: str, caption: str | None, scale: float = 1.0) -> dict[str, Any]:
    """Кегли и строки цифры; `scale` уменьшает блок, когда ему мало места по высоте."""
    v = parse_value(value)
    # единица словом («трлн $», «қадам») — строкой под числом: рядом она съела бы его кегль
    suffix, unit = _split_tail(v.suffix)
    around = text_width(v.prefix + suffix, AFFIX_SHARE) + text_width(v.number, 1.0)
    size = min(int(NUMBER_SIZE * scale), math.floor(DIGIT_WIDTH / around))
    unit_size = 0
    if unit:
        unit_size = min(round(size * AFFIX_SHARE), math.floor(DIGIT_WIDTH / text_width(unit, 1.0)))
    if size < NUMBER_MIN * scale or (unit and unit_size < MIN_SIZE * scale):
        raise CardError(f"значение слишком длинное для крупной цифры ({NUMBER_MIN} px): сократите")
    lines: list[str] = []
    top_size = caption_size = max(MIN_SIZE, round(DIGIT_CAPTION_SIZE * scale))
    if caption:
        for caption_size in _sizes(top_size, MIN_SIZE):
            found = _balanced(caption, caption_size, DIGIT_WIDTH)
            if found and len(found) <= DIGIT_CAPTION_LINES:
                lines = found
                break
        else:
            raise CardError(
                f"подпись не входит и самым мелким кеглем ({DIGIT_CAPTION_LINES} строки по "
                f"{MIN_SIZE} px): сократите"
            )
    height = math.ceil(size * NUMBER_LINE)
    block = height + math.ceil(unit_size * DIGIT_LINE)
    if lines:
        block += DIGIT_GAP + math.ceil(len(lines) * caption_size * DIGIT_LINE)
    return {
        "prefix": v.prefix, "number": v.number, "suffix": suffix, "unit": unit, "unitSize": unit_size,
        "fontSize": size, "affixSize": round(size * AFFIX_SHARE), "numberHeight": height,
        "gap": DIGIT_GAP if lines else 0, "captionLines": lines, "captionSize": caption_size,
        "lineHeight": DIGIT_LINE, "height": block,
    }  # fmt: skip


def digit_layout(
    value: str, caption: str | None, length: int, fps: int, top: float, bottom: float
) -> dict[str, Any]:
    """Цифра с подписью по середине полосы [top, bottom] px кадра."""
    for percent in range(100, 40, -5):
        fit = digit_fit(value, caption, percent / 100)
        if fit["height"] <= bottom - top:
            break
    height = fit.pop("height")
    start = round(max(top, (top + bottom - height) / 2), 1)
    return {
        **fit,
        "steps": count_steps(parse_value(value), length, fps),
        "top": start,
        "box": [start, round(start + height, 1)],
    }


# --- место плашки ----------------------------------------------------------------------------


def plate_layout(
    text: str,
    faces: list[dict[str, Any]],
    title: tuple[float, float] | None,
    zone_top: float,
    zone_bottom: float,
    headroom: float,
    forehead: float,
) -> tuple[dict[str, Any], str, bool]:
    """(что рисовать, где стоит, закрывает ли лицо). `faces` — ответ `vision` на кадрах плашки (она
    идёт на общем плане), `title` — рамка титра, если он в это время на экране; зона — px.

    Места по порядку: под подбородком (внизу зоны), над головой (вверху зоны или под титром).
    Сперва самым крупным кеглем, обходящим волосы; не выходит — не выше линии лба. Без лица —
    внизу зоны.
    """
    fits = plate_fits(text)
    top_edge = zone_top + PLATE_GAP_PX
    if title:
        top_edge = max(top_edge, title[1] + placement.MARGIN_PX + PLATE_GAP_PX)
    taken = [placement.Area(0, title[0], placement.FRAME_W, title[1])] if title else []

    def block(size: int, lines: list[str], name: str) -> dict[str, Any]:
        height = plate_height(len(lines), size)
        y = top_edge if name == placement.TOP else zone_bottom - PLATE_GAP_PX - height
        return {
            "lines": lines, "fontSize": size, "lineHeight": PLATE_LINE, "padX": PLATE_PAD_X,
            "top": round(y, 1), "height": height, "box": [round(y, 1), round(y + height, 1)],
        }  # fmt: skip

    for margin in (headroom, forehead):
        closed = [a for f in faces for a in placement.closed_areas(f, margin)]
        for size, lines in fits:
            for name in (placement.BOTTOM, placement.TOP):
                found = block(size, lines, name)
                if placement.fits((found["box"][0], found["box"][1]), [*closed, *taken]):
                    return found, name, False
    size, lines = fits[0]
    return block(size, lines, placement.BOTTOM), placement.BOTTOM, True
