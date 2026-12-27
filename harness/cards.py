"""Плашки и крупная цифра (режим «динамика»): перенос строк, кегли, счёт и место на кадре.

Только числа и строки: по ним рисует `remotion/src/Cards.tsx`, цвета и шрифт — в `theme.ts`.
Переносы делаются здесь: по ним известна высота блока, а значит — где он встанет и не заденет ли
лицо. Ширины знаков, кегли и высоты строк — из стиля (`styles.py`).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from harness import placement
from harness.styles import CALM, Style

SIZE_STEP = 4
MIN_SIZE = 48  # мельче с телефона не читается
PLATE_MAX_LINES = 3
PLATE_PAD_X = 44
PLATE_PAD_Y = 30
PLATE_TEXT_W = placement.FRAME_W - 2 * placement.SIDE_PX - 2 * PLATE_PAD_X
# от границы безопасной зоны: плашка въезжает снизу на 24 px и отбрасывает тень
PLATE_GAP_PX = 36
NUMBER_SIZE = 340
NUMBER_MIN = 130  # мельче — уже не «крупная цифра»
AFFIX_SHARE = 0.55  # единица и знаки вокруг числа мельче самого числа
NUMBER_LINE = 1.1
DIGIT_WIDTH = 920
DIGIT_GAP = 40
DIGIT_CAPTION_LINES = 3
# диапазон не считается и длиннее числа: ему можно мельче, но всё ещё вдвое крупнее субтитров
RANGE_MIN = 96
COUNT_S = 1.5  # дольше счёт не идёт
HOLD_S = 0.5  # столько в конце стоит значение из файла (AC-5.2)

# число: знак, целая часть (разряды пробелом, апострофом, «,» или «.») и дробная
_NUMBER_RE = re.compile(
    r"(?P<sign>(?<![\w.,])[-−–](?=[0-9]))?"
    r"(?P<int>[0-9]{1,3}(?:(?P<space>[ \u00a0\u2009\u202f'’])[0-9]{3})(?:(?P=space)[0-9]{3})*(?![0-9])"
    r"|[1-9][0-9]{0,2}(?:(?P<mark>[.,])[0-9]{3})(?:(?P=mark)[0-9]{3})*(?![0-9])"
    r"|[0-9]+)"
    r"(?:(?P<point>[.,])(?P<frac>[0-9]+))?"
)
# диапазон: тире или «…» и второе число сразу за первым («10-15», «10% – 15%», «$5 - $10», «−10…−5»).
# Между ними может стоять единица первого числа — слово («5 мин», «10k», «10 °C», «5 000 тг»,
# «5 млн тг») и валюта или процент. Диапазон — пара с одной и той же единицей или без неё
# (`_range_end`): «10 000 шагов — 5 км» им не считается
_RANGE_RE = re.compile(
    r"(?:\s*(?P<unit>(?:°\s*)?[^\W\d_]+\.?(?:\s+[^\W\d_]+\.?)?|°))?(?:\s*[$₸€£¥₽%‰])?"
    r"\s*(?:[-−–—]|…|\.\.\.)\s*(?:[$₸€£¥₽+−-]\s*)?"
    rf"(?:{_NUMBER_RE.pattern})"
)
_UNIT_WORD_RE = re.compile(r"\s*((?:°\s*)?[^\W\d_]+\.?|°)")
# единицы, формы которых правилом `_stem` не свести: разные корни и «о» внутри основы
_FORMS = {
    form: forms[0]
    for forms in (
        ("день", "дня", "дней", "дню", "дни"),
        ("год", "года", "лет", "году", "годы", "годов"),
        ("место", "места", "мест", "месту"),
        ("слово", "слова", "слов", "слову"),
        ("ребенок", "ребёнок", "ребенка", "ребёнка", "дети", "детей"),
        ("человек", "человека", "человеку", "люди", "людей"),
        # сокращения: пары, а не «начало слова» — «м» не минута, а «час» не «часть»
        ("минут", "мин"),
        ("секунд", "сек"),
        ("час", "ч"),
        ("тысяч", "тыс"),
        ("месяц", "мес"),
        ("статья", "статьи", "статей", "статье", "статью"),
        ("семья", "семьи", "семей", "семье", "семью"),
        ("письмо", "письма", "писем", "письму"),
        ("foot", "feet"),
    )
    for form in forms
}
# русские окончания остальных единиц: «час» и «часа»
_ENDINGS = ("ами", "ей", "ов", "ев", "ам", "ах", "а", "я", "ы", "и", "у", "ю", "ь", "е", "о")
# беглая гласная перед последней согласной: «окон» и «окна», «чашек» и «чашки»
_FLEETING_RE = re.compile(r"[оеё](?=[^аеёиоуыэюяйь]$)")


class CardError(ValueError):
    pass


def _stem(word: str) -> str:
    """Единица без регистра, точки, пробела после «°», падежного или множественного окончания и
    беглой гласной."""
    word = re.sub(r"\s+", "", word.lower()).rstrip(".")
    if word in _FORMS:
        return _FORMS[word]
    if word.isascii():  # «box» и «boxes», «minute» и «minutes», «city» и «cities»
        if len(word) <= 2:
            return word
        return re.sub(r"y$", "i", word.removesuffix("s").removesuffix("e"))
    word = next((word[: -len(x)] for x in _ENDINGS if word.endswith(x) and len(word) - len(x) >= 2), word)
    return _FLEETING_RE.sub("", word).replace("й", "")  # «копейка» и «копеек»


def _range_end(value: str, tail: re.Match[str]) -> int | None:
    """Где кончается диапазон, начатый `tail`, или None — это не диапазон. Если у первого числа
    единица словом, за вторым стоит она же или букв дальше нет («5 мин - 10 мин», «5 мин - 10»)."""
    end = tail.end()
    if not (unit := tail["unit"]):
        return end
    for word in re.sub(r"°\s+", "°", unit).split():
        found = _UNIT_WORD_RE.match(value, end)
        if not found or _stem(found[1]) != _stem(word):
            break
        end = found.end()
    else:
        return end
    return None if any(c.isalpha() for c in value[end:]) else end


def text_width(text: str, size: float, style: Style = CALM) -> float:
    """Ширина строки, px (`Style.card_em`)."""
    return size * sum(style.card_em(c) for c in text)


def number_width(text: str, size: float, style: Style = CALM) -> float:
    """Ширина крупного числа: пробел в нём уже пробела шрифта на `digit_space_cut`."""
    spaces = sum(c in " \u00a0" for c in text)
    return text_width(text, size, style) - spaces * style.digit_space_cut * size


def wrap(text: str, size: float, width: float, style: Style = CALM) -> list[str] | None:
    """Строки текста при переносе по словам; None — слово шире строки."""
    lines: list[str] = []
    for word in text.split():
        if text_width(word, size, style) > width:
            return None
        if lines and text_width(f"{lines[-1]} {word}", size, style) <= width:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return lines


def _balanced(text: str, size: float, width: float, style: Style) -> list[str] | None:
    """Те же строки числом, но ровнее: без одного слова на последней строке."""
    lines = wrap(text, size, width, style)
    if not lines:
        return lines
    best = lines
    narrow = width - 20
    while narrow > 0 and (found := wrap(text, size, narrow, style)) and len(found) == len(lines):
        best, narrow = found, narrow - 20
    return best


def _sizes(base: int, low: int) -> range:
    return range(base, low - 1, -SIZE_STEP)


def plate_fits(text: str, style: Style = CALM) -> list[tuple[int, list[str]]]:
    """(кегль, строки) от крупного к мелкому, в которых текст входит в плашку. Пусто не бывает:
    не входит и самым мелким — `CardError`."""
    out = []
    for size in _sizes(style.plate_size, MIN_SIZE):
        lines = _balanced(text, size, PLATE_TEXT_W, style)
        if lines and len(lines) <= PLATE_MAX_LINES:
            out.append((size, lines))
    if not out:
        raise CardError(
            f"текст не входит в плашку и самым мелким кеглем ({PLATE_MAX_LINES} строки по "
            f"{MIN_SIZE} px): сократите"
        )
    return out


def plate_height(lines: int, size: int, style: Style = CALM) -> int:
    return math.ceil(lines * size * style.plate_line) + 2 * PLATE_PAD_Y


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
    if (tail := _RANGE_RE.match(value, m.end())) and (end := _range_end(value, tail)) is not None:
        return Value(value[: m.start()], value[m.start() : end], value[end:], False, 0, 0, "", "", False)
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
    """(остаётся у числа, уходит строкой вниз). У числа — слитное с ним («10x», «%-ный») и всё без
    букв следом («99,9 %», «5 $», «45 67» телефона); с первого слова — вниз («трлн $», «людей»)."""
    end = re.match(r"\S*", tail).end()
    while (token := re.compile(r"\s+(\S+)").match(tail, end)) and not any(c.isalpha() for c in token[1]):
        end = token.end()
    return tail[:end], tail[end:].strip()


def digit_fit(
    value: str, caption: str | None, scale: float = 1.0, style: Style = CALM
) -> dict[str, Any]:
    """Кегли и строки цифры; `scale` уменьшает блок, когда ему мало места по высоте."""
    v = parse_value(value)
    # единица словом («трлн $», «қадам») — строкой под числом: рядом она съела бы его кегль
    suffix, unit = _split_tail(v.suffix)
    number = v.number
    smallest = NUMBER_MIN if v.counted else RANGE_MIN

    def number_size() -> int:
        around = text_width(v.prefix + suffix, AFFIX_SHARE, style) + number_width(number, 1.0, style)
        return min(int(NUMBER_SIZE * scale), math.floor(DIGIT_WIDTH / around))

    size = number_size()
    # длинный диапазон с единицей у обоих чисел: вторая единица («тг», «млн тг») уходит строкой вниз,
    # а не в отказ
    while (
        not v.counted
        and size < smallest * scale
        and (tail := re.search(r"\s+([^\W\d_]+\.?)$", number))
    ):
        number, unit = number[: tail.start()], f"{tail[1]} {unit}".strip()
        size = number_size()
    unit_size = 0
    if unit:
        unit_size = min(round(size * AFFIX_SHARE), math.floor(DIGIT_WIDTH / text_width(unit, 1.0, style)))
    if size < smallest * scale or (unit and unit_size < MIN_SIZE * scale):
        raise CardError(f"значение слишком длинное для крупной цифры ({smallest} px): сократите")
    lines: list[str] = []
    top_size = caption_size = max(MIN_SIZE, round(style.digit_caption_size * scale))
    if caption:
        for caption_size in _sizes(top_size, MIN_SIZE):
            found = _balanced(caption, caption_size, DIGIT_WIDTH, style)
            if found and len(found) <= DIGIT_CAPTION_LINES:
                lines = found
                break
        else:
            raise CardError(
                f"подпись не входит и самым мелким кеглем ({DIGIT_CAPTION_LINES} строки по "
                f"{MIN_SIZE} px): сократите"
            )
    height = math.ceil(size * NUMBER_LINE)
    block = height + math.ceil(unit_size * style.digit_line) + style.digit_bar_px
    if lines:
        block += DIGIT_GAP + math.ceil(len(lines) * caption_size * style.digit_line)
    return {
        "prefix": v.prefix, "number": number, "suffix": suffix, "unit": unit, "unitSize": unit_size,
        "fontSize": size, "affixSize": round(size * AFFIX_SHARE), "numberHeight": height,
        "gap": DIGIT_GAP if lines else 0, "captionLines": lines, "captionSize": caption_size,
        "lineHeight": style.digit_line, "height": block,
    }  # fmt: skip


def digit_layout(
    value: str, caption: str | None, length: int, fps: int, top: float, bottom: float,
    style: Style = CALM,
) -> dict[str, Any]:
    """Цифра с подписью по середине полосы [top, bottom] px кадра."""
    for percent in range(100, 40, -5):
        fit = digit_fit(value, caption, percent / 100, style)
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
    style: Style = CALM,
) -> tuple[dict[str, Any], str, bool]:
    """(что рисовать, где стоит, закрывает ли лицо). `faces` — ответ `vision` на кадрах плашки (она
    идёт на общем плане), `title` — рамка титра, если он в это время на экране; зона — px.

    Места по порядку: под подбородком (внизу зоны), над головой (вверху зоны или под титром).
    Сперва самым крупным кеглем, обходящим волосы; не выходит — не выше линии лба. Без лица —
    внизу зоны.
    """
    fits = plate_fits(text, style)
    top_edge = zone_top + PLATE_GAP_PX
    if title:
        top_edge = max(top_edge, title[1] + placement.MARGIN_PX + PLATE_GAP_PX)
    taken = [placement.Area(0, title[0], placement.FRAME_W, title[1])] if title else []

    def block(size: int, lines: list[str], name: str) -> dict[str, Any]:
        height = plate_height(len(lines), size, style)
        y = top_edge if name == placement.TOP else zone_bottom - PLATE_GAP_PX - height
        return {
            "lines": lines, "fontSize": size, "lineHeight": style.plate_line, "padX": PLATE_PAD_X,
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


# --- шапка (`терминальный`) ------------------------------------------------------------------

HEADER_SIZE = 52
HEADER_OFFSET_PX = 12  # от верха безопасной зоны: поле рамки OCR вокруг букв
HEADER_LINE = 1.25
HEADER_PAD_X = 24
HEADER_GAP = 10  # между плашкой названия и полосой
BAR_HEIGHT = 8
HEADER_TEXT_W = placement.FRAME_W - 2 * placement.SIDE_PX - 2 * HEADER_PAD_X


def header_layout(title: str | None, zone_top: float, style: Style) -> tuple[dict[str, Any], str | None]:
    """Шапка: название одной строкой на плашке и полоса прогресса под ним; без названия — только
    полоса. `zone_top` — верх безопасной зоны, px. Второе значение — что сделано с длинным
    названием (ужато, обрезано по слову с «…») или None."""
    text = " ".join((title or "").split())
    size, note = HEADER_SIZE, None

    def fits(line: str) -> bool:
        return text_width(line, size, style) <= HEADER_TEXT_W

    while text and not fits(text) and size - SIZE_STEP >= MIN_SIZE:
        size -= SIZE_STEP
    if text and size < HEADER_SIZE:
        note = f"название ужато до кегля {size} px"
    if text and not fits(text):
        words = text.split()
        while len(words) > 1 and not fits(" ".join(words).rstrip(" ,;:.-—") + "…"):
            words.pop()
        cut = " ".join(words).rstrip(" ,;:.-—")
        while cut and not fits(cut + "…"):  # одно слово шире строки режется по знакам
            cut = cut[:-1]
        text = cut + "…"
        note = f"название обрезано («…»), кегль {size} px"
    top = zone_top + HEADER_OFFSET_PX
    height = math.ceil(size * HEADER_LINE) if text else 0
    bar_top = top + height + (HEADER_GAP if text else 0)
    return {
        "text": text, "fontSize": size, "top": round(top, 1), "height": height, "padX": HEADER_PAD_X,
        "barTop": round(bar_top, 1), "barHeight": BAR_HEIGHT,
        "box": [round(top, 1), round(bar_top + BAR_HEIGHT, 1)],
    }, note  # fmt: skip
