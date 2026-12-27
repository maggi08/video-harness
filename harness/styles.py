"""Стили оформления (`стиль` в заявке) и метрики их шрифтов.

Здесь всё, что нужно Python, чтобы вписать текст в кадр: ширины знаков, высота строки, насколько
плашка и хвосты букв выходят за блок, кегли. Цвета и сами шрифты — в `remotion/src/theme.ts`
(ключ `Style.key`); общие числа двух файлов (высота строки, поля плашки) сверяет тест.

Таблицы ширин `новостного` (DIN Condensed Bold) и `терминального` (PT Mono Bold) сняты из файлов
системных шрифтов: `uv run python tests/fontfile.py` печатает их целиком, тест сверяет их с файлами.
Высота строки и кегли — выбор вида; выход рамки за блок (`above_em`, `below_em`) посчитан из
`ascent` и `descent` тех же файлов, полей плашки и замера на готовых кадрах. У `спокойного`
(Helvetica Neue) — прежняя оценка с запасом, она не меняется: по ней разложены готовые ролики.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

_WIDE = set("WMЖШЩЮЫФmwшщжюыфм@%")
_WIDE_SIGNS = set("%@‰№")
_SIGNS = set("$₸€£¥₽+−-=<>~#&—–")


def helvetica_em(ch: str) -> float:
    """Ширина знака жирного Helvetica Neue в em — с запасом, чтобы строка не вылезла из поля."""
    if ch == " ":
        return 0.3
    if ch.isupper():
        return 0.98 if ch in _WIDE else 0.76
    if ch.isalpha():
        return 0.88 if ch in _WIDE else 0.62
    if ch.isdigit():
        return 0.62
    return 0.36


# --- шрифты, снятые из файлов --------------------------------------------------------------------

UNKNOWN_EM = 1.0  # знака нет ни в шрифте, ни в `fallback`: его нарисует какой-то запасной шрифт

# DIN Condensed Bold (/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf): ширина → знаки
DIN_WIDTHS = {
    0.186: " ',.:;`ijl\u00a0¨¯´·¸ìíîïĩīĭįıĵĺļłі‘’",
    0.204: "ItÌÍÎÏĨĪĬĮİţŧІ",
    0.222: "()/[\\]f{|}¦ſ",
    0.24: "!¡ªº",
    0.242: "²³¹",
    0.26: "°",
    0.278: "\"rŕŗř“”„",
    0.289: "г",
    0.295: "ŀ",
    0.302: "т",
    0.315: "zźżž",
    0.319: "ғ",
    0.332: "TxŢŤŦТх",
    0.333: "JZĴŹŻŽ",
    0.342: "Г",
    0.352: "%svyýÿśŝşšŷу",
    0.354: "үұ",
    0.359: "э",
    0.362: "ь",
    0.366: "з",
    0.367: "Ғ",
    0.37: "*?EFLaceo§¿ÈÉÊËàáâãäåçèéêëðòóôõöøāăąćĉċčĒēĔĕĖėĘęĚěĹĻĽĿŁōŏőЁЕаеосёәө",
    0.371: "б",
    0.372: "#$0123456789¢£¤¥ĳľ€₸₽",
    0.373: "я",
    0.377: "в",
    0.383: "ч",
    0.385: "п",
    0.387: "к",
    0.388: "YÝŶŸҮҰ",
    0.389: "-XbdghknpquµßñùúûüþĝğġģĥķĸńņňŋũūŭůűųХрһ",
    0.39: "ť",
    0.391: "н",
    0.397: "đħ",
    0.399: "ий",
    0.401: "≈≤≥",
    0.402: "Ь",
    0.404: "Б",
    0.405: "Улцң",
    0.406: "SŚŜŞŠ",
    0.407: "ACPVÀÁÂÃÄÅÇÞĀĂĄĆĈĊČАРСЭ",
    0.408: "ЧқҺ",
    0.414: "КӘ",
    0.418: "Яъ",
    0.419: "д",
    0.421: "П",
    0.426: "BDGHKOQRU«»ÐÒÓÔÕÖØÙÚÛÜĎĐĜĞĠĢĤĶŌŎŐŔŖŘŨŪŬŮŰŲВНОӨ",
    0.427: "З",
    0.431: "Ħ",
    0.436: "ИЙ",
    0.437: "ЦҚ",
    0.442: "Ң",
    0.444: "N¶ÑŃŅŇŊ",
    0.449: "Л",
    0.46: "Ъ",
    0.467: "Д",
    0.481: "&",
    0.5: "_м–•",
    0.52: "ы",
    0.523: "ŉ",
    0.536: "wŵ",
    0.537: "Ĳ‰",
    0.539: "ю",
    0.546: "ф",
    0.555: "¼½¾",
    0.556: "MМш",
    0.558: "ж",
    0.572: "æœЫщ",
    0.575: "ď",
    0.592: "mФ",
    0.593: "WŴ",
    0.6: "+<=>^~¬±×÷−",
    0.608: "ШЮ",
    0.61: "Œ",
    0.611: "Æ",
    0.616: "Ж",
    0.624: "Щ",
    0.7: "№",
    0.8: "@©®",
    0.99: "™",
    1.0: "—…",
}
# PT Mono Bold (/System/Library/Fonts/Supplemental/PTMono.ttc): моноширинный, все знаки по 0,6
PT_MONO_WIDTHS = {
    0.6: (
        " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_"
        "`abcdefghijklmnopqrstuvwxyz{|}~\u00a0¡¢£¤¥¦§¨©ª«¬®¯°±²³´µ¶·¸¹º»¼½¾¿ÀÁ"
        "ÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖ×ØÙÚÛÜÝÞßàáâãäåæçèéêëìíîïðñòóôõö÷øùúûüýþÿĀā"
        "ĂăĄąĆćĈĉČčĎďĐđĒēĖėĘęĚěĜĝĞğĢģĤĥĦħĪīĮįİıĴĵĶķĹĺĻļĽľŁłŃńŅņŇňŌōŐőŒœŔŕ"
        "ŖŗŘřŚśŜŝŞşŠšŢţŤťŪūŬŭŮůŰűŲųŸŹźŻżŽžſЁІАБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫ"
        "ЬЭЮЯабвгдежзийклмнопрстуфхцчшщъыьэюяёіҒғҚқҢңҮүҰұҺһӘәӨө–—‘’“”„•…‰"
        "€₽№™←↑→↓−≈≤≥"
    ),
}
# знаки, которых нет в шрифте стиля: их рисует следующий шрифт списка — Helvetica Neue Bold
# (/System/Library/Fonts/HelveticaNeue.ttc). ₸ нет в PT Mono; узких пробелов — в обоих
FALLBACK_EM = {"₸": 0.556, "\u2009": 0.044, "\u202f": 0.044}


FONTS = Path("/System/Library/Fonts/Supplemental")
DIN_FILE = FONTS / "DIN Condensed Bold.ttf"
PT_MONO_FILE = FONTS / "PTMono.ttc"


def _table(widths: dict[float, str]) -> dict[str, float]:
    return {ch: em for em, chars in widths.items() for ch in chars}


@dataclass(frozen=True)
class Style:
    name: str  # значение поля «стиль»
    key: str  # запись в `THEMES` (`theme.ts`)
    font: str = ""  # семейство шрифта темы; пусто — набор системных, проверять нечего
    font_file: Path | None = None  # без него ширины таблицы не про то, что нарисует Chrome
    widths: dict[str, float] = field(default_factory=dict)  # пусто — оценка `helvetica_em`
    upper: bool = False  # тема рисует заглавными: ширины считаются по ним
    safety: float = 1.0  # запас к ширине строки (кернинг, округление Chrome)
    line_height: float = 1.15  # как `lineHeight` темы
    # рамка текста выходит за блок строк на эти доли кегля: хвосты букв, поле плашки
    above_em: float = 0.05
    below_em: float = 0.27
    # зазор блока от края безопасной зоны: `(хвосты + поле OCR)·кегль + тень` (плюс общий запас)
    accent_em: float = 0.06
    descent_em: float = 0.25
    ocr_pad_em: float = 0.12
    shadow_px: int = 11
    plate_em: tuple[float, float, float] | None = None  # (поле вокруг, добавка сверху, снизу)
    caption_size: int = 84
    hook_size: int = 76
    hair_size: int = 64  # с этого кегля титр обходит и волосы
    plate_size: int = 72  # кегль `плашки`
    plate_line: float = 1.2
    digit_line: float = 1.2
    digit_caption_size: int = 68
    digit_bar_px: int = 0  # полоса под числом: сколько высоты она занимает в блоке цифры
    header: bool = False  # шапка с названием и полосой прогресса
    title_gap_px: int = 8  # между титром и субтитрами под ним (с плашками — между плашками)
    text_shift: float = 0.0  # `card.textShift` темы: сдвиг строк плашки внутри её высоты
    # на сколько em крупной цифры пробел в числе уже пробела шрифта (`digit.wordSpacing` темы)
    digit_space_cut: float = 0.0

    def spread_em(self) -> float:
        """Горизонтальное поле плашки под титром и субтитрами, em."""
        return self.plate_em[0] if self.plate_em else 0.0

    def em(self, ch: str) -> float:
        """Ширина знака в em — для переноса субтитров и титра."""
        if not self.widths:
            return helvetica_em(ch)
        drawn = ch.upper() if self.upper else ch
        return self.safety * sum(
            self.widths.get(c, FALLBACK_EM.get(c, UNKNOWN_EM)) for c in drawn
        )

    def card_em(self, ch: str) -> float:
        """То же для плашки и цифры: у `спокойного` знаки валют и процента шире оценки."""
        if not self.widths:
            return 1.0 if ch in _WIDE_SIGNS else 0.75 if ch in _SIGNS else helvetica_em(ch)
        return self.em(ch)


CALM = Style("спокойный", "calm")
NEWS = Style(
    "новостной", "news", "DIN Condensed", DIN_FILE, _table(DIN_WIDTHS), upper=True,
    safety=1.02, line_height=1.25, title_gap_px=28, text_shift=0.12,
    above_em=0.16, below_em=0.02, accent_em=0.16, descent_em=0.04, ocr_pad_em=0.08, shadow_px=0,
    plate_em=(0.12, 0.16, 0.0), caption_size=108, hook_size=104, hair_size=84, plate_size=88,
    plate_line=1.15, digit_line=1.15, digit_caption_size=84, digit_bar_px=40,
)  # fmt: skip
TERMINAL = Style(
    "терминальный", "terminal", "PT Mono", PT_MONO_FILE, _table(PT_MONO_WIDTHS), safety=1.01,
    line_height=1.35, title_gap_px=28, digit_space_cut=0.3,
    above_em=0.04, below_em=0.04, accent_em=0.04, descent_em=0.04, ocr_pad_em=0.08, shadow_px=0,
    plate_em=(0.14, 0.0, 0.0), caption_size=72, hook_size=68, hair_size=56, plate_size=60,
    plate_line=1.3, digit_line=1.3, digit_caption_size=56, header=True,
)  # fmt: skip
STYLES = (CALM, NEWS, TERMINAL)
BY_NAME = {s.name: s for s in STYLES}


def of(name: str | None) -> Style:
    """Стиль по имени из заявки или таймлайна; пусто — `спокойный`."""
    return BY_NAME[name] if name else CALM


def font_problem(style: Style) -> str | None:
    """Почему стилем нельзя собрать ролик: без файла шрифта Chrome нарисует запасной, шире
    расчётного, и текст поедет на лицо."""
    if style.font_file is None or style.font_file.is_file():
        return None
    return f"стиль «{style.name}»: нет шрифта {style.font} (файл {style.font_file})"
