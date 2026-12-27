"""Ширины знаков прямо из файла шрифта (TrueType и коллекция `.ttc`): так получены и так
перепроверяются таблицы `harness/styles.py`. Только чтение таблиц `name`, `head`, `hhea`, `hmtx`,
`cmap` стандартной библиотекой; рабочему коду модуль не нужен.

`uv run python tests/fontfile.py` печатает таблицы целиком: знаки `CHARSET`, которые есть в шрифте,
по ширинам.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

DIN = Path("/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf")
PT_MONO = Path("/System/Library/Fonts/Supplemental/PTMono.ttc")
HELVETICA = Path("/System/Library/Fonts/HelveticaNeue.ttc")

# какие знаки есть в таблицах: ASCII, Latin-1 и Latin Extended-A (без мягкого переноса: его не
# рисуют), русские и казахские буквы, знаки из речи и заявки
CHARSET = "".join(
    [
        *map(chr, range(0x20, 0x7F)),
        *(chr(c) for c in range(0xA0, 0x180) if c != 0xAD),
        *map(chr, range(0x410, 0x450)),
        "ЁёӘәҒғҚқҢңӨөҰұҮүҺһІі",
        "\u2009\u202f€₸₽—–−…№„“”’‘•≈≤≥‰™→←↑↓",
    ]
)


@dataclass(frozen=True)
class Font:
    ascent: float  # доли em по `hhea`
    descent: float
    widths: dict[str, float]  # знак → ширина в em


def _tables(data: bytes, at: int) -> dict[str, int]:
    count = struct.unpack_from(">H", data, at + 4)[0]
    rows = (struct.unpack_from(">4sIII", data, at + 12 + 16 * i) for i in range(count))
    return {tag.decode("latin-1"): offset for tag, _, offset, _ in rows}


def _full_name(data: bytes, table: int) -> str:
    """Полное имя (запись 4): у части системных шрифтов оно есть только в записи платформы Mac."""
    _, count, strings = struct.unpack_from(">HHH", data, table)
    mac = ""
    for i in range(count):
        platform, _, language, kind, length, offset = struct.unpack_from(">6H", data, table + 6 + 12 * i)
        if kind != 4:
            continue
        start = table + strings + offset
        if platform == 3 and language == 0x409:
            return data[start : start + length].decode("utf-16-be")
        if platform == 1:
            mac = data[start : start + length].decode("mac-roman")
    return mac


def _cmap(data: bytes, table: int) -> dict[int, int]:
    """Код знака → номер глифа (форматы 4 и 12)."""
    out: dict[int, int] = {}
    for i in range(struct.unpack_from(">H", data, table + 2)[0]):
        at = table + struct.unpack_from(">I", data, table + 8 + 8 * i)[0]
        kind = struct.unpack_from(">H", data, at)[0]
        if kind == 4:
            n = struct.unpack_from(">H", data, at + 6)[0] // 2
            ends = struct.unpack_from(f">{n}H", data, at + 14)
            starts = struct.unpack_from(f">{n}H", data, at + 16 + 2 * n)
            deltas = struct.unpack_from(f">{n}H", data, at + 16 + 4 * n)
            ranges_at = at + 16 + 6 * n
            ranges = struct.unpack_from(f">{n}H", data, ranges_at)
            for k in range(n):
                for code in range(starts[k], min(ends[k] + 1, 0xFFFF)):
                    glyph = code
                    if ranges[k]:
                        where = ranges_at + 2 * k + ranges[k] + 2 * (code - starts[k])
                        glyph = struct.unpack_from(">H", data, where)[0]
                        if not glyph:
                            continue
                    if glyph := (glyph + deltas[k]) & 0xFFFF:
                        out[code] = glyph
        elif kind == 12:
            for k in range(struct.unpack_from(">I", data, at + 12)[0]):
                first, last, glyph = struct.unpack_from(">III", data, at + 16 + 12 * k)
                out.update({code: glyph + code - first for code in range(first, last + 1)})
    return out


def load(path: Path, full_name: str) -> Font:
    """Начертание `full_name` из файла; нет такого — `ValueError`."""
    data = path.read_bytes()
    offsets = (0,)
    if data[:4] == b"ttcf":
        offsets = struct.unpack_from(f">{struct.unpack_from('>I', data, 8)[0]}I", data, 12)
    for at in offsets:
        tables = _tables(data, at)
        if _full_name(data, tables["name"]) != full_name:
            continue
        em = struct.unpack_from(">H", data, tables["head"] + 18)[0]
        ascent, descent = struct.unpack_from(">hh", data, tables["hhea"] + 4)
        metrics = struct.unpack_from(">H", data, tables["hhea"] + 34)[0]
        widths = {
            chr(code): round(
                struct.unpack_from(">H", data, tables["hmtx"] + 4 * min(glyph, metrics - 1))[0] / em, 3
            )
            for code, glyph in _cmap(data, tables["cmap"]).items()
        }
        return Font(ascent / em, -descent / em, widths)
    raise ValueError(f"{path.name}: начертания «{full_name}» нет")


def table(path: Path, full_name: str) -> dict[str, float]:
    """Таблица ширин стиля: знаки `CHARSET`, которые есть в начертании `full_name`."""
    widths = load(path, full_name).widths
    return {ch: widths[ch] for ch in CHARSET if ch in widths}


def main() -> None:
    for path, name in ((DIN, "DIN Condensed Bold"), (PT_MONO, "PT Mono Bold")):
        grouped: dict[float, str] = {}
        for ch, width in sorted(table(path, name).items()):
            grouped[width] = grouped.get(width, "") + ch
        font = load(path, name)
        print(f"{name}: ascent {font.ascent:g}, descent {font.descent:g}")
        for width, chars in sorted(grouped.items()):
            print(f"    {width}: {chars!r},")
        print(f"  нет в шрифте: {''.join(c for c in CHARSET if c not in font.widths)!r}")


if __name__ == "__main__":
    main()
