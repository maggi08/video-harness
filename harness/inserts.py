"""`inserts.yaml`: перебивки, скриншоты, плашки и крупные цифры (режим «динамика»).

Файл пишет агент, правит владелец: что и где показать, харнес не выдумывает (D9). Место вставки —
фраза из речи, а не секунды (D10): смена нарезки его не ломает. Голос идёт дальше, свой звук
вставки выключен. Файл — данные: читается `safe_load`, пути — от папки ролика.

`load` проверяет всё, для чего не нужны слова (до приведения и распознавания), `place` — фразы по
словам нарезки, `layer` готовит приведённые копии файлов (кэш по отпечатку) и слой таймлайна.
Исходники вставок только читаются.
"""

from __future__ import annotations

import contextlib
import difflib
import hashlib
import json
import math
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from harness import (
    audio,
    cards,
    ingest,
    measure,
    placement,
    probe,
    qa,
    request,
    timeline,
    transcribe,
    vision,
)
from harness.styles import CALM, Style
from harness.text import code_span, display_name

FILE_NAME = "inserts.yaml"
BROLL = "перебивка"
SCREENSHOT = "скриншот"
PLATE = timeline.PLATE
DIGIT = timeline.DIGIT
# свои поля каждого вида; остальные — общие
KIND_FIELDS = {
    BROLL: ("файл",),
    SCREENSHOT: ("файл", "маркер"),
    PLATE: ("текст",),
    DIGIT: ("значение", "подпись"),
}
KINDS = tuple(KIND_FIELDS)
MEDIA = (BROLL, SCREENSHOT)  # вставки из файла
COMMON_FIELDS = ("вид", "фраза", "номер", "длительность")
FIELDS = (*COMMON_FIELDS, "файл", "маркер", "текст", "значение", "подпись")
MIN_S = 1.0  # D10в; верхняя граница — `dynamics.max_static_s` из допусков
DEFAULT_S = 2.5
VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".mkv", ".webm")
HEIC_SUFFIXES = (".heic", ".heif")  # так снимает iPhone; ffmpeg их целиком не читает — сперва `sips`
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", *HEIC_SUFFIXES)
SIPS = "/usr/bin/sips"  # штатный в macOS
SRGB_PROFILE = "/System/Library/ColorSync/Profiles/sRGB Profile.icc"  # снимки iPhone — в Display P3
PHRASE_MATCH = 0.8  # похожесть фразы и слов речи (буквы подряд): терпит расхождения распознавания
WORD_MATCH = 0.6  # первое и последнее слово окна похожи на первое и последнее слово фразы
MARKER_MATCH = 0.75  # то же для слов маркера: Vision путает буквы чаще, чем Whisper
ZOOM_END = 1.06  # D10е: наезд на скриншот за время вставки
# скриншот шире уменьшается: больше кадру 1080 не нужно. Высота почти не ограничена — страницу
# выше `SHOT_ASPECT` ширин вырезают вокруг маркера (`_window`), а не растягивают из уменьшенной
SHOT_MAX = (2160, 16000)
SHOT_ASPECT = 4
PLATE_CLEARANCE_PX = 40  # маркер высокого скриншота — не ниже этого над субтитрами: там их плашка
DARK = 0.45  # средняя яркость под маркером ниже — страница тёмная, полоса осветляет
CONVERT_VERSION = 2  # часть ключа кэша: поменялось приведение — копии делаются заново
TIMEOUT_S = 900

TEMPLATE = """\
# Вставки ролика (режим «динамика»). Пока список пуст, в ролике только смена крупности.
#
# Чтобы добавить вставку, уберите «# » в начале строк примера под «вставки:».
вставки:
# - вид: перебивка          # видео или фото на весь экран; голос идёт дальше
#   фраза: слова из речи    # с первого слова фразы вставка начинается
#   номер:                  # которое по счёту вхождение фразы; пусто — первое
#   файл: inserts/desk.mp4  # путь от папки ролика
#   длительность:           # секунды, от 1 до {max_s:g}; пусто — 2,5
# - вид: скриншот           # картинка целиком, медленный наезд
#   фраза: другие слова
#   файл: inserts/page.png
#   длительность: 3
#   маркер: слова на скриншоте, которые подсветить
# - вид: плашка             # короткий текст рядом с головой, на общем плане без субтитров
#   фраза: ещё слова
#   текст: Без телефона
# - вид: цифра              # крупная цифра на весь экран, счёт от нуля до значения
#   фраза: и ещё слова
#   значение: "1 250"       # в кавычках: «5 трлн $», «99,9 %»
#   подпись: шагов в день   # необязательно
"""


class InsertsError(RuntimeError):
    pass


class _UniqueKeyLoader(yaml.SafeLoader):
    """`safe_load`, который не берёт молча последнее значение повторного ключа: второй «вставки:»
    или забытое «- » выбросили бы вставки без единого слова."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[tuple[str, str]] = set()
        for key, _ in node.value:
            if not isinstance(key, yaml.ScalarNode):
                continue
            if (key.tag, key.value) in seen:
                raise InsertsError(
                    f"{FILE_NAME}: ключ «{display_name(key.value, 40)}» повторяется "
                    f"(строка {key.start_mark.line + 1}); у второй вставки должно быть «- » в начале"
                )
            seen.add((key.tag, key.value))
        # «значение» показывается буква в букву, а YAML читает «+5» как 5, «010» как 8, «1:30» как 90:
        # берётся исходный текст
        node.value = [
            (k, yaml.ScalarNode("tag:yaml.org,2002:str", v.value, v.start_mark, v.end_mark, v.style))
            if getattr(k, "value", None) == "значение" and v.tag == "tag:yaml.org,2002:int"
            else (k, v)
            for k, v in node.value
        ]
        return super().construct_mapping(node, deep=deep)


@dataclass(frozen=True)
class Insert:
    number_in_file: int
    kind: str
    phrase: str
    occurrence: int | None
    file: Path | None  # у плашки и цифры файла нет
    duration_s: float
    marker: str | None
    video: bool
    source_s: float | None = None  # длина видео; у картинки None
    text: str | None = None  # плашка
    value: str | None = None  # цифра
    caption: str | None = None  # подпись под цифрой

    @property
    def title(self) -> str:
        return f"вставка {self.number_in_file} ({self.kind}, «{display_name(self.phrase, 60)}»)"


def _input(file: Path) -> list[str]:
    """Вход ffmpeg; у картинки `%` и `*` в имени — буквы, а не шаблон последовательности кадров."""
    if file.suffix.lower() in IMAGE_SUFFIXES:
        return ["-f", "image2", "-pattern_type", "none", "-i", str(file)]
    return ["-i", str(file)]


def _decodable(file: Path, folder: Path) -> Path:
    """Файл, который читает ffmpeg: сам `file`, а для HEIC — его копия PNG в `folder`, сделанная
    `sips` (поворот снимка остаётся меткой, ffmpeg её применяет). Исходник не меняется."""
    if file.suffix.lower() not in HEIC_SUFFIXES:
        return file
    out = folder / "heic.png"
    cmd = [SIPS, "--matchTo", SRGB_PROFILE, "-s", "format", "png", str(file), "--out", str(out)]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=TIMEOUT_S, check=False,
            stdin=subprocess.DEVNULL,
        )  # fmt: skip
        why = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [f"код {proc.returncode}"]
        done = proc.returncode == 0 and out.is_file()
    except (OSError, subprocess.TimeoutExpired) as exc:
        why, done = [str(exc)], False
    if not done:
        raise InsertsError(
            f"файл {file.name}: HEIC переводит штатная программа macOS `sips`, она не отработала "
            f"({display_name(why[0], 200)}); сохраните снимок как JPEG или PNG"
        )
    return out


def _media_length(paths: dict[str, Any], file: Path) -> float | None:
    """Проверяет, что первый кадр читается; у видео возвращает длину картинки, у фото — None."""
    if file.suffix.lower() in HEIC_SUFFIXES:
        with tempfile.TemporaryDirectory(prefix="heic-") as tmp:
            return _media_length(paths, _decodable(file, Path(tmp)))
    cmd = [*audio.ffmpeg_cmd(paths), "-xerror", *_input(file), "-map", "0:v:0", "-frames:v", "1",
           "-f", "null", "-"]  # fmt: skip
    audio.run_ffmpeg(cmd, TIMEOUT_S, "проверка файла")
    if file.suffix.lower() in IMAGE_SUFFIXES:
        return None
    info = probe.probe(paths, file)
    return info["video_duration_s"] or info["duration_s"]


def _text(entry: dict[str, Any], name: str) -> str | None:
    value = entry.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise InsertsError(f"поле «{name}» должно быть строкой")
    return value.strip() or None


def _entry(
    paths: dict[str, Any], folder: Path, entry: Any, n: int, max_s: float, style: Style
) -> Insert:
    if not isinstance(entry, dict):
        raise InsertsError("это не список полей «имя: значение»")
    if unknown := [str(k) for k in entry if k not in FIELDS]:
        raise InsertsError(
            f"незнакомое поле «{display_name(unknown[0], 40)}»; есть: {', '.join(FIELDS)}"
        )
    kind = _text(entry, "вид")
    if kind not in KINDS:
        raise InsertsError(f"вид «{display_name(kind or '', 40)}»: бывает {', '.join(KINDS)}")
    phrase = _text(entry, "фраза")
    if not phrase or not measure.WORD_RE.findall(phrase):
        raise InsertsError("пусто поле «фраза»")
    occurrence = entry.get("номер")
    if occurrence is not None and (
        not isinstance(occurrence, int) or isinstance(occurrence, bool) or occurrence < 1
    ):
        raise InsertsError("«номер» — целое число от 1")
    raw = entry.get("длительность")
    duration = DEFAULT_S
    if raw is not None:
        try:
            duration = request.parse_duration("" if isinstance(raw, bool) else str(raw))
        except request.RequestError as exc:
            raise InsertsError(str(exc)) from exc
    if duration < MIN_S:
        raise InsertsError(f"длительность {duration:g} с меньше {MIN_S:g} с")
    if duration > max_s:
        raise InsertsError(
            f"длительность {duration:g} с больше {max_s:g} с: вставка сама станет статикой, "
            "разбейте на две"
        )
    marker = _text(entry, "маркер")
    if marker and kind != SCREENSHOT:
        raise InsertsError("«маркер» бывает только у скриншота")
    if alien := [k for k in entry if k not in (*COMMON_FIELDS, *KIND_FIELDS[kind]) and entry[k] is not None]:
        raise InsertsError(f"у вида «{kind}» нет поля «{alien[0]}»")
    if kind not in MEDIA:
        return _card(entry, Insert(n, kind, phrase, occurrence, None, duration, None, False), style)
    name = _text(entry, "файл")
    if not name:
        raise InsertsError("пусто поле «файл»")
    try:  # длинное имя, `~нетакого`, NUL в пути — тоже не тот ввод, а не traceback
        file = request.resolve_path(name, folder).resolve()
        found = file.is_file()
    except (OSError, ValueError, RuntimeError) as exc:
        raise InsertsError(
            f"путь «{display_name(name, 80)}» не читается: {display_name(exc, 200)}"
        ) from exc
    suffix = file.suffix.lower()
    allowed = IMAGE_SUFFIXES if kind == SCREENSHOT else IMAGE_SUFFIXES + VIDEO_SUFFIXES
    if not found:
        raise InsertsError(f"файла {file} нет")
    if suffix not in allowed:
        raise InsertsError(f"файл {file.name}: для вида «{kind}» нужен {', '.join(allowed)}")
    try:
        length = _media_length(paths, file)
    except (audio.FfmpegError, probe.ProbeError) as exc:
        raise InsertsError(f"файл {file.name} не читается: {display_name(exc, 200)}") from exc
    if length is not None and length < MIN_S:
        raise InsertsError(f"видео {file.name} короче {MIN_S:g} с")
    return Insert(
        n, kind, phrase, occurrence, file, duration, marker, suffix in VIDEO_SUFFIXES, length
    )


@contextlib.contextmanager
def _fitting(style: Style) -> Iterator[None]:
    """Отказ вписывания называет стиль: в другом тот же текст может входить."""
    try:
        yield
    except cards.CardError as exc:
        raise InsertsError(f"{exc} (стиль «{style.name}»)") from exc


def _card(entry: dict[str, Any], item: Insert, style: Style) -> Insert:
    """Плашка и цифра: текст проверяется на то, что он есть и входит в кадр."""
    try:
        if item.kind == PLATE:
            if not (text := _text(entry, "текст")):
                raise InsertsError("пусто поле «текст»")
            text = " ".join(text.split())
            with _fitting(style):
                cards.plate_fits(text, style)
            return replace(item, text=text)
        raw = entry.get("значение")
        if raw is not None and not isinstance(raw, str):
            raise InsertsError("«значение» возьмите в кавычки: так оно будет показано буква в букву")
        if not (value := (raw or "").strip()):
            raise InsertsError("пусто поле «значение»")
        caption = _text(entry, "подпись")
        caption = " ".join(caption.split()) if caption else None
        cards.parse_value(value)  # «нет числа» от стиля не зависит
        with _fitting(style):
            cards.digit_fit(value, caption, style=style)
        return replace(item, value=value, caption=caption)
    except cards.CardError as exc:
        raise InsertsError(str(exc)) from exc


def load(paths: dict[str, Any], folder: Path, max_s: float, style: Style = CALM) -> list[Insert]:
    """Вставки из `folder/inserts.yaml`; нет файла — пусто. Все проблемы — одним `InsertsError`.
    `style` — по нему проверяется, входят ли тексты плашек и цифр в кадр."""
    source = folder / FILE_NAME
    if not source.is_file():
        return []
    try:
        doc = yaml.load(source.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise InsertsError(f"{FILE_NAME} не прочитался: {display_name(exc, 300)}") from exc
    if doc is None:
        return []
    if not isinstance(doc, dict) or set(doc) - {"вставки"}:
        raise InsertsError(f"{FILE_NAME}: ожидается один список «вставки:»")
    entries = doc.get("вставки") or []
    if not isinstance(entries, list):
        raise InsertsError(f"{FILE_NAME}: «вставки» — не список")
    out, problems = [], []
    for n, entry in enumerate(entries, 1):
        try:
            out.append(_entry(paths, folder, entry, n, max_s, style))
        except InsertsError as exc:
            kind = entry.get("вид") if isinstance(entry, dict) else None
            label = f" ({display_name(kind, 40)})" if kind else ""
            problems.append(f"вставка {n}{label}: {exc}")
    if problems:
        raise InsertsError("; ".join(problems))
    return out


# --- фраза в речи --------------------------------------------------------------------------------


def _keys(text: str) -> list[str]:
    return [qa.fold_read(w) for w in measure.WORD_RE.findall(text)]


def _ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _alike(a: str, b: str) -> bool:
    return a.startswith(b) or b.startswith(a) or _ratio(a, b) >= WORD_MATCH


def _windows(want: list[str], words: list[str]) -> list[tuple[float, int, int, int]]:
    """(похожесть, −разница длин, начало, конец) окон в длину фразы и на слово короче или длиннее:
    распознавание склеивает и рвёт слова."""
    joined = "".join(want)
    out = []
    for size in {max(len(want) - 1, 1), len(want), len(want) + 1}:
        for i in range(len(words) - size + 1):
            score = _ratio(joined, "".join(words[i : i + size]))
            out.append((score, -abs(size - len(want)), i, i + size))
    return out


def find_phrase(want: list[str], words: list[str], threshold: float = PHRASE_MATCH) -> list[tuple[int, int]]:
    """Непересекающиеся вхождения `want` в `words` (обе — после `_keys`): [(начало, конец)] по порядку.

    Есть дословные (буквы подряд совпадают) — берутся только они: похожая форма слова раньше по
    тексту не должна их обходить. Нестрогие — только когда дословных нет.
    """
    if not want:
        return []
    picked: list[tuple[int, int]] = []
    ranked = sorted(_windows(want, words), key=lambda w: (-w[0], -w[1], w[2]))
    exact = [w for w in ranked if w[0] == 1.0]
    for score, _, a, b in exact or ranked:
        if score < threshold:
            break
        if not exact and not (_alike(words[a], want[0]) and _alike(words[b - 1], want[-1])):
            continue
        if all(b <= x or a >= y for x, y in picked):
            picked.append((a, b))
    return sorted(picked)


@dataclass(frozen=True)
class Placed:
    insert: Insert
    start: int
    end: int


def _available(item: Insert, fps: int, max_frames: int) -> int:
    """Сколько кадров вставка может идти: потолок длительности и длина видео."""
    if item.source_s is None:
        return max_frames
    return min(max_frames, math.floor(item.source_s * fps + 0.5))


def place(
    items: list[Insert],
    words: list[dict[str, Any]],
    fps: int,
    total: int,
    cuts: list[int],
    min_gap: int,
    max_s: float,
) -> tuple[list[Placed], list[str], list[str]]:
    """Кадры вставок по словам нарезки. Возвращает (вставки по порядку, чего не поставить, заметки).

    Начало — кадр первого слова фразы. Конец можно подвинуть: если до склейки или следующей
    вставки от него меньше `min_gap` кадров, он встаёт на неё, когда это позволяют потолок
    длительности и длина файла: иначе лицо мелькнуло бы на долю секунды.
    """
    tokens, starts, shown = [], [], []
    for w in words:
        for raw in measure.WORD_RE.findall(w["w"]):
            tokens.append(qa.fold_read(raw))
            starts.append(w["start"])
            shown.append(raw)
    found: list[tuple[int, int, Insert]] = []
    problems, notes = [], []
    for item in items:
        want = _keys(item.phrase)
        hits = find_phrase(want, tokens)
        if not hits:
            near = max(_windows(want, tokens), default=None)
            closest = (
                f"; ближайшая похожая — «{display_name(' '.join(shown[near[2] : near[3]]), 80)}» "
                f"({starts[near[2]]:.2f} с)"
                if near
                else "; слов в ролике нет"
            )
            problems.append(f"{item.title}: такой фразы в речи нет{closest}")
            continue
        number = item.occurrence or 1
        if number > len(hits):
            problems.append(f"{item.title}: фраза звучит {len(hits)} раз, вхождения {number} нет")
            continue
        a, b = hits[number - 1]
        start = round(starts[a] * fps)
        if start >= total:
            problems.append(f"{item.title}: фраза звучит после конца ролика")
            continue
        if "".join(tokens[a:b]) != "".join(want):
            notes.append(
                f"{item.title}: дословно такой фразы в речи нет, взята похожая — "
                f"«{display_name(' '.join(shown[a:b]), 80)}» ({starts[a]:.2f} с)"
            )
        if item.occurrence is None and len(hits) > 1:
            times = ", ".join(f"{starts[a]:.2f}" for a, _ in hits)
            notes.append(
                f"{item.title}: фраза звучит {len(hits)} раза ({times} с), взята первая; "
                "другую задаёт «номер»"
            )
        frames = round(item.duration_s * fps)
        length = min(frames, _available(item, fps, frames))
        if length < frames:
            notes.append(f"{item.title}: видео короче {item.duration_s:g} с, вставка кончается с ним")
        if total - start < round(MIN_S * fps):
            problems.append(
                f"{item.title}: от фразы до конца ролика {(total - start) / fps:.2f} с, вставка вышла бы "
                f"короче {MIN_S:g} с; перенесите её на фразу раньше или уберите"
            )
            continue
        if start + length > total:
            notes.append(f"{item.title}: ролик кончается раньше вставки, она обрезана")
        found.append((start, min(start + length, total), item))
    found.sort(key=lambda f: (f[0], f[2].number_in_file))
    kept: list[tuple[int, int, Insert]] = []
    for start, end, item in found:
        if kept and start < kept[-1][1]:
            problems.append(f"{kept[-1][2].title} и {item.title} пересекаются")
            continue
        kept.append((start, end, item))
    out = []
    for i, (start, end, item) in enumerate(kept):
        after = kept[i + 1][0] if i + 1 < len(kept) else total
        most = min(start + _available(item, fps, int(max_s * fps)), after)
        near = [  # `after` — следующая вставка или конец ролика
            c
            for c in [*cuts, after]
            if 0 < abs(c - end) < min_gap and start + round(MIN_S * fps) <= c <= most
        ]
        if near:
            moved = min(near, key=lambda c: (abs(c - end), c))
            notes.append(
                f"{item.title}: конец перенесён с {end / fps:.2f} на {moved / fps:.2f} с, "
                "к склейке, следующей вставке или концу ролика"
            )
            end = moved
        notes += _flashes(item, start, end, after, cuts, out[-1].end if out else 0, fps, total, min_gap)
        out.append(Placed(item, start, end))
    return out, problems, notes


def _flashes(
    item: Insert,
    start: int,
    end: int,
    after: int,
    cuts: list[int],
    previous_end: int,
    fps: int,
    total: int,
    min_gap: int,
) -> list[str]:
    """Зазоры короче `min_gap` у краёв вставки, которые убрать нельзя: лицо видно долю секунды. `after` —
    начало следующей вставки или `total`; зазор перед вставкой после другой вставки называет та."""
    out = []
    before = max([0, *(c for c in cuts if c <= start)])
    if before >= previous_end and 0 < start - before < min_gap:
        what = "склейки" if before else "начала ролика"
        out.append(
            f"{item.title}: план перед вставкой всего {(start - before) / fps:.2f} с (от {what}); "
            "начало держится за фразу"
        )
    boundary = min([after, *(c for c in cuts if c >= end)])
    if 0 < boundary - end < min_gap:
        what = "склейки" if boundary < after else "конца ролика" if after == total else "следующей вставки"
        out.append(
            f"{item.title}: план после вставки всего {(boundary - end) / fps:.2f} с (до {what}), "
            "перенести конец некуда"
        )
    return out


# --- приведённые копии и слой таймлайна ------------------------------------------------------------


def _filters(paths: dict[str, Any], item: Insert) -> str:
    chain = ["scale=w='trunc(iw*sar/2)*2':h=ih", "setsar=1"]
    if item.video:
        chain.append(ingest.video_filter(probe.probe(paths, item.file)))
        # метки цвета — на самих кадрах: ключи кодировщика неразмеченный вход не переписывают
        chain.append("setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv")
    if item.kind == SCREENSHOT:
        w, h = SHOT_MAX
        chain.append(
            f"scale=w='min({w},iw)':h='min({h},ih)':force_original_aspect_ratio=decrease,format=rgba"
        )
    else:
        chain.append(
            f"scale={placement.FRAME_W}:{placement.FRAME_H}:force_original_aspect_ratio=increase:"
            f"flags=lanczos,crop={placement.FRAME_W}:{placement.FRAME_H},setsar=1,"
            f"format={'yuv420p' if item.video else 'rgb24'}"
        )
    return ",".join(chain)


def prepare(paths: dict[str, Any], item: Insert, cache: Path, max_s: float) -> Path:
    """Копия файла вставки для рендера: видео — 1080×1920 SDR 30 кадров/с без звука, фото — тот же
    кадр, скриншот — PNG целиком. Кэш по отпечатку исходника."""
    key = json.dumps([transcribe.fingerprint(item.file), item.kind, max_s, CONVERT_VERSION])
    suffix = ".mp4" if item.video else ".png"
    dest = cache / (hashlib.sha1(key.encode()).hexdigest()[:16] + suffix)
    if dest.is_file():
        return dest
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="heic-", dir=cache) as tmp:
        try:
            _convert(paths, item, _decodable(item.file, Path(tmp)), dest, max_s)
        except InsertsError as exc:
            raise InsertsError(f"{item.title}: {exc}") from exc
    return dest


def _convert(paths: dict[str, Any], item: Insert, source: Path, dest: Path, max_s: float) -> None:
    part = dest.with_name(f"part-{dest.name}")
    cmd = [*audio.ffmpeg_cmd(paths), "-y", *_input(source), "-map", "0:v:0", "-an",
           "-vf", _filters(paths, item), "-map_metadata", "-1"]  # fmt: skip
    if item.video:
        cmd += [
            "-t", f"{max_s + 0.5:g}", "-r", str(ingest.TARGET_FPS),
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv", "-movflags", "+faststart",
        ]  # fmt: skip
    else:
        cmd += ["-frames:v", "1", "-update", "1"]
    try:
        audio.run_ffmpeg([*cmd, str(part)], TIMEOUT_S, f"приведение {item.file.name}")
    except audio.FfmpegError as exc:
        part.unlink(missing_ok=True)
        raise InsertsError(str(exc)) from exc
    part.replace(dest)


def image_size(paths: dict[str, Any], image: Path) -> tuple[int, int]:
    """(ширина, высота) приведённой PNG: из заголовка файла."""
    head = image.read_bytes()[:24]
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def shot_box(
    width: int,
    height: int,
    zone_top: float,
    captions_top: float,
    markers: list[dict[str, float]] | None = None,
) -> tuple[dict[str, float], float]:
    """Где скриншот стоит в начале вставки (px кадра) и доля его высоты, вокруг которой идёт наезд
    до `ZOOM_END`. К концу наезда ширина не больше кадра: по бокам ничего не режется.

    Помещается между верхом безопасной зоны и субтитрами — встаёт туда, наезд вокруг середины.
    Не помещается (снимок экрана телефона) — на всю ширину: без маркера верх страницы у верха зоны,
    с маркером страница сдвинута так, что полосы видны над субтитрами; наезд вокруг них.
    """
    top_edge = zone_top * placement.FRAME_H
    wide = placement.FRAME_W / width / ZOOM_END
    w, h = width * wide, height * wide
    if h * ZOOM_END <= captions_top - top_edge:
        origin, top = 0.5, (top_edge + captions_top) / 2 - h / 2
    elif not markers:
        origin, top = 0.0, top_edge
    else:
        first = min(m["top"] for m in markers)
        last = max(m["top"] + m["height"] for m in markers)
        origin = (first + last) / 2
        limit = captions_top - PLATE_CLEARANCE_PX
        # середина полос — в середину видимой части: продолжение строки видно над субтитрами;
        # конец страницы не поднимается выше них
        top = max((top_edge + limit) / 2 - origin * h, captions_top - h)
        top = min(top, top_edge, limit - (origin + (last - origin) * ZOOM_END) * h)
        top = max(top, top_edge - (origin - (origin - first) * ZOOM_END) * h)
    box = {
        "left": round((placement.FRAME_W - w) / 2, 1),
        "top": round(top, 1),
        "width": round(w, 1),
        "height": round(h, 1),
    }
    return box, round(origin, 4)


def marker_rects(
    lines: list[dict[str, Any]], phrase: str, loose: list[str] | None = None
) -> list[dict[str, float]]:
    """Рамки слов `phrase` на картинке по ответу Vision (`lines` с `words`), по строке на полосу;
    доли картинки. Не нашлись — пусто. В `loose` кладётся прочитанное, если взято не дословное."""
    tokens, owners = [], []
    for row, line in enumerate(sorted(lines, key=lambda x: (x["box"][1], x["box"][0]))):
        for word in line.get("words") or []:
            for key in _keys(word["text"]):
                tokens.append(key)
                owners.append((row, word["box"]))
    hits = find_phrase(_keys(phrase), tokens, MARKER_MATCH)
    if not hits:
        return []
    found = tokens[hits[0][0] : hits[0][1]]
    if loose is not None and "".join(found) != "".join(_keys(phrase)):
        loose.append(" ".join(found))
    rows: dict[int, list[list[float]]] = {}
    for row, box in owners[hits[0][0] : hits[0][1]]:
        rows.setdefault(row, []).append(box)
    out = []
    for boxes in rows.values():
        x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
        out.append(
            {"left": round(x0, 4), "top": round(y0, 4),
             "width": round(x1 - x0, 4), "height": round(y1 - y0, 4)}
        )  # fmt: skip
    return out


def _brightness(paths: dict[str, Any], image: Path, rect: dict[str, float], work: Path) -> float:
    raw = work / "marker.gray"
    crop = (
        f"crop=w='max(1,iw*{rect['width']})':h='max(1,ih*{rect['height']})':"
        f"x='iw*{rect['left']}':y='ih*{rect['top']}',scale=1:1:flags=area,format=gray"
    )
    cmd = [*audio.ffmpeg_cmd(paths), "-y", *_input(image), "-vf", crop, "-f", "rawvideo", str(raw)]
    audio.run_ffmpeg(cmd, TIMEOUT_S, "яркость под маркером")
    return raw.read_bytes()[0] / 255


def _window(
    paths: dict[str, Any], image: Path, markers: list[dict[str, float]]
) -> tuple[Path, list[dict[str, float]]]:
    """Очень длинный снимок страницы вырезается вокруг маркера (без него — сверху): целиком его не
    показать, а уменьшенная копия размыла бы буквы. Возвращает (файл, полосы в долях выреза)."""
    width, height = image_size(paths, image)
    keep = width * SHOT_ASPECT
    if height <= keep:
        return image, markers
    top = 0
    if markers:
        first = min(m["top"] for m in markers)
        last = max(m["top"] + m["height"] for m in markers)
        top = round(min(max((first + last) / 2 * height - keep / 2, 0), height - keep))
    dest = image.with_name(f"{image.stem}-{top}.png")
    if not dest.is_file():
        part = dest.with_name(f"part-{dest.name}")
        cmd = [*audio.ffmpeg_cmd(paths), "-y", *_input(image), "-vf", f"crop=iw:{keep}:0:{top}",
               "-frames:v", "1", "-update", "1", str(part)]  # fmt: skip
        audio.run_ffmpeg(cmd, TIMEOUT_S, "вырез длинного скриншота")
        part.replace(dest)
    moved = [
        {**m, "top": round((m["top"] * height - top) / keep, 4),
         "height": round(m["height"] * height / keep, 4)}
        for m in markers
    ]  # fmt: skip
    return dest, moved


def layer(
    paths: dict[str, Any],
    placed: list[Placed],
    cache: Path,
    work: Path,
    fps: int,
    max_s: float,
    zone_top: float,
    captions_top: float,
    title: tuple[int, float] | None = None,
    header: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Слой `inserts` таймлайна и заметки отчёта. `title` — (кадр, где титр гаснет, низ его рамки px):
    скриншот под титром начинается ниже него. С шапкой (`header`) `zone_top` — её низ, и страница
    выше него не видна."""
    out, notes = [], []
    for p in placed:
        item = p.insert
        assert item.file is not None
        file = prepare(paths, item, cache, max_s)
        end = p.end
        media = "video" if item.video else "photo"
        extra: dict[str, Any] = {}
        if item.kind == SCREENSHOT:
            media = "screenshot"
            extra["zoomTo"] = ZOOM_END
            extra["markers"] = []
            if item.marker:
                try:
                    (read,) = vision.analyze(paths, [file], text=True, words=True)
                    loose: list[str] = []
                    rects = marker_rects(read["lines"], item.marker, loose)
                    if loose:
                        notes.append(
                            f"{item.title}: дословно слов маркера на скриншоте нет, подсвечено похожее — "
                            f"«{display_name(loose[0], 60)}»"
                        )
                    if rects:
                        extra["markers"] = rects
                    else:
                        notes.append(
                            f"{item.title}: маркер {code_span(item.marker, 60)} на скриншоте не найден, "
                            "скриншот без маркера"
                        )
                except vision.VisionError as exc:
                    notes.append(f"{item.title}: скриншот без маркера: {display_name(exc, 200)}")
            file, extra["markers"] = _window(paths, file, extra["markers"])
            if extra["markers"]:
                dark = _brightness(paths, file, extra["markers"][0], work) < DARK
                extra["blend"] = "screen" if dark else "multiply"
            top_edge = zone_top
            if header:
                extra["clipTop"] = round(top_edge * placement.FRAME_H, 1)
            if title and p.start < title[0]:
                top_edge = max(zone_top, (title[1] + placement.MARGIN_PX) / placement.FRAME_H)
                extra["clipTop"] = round(top_edge * placement.FRAME_H, 1)
            extra["box"], origin = shot_box(
                *image_size(paths, file), top_edge, captions_top, extra["markers"]
            )
            if origin != 0.5:
                extra["zoomOrigin"] = origin
        notes.append(
            f"Вставка: {item.kind} {code_span(item.file.name, 60)} на «{display_name(item.phrase, 60)}», "
            f"{p.start / fps:.2f}–{end / fps:.2f} с"
        )
        out.append(
            {"startFrame": p.start, "endFrame": end, "kind": item.kind, "media": media,
             "file": str(file), "phrase": item.phrase, "source": str(item.file), **extra}
        )  # fmt: skip
    return out, notes
