"""`timeline.json`: что и где стоит в ролике. Из него берутся props для Remotion; позже из него же
строится проект CapCut.

Источник истины — кадры (`fps` в заголовке); секунды рядом — справочно. Базовая картинка Remotion —
`base` (`rough.mp4`); `clips` описывают, из каких кусков `source.mp4` она склеена. Ключевые кадры
музыки дробные: спад и подъём длятся 4,5 кадра. Слой `zooms` — планы крупности режима
«динамика» (`zoom.py`), в «голове» пуст; `inserts` — перебивки и скриншоты (`inserts.py`). `lost` —
вставки из плана, которым не нашлось места; `cards` — плашки и крупные цифры (`cards.py`),
`sounds` — звуки появления вставок (`sounds.py`). `style` (стиль оформления, `styles.py`) и слой
`header` (шапка) пишутся, только когда они есть: без них ролик `спокойный`.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

from harness import cut, request, styles

VERSION = 1
FILE_NAME = "timeline.json"
PUBLIC_VIDEO = "video.mp4"  # имя базовой картинки в public-папке рендера
LIST_LAYERS = ("zooms", "inserts", "cards", "sounds")
PLATE = "плашка"  # виды `cards`
DIGIT = "цифра"
ZOOM = "крупность"  # виды событий смены картинки (`events`)
CUT = "склейка"
INSERT = "вставка"
CARD = "плашка на экране"

_NUM = (int, float)
# границы чисел из `timeline.json`: файл лежит рядом с роликом и может быть чужим, а кадры и окно кропа
# уходят в фильтры ffmpeg
_MAX_SIDE = 16384
_MAX_FRAMES = 10**7  # 92 часа при 30 кадрах/с
_FRAME_LIMITS = dict.fromkeys(("inFrame", "outFrame", "startFrame", "endFrame", "rampFrames"), (0, _MAX_FRAMES))
_HEAD_LIMITS = {  # поля верхнего уровня: `height` шапки без строки текста — ноль, это другое поле
    "fps": (1, 240),
    "width": (1, _MAX_SIDE),
    "height": (1, _MAX_SIDE),
    "durationFrames": (1, _MAX_FRAMES),
}
_CROP = dict.fromkeys(("width", "height", "x", "y", "source_width", "source_height"), int)
_FIELDS: dict[str, Any] = {
    "version": int,
    "fps": int,
    "width": int,
    "height": int,
    "durationFrames": int,
    "durationSeconds": _NUM,
    "mode": str,
    "base": dict,
    "clips": list,
    "layers": dict,
}
_CLIP = {"file": str, "inFrame": int, "outFrame": int, "startFrame": int}
_GROUP = {"startFrame": int, "endFrame": int, "fontSize": int, "bottomPx": _NUM, "words": list}
_WORD = {"text": str, "startFrame": int}
_TITLE = {"text": str, "startFrame": int, "endFrame": int, "fontSize": int, "topPx": _NUM}
_MUSIC = {"file": str, "keyframes": list}
_SHOT = {"startFrame": int, "endFrame": int, "scale": _NUM, "x": _NUM, "y": _NUM, "rampFrames": int}
_KEYFRAME = {"frame": _NUM, "gain": _NUM}
_INSERT = {"startFrame": int, "endFrame": int, "media": str, "file": str}
_INSERT_PROPS = (
    "startFrame", "endFrame", "media", "box", "zoomTo", "zoomOrigin", "markers", "blend", "clipTop",
)  # fmt: skip
_CARD = {"startFrame": int, "endFrame": int, "kind": str, "box": list, "fontSize": int, "top": _NUM}
_SOUND = {"startFrame": int, "endFrame": int, "file": str, "gain": _NUM}
_HEADER_PROPS = ("text", "fontSize", "top", "height", "padX", "barTop", "barHeight")
_HEADER = {"text": str, "fontSize": int, "top": _NUM, "height": int, "padX": int, "barTop": _NUM,
           "barHeight": int, "box": list}  # fmt: skip
_CARD_PROPS = {
    PLATE: ("plate", ("lines", "fontSize", "lineHeight", "top", "height", "padX")),
    DIGIT: ("digit", ("prefix", "number", "suffix", "unit", "unitSize", "steps", "fontSize", "affixSize", "numberHeight",
                      "gap", "captionLines", "captionSize", "lineHeight", "top")),
}  # fmt: skip


class TimelineError(RuntimeError):
    pass


def _seconds(frame: float, fps: int) -> float:
    return round(frame / fps, 4)


def source_clips(cut_dir: Path, total_frames: int) -> list[tuple[str, int, int]]:
    """[(файл, вход, выход)] в кадрах. Папка без `cutlist.json` — один клип: `rough.mp4` целиком."""
    path = cut_dir / "cutlist.json"
    if not path.is_file():
        return [(str(cut_dir / "rough.mp4"), 0, total_frames)]
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TimelineError(f"cutlist.json не прочитался: {exc}") from exc
    if not isinstance(doc, dict):
        raise TimelineError("cutlist.json: не объект JSON")
    return [(str(cut_dir / "source.mp4"), a, b) for a, b in cut.clip_frames(doc)]


def build(
    *,
    fps: int,
    width: int,
    height: int,
    total_frames: int,
    base: Path,
    crop: dict[str, Any] | None = None,
    clips: list[tuple[str, int, int]],
    groups: list[dict[str, Any]],
    hook: dict[str, Any] | None,
    music: tuple[Path, list[list[float]]] | None,
    mode: str = request.MODE_HEAD,
    face: dict[str, Any] | None = None,
    places: list[dict[str, Any]] | None = None,
    zooms: list[dict[str, Any]] | None = None,
    inserts: list[dict[str, Any]] | None = None,
    lost: list[str] | None = None,
    cards: list[dict[str, Any]] | None = None,
    sounds: list[dict[str, Any]] | None = None,
    style: styles.Style = styles.CALM,
    header: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Документ таймлайна. `groups` и `hook` — раскладка `assemble` в кадрах, `music` — файл и
    ключевые кадры `[секунды, множитель]`. `crop` — окно, вырезанное из `base` перед рендером (запись не
    9:16): рамки лица сняты с этого окна. `face` — рамки лица на кадрах (после кропа), `places` —
    выбранное место субтитров: следующим этапам не нужно запускать Vision заново (D10)."""
    placed, at = [], 0
    for file, a, b in clips:
        placed.append(
            {
                "file": file,
                "inFrame": a,
                "outFrame": b,
                "startFrame": at,
                "in": _seconds(a, fps),
                "out": _seconds(b, fps),
                "start": _seconds(at, fps),
            }
        )
        at += b - a

    def timed(item: dict[str, Any], start: int) -> dict[str, Any]:
        if "words" in item:
            words = [{**w, "start": _seconds(w["startFrame"], fps)} for w in item["words"]]
            item = {**item, "words": words}
        return {
            **item,
            "startFrame": start,
            "start": _seconds(start, fps),
            "end": _seconds(item["endFrame"], fps),
        }

    soundtrack = None
    if music is not None:
        keys = [{"frame": round(t * fps, 4), "seconds": t, "gain": g} for t, g in music[1]]
        soundtrack = {"file": str(music[0]), "keyframes": keys}
    return {
        "version": VERSION,
        "fps": fps,
        "width": width,
        "height": height,
        "durationFrames": total_frames,
        "durationSeconds": _seconds(total_frames, fps),
        "mode": mode,
        **({} if style is styles.CALM else {"style": style.name}),
        "base": {"file": str(base), **({} if crop is None else {"crop": crop})},
        "clips": placed,
        **({"lost": lost} if lost else {}),
        **({} if face is None else {"face": face}),
        **({} if places is None else {"places": places}),
        "layers": {
            "subtitles": [timed(g, g["startFrame"]) for g in groups],
            "title": timed(hook, 0) if hook else None,
            "music": soundtrack,
            "zooms": [timed(z, z["startFrame"]) for z in zooms or []],
            "inserts": [timed(i, i["startFrame"]) for i in inserts or []],
            "cards": [timed(c, c["startFrame"]) for c in cards or []],
            "sounds": [timed(x, x["startFrame"]) for x in sounds or []],
            **({"header": header} if header else {}),
        },
    }


def hidden_spans(doc: dict[str, Any]) -> list[tuple[int, int]]:
    """[(первый кадр, кадр после последнего)] перебивок, скриншотов и крупных цифр: там головы не
    видно."""
    layers = doc["layers"]
    full = [*layers["inserts"], *(c for c in layers["cards"] if c["kind"] == DIGIT)]
    return sorted((i["startFrame"], i["endFrame"]) for i in full)


def plates(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for c in doc["layers"].get("cards") or [] if c["kind"] == PLATE]


def covered(spans: list[tuple[int, int]], frame: int) -> bool:
    """Кадр под вставкой: промежутки — [первый, кадр после последнего)."""
    return any(a <= frame < b for a, b in spans)


def free_spans(spans: list[tuple[int, int]], total: int) -> list[tuple[int, int]]:
    """Непустые промежутки [0, total) вне вставок `spans` (по порядку, без пересечений)."""
    edges = [0, *(x for span in spans for x in span), total]
    return [(a, b) for a, b in list(itertools.pairwise(edges))[::2] if a < b]


def events(doc: dict[str, Any], min_step: float) -> list[dict[str, Any]]:
    """Смены картинки, которые обещает таймлайн: {"frame", "kind", "ramp"} по порядку. Смена
    крупности — там, где масштаб отличается от прошлого плана не меньше чем на `min_step`; склейка —
    начало клипа; вставка (и крупная цифра) — её начало и конец; плашка — её появление и уход. Под
    вставкой и на её краях склеек и крупности не видно: они не в счёт. Смена субтитров событием не
    считается. Приёмка подтверждает каждое картинкой (`motion.py`)."""
    total = doc["durationFrames"]
    shots = doc["layers"]["zooms"]
    spans = hidden_spans(doc)

    def shown(frame: int) -> bool:
        # и под вставкой, и на обоих её краях (`frame - 1` — это край `b`)
        return 0 < frame < total and not (covered(spans, frame) or covered(spans, frame - 1))

    out = [
        {"frame": b["startFrame"], "kind": ZOOM, "ramp": b["rampFrames"]}
        for a, b in itertools.pairwise(shots)
        if abs(b["scale"] - a["scale"]) >= min_step - 1e-9 and shown(b["startFrame"])
    ]
    out += [
        {"frame": c["startFrame"], "kind": CUT, "ramp": 0}
        for c in doc["clips"]
        if shown(c["startFrame"])
    ]
    out += [
        {"frame": f, "kind": INSERT, "ramp": 0}
        for f in sorted({f for span in spans for f in span})
        if 0 < f < total
    ]
    out += [
        {"frame": f, "kind": CARD, "ramp": 0}
        for f in sorted({c[k] for c in plates(doc) for k in ("startFrame", "endFrame")})
        if shown(f)
    ]
    return sorted(out, key=lambda e: (e["frame"], e["kind"]))


def _check(obj: Any, spec: dict[str, Any], where: str) -> None:
    if not isinstance(obj, dict):
        raise TimelineError(f"timeline.json: «{where}» — не объект")
    for name, kind in spec.items():
        field = f"{where}.{name}" if where else name
        if name not in obj:
            raise TimelineError(f"timeline.json: нет обязательного поля «{field}»")
        if not isinstance(obj[name], kind) or isinstance(obj[name], bool):
            raise TimelineError(f"timeline.json: поле «{field}» не того типа")
        if isinstance(obj[name], float) and not math.isfinite(obj[name]):
            raise TimelineError(f"timeline.json: поле «{field}» — не конечное число")
        low, high = (_FRAME_LIMITS if where else _FRAME_LIMITS | _HEAD_LIMITS).get(name, (None, None))
        if low is not None and not low <= obj[name] <= high:
            raise TimelineError(f"timeline.json: поле «{field}» вне границ")


def _check_crop(crop: Any) -> None:
    """Окно кропа: целые числа внутри кадра записи (`fit.py`)."""
    _check(crop, _CROP, "base.crop")
    for side, at, size in (("source_width", "x", "width"), ("source_height", "y", "height")):
        frame, start, length = crop[side], crop[at], crop[size]
        # +1: начало и размер окна округляются порознь
        if not (0 < frame <= _MAX_SIDE and 0 < length <= frame and 0 <= start <= frame - length + 1):
            raise TimelineError(f"timeline.json: окно «base.crop» ({at}, {size}) вне кадра")


def validate(doc: Any) -> dict[str, Any]:
    """Проверяет версию и обязательные поля; ошибка называет поле. Возвращает `doc`."""
    if not isinstance(doc, dict):
        raise TimelineError("timeline.json: не объект JSON")
    if "version" in doc and doc["version"] != VERSION:
        raise TimelineError(
            f"timeline.json: поле «version» = {doc['version']!r}, поддерживается только {VERSION}"
        )
    _check(doc, _FIELDS, "")
    if "style" in doc and doc["style"] not in styles.BY_NAME:
        raise TimelineError(
            f"timeline.json: поле «style» — неизвестный стиль; есть: {', '.join(styles.BY_NAME)}"
        )
    _check(doc["base"], {"file": str}, "base")
    if "crop" in doc["base"]:
        _check_crop(doc["base"]["crop"])
    for n, clip in enumerate(doc["clips"]):
        _check(clip, _CLIP, f"clips[{n}]")
    layers = doc["layers"]
    _check(layers, {"subtitles": list, **dict.fromkeys(LIST_LAYERS, list)}, "layers")
    for n, shot in enumerate(layers["zooms"]):
        _check(shot, _SHOT, f"layers.zooms[{n}]")
    for name, spec in (("inserts", _INSERT), ("cards", _CARD), ("sounds", _SOUND)):
        for n, item in enumerate(layers[name]):
            _check(item, spec, f"layers.{name}[{n}]")
    for name in ("title", "music"):  # null — слоя в ролике нет, но само поле обязательно
        if name not in layers:
            raise TimelineError(f"timeline.json: нет обязательного поля «layers.{name}»")
    for n, group in enumerate(layers["subtitles"]):
        _check(group, _GROUP, f"layers.subtitles[{n}]")
        for k, word in enumerate(group["words"]):
            _check(word, _WORD, f"layers.subtitles[{n}].words[{k}]")
    if layers.get("header") is not None:
        _check(layers["header"], _HEADER, "layers.header")
    if layers["title"] is not None:
        _check(layers["title"], _TITLE, "layers.title")
    if layers["music"] is not None:
        _check(layers["music"], _MUSIC, "layers.music")
        for n, key in enumerate(layers["music"]["keyframes"]):
            _check(key, _KEYFRAME, f"layers.music.keyframes[{n}]")
    return doc


def load(path: Path) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TimelineError(f"timeline.json не прочитался: {exc}") from exc
    return validate(doc)


def save(doc: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def insert_name(n: int, item: dict[str, Any]) -> str:
    """Имя файла вставки `n` в public-папке рендера."""
    return f"insert{n}{Path(item['file']).suffix}"


def sound_name(item: dict[str, Any]) -> str:
    """Имя файла звука в public-папке рендера."""
    return f"sound-{Path(item['file']).name}"


def props(doc: dict[str, Any]) -> dict[str, Any]:
    """Props композиции `TalkingHead` из таймлайна. Имена файлов — в public-папке рендера."""
    validate(doc)
    fps = doc["fps"]
    layers = doc["layers"]
    title, music = layers["title"], layers["music"]
    groups = [
        {
            **{k: g[k] for k in ("startFrame", "endFrame", "fontSize", "bottomPx")},
            **({"plate": True} if g.get("plate") else {}),
            "words": [{k: w[k] for k in _WORD} for w in g["words"]],
        }
        for g in layers["subtitles"]
    ]
    zooms = [{k: z[k] for k in _SHOT if k != "endFrame"} for z in layers["zooms"]]
    inserts = [
        {**{k: i[k] for k in _INSERT_PROPS if k in i}, "src": insert_name(n, i)}
        for n, i in enumerate(layers["inserts"])
    ]
    cards = []
    for c in layers["cards"]:
        kind, names = _CARD_PROPS[c["kind"]]
        cards.append({"type": kind, **{k: c[k] for k in ("startFrame", "endFrame", *names)}})
    sounds = [
        {"startFrame": x["startFrame"], "durationFrames": x["endFrame"] - x["startFrame"],
         "src": sound_name(x), "gain": x["gain"]}
        for x in layers["sounds"]
    ]  # fmt: skip
    style = styles.of(doc.get("style"))
    header = layers.get("header")
    return {
        # `спокойный` без шапки — props прежние
        **({} if style is styles.CALM else {"theme": style.key}),
        **({"header": {k: header[k] for k in _HEADER_PROPS}} if header else {}),
        # без наездов, вставок, плашек и звуков полей нет: props «головы» прежние
        **({"zooms": zooms} if zooms else {}),
        **({"inserts": inserts} if inserts else {}),
        **({"cards": cards} if cards else {}),
        **({"sounds": sounds} if sounds else {}),
        "videoSrc": PUBLIC_VIDEO,
        "durationInFrames": doc["durationFrames"],
        "groups": groups,
        "hook": None
        if title is None
        else {k: title[k] for k in ("text", "endFrame", "fontSize", "topPx")},
        "music": None
        if music is None
        else {
            "src": f"music{Path(music['file']).suffix}",
            "gain": [[_seconds(k["frame"], fps), k["gain"]] for k in music["keyframes"]],
        },
    }
