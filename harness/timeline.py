"""`timeline.json`: что и где стоит в ролике. Из него берутся props для Remotion; позже из него же
строится проект CapCut.

Источник истины — кадры (`fps` в заголовке); секунды рядом — справочно. Базовая картинка Remotion —
`base` (`rough.mp4`); `clips` описывают, из каких кусков `source.mp4` она склеена. Ключевые кадры
музыки дробные: спад и подъём длятся 4,5 кадра. Слой `zooms` — планы крупности режима
«динамика» (`zoom.py`), в «голове» пуст. Слои `inserts`, `cards`, `sounds` есть в схеме и пока пустые.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

from harness import cut, request

VERSION = 1
FILE_NAME = "timeline.json"
PUBLIC_VIDEO = "video.mp4"  # имя базовой картинки в public-папке рендера
EMPTY_LAYERS = ("inserts", "cards", "sounds")
ZOOM = "крупность"  # виды событий смены картинки (`events`)
CUT = "склейка"

_NUM = (int, float)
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
        "base": {"file": str(base), **({} if crop is None else {"crop": crop})},
        "clips": placed,
        **({} if face is None else {"face": face}),
        **({} if places is None else {"places": places}),
        "layers": {
            "subtitles": [timed(g, g["startFrame"]) for g in groups],
            "title": timed(hook, 0) if hook else None,
            "music": soundtrack,
            "zooms": [timed(z, z["startFrame"]) for z in zooms or []],
            **{name: [] for name in EMPTY_LAYERS},
        },
    }


def events(doc: dict[str, Any], min_step: float) -> list[dict[str, Any]]:
    """Смены картинки, которые обещает таймлайн: {"frame", "kind", "ramp"} по порядку. Смена
    крупности — там, где масштаб отличается от прошлого плана не меньше чем на `min_step`; склейка —
    начало клипа. Смена субтитров событием не считается. Приёмка подтверждает каждое картинкой
    (`motion.py`); вставки и плашки добавятся сюда же."""
    total = doc["durationFrames"]
    shots = doc["layers"]["zooms"]
    out = [
        {"frame": b["startFrame"], "kind": ZOOM, "ramp": b["rampFrames"]}
        for a, b in itertools.pairwise(shots)
        if abs(b["scale"] - a["scale"]) >= min_step - 1e-9 and 0 < b["startFrame"] < total
    ]
    out += [
        {"frame": c["startFrame"], "kind": CUT, "ramp": 0}
        for c in doc["clips"]
        if 0 < c["startFrame"] < total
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


def validate(doc: Any) -> dict[str, Any]:
    """Проверяет версию и обязательные поля; ошибка называет поле. Возвращает `doc`."""
    if not isinstance(doc, dict):
        raise TimelineError("timeline.json: не объект JSON")
    if "version" in doc and doc["version"] != VERSION:
        raise TimelineError(
            f"timeline.json: поле «version» = {doc['version']!r}, поддерживается только {VERSION}"
        )
    _check(doc, _FIELDS, "")
    _check(doc["base"], {"file": str}, "base")
    for n, clip in enumerate(doc["clips"]):
        _check(clip, _CLIP, f"clips[{n}]")
    layers = doc["layers"]
    _check(layers, {"subtitles": list, **dict.fromkeys(("zooms", *EMPTY_LAYERS), list)}, "layers")
    for n, shot in enumerate(layers["zooms"]):
        _check(shot, _SHOT, f"layers.zooms[{n}]")
    for name in ("title", "music"):  # null — слоя в ролике нет, но само поле обязательно
        if name not in layers:
            raise TimelineError(f"timeline.json: нет обязательного поля «layers.{name}»")
    for n, group in enumerate(layers["subtitles"]):
        _check(group, _GROUP, f"layers.subtitles[{n}]")
        for k, word in enumerate(group["words"]):
            _check(word, _WORD, f"layers.subtitles[{n}].words[{k}]")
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


def props(doc: dict[str, Any]) -> dict[str, Any]:
    """Props композиции `TalkingHead` из таймлайна. Имена файлов — в public-папке рендера."""
    validate(doc)
    fps = doc["fps"]
    layers = doc["layers"]
    title, music = layers["title"], layers["music"]
    groups = [
        {
            **{k: g[k] for k in ("startFrame", "endFrame", "fontSize", "bottomPx")},
            "words": [{k: w[k] for k in _WORD} for w in g["words"]],
        }
        for g in layers["subtitles"]
    ]
    zooms = [{k: z[k] for k in _SHOT if k != "endFrame"} for z in layers["zooms"]]
    return {
        # без наездов поля нет: props «головы» прежние
        **({"zooms": zooms} if zooms else {}),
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
