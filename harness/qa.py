"""Приёмщик: ролик против допусков `config/tolerances.yaml` и образца → таблица вердиктов и лист кадров.

Допуски читаются только из `config/tolerances.yaml` (AC-4.6): ни параметра функции, ни флага
CLI, ни переменной окружения, которые их меняют. Вердикты:
PASS/FAIL — блокирующие строки (формат, громкость, громкость по кускам речи, хук, субтитры,
безопасная зона, лицо не закрыто, в «динамике» статика и вставки, длительность из заявки); «справочно» — темп, число планов, медиана плана и
длительность против образца; «не проверено» — сверка субтитров с речью для языка вне
`config/cut.yaml: full_languages`. Код выхода ≠ 0 только при FAIL.

Безопасная зона блокирует только наш текст — строки OCR, совпадающие с подписями и титром из
`captions.json` (`groups`, `hook`); для `.srt` титр неизвестен, поэтому в окне хука блокирует и
строка, не похожая на реплику; прочий текст в кадре (циферблат, вывеска) идёт справочной строкой.
Без `--subs` сведений о нашем тексте нет, и блокирует любая строка.
"""

from __future__ import annotations

import difflib
import functools
import json
import math
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness import (
    audio,
    config,
    ffskill,
    measure,
    motion,
    placement,
    probe,
    request,
    timeline,
    transcribe,
    vision,
)
from harness.profile import num
from harness.text import code_span, display_name

PASS = "PASS"
FAIL = "FAIL"
INFO = "справочно"
UNCHECKED = "не проверено"

SHEET_FPS = 4  # D2: кадр каждые 0,25 с
SHEET_COLS, SHEET_ROWS = 8, 8
SHEET_THUMB = (162, 288)
FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
)
# окно громкости считается, если слова по таймкодам (склеенные при зазоре не больше
# `measure.VOICED_GAP_S`, паузы огибающей не вычитаются) занимают не меньше этой доли окна
WINDOW_SPEECH_MIN = 0.8
# Кадры для OCR: по кадру в секунду (frames.py: --interval минимум 1). По умолчанию TranscribeTool
# брал max(1, длина/6) с и давал 6–7 кадров на 32–40 с — безопасная зона и хук судились по ним.
FRAMES_ARGS = ["--interval", "1"]
MAX_LISTED = 8  # сколько расхождений печатать в таблице; полный список — в qa.json


class QaError(RuntimeError):
    pass


# --- допуски -------------------------------------------------------------------------------


def _tol(tolerances: dict[str, Any], section: str, key: str) -> float:
    try:
        return float(tolerances[section][key])
    except (KeyError, TypeError, ValueError) as exc:
        raise QaError(f"в config/tolerances.yaml нет числа {section}.{key}") from exc


# --- вывод ---------------------------------------------------------------------------------


def fmt(value: float | None, digits: int = 1, unit: str = "") -> str:
    if value is None:
        return "—"
    return num(value, digits) + (f" {unit}" if unit else "")


def span(start: float, end: float) -> str:
    return f"{fmt(start, 2)}–{fmt(end, 2)} с"


def _row(
    key: str,
    param: str,
    ours: str,
    reference: str,
    tolerance: str,
    verdict: str,
    *,
    details: list[str] | None = None,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": key,
        "param": param,
        "ours": ours,
        "reference": reference,
        "tolerance": tolerance,
        "verdict": verdict,
        "blocking": verdict in (PASS, FAIL),
        "details": details or [],
        "data": data or {},
    }


def _unmeasured(key: str, param: str, tolerance: str, reason: str) -> dict[str, Any]:
    """Блокирующая строка, которую не из чего посчитать, — FAIL: непроверенное не пропускается."""
    return _row(key, param, "не измерено", "—", tolerance, FAIL, details=[display_name(reason, 300)])


# --- формат --------------------------------------------------------------------------------


def format_rows(m: dict[str, Any], tolerances: dict[str, Any]) -> list[dict[str, Any]]:
    want_w = int(_tol(tolerances, "format", "width"))
    want_h = int(_tol(tolerances, "format", "height"))
    want_fps = _tol(tolerances, "format", "fps")
    fps_tol = _tol(tolerances, "format", "fps_tolerance")
    w, h, fps = m["width"], m["height"], m["fps"]
    size_ok = (w, h) == (want_w, want_h) and w * 16 == h * 9
    fps_ok = fps is not None and abs(fps - want_fps) <= fps_tol
    return [
        _row(
            "size",
            "размер кадра",
            f"{w}×{h}",
            f"{want_w}×{want_h} (9:16)",
            "точно",
            PASS if size_ok else FAIL,
            details=[] if size_ok else [f"кадр {w}×{h}, нужен {want_w}×{want_h}"],
        ),
        _row(
            "fps",
            "кадров в секунду",
            fmt(fps, 2),
            fmt(want_fps, 0),
            f"±{fmt(fps_tol, 2)}",
            PASS if fps_ok else FAIL,
            details=[] if fps_ok else [f"{fmt(fps, 2)} кадр/с, нужно {fmt(want_fps, 0)}"],
        ),
    ]


def platform_row(paths: dict[str, Any], video: Path) -> dict[str, Any]:
    """`check.py --platform reels` ffmpeg-skill (громкость мерит сам qa — `--no-loudness`)."""
    param = "площадка Reels (check.py)"
    try:
        result = ffskill.run_script(
            paths, "check", str(video), "--platform", "reels", "--no-loudness"
        )
        checks = result["checks"]
    except (ffskill.FfSkillError, KeyError, TypeError) as exc:
        return _unmeasured("platform", param, "check.py", f"check.py не отработал: {exc}")
    failed = [c for c in checks if c.get("status") == "FAIL"]
    details = [
        f"{c.get('check')}: {c.get('value')} (ожидается {c.get('expected')})" for c in failed
    ]
    return _row(
        "platform",
        param,
        f"{len(failed)} FAIL" if failed else "без замечаний",
        "reels",
        "check.py",
        FAIL if failed else PASS,
        details=details,
    )


# --- громкость -----------------------------------------------------------------------------


def loudness_rows(m: dict[str, Any], tolerances: dict[str, Any]) -> list[dict[str, Any]]:
    target = _tol(tolerances, "loudness", "target_lufs")
    tol_lu = _tol(tolerances, "loudness", "tolerance_lu")
    peak_max = _tol(tolerances, "loudness", "true_peak_max_dbtp")
    dev_max = _tol(tolerances, "loudness", "block_deviation_lu")
    loud = m["loudness"]
    lufs, peak = loud["integrated_lufs"], loud["true_peak_dbtp"]
    why = loud.get("reason") or "громкость не измерена"
    rows: list[dict[str, Any]] = []
    tol_text = f"{fmt(target, 0)} ±{fmt(tol_lu, 0)}"
    if lufs is None:
        rows.append(_unmeasured("lufs", "громкость, LUFS", tol_text, why))
    else:
        ok = abs(lufs - target) <= tol_lu + 1e-9
        rows.append(
            _row(
                "lufs",
                "громкость, LUFS",
                fmt(lufs, 1),
                fmt(target, 0),
                f"±{fmt(tol_lu, 0)} LU",
                PASS if ok else FAIL,
                details=[] if ok else [f"{fmt(lufs, 1)} LUFS, нужно {tol_text}"],
            )
        )
    peak_text = f"≤ {fmt(peak_max, 1)}"
    if peak is None:
        rows.append(_unmeasured("peak", "true peak, dBTP", peak_text, why))
    else:
        ok = peak <= peak_max + 1e-9
        rows.append(
            _row(
                "peak",
                "true peak, dBTP",
                fmt(peak, 1),
                peak_text,
                peak_text,
                PASS if ok else FAIL,
                details=[] if ok else [f"пик {fmt(peak, 1)} dBTP выше {fmt(peak_max, 1)}"],
            )
        )
    rows.append(_blocks_row(loud, lufs, dev_max, why))
    return rows


def _blocks_row(
    loud: dict[str, Any], integrated: float | None, dev_max: float, why: str
) -> dict[str, Any]:
    """Куски речи (паузы > 1 с делят) и 5-секундные окна, где слова по таймкодам занимают ≥ 80% окна.

    Черновик харнеса после `cut` — один блок (стыки ≤ 0,25 с), поэтому одни блоки провал
    громкости внутри речи не видят: окна его находят.
    """
    param = "громкость по кускам речи"
    tol_text = f"≤ {fmt(dev_max, 0)} LU от интегральной"
    pieces = [
        {"kind": "кусок", "start": b["start"], "end": b["end"], "lufs": b["lufs"]}
        for b in loud["blocks"]
        if b["lufs"] is not None
    ] + [
        {"kind": "окно", "start": w["start"], "end": w["end"], "lufs": w["lufs"]}
        for w in loud.get("windows") or []
        if w["lufs"] is not None and (w.get("speech_share") or 0.0) >= WINDOW_SPEECH_MIN - 1e-9
    ]
    if integrated is None or not pieces:
        reason = why if integrated is None else "нет блоков речи для замера"
        return _unmeasured("blocks", param, tol_text, reason)
    for p in pieces:
        p["dev"] = abs(p["lufs"] - integrated)
    bad = [p for p in pieces if p["dev"] > dev_max + 1e-9]
    worst = max(pieces, key=lambda p: p["dev"])
    details = [
        f"{p['kind']} {span(p['start'], p['end'])}: {fmt(p['lufs'], 1)} LUFS при интегральной "
        f"{fmt(integrated, 1)} (отход {fmt(p['dev'], 1)} LU)"
        for p in bad
    ]
    return _row(
        "blocks",
        param,
        f"макс. отход {fmt(worst['dev'], 1)} LU ({worst['kind']} {span(worst['start'], worst['end'])})",
        f"интегральная {fmt(integrated, 1)}",
        tol_text,
        FAIL if bad else PASS,
        details=details,
        data={
            "offenders": [
                {"kind": p["kind"], "start": p["start"], "end": p["end"], "lufs": p["lufs"]}
                for p in bad
            ]
        },
    )


# --- хук и безопасная зона -----------------------------------------------------------------


def _check_frames_shape(doc: dict[str, Any], name: str) -> None:
    """`.frames.json` валиден по JSON, но может быть неверной формы: это ошибка входа."""
    try:
        for frame in doc["frames"]:
            float(frame["t"])
            for line in frame.get("lines") or []:
                box = line["box"]
                if not isinstance(box, list) or len(box) < 4:
                    raise TypeError("рамка не список из четырёх чисел")
                [float(v) for v in box[:4]]
                str(line.get("text", ""))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise QaError(f"{name}: неверная форма кадров ({exc})") from exc


def _read_frames(sidecars: transcribe.Sidecars) -> tuple[dict[str, Any] | None, str]:
    if sidecars.frames is None:
        return None, "нет .frames.json: текст на экране не прочитан"
    try:
        doc = transcribe.read_frames(sidecars.frames)
    except (OSError, ValueError, TypeError) as exc:
        return None, f".frames.json не прочитался: {exc}"
    if not doc.get("ocr", True):
        return None, "текст на экране не распознавался (кадры без OCR)"
    _check_frames_shape(doc, sidecars.frames.name)
    return doc, ""


def hook_row(
    m: dict[str, Any],
    frames: dict[str, Any] | None,
    why_no_frames: str,
    tolerances: dict[str, Any],
) -> dict[str, Any]:
    """Окно хука считает `measure` (`m["hook"]`, окно — из допусков); здесь только вердикт."""
    window = m["hook"]["window_s"]
    start_max = _tol(tolerances, "hook", "speech_start_max_s")
    tol_text = f"текст в первые {fmt(window, 0)} с, речь с ≤ {fmt(start_max, 0)} с"
    speech_start = m["speech"]["start_s"]
    has_text = m["hook"]["has_text"]
    if frames is None or speech_start is None or has_text is None:
        reason = why_no_frames or m["speech"]["reason"] or "речь не найдена"
        return _unmeasured("hook", "хук", tol_text, reason)
    problems = []
    if not has_text:
        problems.append(f"в первые {fmt(window, 0)} с нет текста на экране")
    if speech_start > start_max + 1e-9:
        problems.append(
            f"речь начинается на {fmt(speech_start, 2)} с, нужно не позже {fmt(start_max, 0)} с"
        )
    return _row(
        "hook",
        "хук",
        f"текст: {'да' if has_text else 'нет'}, речь с {fmt(speech_start, 1)} с",
        "—",
        tol_text,
        FAIL if problems else PASS,
        details=problems,
    )


OWN_TEXT_PAD_S = 0.2  # подпись или титр считаются видимыми в кадре ±0,2 с от их показа (кадры с шагом 1 с)
OWN_TEXT_SHARE = 0.5  # строка OCR — наш текст, если не меньше половины её слов нашлось среди слов подписи/титра


@dataclass
class OwnText:
    """Наш текст, нарисованный в ролике: подписи (с группами показа, если есть) и титр хука."""

    groups: list[tuple[float, float, list[str]]]
    hook: tuple[float, float, list[str]] | None
    # `.srt` не знает титра: в окне хука строка, не опознанная как реплика, считается нашей
    unknown_hook_until: float | None = None  # только для .srt: титра в файле нет
    inserts: tuple[tuple[float, float], ...] = ()  # когда на экране вставка: (с, до)
    boxes: tuple[tuple[float, float, float, float], ...] = ()  # (с, до, верх, низ) нашего текста
    cards: tuple[tuple[float, float, float, float], ...] = ()  # плашки и цифры: (с, до, верх, низ)
    header: tuple[float, float, float, float, list[str]] | None = None  # шапка: то же и её слова

    def _subtitle_pool(self, t: float) -> list[str]:
        # группа показана целиком, пока видна: в кадре слова до и после текущего
        return [w for a, b, ws in self.groups if a - OWN_TEXT_PAD_S <= t <= b + OWN_TEXT_PAD_S for w in ws]

    def _hook_pool(self, t: float) -> list[str]:
        if self.hook and self.hook[0] - OWN_TEXT_PAD_S <= t <= self.hook[1] + OWN_TEXT_PAD_S:
            return self.hook[2]
        return []

    def _on_insert_elsewhere(self, t: float, y: float | None) -> bool:
        """Строка на вставке вне места нашей подписи и титра: это текст самой вставки."""
        if y is None or not any(a <= t < b for a, b in self.inserts):
            return False
        return not any(
            a - OWN_TEXT_PAD_S <= t <= b + OWN_TEXT_PAD_S and top <= y <= bottom
            for a, b, top, bottom in self.boxes
        )

    def owns(
        self,
        t: float,
        text: str,
        similarity: float,
        fold: Callable[[str], str] = measure.fold,
        y: float | None = None,
    ) -> bool:
        """Не меньше половины слов строки нечётко совпало со словами подписи, видимой в кадре, или титра.

        `y` — середина строки, доля высоты: во время вставки нашим считается только текст на месте
        подписи или титра, даже если слова совпали (текст скриншота повторяет речь). Всё, что
        прочитано внутри плашки или цифры, — наше: цифра во время счёта меняется, а под ней только
        размытый кадр."""
        if y is not None and any(a <= t < b and top <= y <= bottom for a, b, top, bottom in self.cards):
            return True
        if y is not None and self.header:
            a, b, top, bottom, words = self.header
            # в полосе шапки нашими по ней считаются только её слова: там же бывает вывеска записи
            if a <= t < b and top <= y <= bottom and _matches(text, words, similarity, fold_read):
                return True
        if self._on_insert_elsewhere(t, y):
            return False
        for pool in (self._subtitle_pool(t), self._hook_pool(t)):
            if _matches(text, pool, similarity, fold):
                return True
        return (
            bool(_tokens(text))
            and self.unknown_hook_until is not None
            and t <= self.unknown_hook_until
        )


def _close(a: str, b: str, similarity: float) -> bool:
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= similarity


def _matches(text: str, pool: list[str], similarity: float, fold: Callable[[str], str]) -> bool:
    """Не меньше половины слов строки нашлось среди слов `pool`."""
    line = [fold(w) for w in _tokens(text)]
    words = [fold(w) for w in pool]
    hit = sum(any(_close(w, c, similarity) for c in words) for w in line)
    return bool(hit) and hit >= OWN_TEXT_SHARE * len(line)


# Vision не читает по-казахски и путает латиницу с кириллицей: обе стороны сравнения сводятся к
# одним буквам (қ→к, ө→о, ә→е…)
_LOOKALIKE = str.maketrans("қөұүңғәһiaeopcxy", "коуунгехіаеорсху")


def fold_read(word: str) -> str:
    """Слово для сравнения прочитанного Vision с нашим."""
    return measure.fold(word).translate(_LOOKALIKE)


@functools.lru_cache(maxsize=8)
def _read_source_cached(path: Path, mtime_ns: int, size: int) -> Any:
    return transcribe.read_srt(path) if path.suffix.lower() == ".srt" else transcribe.read_words(path)


def _read_source(path: Path) -> Any:
    """Реплики `.srt` или документ слов JSON: файл читается один раз за `qa` (ключ — mtime и размер)."""
    st = path.stat()
    return _read_source_cached(path, st.st_mtime_ns, st.st_size)  # вызывающие не меняют результат


def read_own_text(path: Path | None, hook_window_s: float | None = None) -> OwnText | None:
    """Наш текст из `captions.json` (`groups` и `hook`, который может быть null) или `.srt`.

    В `.srt` титра нет: строки в первые `hook_window_s` с, не похожие на реплики, считаются нашими.

    Нет файла или одного из ключей `groups`/`hook` (старый `captions.json`, `.words.json`) —
    None: что нарисовано, неизвестно, блокируют все строки.
    """
    if path is None:
        return None
    groups: list[tuple[float, float, list[str]]] = []
    hook = None
    unknown_hook_until: float | None = None
    inserts: list[tuple[float, float]] = []
    boxes: list[tuple[float, float, float, float]] = []
    cards: list[tuple[float, float, float, float]] = []
    header = None
    try:
        if path.suffix.lower() == ".srt":
            unknown_hook_until = hook_window_s
            cues = _read_source(path)
            groups = [  # реплика .srt показана целиком, пока идёт
                (float(c["start"]), float(c["end"]), [measure.fold(x) for x in _tokens(c["text"])]) for c in cues
            ]
            if not groups:
                return None
        else:
            doc = _read_source(path)
            if "groups" not in doc or "hook" not in doc:
                return None
            for g in doc.get("groups") or []:
                groups.append(
                    (float(g["start"]), float(g["end"]), [measure.fold(x) for x in _tokens(str(g["text"]))])
                )
            h = doc.get("hook")
            if isinstance(h, dict) and h.get("text"):
                hook = (float(h["start"]), float(h["end"]), [measure.fold(x) for x in _tokens(str(h["text"]))])
            inserts = [(float(i["start"]), float(i["end"])) for i in doc.get("inserts") or []]
            boxes = [
                (float(x["start"]), float(x["end"]), float(x["box"][0]), float(x["box"][1]))
                for x in [*(doc.get("groups") or []), *([h] if isinstance(h, dict) else [])]
                if x.get("box")
            ]
            # всё, что прочитано внутри плашки и цифры, — наше, и над вставкой тоже
            cards = [
                (float(c["start"]), float(c["end"]), float(c["box"][0]), float(c["box"][1]))
                for c in doc.get("cards") or []
            ]
            head = doc.get("header")
            if isinstance(head, dict):
                header = (
                    float(head["start"]), float(head["end"]),
                    float(head["box"][0]), float(head["box"][1]),
                    [measure.fold(x) for x in _tokens(str(head["text"]))],
                )  # fmt: skip
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None
    return OwnText(
        groups, hook, unknown_hook_until, tuple(inserts), tuple(boxes), tuple(cards), header
    )


def _split_lines(
    frames: dict[str, Any], tolerances: dict[str, Any], own: OwnText | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Строки OCR по кадрам: (наш текст, прочий). Без сведений о нашем тексте все строки — наши."""
    top = _tol(tolerances, "safe_zone", "top")
    bottom = _tol(tolerances, "safe_zone", "bottom")
    similarity = _tol(tolerances, "subtitles", "name_similarity")
    ours: list[dict[str, Any]] = []
    other: list[dict[str, Any]] = []
    for frame in sorted(frames["frames"], key=lambda f: float(f["t"])):
        for line in frame.get("lines") or []:
            text = str(line.get("text", "")).strip()
            if not text:
                continue
            t = float(frame["t"])
            y0, y1 = float(line["box"][1]), float(line["box"][3])
            item = {"t": t, "text": text, "y0": y0, "y1": y1,
                    "outside": y0 < top - 1e-9 or y1 > bottom + 1e-9}  # fmt: skip
            (ours if own is None or own.owns(t, text, similarity, y=(y0 + y1) / 2) else other).append(item)
    return ours, other


def _zone_detail(o: dict[str, Any]) -> str:
    return (
        f"с {fmt(o['t'], 2)} с: {code_span(o['text'], 40)} занимает {fmt(o['y0'] * 100, 0)}–"
        f"{fmt(o['y1'] * 100, 0)}% высоты"
    )


def _truncated(items: list[Any], line: Callable[[Any], str]) -> list[str]:
    """Первые `MAX_LISTED` расхождений строками и «и ещё N» для остального."""
    details = [line(o) for o in items[:MAX_LISTED]]
    if len(items) > MAX_LISTED:
        details.append(f"и ещё {len(items) - MAX_LISTED}")
    return details


def _listed(items: list[dict[str, Any]]) -> list[str]:
    return _truncated(items, _zone_detail)


def _outside_data(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"outside": [{k: o[k] for k in ("t", "text", "y0", "y1")} for o in items]}


def zone_rows(
    frames: dict[str, Any] | None,
    why_no_frames: str,
    tolerances: dict[str, Any],
    own: OwnText | None = None,
) -> list[dict[str, Any]]:
    """Строки «безопасная зона» (блокирует только наш текст) и справочная «прочий текст»; один разбор кадров."""
    top = _tol(tolerances, "safe_zone", "top")
    bottom = _tol(tolerances, "safe_zone", "bottom")
    tol_text = f"{fmt(top * 100, 0)}–{fmt(bottom * 100, 0)}% высоты"
    if frames is None:
        return [_unmeasured("safe_zone", "безопасная зона", tol_text, why_no_frames)]
    ours, other = _split_lines(frames, tolerances, own)
    outside = [o for o in ours if o["outside"]]
    rows = [
        _row(
            "safe_zone",
            "безопасная зона",
            f"{len(outside)} из {len(ours)} строк вне зоны",
            "—",
            tol_text,
            FAIL if outside else PASS,
            details=_listed(outside),
            data=_outside_data(outside),
        )
    ]
    if other and own is not None:
        other_outside = [o for o in other if o["outside"]]
        rows.append(
            _row(
                "safe_zone_other",
                "безопасная зона: прочий текст в кадре",
                f"{len(other_outside)} из {len(other)} строк вне зоны (не наш текст)",
                "—",
                tol_text,
                INFO,
                details=_listed(other_outside) or ["вне зоны ничего нет"],
                data=_outside_data(other_outside),
            )
        )
    return rows


# --- лицо не закрыто ------------------------------------------------------------------------

HOOK_FADE_S = 0.2  # титр в конце гаснет (6 кадров): не прочитан — не значит, что его нет


@dataclass
class Shown:
    """Наш текст по раскладке: когда виден и где (`box` — доли высоты; у старых субтитров нет)."""

    start: float
    end: float
    words: list[str]
    text: str
    box: tuple[float, float] | None
    title: bool = False
    cue: bool = False  # реплика .srt: ролик показывает её порциями по 1–4 слова


def read_shown(path: Path | None) -> list[Shown]:
    """Группы, плашки, цифры, шапка и титр из `captions.json` или реплики `.srt`; нет файла или он
    другой — пусто."""
    if path is None:
        return []
    try:
        doc = _read_source(path)
        cue = path.suffix.lower() == ".srt"
        if cue:
            items = [(c, False) for c in doc]
        else:
            items = [(g, False) for g in [*(doc.get("groups") or []), *(doc.get("cards") or [])]]
            if isinstance(doc.get("header"), dict):  # и пустая шапка не должна лежать на лице
                items.append((doc["header"], False))
            if isinstance(doc.get("hook"), dict) and doc["hook"].get("text"):
                items.append((doc["hook"], True))
        out = []
        for item, title in items:
            box = item.get("box")
            start, end, text = float(item["start"]), float(item["end"]), str(item["text"])
            placed = None if box is None else (float(box[0]), float(box[1]))
            out.append(Shown(start, end, _tokens(text), text, placed, title, cue))
        return out
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return []


def _words_read(words: list[str], read: list[str], similarity: float) -> int:
    """Сколько слов группы нашлось в прочитанных строках."""
    seen = [fold_read(w) for line in read for w in _tokens(line)]
    return sum(any(_close(fold_read(w), s, similarity) for s in seen) for w in words)


def _face_row(ours: str, verdict: str, details: list[str], data: dict[str, Any] | None = None) -> dict[str, Any]:
    return _row(
        "face", "лицо не закрыто", ours, "—", "текст не пересекает лицо", verdict,
        details=details, data=data,
    )  # fmt: skip


def face_row(
    frames: list[dict[str, Any]],
    fps: float,
    own: OwnText | None,
    shown: list[Shown],
    tolerances: dict[str, Any],
) -> dict[str, Any]:
    """Наш текст против области лица на каждом проверенном кадре (`vision.video_frames`, с текстом).

    Без сведений о нашем тексте (нет `--subs`) и без прочитанных строк — «не проверено»: сказать,
    что лицо открыто, не по чему.

    Текст берётся двумя путями: прочитанное Vision, опознанное как наше, и рамки раскладки из
    `captions.json`. Текст без рамки, который должен быть на кадре: прочитано не больше половины
    слов — FAIL, прочитано не всё — «не проверено» (непрочитанная строка могла лечь на лицо).
    Реплика `.srt` показывается порциями, для неё хватает одной прочитанной строки.

    Закрытая область — от лба (`face.forehead`) до подбородка.
    """
    forehead = _tol(tolerances, "face", "forehead")
    similarity = _tol(tolerances, "subtitles", "name_similarity")
    # под вставкой голова закрыта: лицо, найденное там, не говорящего
    hidden = [] if own is None else [(round(a * fps), round(b * fps)) for a, b in own.inserts]
    faced = [f for f in frames if f["face"] and not timeline.covered(hidden, f["frame"])]
    if not faced:
        return _face_row("лица нет", INFO, ["лицо ни на одном кадре не найдено"])
    if own is None and not shown and not any(f.get("lines") for f in faced):
        return _face_row(
            "лицо не проверено",
            UNCHECKED,
            ["нет ни субтитров и титра (`--subs`), ни прочитанного текста: сравнивать с лицом нечего"],
        )
    covered: list[tuple[float, str]] = []
    unread: list[tuple[float, str]] = []
    partial: list[tuple[float, str]] = []
    for frame in faced:
        n = frame["frame"]
        t = n / fps
        areas = placement.closed_areas(frame, forehead)
        boxes: list[tuple[tuple[float, float, float, float], str]] = []
        read = []
        for line in frame.get("lines") or []:
            if own is not None and not own.owns(t, line["text"], similarity, fold_read):
                continue
            x0, y0, x1, y1 = line["box"]
            boxes.append(((x0 * placement.FRAME_W, y0 * placement.FRAME_H,
                           x1 * placement.FRAME_W, y1 * placement.FRAME_H), line["text"]))  # fmt: skip
            read.append(line["text"])
        for item in shown:
            end = item.end - HOOK_FADE_S if item.title and item.box is None else item.end
            if not round(item.start * fps) <= n < round(end * fps):
                continue
            if item.box is not None:  # по ширине подпись занимает всё поле текста
                boxes.append(((0.0, item.box[0] * placement.FRAME_H,
                               placement.FRAME_W, item.box[1] * placement.FRAME_H), item.text))  # fmt: skip
            elif item.cue:
                if not any(_matches(line, item.words, similarity, fold_read) for line in read):
                    unread.append((t, item.text))
            elif 2 * (hit := _words_read(item.words, read, similarity)) <= len(item.words):
                unread.append((t, item.text))
            elif hit < len(item.words):
                partial.append((t, item.text))
        for (x0, y0, x1, y1), text in boxes:
            if any(x0 < a.x1 and x1 > a.x0 and y0 < a.y1 and y1 > a.y0 for a in areas):
                covered.append((t, text))
                break
    details = _truncated(covered, lambda c: f"с {fmt(c[0], 2)} с: {code_span(c[1], 40)} на лице")
    details += _truncated(
        unread, lambda c: f"с {fmt(c[0], 2)} с: {code_span(c[1], 40)} не прочитан, проверить нечем"
    )
    details += _truncated(
        partial,
        lambda c: f"с {fmt(c[0], 2)} с: {code_span(c[1], 40)} прочитан не целиком, остальное не проверено",
    )
    if covered:
        details.append("снимите чуть дальше (лицо мельче в кадре) или поправьте «сдвиг кадра»")
    return _face_row(
        f"на лице {len(covered)} из {len(faced)} кадров с лицом"
        + (f", не прочитано {len(unread)}" if unread else "")
        + (f", прочитано не целиком {len(partial)}" if partial else ""),
        FAIL if covered or unread else UNCHECKED if partial else PASS,
        details,
        {
            "covered": [{"t": round(t, 3), "text": x} for t, x in covered],
            "unread": [{"t": round(t, 3), "text": x} for t, x in unread],
            "partial": [{"t": round(t, 3), "text": x} for t, x in partial],
        },
    )


def check_face(
    paths: dict[str, Any],
    video: Path,
    m: dict[str, Any],
    work_dir: Path,
    own: OwnText | None,
    shown: list[Shown],
    tolerances: dict[str, Any],
) -> dict[str, Any]:
    fps = m["fps"] or _tol(tolerances, "format", "fps")
    step = max(1, round(fps / _tol(tolerances, "face", "samples_per_second")))
    numbers = vision.sample_numbers(round(m["duration_s"] * fps), step)
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        frames = vision.video_frames(paths, video, numbers, work_dir, text=True)
    except (vision.VisionError, OSError) as exc:
        return _face_row("лицо не проверено", FAIL, [f"лицо не проверено: {display_name(exc, 300)}"])
    return face_row(frames, fps, own, shown, tolerances)


# --- статика («динамика») -------------------------------------------------------------------


def _timeline_beside(video: Path) -> tuple[dict[str, Any] | None, str]:
    """(таймлайн рядом с роликом, почему его нет)."""
    path = video.parent / timeline.FILE_NAME
    if not path.is_file():
        return None, f"нет {timeline.FILE_NAME} рядом с роликом: смены проверить не по чему"
    try:
        return timeline.load(path), ""
    except timeline.TimelineError as exc:
        return None, str(exc)


def inserts_row(video: Path) -> list[dict[str, Any]]:
    """Вставка из плана, которой не нашлось места (фраза пропала после новой нарезки), — FAIL.
    Что поставленные видны в ролике, проверяет «статика»."""
    doc, _ = _timeline_beside(video)
    lost = doc.get("lost") if doc else None
    if not lost:
        return []
    return [
        _row(
            "inserts",
            "вставки",
            f"не поставлено {len(lost)}",
            "—",
            "все из inserts.yaml",
            FAIL,
            details=_truncated(lost, lambda x: display_name(x, 300)),
        )
    ]


def static_row(
    paths: dict[str, Any],
    video: Path,
    m: dict[str, Any],
    work_dir: Path,
    mode: str,
    tolerances: dict[str, Any],
) -> list[dict[str, Any]]:
    """Самый длинный отрезок без смены картинки. Строка есть только в «динамике» — по заявке или по
    `timeline.json` рядом с роликом. Смены берутся из таймлайна, засчитываются только видимые."""
    doc, problem = _timeline_beside(video)
    if mode != request.MODE_DYNAMIC and (doc is None or doc["mode"] != request.MODE_DYNAMIC):
        return []
    limits = {
        key: _tol(tolerances, "dynamics", key)
        for key in (
            "max_static_s",
            "max_scale",
            "min_scale_step",
            "match_max",
            "match_ratio",
            "cut_diff",
            "cut_ratio",
        )
    }
    param = "статика"
    tol_text = f"смена картинки не реже раза в {fmt(limits['max_static_s'], 1)} с"
    fps = m["fps"] or _tol(tolerances, "format", "fps")
    if doc is None:
        return [_unmeasured("static", param, tol_text, problem)]
    total = doc["durationFrames"]
    if abs(total - m["duration_s"] * fps) > vision.TAIL_FRAMES:
        return [_unmeasured("static", param, tol_text, "таймлайн от другого ролика: длина не сходится")]
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        events = motion.confirm(paths, video, doc, work_dir, limits)
    except (motion.MotionError, OSError) as exc:
        return [_unmeasured("static", param, tol_text, str(exc))]
    start, end = motion.longest_still(events, total)
    longest = (end - start) / fps
    details = []
    if longest > limits["max_static_s"] + 1e-9:
        details.append(f"{span(start / fps, end / fps)}: {fmt(longest, 1)} с без смены картинки")
    unseen = [e for e in events if not e["seen"]]
    details += _truncated(
        unseen, lambda e: f"с {fmt(e['frame'] / fps, 2)} с: {e['kind']} из таймлайна в ролике не видна"
    )
    big = [z for z in doc["layers"]["zooms"] if z["scale"] > limits["max_scale"] + 1e-9]
    details += [
        f"с {fmt(z['startFrame'] / fps, 2)} с: масштаб {fmt(z['scale'], 2)} выше {fmt(limits['max_scale'], 2)}"
        for z in big[:MAX_LISTED]
    ]
    lost_edge = any(e["kind"] == timeline.INSERT for e in unseen)  # вставки в ролике нет
    failed = bool(big) or lost_edge or longest > limits["max_static_s"] + 1e-9
    return [
        _row(
            "static",
            param,
            f"дольше всего {fmt(longest, 1)} с ({span(start / fps, end / fps)}), "
            f"видно смен {sum(e['seen'] for e in events)} из {len(events)}",
            "—",
            tol_text,
            FAIL if failed else PASS,
            details=details,
            data={"longest_s": round(longest, 3), "events": events},
        )
    ]


# --- субтитры ------------------------------------------------------------------------------

Token = tuple[str, float, float, str]  # (слово в нижнем регистре, начало, конец, как написано)


def _tokens(text: str) -> list[str]:
    return measure.WORD_RE.findall(text)


def tokens_from_words(doc: dict[str, Any]) -> list[Token]:
    out: list[Token] = []
    for w in doc["words"]:
        start, end = w.get("start"), w.get("end")
        if start is None or end is None:
            continue
        toks = _tokens(str(w.get("w", "")))
        for i, raw in enumerate(toks):
            a = float(start) + (float(end) - float(start)) * i / len(toks)
            b = float(start) + (float(end) - float(start)) * (i + 1) / len(toks)
            out.append((measure.fold(raw), a, b, raw))
    return out


def tokens_from_srt(cues: list[dict[str, Any]]) -> list[Token]:
    return tokens_from_words(
        {"words": [{"w": c["text"], "start": c["start"], "end": c["end"]} for c in cues]}
    )


def read_tokens(path: Path) -> list[Token]:
    """Слова из `.words.json` (схема `{"words": [{"w", "start", "end"}]}`) или `.srt`."""
    try:
        if path.suffix.lower() == ".srt":
            return tokens_from_srt(_read_source(path))
        return tokens_from_words(_read_source(path))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise QaError(f"{path.name}: не прочитался: {exc}") from exc


def align(heard: list[Token], subs: list[Token]) -> list[dict[str, Any]]:
    """Расхождения субтитров с услышанным (редакционное расстояние по словам)."""
    n, k = len(heard), len(subs)
    dist = [[0] * (k + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dist[i][0] = i
    for j in range(k + 1):
        dist[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, k + 1):
            miss = heard[i - 1][0] != subs[j - 1][0]
            dist[i][j] = min(dist[i - 1][j - 1] + miss, dist[i - 1][j] + 1, dist[i][j - 1] + 1)
    diffs: list[dict[str, Any]] = []
    i, j = n, k
    while i > 0 or j > 0:
        miss = i > 0 and j > 0 and heard[i - 1][0] != subs[j - 1][0]
        if i > 0 and j > 0 and dist[i][j] == dist[i - 1][j - 1] + miss:
            if miss:
                diffs.append(_diff("замена", heard[i - 1], subs[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dist[i][j] == dist[i - 1][j] + 1:
            diffs.append(_diff("пропущено", heard[i - 1], None))
            i -= 1
        else:
            diffs.append(_diff("лишнее", None, subs[j - 1]))
            j -= 1
    return sorted(diffs, key=lambda d: d["start"])


def _diff(kind: str, heard: Token | None, sub: Token | None) -> dict[str, Any]:
    at = sub or heard
    assert at is not None
    return {
        "kind": kind,
        "subtitle": sub[3] if sub else None,
        "heard": heard[3] if heard else None,
        "start": round(at[1], 3),
        "end": round(at[2], 3),
    }


def _diff_text(d: dict[str, Any]) -> str:
    if d["kind"] == "замена":
        what = f"в субтитрах «{d['subtitle']}», в звуке «{d['heard']}»"
    elif d["kind"] == "лишнее":
        what = f"в субтитрах «{d['subtitle']}», в звуке этого слова нет"
    else:
        what = f"в звуке «{d['heard']}», в субтитрах его нет"
    return f"{span(d['start'], d['end'])}: {what}"


def name_windows(names: list[str], subs: list[Token], similarity: float) -> list[tuple[str, int, int]]:
    """Места, где слова пишут имя или термин из заявки не так, как в заявке: (термин, индекс, число слов).

    Общее сравнение приёмки и сборки (`assemble` подставляет написание заявки тем же способом).
    """
    out: list[tuple[str, int, int]] = []
    for name in names:
        want = _tokens(name)
        if not want:
            continue
        want_norm = " ".join(measure.fold(t) for t in want)
        n = len(want)
        i = 0
        while i + n <= len(subs):
            window = subs[i : i + n]
            got_norm = " ".join(t[0] for t in window)
            ratio = difflib.SequenceMatcher(None, want_norm, got_norm).ratio()
            close = got_norm == want_norm or (len(want_norm) > 3 and ratio >= similarity)
            written = " ".join(t[3] for t in window)
            if close and written != " ".join(want):
                out.append((name, i, n))
                i += n
            else:
                i += 1
    return out


def name_mismatches(names: list[str], subs: list[Token], similarity: float) -> list[dict[str, Any]]:
    """Места, где субтитры пишут имя или термин из заявки не так, как в заявке."""
    return [
        {
            "term": name,
            "written": " ".join(t[3] for t in subs[i : i + n]),
            "start": round(subs[i][1], 3),
            "end": round(subs[i + n - 1][2], 3),
        }
        for name, i, n in name_windows(names, subs, similarity)
    ]


def subtitle_rows(
    req: request.Request,
    subs_path: Path | None,
    sidecars: transcribe.Sidecars,
    tolerances: dict[str, Any],
) -> list[dict[str, Any]]:
    wer_max = _tol(tolerances, "subtitles", "wer_max")
    similarity = _tol(tolerances, "subtitles", "name_similarity")
    if not req.subtitles:
        return [_row("subs", "субтитры", "без субтитров", "—", "по заявке", PASS)]
    if subs_path is None:
        return [
            _row(
                "subs",
                "субтитры",
                "не переданы",
                "—",
                "нужны",
                FAIL,
                details=["субтитры не переданы: укажи --subs <captions.json|.srt>"],
            )
        ]
    subs = read_tokens(subs_path)
    rows = [
        _row(
            "subs",
            "субтитры",
            f"{len(subs)} слов",
            "—",
            "нужны",
            PASS if subs else FAIL,
            details=[] if subs else ["в файле субтитров нет слов"],
        )
    ]
    if req.names:
        bad = name_mismatches(req.names, subs, similarity)
        details = _truncated(
            bad,
            lambda b: f"{span(b['start'], b['end'])}: в субтитрах «{b['written']}», в заявке «{b['term']}»",
        )
        rows.append(
            _row(
                "names",
                "субтитры: имена и термины",
                f"{len(bad)} расхождений",
                f"{len(req.names)} из заявки",
                "написано как в заявке",
                FAIL if bad else PASS,
                details=details,
                data={"mismatches": bad},
            )
        )
    rows.append(_wer_row(req, subs, sidecars, wer_max, read_verified(subs_path)))
    return rows


def read_verified(path: Path) -> bool | None:
    """`verified` из `captions.json` (режим решил `cut`); у `.srt` и файла без поля — None."""
    if path.suffix.lower() == ".srt":
        return None
    try:
        value = _read_source(path).get("verified")
    except (OSError, ValueError, TypeError):
        return None
    return value if isinstance(value, bool) else None


def _wer_row(
    req: request.Request,
    subs: list[Token],
    sidecars: transcribe.Sidecars,
    wer_max: float,
    verified: bool | None = None,
) -> dict[str, Any]:
    param = "субтитры: сверка со звуком"
    tol_text = f"WER ≤ {fmt(wer_max * 100, 0)}%"
    language = req.language
    heard: list[Token] | None = None
    try:
        if sidecars.words is not None:
            doc = transcribe.read_words(sidecars.words)
            language = language or doc.get("language")
            heard = tokens_from_words(doc)
        elif sidecars.srt is not None:
            heard = tokens_from_srt(transcribe.read_srt(sidecars.srt))
    except (OSError, ValueError, KeyError, TypeError):
        heard = None
    full = [str(x).lower() for x in config.load_cut().get("full_languages") or []]
    if verified is False:  # режим решил `cut`: он записал в captions.json, что нарезка «только паузы»
        return _row(
            "wer",
            param,
            f"не проверено — язык {language or 'не определён'}",
            "—",
            tol_text,
            UNCHECKED,
            details=["captions.json: verified=false (нарезка только по паузам): сверка ненадёжна"],
        )
    if verified is None and language is not None and language.lower() not in full:
        return _row(
            "wer",
            param,
            f"не проверено — язык {language}",
            "—",
            tol_text,
            UNCHECKED,
            details=[f"язык {language} вне full_languages ({', '.join(full)}): сверка ненадёжна"],
        )
    if not heard:
        return _unmeasured("wer", param, tol_text, "финальный звук не распознан: сверять не с чем")
    diffs = align(heard, subs)
    wer = len(diffs) / len(heard)
    details = _truncated(diffs, _diff_text)
    return _row(
        "wer",
        param,
        f"WER {fmt(wer * 100, 1)}% ({len(diffs)} из {len(heard)} слов)",
        "—",
        tol_text,
        FAIL if wer > wer_max + 1e-9 else PASS,
        details=details,
        data={"wer": round(wer, 4), "diffs": diffs},
    )


# --- длительность и образец ----------------------------------------------------------------


def request_duration_row(
    m: dict[str, Any], req: request.Request, tolerances: dict[str, Any]
) -> list[dict[str, Any]]:
    if req.duration_s is None:
        return []
    tol = _tol(tolerances, "request_duration", "tolerance")
    ours, want = m["duration_s"], req.duration_s
    rel = (ours - want) / want if want else math.inf
    ok = abs(rel) <= tol + 1e-9
    return [
        _row(
            "duration_request",
            "длительность против заявки",
            fmt(ours, 1, "с"),
            fmt(want, 1, "с"),
            f"±{fmt(tol * 100, 0)}%",
            PASS if ok else FAIL,
            details=[]
            if ok
            else [f"{fmt(ours, 1)} с при заявленных {fmt(want, 1)} с ({fmt(rel * 100, 1)}%)"],
        )
    ]


def load_reference(paths: dict[str, Any], ref: Path, work_root: Path) -> dict[str, Any]:
    """Числа образца: видео (замеряется), `m.json` замера или `profile.json` (медианы)."""
    names = ("duration_s", "shot_count", "shot_median_s", "wpm_speech")
    if ref.suffix.lower() == ".json":
        try:
            doc = json.loads(ref.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise QaError(f"образец {ref.name} не прочитался: {exc}") from exc
        if not isinstance(doc, dict):
            raise QaError(f"образец {ref.name}: ожидался объект JSON")
        if isinstance(doc.get("params"), dict):
            params = doc["params"]
            if not all(isinstance(params.get(k) or {}, dict) for k in names):
                raise QaError(f"образец {ref.name}: params.<параметр> должен быть объектом")
            return {
                "kind": "профиль",
                "label": f"профиль {ref.parent.name} ({doc.get('measured', '?')} роликов, медианы)",
                **{k: (params.get(k) or {}).get("median") for k in names},
            }
        if "shots" in doc and "duration_s" in doc:
            if not isinstance(doc["shots"], dict) or not isinstance(
                doc.get("speech") or {}, dict
            ):
                raise QaError(f"образец {ref.name}: shots и speech должны быть объектами")
            return {
                "kind": "замер",
                "label": f"замер {ref.name}",
                "duration_s": doc["duration_s"],
                "shot_count": doc["shots"]["count"],
                "shot_median_s": doc["shots"]["median_s"],
                "wpm_speech": (doc.get("speech") or {}).get("wpm_speech"),
            }
        raise QaError(f"образец {ref.name}: не профиль (нет params) и не замер (нет shots)")
    work_dir = work_root / transcribe.work_dir_name(ref)
    try:
        # язык не задаётся: образец замерялся автоопределением, как профиль (язык заявки — для нашего ролика)
        m = measure.measure_video(paths, ref, work_dir=work_dir, use_ocr=False)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        raise QaError(f"образец {ref.name} не замерен: {exc}") from exc
    return {
        "kind": "видео",
        "label": f"образец {ref.name}",
        "duration_s": m["duration_s"],
        "shot_count": m["shots"]["count"],
        "shot_median_s": m["shots"]["median_s"],
        "wpm_speech": m["speech"]["wpm_speech"],
    }


def reference_rows(
    m: dict[str, Any], ref: dict[str, Any] | None, tolerances: dict[str, Any]
) -> list[dict[str, Any]]:
    spec = (
        ("duration", "длительность", m["duration_s"], "duration_s", "duration", 1, "с"),
        ("pace", "темп речи, слов/мин", m["speech"]["wpm_speech"], "wpm_speech", "pace", 0, ""),
        ("shots", "число планов", m["shots"]["count"], "shot_count", "shots", 0, ""),
        ("shot_median", "медиана плана", m["shots"]["median_s"], "shot_median_s", "shot_median", 2, "с"),
    )  # fmt: skip
    rows = []
    for key, param, ours, ref_key, tol_key, digits, unit in spec:
        tol = _tol(tolerances, "reference", tol_key)
        tol_text = f"±{fmt(tol * 100, 0)}%"
        want = None if ref is None else ref.get(ref_key)
        if ref is None or want is None or ours is None:
            note = "образец не задан" if ref is None else "не измерено у ролика или образца"
            rows.append(
                _row(
                    key,
                    param,
                    fmt(ours, digits, unit),
                    fmt(want, digits, unit),
                    tol_text,
                    INFO,
                    details=[note],
                )
            )
            continue
        rel = (ours - want) / want if want else None
        within = rel is not None and abs(rel) <= tol + 1e-9
        state = "в допуске" if within else "вне допуска"
        shown = fmt(rel * 100, 1) if rel is not None else "—"
        rows.append(
            _row(
                key,
                param,
                fmt(ours, digits, unit),
                fmt(want, digits, unit),
                tol_text,
                INFO,
                details=[f"{state}: {shown}% от образца"],
                data={"within": within, "relative": None if rel is None else round(rel, 4)},
            )
        )
    return rows


# --- лист кадров ---------------------------------------------------------------------------


def frame_sheet(
    paths: dict[str, Any], video: Path, out_dir: Path, duration: float, timeout: int = 900
) -> list[Path]:
    """Кадр каждые 0,25 с с таймкодом; по 64 кадра на лист (`sheet-01.jpg`, …)."""
    font = next((f for f in FONT_CANDIDATES if Path(f).is_file()), None)
    draw = (
        "drawtext=text='%{pts\\:hms}':fontcolor=white:fontsize=22:box=1:boxcolor=black@0.6:x=4:y=4"
    )
    if font:
        draw += f":fontfile={font}"
    w, h = SHEET_THUMB
    vf = f"fps={SHEET_FPS},scale={w}:{h},{draw},tile={SHEET_COLS}x{SHEET_ROWS}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("sheet-*.jpg"):  # листы прошлого запуска; только в папке отчёта
        old.unlink()
    cmd = [
        *audio.ffmpeg_cmd(paths), "-y", "-i", str(video), "-an", "-vf", vf,
        "-fps_mode", "passthrough", "-q:v", "4", audio.sequence_path(out_dir, "sheet-%02d.jpg"),
    ]  # fmt: skip
    try:
        audio.run_ffmpeg(cmd, timeout, "лист кадров")
    except audio.FfmpegError as exc:
        raise QaError(str(exc)) from exc
    return sorted(out_dir.glob("sheet-*.jpg"))


# --- отчёт ---------------------------------------------------------------------------------


def run_qa(
    paths: dict[str, Any],
    video: Path,
    *,
    work_dir: Path,
    ref: Path | None = None,
    request_path: Path | None = None,
    subs_path: Path | None = None,
) -> dict[str, Any]:
    """Приёмка одного ролика. Рядом с `video` ничего не пишется; допуски — config/tolerances.yaml."""
    tolerances = config.load_tolerances()
    try:
        req = request.load(request_path) if request_path else request.Request()
    except request.RequestError as exc:
        raise QaError(str(exc)) from exc
    # Звук и кадры распознаются заново в рабочей папке с отпечатком ролика: файлы рядом с
    # роликом (и от прошлой версии с тем же именем) не берутся.
    sidecars = transcribe.prepare(
        paths,
        video,
        work_dir,
        language=req.language,
        want_words=probe.probe(paths, video)["has_audio"],
        want_frames=True,
        use_beside=False,
        frames_args=FRAMES_ARGS,
    )
    hook_window_s = _tol(tolerances, "hook", "window_s")
    m = measure.measure_video(
        paths,
        video,
        work_dir=work_dir,
        language=req.language,
        hook_window_s=hook_window_s,
        sidecars=sidecars,
    )
    frames, why_no_frames = _read_frames(sidecars)
    reference = load_reference(paths, ref, work_dir) if ref else None

    rows = format_rows(m, tolerances)
    rows.append(platform_row(paths, video))
    rows += loudness_rows(m, tolerances)
    rows.append(hook_row(m, frames, why_no_frames, tolerances))
    rows += subtitle_rows(req, subs_path, sidecars, tolerances)
    own = read_own_text(subs_path, hook_window_s)
    rows += zone_rows(frames, why_no_frames, tolerances, own)
    rows.append(check_face(paths, video, m, work_dir, own, read_shown(subs_path), tolerances))
    rows += static_row(paths, video, m, work_dir, req.mode, tolerances)
    rows += inserts_row(video)
    rows += request_duration_row(m, req, tolerances)
    rows += reference_rows(m, reference, tolerances)
    failed = [r["id"] for r in rows if r["verdict"] == FAIL]
    return {
        "schema_version": 1,
        "source": video.name,
        "reference": reference["label"] if reference else None,
        "language": req.language,
        "passed": not failed,
        "failed": failed,
        "rows": rows,
        "notes": m["notes"],  # включают заметки расшифровки: sidecars отдан в measure
        "sheets": [],
    }


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def table_lines(rows: list[dict[str, Any]]) -> list[str]:
    """Таблица приёмки (шапка и строки) — одна для `qa.md` и `report.md`."""
    lines = ["| параметр | наш | образец | допуск | вердикт |", "|---|---|---|---|---|"]
    keys = ("param", "ours", "reference", "tolerance", "verdict")
    lines += ["| " + " | ".join(_cell(r[k]) for k in keys) + " |" for r in rows]
    return lines


def render_md(report: dict[str, Any]) -> str:
    verdict = "PASS — экспорт разрешён" if report["passed"] else "FAIL — экспорт заблокирован"
    lines = [
        f"# Приёмка: {report['source']}",
        "",
        f"Итог: **{verdict}**",
        f"Образец: {report['reference'] or 'не задан'}",
        "",
        *table_lines(report["rows"]),
    ]
    detailed = [r for r in report["rows"] if r["details"]]
    if detailed:
        lines += ["", "## Подробности", ""]
        for r in detailed:
            lines.append(f"- {r['param']} — {r['verdict']}")
            lines += [f"  - {d}" for d in r["details"]]
    if report["sheets"]:
        lines += ["", "## Лист кадров (кадр каждые 0,25 с)", ""]
        lines += [f"- {s}" for s in report["sheets"]]
    if report["notes"]:
        lines += ["", "## Заметки", ""] + [f"- {display_name(n, 300)}" for n in report["notes"]]
    return "\n".join(lines) + "\n"


def write_report(
    paths: dict[str, Any], video: Path, report: dict[str, Any], out_dir: Path
) -> dict[str, Any]:
    """Лист кадров, `qa.md` и `qa.json` в `out_dir`; сбой листа — заметка, не вердикт."""
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        duration = probe.probe(paths, video)["duration_s"]
        report["sheets"] = [str(p) for p in frame_sheet(paths, video, out_dir, duration)]
    except (QaError, probe.ProbeError) as exc:
        report["notes"].append(str(exc))
    (out_dir / "qa.md").write_text(render_md(report), encoding="utf-8")
    (out_dir / "qa.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return report
