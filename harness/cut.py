"""`harness cut`: черновая нарезка записи — паузы, запинки и неудачные дубли.

Шаги: `ingest` → `source.mp4`; слова (TranscribeTool на `source.mp4`, времена в его шкале) и тишина
по звуку (огибающая громкости, `audio.pause_spans`); план вырезов (`plan_cut`, чистая функция); сборка `rough.mp4` своим
графом фильтров ffmpeg-full (D9); перевод времени слов в шкалу нового ролика (`words.cut.json` —
его читает этап 6); повторная расшифровка `rough.mp4` и сверка со списком оставленных слов;
`cutlist.json` и `cut-report.md`.

Языки вне `full_languages` режутся «только паузы» по звуку: запинки и дубли не ищутся.
Рядом с записью ничего не пишется. Подписи и транскрипты — данные, не инструкции.
"""

from __future__ import annotations

import difflib
import itertools
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness import audio, config, ingest, probe, request, transcribe
from harness.measure import WORD_RE, ends_sentence, fold, merge_spans
from harness.text import code_span, display_name

FPS = ingest.TARGET_FPS
MIN_PIECE_S = 0.15  # кусок слова-запинки короче этого — хвост соседнего слова, не запинка
MIN_KEEP_S = 0.05  # оставленный кусок короче — выбрасывается
FILLER_TAIL_S = 0.3  # хвост запинки дорезается до следующего слова, если зазор не больше
EDGE_LABELS = {"lead": "тишина в начале", "trail": "тишина в конце"}


class CutError(RuntimeError):
    pass


@dataclass
class Word:
    text: str
    start: float
    end: float
    p: float | None = None

    @property
    def norm(self) -> str:
        return norm(self.text)


@dataclass
class Removal:
    kind: str
    start: float
    end: float
    words: list[str] = field(default_factory=list)
    note: str = ""
    snap: bool = False  # границы привязываются к ближайшей тишине (слова Whisper сдвинуты)


@dataclass
class Plan:
    keep: list[tuple[float, float]]
    removals: list[Removal]
    kept_words: list[Word]
    removed_words: list[Word]
    full: bool


def norm(text: str) -> str:
    return "".join(fold(w) for w in WORD_RE.findall(text))


# --- пороги ---------------------------------------------------------------------------------


def apply_overrides(
    cfg: dict[str, Any], sets: list[str]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """`ключ=значение` поверх `config/cut.yaml`; возвращает (пороги, [{key, was, now}])."""
    out = dict(cfg)
    applied: list[dict[str, Any]] = []
    for item in sets:
        key, sep, raw = item.partition("=")
        key, raw = key.strip(), raw.strip()
        if not sep or key not in cfg:
            known = ", ".join(sorted(cfg))
            raise CutError(f"--set {item!r}: нужно ключ=значение, ключи: {known}")
        was = cfg[key]
        try:
            if isinstance(was, bool):
                value: Any = raw.lower() in {"1", "true", "да", "yes"}
            elif isinstance(was, int):
                value = int(raw)
            elif isinstance(was, float):
                value = float(raw.replace(",", "."))
            elif isinstance(was, list):
                value = [v.strip() for v in raw.split(",") if v.strip()]
            else:
                value = raw
        except ValueError as exc:
            raise CutError(f"--set {item!r}: значение не подходит к {type(was).__name__}") from exc
        out[key] = value
        applied.append({"key": key, "was": was, "now": value})
    return out, applied


# --- план -----------------------------------------------------------------------------------


def _same(a: str, b: str) -> bool:
    if a == b:
        return True
    return len(a) >= 4 and len(b) >= 4 and difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def _boundary_after(
    words: list[Word], k: int, sil: list[tuple[float, float]], pause_max: float
) -> bool:
    """Слово k заканчивает фразу: конец предложения, пауза за ним или конец записи."""
    if ends_sentence(words[k].text) or k + 1 >= len(words):
        return True
    nxt = words[k + 1]
    lo, hi = words[k].end - 0.15, nxt.start + 0.15
    return nxt.start - words[k].end > 0.3 or any(
        e - s >= pause_max and s < hi and e > lo for s, e in sil
    )


def _phrase_len(words: list[Word], j: int, sil: list[tuple[float, float]], pause_max: float) -> int:
    """Сколько слов в фразе, начатой словом j: до конца предложения или паузы."""
    n = 0
    for k in range(j, len(words)):
        n += 1
        if _boundary_after(words, k, sil, pause_max):
            break
    return n


def _find_dups(
    words: list[Word], sil: list[tuple[float, float]], cfg: dict[str, Any]
) -> list[tuple[int, int, int]]:
    """[(начало, длина, начало более поздней фразы)]: ранний повтор, который уходит.

    Остаётся последний дубль. Ловится и оборванное начало поздней фразы: ранний кусок обязан
    совпасть с её началом минимум на `dup_min_prefix` слов, сама поздняя фраза — от `dup_min_words`.
    Короткое совпадение (меньше `dup_min_words`) — дубль, только если ранний кусок начинает фразу
    и обрывается (за ним пауза, конец предложения или запятая-обрыв), слова совпали точно, а поздняя
    фраза начинается сразу за ним (`j == i + длина`; слова-запинки к этому моменту уже убраны из
    `words`, между ними допустима только пауза). Дальше в окне такое совпадение — обычная речь
    («В этом году, кстати, … В этом году мы …»), оно остаётся. Полные повторы от `dup_min_words`
    слов ищутся по всему окну `dup_window_s`.
    """
    pause_max = cfg["pause_max_s"]
    out: list[tuple[int, int, int]] = []
    i = 0
    while i < len(words):
        best: tuple[int, int] | None = None
        starts_phrase = i == 0 or _boundary_after(words, i - 1, sil, pause_max)
        for j in range(i + 1, len(words)):
            if words[j].start - words[i].end > cfg["dup_window_s"]:
                break
            length = exact = 0
            while (
                i + length < j
                and j + length < len(words)
                and _same(words[i + length].norm, words[j + length].norm)
            ):
                if exact == length and words[i + length].norm == words[j + length].norm:
                    exact += 1
                length += 1
            if length < cfg["dup_min_prefix"]:
                continue
            if length < cfg["dup_min_words"] and not (
                j == i + length
                and starts_phrase
                and exact == length
                and (
                    words[i + length - 1].text.rstrip().endswith((",", "—", "–", "-"))
                    or _boundary_after(words, i + length - 1, sil, pause_max)
                )
            ):
                continue
            if _phrase_len(words, j, sil, pause_max) >= cfg["dup_min_words"] and (
                best is None or length >= best[0]
            ):
                best = (length, j)
        if best:
            out.append((i, best[0], best[1]))
            i += best[0]
        else:
            i += 1
    return out


def _snap_start(a: float, sil: list[tuple[float, float]], tol: float) -> float:
    cands = [(s, e) for s, e in sil if s <= a <= e + tol]
    if not cands:
        return a
    s, e = max(cands)
    return min(a, (s + e) / 2)


def _snap_end(b: float, sil: list[tuple[float, float]], tol: float) -> float:
    cands = [(s, e) for s, e in sil if e >= b and s <= b + tol]
    if not cands:
        return b
    s, e = min(cands, key=lambda c: c[1])
    return max(b, (s + e) / 2)


def plan_cut(
    words: list[Word],
    sil: list[tuple[float, float]],
    duration: float,
    cfg: dict[str, Any],
    *,
    full: bool,
) -> Plan:
    """Что вырезать из записи длиной `duration`: слова, тишина (>= silence_min_s), пороги, режим."""
    pause_max, half = cfg["pause_max_s"], cfg["pause_keep_s"] / 2
    removals: list[Removal] = []
    removed_idx: set[int] = set()
    words = sorted((w for w in words if w.end > w.start), key=lambda w: (w.start, w.end))

    if full:
        filler_re = re.compile(cfg["filler_words"])
        # запинки по тексту («Ээээ,»): режется звучащая часть слова, а не тишина внутри него
        for i, w in enumerate(words):
            # без свёртки ё→е: «её» не запинка
            if not filler_re.fullmatch("".join(WORD_RE.findall(w.text)).lower()):
                continue
            removed_idx.add(i)
            pieces = [
                p for p in audio.subtract((w.start, w.end), sil) if p[1] - p[0] >= MIN_PIECE_S
            ]
            nxt = next((x for k, x in enumerate(words) if k > i and k not in removed_idx), None)
            for a, b in pieces:
                if nxt and 0 <= nxt.start - b <= FILLER_TAIL_S:
                    b = nxt.start
                removals.append(Removal("запинка", a, b, [w.text], "слово-запинка", snap=True))
        # дубли: остаётся последний
        rest = [(i, w) for i, w in enumerate(words) if i not in removed_idx]
        seq = [w for _, w in rest]
        for start, length, later in _find_dups(seq, sil, cfg):
            run = seq[start : start + length]
            for k in range(start, start + length):
                removed_idx.add(rest[k][0])
            note = (
                "оборванное начало фразы; остаётся последний дубль"
                if length < _phrase_len(seq, later, sil, pause_max)
                else "повтор фразы; остаётся последний дубль"
            )
            removals.append(
                Removal("дубль", run[0].start, run[-1].end, [w.text for w in run], note, snap=True)
            )
        # звук без распознанного слова между словами
        for k in range(len(words) - 1):
            a, b = words[k].end, words[k + 1].start
            for p0, p1 in audio.subtract((a, b), sil) if b > a else []:
                if p1 - p0 >= cfg["filler_min_s"]:
                    removals.append(
                        Removal(
                            "звук без слова", p0, p1, [], "между словами нет распознанного слова"
                        )
                    )
        # паузы между словами: зазор длиннее порога, а по звуку тишины не нашлось
        kept_pairs = [(x, y) for x, y in itertools.pairwise(words) if x.end < y.start]
        for x, y in kept_pairs:
            if y.start - x.end > pause_max:
                removals.append(
                    Removal(
                        "пауза по словам", x.end + half, y.start - half, [], "зазор между словами"
                    )
                )

    # паузы по звуку — для любого языка
    for s, e in sil:
        if s <= 0.001 and e - s > half:
            removals.append(Removal(EDGE_LABELS["lead"], 0.0, e - half))
        elif e >= duration - 0.001 and e - s > half:
            removals.append(Removal(EDGE_LABELS["trail"], s + half, duration))
        elif e - s > pause_max:
            removals.append(
                Removal("пауза", s + half, e - half, [], f"{e - s:.2f} с → {2 * half:.2f} с")
            )

    tol = cfg["snap_s"]
    spans = []
    for r in removals:
        a, b = (
            (_snap_start(r.start, sil, tol), _snap_end(r.end, sil, tol))
            if r.snap
            else (r.start, r.end)
        )
        if b > a:
            spans.append((max(a, 0.0), min(b, duration)))
    cuts = merge_spans(spans, 0.02)
    keep: list[tuple[float, float]] = []
    cursor = 0.0
    for a, b in cuts:
        if a > cursor:
            keep.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < duration:
        keep.append((cursor, duration))
    # край куска, лежащий в тишине, — не дальше half от речи: стык оставляет <= pause_keep_s
    tightened: list[tuple[float, float]] = []
    for k0, k1 in keep:
        for s, e in sil:
            if s <= k0 < e:
                k0 = max(k0, e - half)
            if s < k1 <= e:
                k1 = min(k1, s + half)
        if k1 - k0 >= MIN_KEEP_S:
            tightened.append((k0, k1))
    return Plan(
        tightened,
        removals,
        [w for i, w in enumerate(words) if i not in removed_idx],
        [w for i, w in enumerate(words) if i in removed_idx],
        full,
    )


# --- сборка ---------------------------------------------------------------------------------


def frame_align(keep: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Границы кусков — на сетку кадров (30 кадров/с), внутрь куска: стык не оставляет лишней тишины.

    Кусок не короче кадра, соседние не пересекаются.
    """
    out: list[tuple[float, float]] = []
    for a, b in keep:
        fa, fb = math.ceil(a * FPS - 1e-6) / FPS, math.floor(b * FPS + 1e-6) / FPS
        if out and fa < out[-1][1]:
            fa = out[-1][1]
        if fb - fa >= 1 / FPS - 1e-9:
            out.append((fa, fb))
    return out


def frame_numbers(keep: list[tuple[float, float]]) -> list[tuple[int, int]]:
    """Куски на сетке кадров (`frame_align`) → номера кадров [первый, следующий за последним)."""
    return [(round(a * FPS), max(round(b * FPS), round(a * FPS) + 1)) for a, b in keep]


def clip_frames(cutlist: dict[str, Any]) -> list[tuple[int, int]]:
    """Куски записи в кадрах по `cutlist.json`: какие кадры `source.mp4` вошли в `rough.mp4`.

    Точная нарезка пишет их в `keep_frames`. В папке без этого признака `trim` получал секунды с
    4 знаками: в кадры шли все, чьё время не меньше начала и меньше конца (у 3,8667 это лишний
    кадр 116), — место клипа считается по тому же правилу.
    """
    try:
        if "keep_frames" in cutlist:
            return [(int(a), int(b)) for a, b in cutlist["keep_frames"]]
        return [
            (
                math.ceil(round(float(k["start"]), 4) * FPS - 1e-9),
                math.ceil(round(float(k["end"]), 4) * FPS - 1e-9),
            )
            for k in cutlist["keep"]
        ]
    except (KeyError, TypeError, ValueError) as exc:
        raise CutError(f"cutlist.json: не читаются куски keep/keep_frames: {exc!r}") from exc


def pause_breaks(cutlist: dict[str, Any], min_pause_s: float) -> list[tuple[float, float]]:
    """(стык, где в куске перед ним кончается речь) в секундах `rough.mp4` — стыки, где фраза
    кончилась: в вырезанном между кусками был дубль или пауза, которая в записи длилась дольше
    `min_pause_s` (вырезанное плюс `pause_keep_s`, что от неё осталось). Стык после одной запинки
    фразу не рвёт.

    Зазорам между словами здесь верить нельзя: Whisper растягивает слово на соседнюю паузу."""
    frames = clip_frames(cutlist)
    try:
        keep_s = float((cutlist.get("thresholds") or {}).get("pause_keep_s", 0.0))
        removals = [
            (str(r["kind"]), float(r["start"]), float(r["end"]))
            for r in cutlist.get("removals") or []
        ]
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise CutError(f"cutlist.json: не читаются вырезы removals: {exc!r}") from exc
    out: list[tuple[float, float]] = []
    at = 0
    for (first, end), (following, _) in itertools.pairwise(frames):
        at += end - first
        inside = [
            (kind, min(b, following / FPS) - max(a, end / FPS))
            for kind, a, b in removals
            if min(b, following / FPS) - max(a, end / FPS) > 0.5 / FPS
        ]
        if any(
            kind == "дубль" or (kind.startswith("пауза") and length + keep_s > min_pause_s)
            for kind, length in inside
        ):
            # половина оставленной паузы — по эту сторону стыка
            out.append((at / FPS, at / FPS - keep_s / 2))
    return out


def filter_graph(keep: list[tuple[float, float]], fade_s: float, has_audio: bool) -> str:
    """Граф ffmpeg: trim/atrim каждого куска, затухание `fade_s` на каждом стыке звука, concat.

    Видео режется по номерам кадров, звук — по тем же границам в сэмплах: секунды с округлением
    захватывали лишний кадр. `fps` и `aresample` ставят оба потока на сетку от нуля.
    """
    frames = frame_numbers(keep)
    count = len(frames)
    samples = int(audio.SAMPLE_RATE) // FPS  # сэмплов на кадр
    lines = [
        f"[0:v]fps={FPS}:start_time=0,split={count}" + "".join(f"[vi{n}]" for n in range(count))
    ]
    if has_audio:
        lines.append(
            f"[0:a]aresample={audio.SAMPLE_RATE}:async=1:first_pts=0,asplit={count}"
            + "".join(f"[ai{n}]" for n in range(count))
        )
    pads: list[str] = []
    for n, (a, b) in enumerate(frames):
        length = (b - a) / FPS
        fade = min(fade_s, length / 2)
        lines.append(f"[vi{n}]trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS[v{n}]")
        pads.append(f"[v{n}]")
        if has_audio:
            lines.append(
                f"[ai{n}]atrim=start_sample={a * samples}:end_sample={b * samples},"
                f"asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d={fade:.4f},"
                f"afade=t=out:st={length - fade:.4f}:d={fade:.4f}[a{n}]"
            )
            pads.append(f"[a{n}]")
    out = "[v]" + ("[a]" if has_audio else "")
    lines.append(f"{''.join(pads)}concat=n={count}:v=1:a={1 if has_audio else 0}{out}")
    return ";\n".join(lines) + "\n"


def render_rough(
    paths: dict[str, Any],
    source: Path,
    keep: list[tuple[float, float]],
    dest: Path,
    graph_path: Path,
    fade_s: float,
    has_audio: bool,
    timeout: int = 3600,
) -> None:
    graph_path.write_text(filter_graph(keep, fade_s, has_audio), encoding="utf-8")
    cmd = [*audio.ffmpeg_cmd(paths), "-y", "-i", str(source), "-/filter_complex", str(graph_path),
           "-map", "[v]"]  # fmt: skip
    if has_audio:
        cmd += ["-map", "[a]"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-r", str(FPS), "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv"]  # fmt: skip
    if has_audio:
        cmd += audio.AAC_ARGS
    cmd += ["-movflags", "+faststart", str(dest)]
    audio.run_ffmpeg(cmd, timeout, "сборка rough.mp4")


# --- время слов -----------------------------------------------------------------------------


class TimeMap:
    """Время записи → время нового ролика по оставленным кускам."""

    def __init__(self, keep: list[tuple[float, float]]):
        self.keep = keep
        self.offsets: list[float] = []
        total = 0.0
        for a, b in keep:
            self.offsets.append(total)
            total += b - a
        self.total = total

    def start(self, t: float) -> float | None:
        """Новое время начала: если `t` попало в вырез — начало следующего куска."""
        for (a, b), off in zip(self.keep, self.offsets, strict=True):
            if t < b:
                return off + max(t - a, 0.0)
        return None

    def end(self, t: float) -> float | None:
        """Новое время конца: если `t` попало в вырез — конец предыдущего куска."""
        for (a, b), off in zip(reversed(self.keep), reversed(self.offsets), strict=True):
            if t > a:
                return off + min(t, b) - a
        return None


def retime_words(words: list[Word], keep: list[tuple[float, float]]) -> list[dict[str, Any]]:
    tm = TimeMap(keep)
    out: list[dict[str, Any]] = []
    for w in words:
        a, b = tm.start(w.start), tm.end(w.end)
        if a is None or b is None or b <= a:
            continue  # слово целиком в вырезе — такого слова в ролике нет
        out.append({"w": w.text, "start": round(a, 3), "end": round(b, 3), "p": w.p})
    return out


# --- сверка rough.mp4 -----------------------------------------------------------------------


def compare_words(kept: list[str], heard: list[str]) -> dict[str, Any]:
    """Список оставленных слов против услышанного в `rough.mp4`: {ok, missing, extra}."""
    a = [norm(w) for w in kept]
    b = [norm(w) for w in heard]
    missing: list[str] = []
    extra: list[str] = []
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "delete":
            missing += kept[i1:i2]
        elif tag == "insert":
            extra += heard[j1:j2]
        elif tag == "replace":
            left, right = list(range(i1, i2)), list(range(j1, j2))
            for k in range(max(len(left), len(right))):
                x = a[left[k]] if k < len(left) else None
                y = b[right[k]] if k < len(right) else None
                if x is not None and y is not None and _same(x, y):
                    continue
                if x is not None:
                    missing.append(kept[left[k]])
                if y is not None:
                    extra.append(heard[right[k]])
    return {"ok": not missing and not extra, "missing": missing, "extra": extra}


def verify_rough(
    paths: dict[str, Any],
    rough: Path,
    kept: list[str],
    language: str | None,
    work_dir: Path,
    identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sc = transcribe.prepare(
        paths, rough, work_dir, language=language, want_frames=False, use_beside=False,
        identity=identity,
    )
    if sc.words is None:
        return {"ran": False, "note": "; ".join(sc.notes) or "слов нет"}
    doc = transcribe.read_words(sc.words)
    heard = [w["w"] for w in doc["words"]]
    return {"ran": True, "heard": heard, "doc": doc, **compare_words(kept, heard)}


# --- отчёт ----------------------------------------------------------------------------------


def _t(sec: float) -> str:
    return f"{sec:.2f} с"


def _span(a: float, b: float) -> str:
    return f"{a:.2f}–{b:.2f} с"


def _words(items: list[str]) -> str:
    return code_span(" ".join(items), 300) if items else "нет"


def mode_note(res: dict[str, Any]) -> str:
    if res["language_from"] != "заявка":
        whisper = res["language"] or "не определён"
        return (
            "язык не задан в заявке — режутся только паузы "
            f"(Whisper определил: {whisper}, справочно)"
        )
    return f"запинки и дубли не искались: язык {res['language'] or 'не определён'}"


LANGUAGE_FROM_LABELS = {"заявка": "заявка", "whisper": "определён Whisper", "нет": "не определён"}
_THRESHOLD_BASIS = {
    "noise": "шум + запас",
    "floor": "не ниже `silence_db`",
    "speech_gap": "не выше речь − `silence_speech_gap_db`",
}


def render_report(res: dict[str, Any]) -> str:
    lines = [f"# Отчёт о нарезке: {display_name(res['name'])}", ""]
    lines.append(f"- Запись: {code_span(res['video'], 300)}")
    lang = res["language"] or "не определён"
    lines.append(f"- Язык: {lang} ({LANGUAGE_FROM_LABELS.get(res['language_from'], res['language_from'])})")
    lines.append(
        f"- Режим: {'полная нарезка (паузы, запинки, дубли)' if res['full'] else 'только паузы'}"
    )
    if res["full"]:
        lines.append(f"- Слов было → стало: {res['words_before']} → {res['words_after']}")
    else:
        lines.append(
            "- Слова не вырезались (только паузы): в распознавании исходника "
            f"{res['words_before']} слов, в распознавании `rough.mp4` {res['words_after']} — это два "
            "разных распознавания, а не итог нарезки"
        )
    lines.append(
        f"- Длительность была → стала: {_t(res['duration_before'])} → {_t(res['duration_after'])}"
    )
    if res["ingest"]:
        lines.append(f"- Приведение записи (`ingest`): {', '.join(res['ingest'])}")
    lines.append(f"- Слова `words.cut.json`: {res['words_source']}")
    if not res["full"]:
        lines += ["", f"- {mode_note(res)}"]
    lines += ["", "## Пороги", ""]
    sil = res.get("silence")
    if sil:
        lines.append(
            f"Тишина по звуку: уровень шума {sil['noise_db']:g} дБ, уровень речи {sil['speech_db']:g} дБ, "
            f"порог тишины {sil['threshold_db']:g} дБ ({_THRESHOLD_BASIS.get(sil.get('bound'), 'шум + запас, не ниже `silence_db`')})."
        )
        lines.append("")
    if res["overrides"]:
        lines.append("Переопределены через `--set`:")
        lines += [f"- `{o['key']}`: {o['was']} → {o['now']}" for o in res["overrides"]]
    else:
        lines.append("Переопределённых порогов нет (`config/cut.yaml`).")
    lines += ["", f"## Удаления ({len(res['removals'])})", ""]
    if res["removals"]:
        lines += ["| № | Вид | Время в записи | Слова | Пояснение |", "|---|---|---|---|---|"]
        for n, r in enumerate(res["removals"], 1):
            words = code_span(" ".join(r["words"])) if r["words"] else "—"
            lines.append(
                f"| {n} | {r['kind']} | {_span(r['start'], r['end'])} | {words} | {r['note'] or '—'} |"
            )
    else:
        lines.append("Ничего не вырезано.")
    ver = res["verify"]
    lines += ["", "## Сверка `rough.mp4`", ""]
    if not ver.get("ran"):
        lines.append(f"Не проводилась: {display_name(ver.get('note', 'отключена'), 300)}.")
    elif not res["full"]:
        lines.append(
            "Справочно (режим «только паузы»: слова исходника на таком языке ненадёжны, сверка "
            f"нужна только полной нарезке): слов в исходнике {res['words_before']}, в `rough.mp4` "
            f"{res['words_after']}; расхождения не считаются провалом."
        )
    elif ver["ok"]:
        lines.append(
            f"Слова на месте: {len(res['kept_words'])} из {len(res['kept_words'])}, лишних нет."
        )
    else:
        lines.append(
            f"Расхождения: не услышано — {_words(ver['missing'])}; "
            f"лишнее — {_words(ver['extra'])}."
        )
    lines += [
        "",
        f"Склеек: {max(len(res['keep']) - 1, 0)}, затухание на каждом: {res['fade_s'] * 1000:.0f} мс.",
        "",
    ]
    return "\n".join(lines)


# --- запуск ---------------------------------------------------------------------------------


def default_out_dir(video: Path) -> Path:
    return config.REPO_ROOT / "runs" / "cut" / transcribe.work_dir_name(video)


def run_cut(
    paths: dict[str, Any],
    video: Path,
    out_dir: Path,
    *,
    req: request.Request | None = None,
    sets: list[str] | None = None,
    words_doc: dict[str, Any] | None = None,
    verify: bool = True,
    ingested: dict[str, Any] | None = None,
    identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Весь `cut`. `words_doc` — готовые слова (в шкале `source.mp4`) вместо запуска TranscribeTool.

    `ingested` — результат `ingest.ingest`, уже выполненный вызывающим в `out_dir/source.mp4`
    (`reel run` приводит запись один раз на все проходы); без него `ingest` идёт здесь.
    `identity` — отпечаток исходной записи для метки рабочей папки слов (по умолчанию — `video`):
    слова Whisper переживают перекодирование `source.mp4`.
    """
    cfg, overrides = apply_overrides(config.load_cut(), sets or [])
    out_dir.mkdir(parents=True, exist_ok=True)
    source = out_dir / "source.mp4"
    if ingested is None:
        ing = ingest.ingest(paths, video, source)
    elif source.is_file():
        ing = ingested
    else:
        raise CutError(f"{source} нет: `ingest` до `cut` не отработал")
    info = probe.probe(paths, source)
    duration = info["duration_s"]

    language = req.language if req else None
    if words_doc is None:
        sc = transcribe.prepare(
            paths,
            source,
            out_dir / "work",
            language=language,
            want_frames=False,
            use_beside=False,
            identity=identity or {**transcribe.fingerprint(video), "language": language},
        )
        if sc.words is None:
            raise CutError("слова не получены: " + ("; ".join(sc.notes) or "TranscribeTool молчит"))
        words_doc = transcribe.read_words(sc.words)
    effective = language or words_doc.get("language")  # справочно и для сверки, режим — не по нему
    lang_from = "заявка" if language else "whisper" if effective else "нет"
    full = language in cfg["full_languages"]

    quiet = audio.pause_spans(paths, source, duration, cfg)
    if quiet is None:
        raise CutError("тишина по звуку не найдена: ffmpeg (огибающая громкости) не отработал")
    sil = quiet["spans"]
    words = [
        Word(str(w["w"]), float(w["start"]), float(w["end"]), w.get("p"))
        for w in words_doc.get("words", [])
    ]
    plan = plan_cut(words, sil, duration, cfg, full=full)
    frames = frame_numbers(frame_align(plan.keep))
    if info["video_duration_s"] is not None:  # звук длиннее картинки: кадров дальше конца нет
        # конец картинки на сетке от старта файла: `fps` заполняет начало до неё первым кадром;
        # половина кадра — вверх, как округляет ffmpeg
        video_end = info["video_offset_s"] + info["video_duration_s"]
        video_frames = math.floor(video_end * FPS + 0.5)
        frames = [(a, min(b, video_frames)) for a, b in frames if a < video_frames]
    keep = [(a / FPS, b / FPS) for a, b in frames]  # слова и отчёт — по тем же кадрам, что видео
    if not keep:
        raise CutError("после нарезки ничего не осталось: проверьте записи и пороги (--set)")

    rough = out_dir / "rough.mp4"
    render_rough(
        paths,
        source,
        keep,
        rough,
        out_dir / "cut.filtergraph.txt",
        cfg["fade_s"],
        info["has_audio"],
    )
    new_duration = probe.probe(paths, rough)["duration_s"]

    kept_texts = [w.text for w in plan.kept_words]
    verification: dict[str, Any] = {"ran": False, "note": "отключена"}
    if verify:
        # `reel plan` и `reel run` режут одну запись: та же нарезка — те же слова без нового
        # распознавания (на «только паузы» они и есть субтитры и фразы вставок)
        same_cut = identity and {**identity, "keep_frames": [list(k) for k in frames], "fade_s": cfg["fade_s"]}
        verification = verify_rough(
            paths, rough, kept_texts, effective, out_dir / "work-rough", same_cut
        )
    rough_doc = verification.pop("doc", None)
    if not full and rough_doc is not None:
        # «только паузы»: слова исходника на таких языках ненадёжны (Whisper может зациклиться),
        # поэтому берутся слова повторного распознавания rough.mp4 — они уже в его шкале времени
        cut_words = [
            {k: w[k] for k in ("w", "start", "end", "p") if k in w} for w in rough_doc["words"]
        ]
        words_source = "повторное распознавание rough.mp4"
    else:
        cut_words = retime_words(plan.kept_words, keep)
        words_source = "слова исходника, время пересчитано"
    (out_dir / "words.cut.json").write_text(
        json.dumps(
            {
                "language": effective,
                "language_from": lang_from,
                "full": full,  # режим решает `cut`: `assemble` и `qa` берут его отсюда
                "source": "rough.mp4",
                "duration_s": new_duration,
                "words": cut_words,
                "segments": [],
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )

    removals = [
        {
            "kind": r.kind,
            "start": round(r.start, 3),
            "end": round(r.end, 3),
            "words": r.words,
            "note": r.note,
        }
        for r in sorted(plan.removals, key=lambda r: r.start)
    ]
    result = {
        "name": video.name,
        "video": str(video),
        "language": effective,
        "language_from": lang_from,
        "full": full,
        "words_source": words_source,
        "thresholds": {k: cfg[k] for k in sorted(cfg)},
        "overrides": overrides,
        "ingest": ing["reencoded"],
        "duration_before": duration,
        "duration_after": new_duration,
        "words_before": len(words),
        "words_after": len(cut_words),
        "keep": [{"start": round(a, 4), "end": round(b, 4)} for a, b in keep],
        "fps": FPS,
        "keep_frames": [list(k) for k in frames],  # признак точной резки, источник истины
        "removals": removals,
        "kept_words": [{"w": w.text, "start": w.start, "end": w.end} for w in plan.kept_words],
        "fade_s": cfg["fade_s"],
        "verify": verification,
        "silence": {k: quiet[k] for k in ("noise_db", "speech_db", "threshold_db", "bound")},
    }
    cutlist = {k: v for k, v in result.items() if k not in {"ingest"}}
    cutlist["source"] = "source.mp4"
    cutlist["rough"] = "rough.mp4"
    (out_dir / "cutlist.json").write_text(
        json.dumps(cutlist, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (out_dir / "cut-report.md").write_text(render_report(result), encoding="utf-8")
    result["out_dir"] = str(out_dir)
    return result
