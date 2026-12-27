"""`harness assemble`: `rough.mp4` + `words.cut.json` → `reel.mp4` в Remotion (композиция `TalkingHead`).

Раскладка субтитров, титра и громкости музыки считается здесь (проверяется тестами) и складывается в
`timeline.json` рядом с роликом (`timeline.py`); props берутся из него, Remotion только по ним
рисует. Рядом с исходниками ничего не пишется: видео и музыка для Remotion кладутся во временную
public-папку (жёсткая ссылка или копия). Звук финала — AAC 48 кГц 128 кбит/с (D10).
"""

from __future__ import annotations

import itertools
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from harness import (
    audio,
    cards,
    config,
    cut,
    ffskill,
    inserts,
    measure,
    placement,
    probe,
    qa,
    request,
    sounds,
    styles,
    timeline,
    transcribe,
    vision,
    zoom,
)
from harness.styles import CALM, Style
from harness.text import code_span

PAUSE_BREAK_S = 0.3  # D6: группа рвётся на паузе дольше этого или на знаке конца фразы
MIN_WORD_S = 0.15  # короче слово не произнести: по этому видно, по какую сторону стыка оно сказано
MAX_WORDS = 4
HOOK_MAX_WORDS = 5  # авто-хук: дольше за 3 с не прочитать
HOOK_SAMPLE_STEP = 3  # пока висит титр, лицо замеряется чаще: между замерами он не заезжает на голову
FRAME_W = placement.FRAME_W
FRAME_H = placement.FRAME_H
TEXT_WIDTH_PX = placement.TEXT_WIDTH_PX
count_lines = placement.count_lines
MIN_PIECE_FRAMES = 8  # 0,27 с: короче кусок группы, отрезанный краем вставки, не показывается
MIN_SIZE = 48  # ниже кегль не сжимается: дальше текст обрезается
SIZE_STEP = 4
BOX_SHARE = 0.4  # доля высоты безопасной зоны под титр и под подпись (вместе 0,8: не сходятся)
# Зазор текста от границы безопасной зоны считается от кегля: qa меряет рамки OCR (`.frames.json`),
# а рамка шире глифов. Откалибровано на IMG_8388 v1: у подписи кегля 84 «отырамыз,» рамка OCR
# выходила на 25 px ниже нижнего края блока <p> (хвосты р/у/д/щ и запятая, тень, поле рамки).
# Числа — в стиле (`styles.py`): хвосты и запятая ниже базовой линии (`descent_em`), знаки над
# заглавными — Й, Ё, казахские Ә Ө Ү Ұ Қ Ғ Ң Һ І (`accent_em`), поле рамки OCR (`ocr_pad_em`),
# тень темы (`shadow_px`)
GAP_SAFETY_PX = 12  # запас сверх расчёта
RAMP_S = 0.15
DUCK_DB = 15.0  # D1
MUSIC_BASE_DB = -12.0  # громкость музыки вне речи до общей нормализации
TP_MARGIN_DB = 0.5  # запас цели пика под допуск: AAC после нормализации поднимает межвыборочные пики
MAX_LOUDNESS_PASSES = 2
# Выравнивание речи по окнам приёмки (`level_speech`): окно, отошедшее от интегральной больше чем
# на LEVEL_FROM_LU (допуск приёмки 3 LU), подтягивается к ней; отход больше LEVEL_MAX_DB — не речь
# (дыхание, шум), такое окно не трогается. Между окнами усиление меняется плавно, за LEVEL_RAMP_S.
LEVEL_FROM_LU = 2.0
LEVEL_MAX_DB = 8.0
LEVEL_RAMP_S = 0.3
COMPOSITION = "TalkingHead"
RENDER_TIMEOUT_S = 900


class AssembleError(RuntimeError):
    pass


# --- слова и субтитры ------------------------------------------------------------------------


def clean_words(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Слова `.words.json` со временем: [{"w", "start", "end"}], по порядку."""
    out = []
    for w in doc.get("words", []):
        text = str(w.get("w", "")).strip()
        if text and w.get("start") is not None and w.get("end") is not None:
            out.append({"w": text, "start": float(w["start"]), "end": float(w["end"])})
    return sorted(out, key=lambda w: (w["start"], w["end"]))


def words_from_srt(cues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Слова реплик `.srt`: время реплики делится между её словами поровну."""
    out = []
    for cue in cues:
        parts = str(cue["text"]).split()
        for i, part in enumerate(parts):
            span = cue["end"] - cue["start"]
            out.append(
                {
                    "w": part,
                    "start": cue["start"] + span * i / len(parts),
                    "end": cue["start"] + span * (i + 1) / len(parts),
                }
            )
    return out


def words_from_text(text: str, spoken: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Слова готового текста на шкале речи: слово k получает долю слов речи k/M…(k+1)/M."""
    parts = text.split()
    if not parts:
        return []
    if not spoken:
        raise AssembleError("режим «текст» требует слов речи в words.cut.json: их нет")
    n, m = len(spoken), len(parts)

    def start_at(x: float) -> float:
        i = min(int(x), n - 1)
        w = spoken[i]
        return w["start"] + (x - i) * (w["end"] - w["start"])

    def end_at(x: float) -> float:
        if x >= n:
            return spoken[-1]["end"]
        if x == int(x):  # граница между словами речи: конец предыдущего, а не начало следующего
            return spoken[int(x) - 1]["end"]
        return start_at(x)

    out = []
    for k, part in enumerate(parts):
        a = start_at(k * n / m)
        out.append({"w": part, "start": a, "end": max(end_at((k + 1) * n / m), a)})
    return out


def apply_names(
    words: list[dict[str, Any]], names: list[str], similarity: float
) -> list[dict[str, Any]]:
    """Подставляет написание имён и терминов из заявки тем же сравнением, что у `qa` (D7)."""
    if not names:
        return words
    tokens = qa.tokens_from_words({"words": words})
    owner = [wi for wi, w in enumerate(words) for _ in measure.WORD_RE.findall(w["w"])]
    out = [dict(w) for w in words]
    for term, i, n in qa.name_windows(names, tokens, similarity):
        want = measure.WORD_RE.findall(term)
        for j in range(n):
            wi = owner[i + j]
            out[wi]["w"] = out[wi]["w"].replace(tokens[i + j][3], want[j], 1)
    return out


def caption_words(
    req: request.Request, doc: dict[str, Any], similarity: float
) -> list[dict[str, Any]]:
    spoken = clean_words(doc)
    if req.subtitles_mode == "none":
        return []
    if req.subtitles_mode == "srt":
        assert req.subtitles_file is not None
        try:
            words = words_from_srt(transcribe.read_srt(req.subtitles_file))
        except OSError as exc:
            raise AssembleError(f"{req.subtitles_file.name}: не читается: {exc}") from exc
    elif req.subtitles_mode == "text":
        assert req.subtitles_file is not None
        try:
            text = req.subtitles_file.read_text(encoding="utf-8")
        except OSError as exc:
            raise AssembleError(f"{req.subtitles_file.name}: не читается: {exc}") from exc
        words = words_from_text(text, spoken)
    else:
        words = spoken
    return apply_names(words, req.names, similarity)


def caption_bottom_px(size: float, zone_bottom: float, style: Style = CALM) -> float:
    """Отступ нижнего края блока подписи от низа кадра, px: рамка OCR с хвостами букв — внутри зоны."""
    gap = (style.descent_em + style.ocr_pad_em) * size + style.shadow_px + GAP_SAFETY_PX
    return FRAME_H * (1 - zone_bottom) + gap


def hook_top_px(size: float, zone_top: float, style: Style = CALM) -> float:
    """Отступ верхнего края блока титра от верха кадра, px: знаки над заглавными — внутри зоны."""
    gap = (style.accent_em + style.ocr_pad_em) * size + style.shadow_px + GAP_SAFETY_PX
    return FRAME_H * zone_top + gap


def fit_text(text: str, base: int, max_height: float, style: Style = CALM) -> tuple[int, str, str | None]:
    """Вписывает текст в высоту `max_height`: перенос по ширине, кегль вниз до `MIN_SIZE`, иначе
    обрезка с «…». Возвращает (кегль, текст, заметка или None)."""

    def fits(t: str, size: int) -> bool:
        return count_lines(t, size, style=style) * size * style.line_height <= max_height

    size = base
    while not fits(text, size) and size - SIZE_STEP >= MIN_SIZE:
        size -= SIZE_STEP
    if fits(text, size):
        return size, text, (f"кегль {base} → {size} px" if size < base else None)
    for k in range(len(text) - 1, 0, -1):
        cut = text[:k].rstrip(" ,;:.-—") + "…"
        if fits(cut, size):
            return size, cut, f"обрезано до {k} знаков («…»), кегль {size} px"
    return size, "…", f"обрезано до «…», кегль {size} px"


def starts_phrase(prev: dict[str, Any] | None, word: dict[str, Any]) -> bool:
    """Слово начинает фразу: до него конец предложения или пауза дольше `PAUSE_BREAK_S`."""
    return (
        prev is None
        or word["start"] - prev["end"] > PAUSE_BREAK_S
        or measure.ends_sentence(prev["w"])
    )


def split_at_breaks(
    words: list[dict[str, Any]], fps: int, breaks: list[tuple[float, float]] | tuple[tuple[float, float], ...]
) -> tuple[list[dict[str, Any]], set[int]]:
    """(слова, номера тех, что идут первыми после стыка из `breaks`).

    Слово, которое кончается позже стыка, сказано после него — если до паузы на него не осталось
    `MIN_WORD_S` речи: Whisper тянет начало слова назад на паузу. Такое начало сдвигается на стык,
    до него слово ещё не звучало. Начавшееся раньше — это слово перед паузой с растянутым концом."""
    words, after = list(words), set()
    for at, speech_end in breaks:
        n = next(
            (i for i, w in enumerate(words)
             if w["end"] > at + 1 / fps and w["start"] > speech_end - MIN_WORD_S),
            None,
        )  # fmt: skip
        if n is None:
            continue
        after.add(n)
        if words[n]["start"] < at:
            words[n] = {**words[n], "start": at}
    return words, after


def layout_groups(
    words: list[dict[str, Any]],
    fps: int,
    total_frames: int,
    max_height: float = BOX_SHARE * 0.6 * FRAME_H,
    notes: list[str] | None = None,
    zone_bottom: float = 0.75,
    style: Style = CALM,
    breaks: list[tuple[float, float]] | tuple[tuple[float, float], ...] = (),
) -> list[dict[str, Any]]:
    """Группы по 1–4 слова: `{"startFrame", "endFrame", "fontSize", "bottomPx", "words": [{"text", "startFrame"}]}`.

    Слово выделяется с кадра `round(start * fps)` (AC-6.2); кадры начала слов строго растут, и
    каждое слово держится хотя бы кадр: если слов больше, чем кадров, начала сжимаются к концу
    группы, а следующая группа начинается не раньше конца предыдущей. Кегль группы — по высоте
    `max_height` (`fit_text`); что не влезло, пишется в `notes`.

    `breaks` — стыки нарезки, где фраза кончилась (`cut.pause_breaks`): группа через такой стык не
    идёт (какое слово первое после него — `split_at_breaks`).
    """
    words, after = split_at_breaks(words, fps, breaks)
    segments: list[list[dict[str, Any]]] = []
    for n, w in enumerate(words):
        if n in after or starts_phrase(segments[-1][-1] if segments else None, w):
            segments.append([])
        segments[-1].append(w)
    chunks: list[tuple[list[dict[str, Any]], bool]] = []  # (слова, за группой пауза или конец)
    for seg in segments:
        parts = one_line_chunks(seg, style)
        chunks += [(part, g == len(parts) - 1) for g, part in enumerate(parts)]
    groups: list[dict[str, Any]] = []
    prev_end = 0
    for idx, (chunk, last_of_segment) in enumerate(chunks):
        start = max(round(chunk[0]["start"] * fps), prev_end)
        end = round(chunk[-1]["end"] * fps)
        nxt = chunks[idx + 1][0][0] if idx + 1 < len(chunks) else None
        if nxt is not None and not last_of_segment:
            end = round(nxt["start"] * fps)  # внутри фразы подпись не гаснет между группами
        elif nxt is not None and (
            nxt["start"] - chunk[-1]["end"] <= PAUSE_BREAK_S
            or round(nxt["start"] * fps) - end <= round(PAUSE_BREAK_S * fps)
        ):
            end = round(nxt["start"] * fps)  # фраза кончилась без паузы: сразу следующая
        end = min(max(end, start + len(chunk)), total_frames)
        frames = [max(round(w["start"] * fps), start) for w in chunk]
        for i in range(1, len(frames)):
            frames[i] = max(frames[i], frames[i - 1] + 1)  # строго растут: слово видно хоть кадр
        frames[-1] = min(frames[-1], end - 1)
        for i in range(len(frames) - 2, -1, -1):
            frames[i] = min(frames[i], frames[i + 1] - 1)  # не дальше конца группы
        texts = [w["w"] for w in chunk]
        size, fitted, note = fit_text(" ".join(texts), style.caption_size, max_height, style)
        if fitted != " ".join(texts):  # обрезано: оставляем показанные слова
            parts = fitted.split()
            texts, frames = parts, frames[: len(parts)]
        if note and notes is not None:
            notes.append(f"субтитры с {start / fps:.2f} с: {note}")
        groups.append(
            {
                "startFrame": start,
                "endFrame": end,
                "fontSize": size,
                "bottomPx": round(caption_bottom_px(size, zone_bottom, style), 1),
                "words": [{"text": t, "startFrame": f} for t, f in zip(texts, frames, strict=True)],
            }
        )
        prev_end = end
    return groups


def one_line_chunks(seg: list[dict[str, Any]], style: Style = CALM) -> list[list[dict[str, Any]]]:
    """Фраза, поделённая поровну на наименьшее число групп по 1–`MAX_WORDS` слов, каждая из
    которых умещается в одну строку кеглем подписи стиля.

    Подпись растёт вверх от нижней границы зоны (`caption_bottom_px`), поэтому вторая строка
    поднимается на лицо говорящего; в одну строку подпись стоит под подбородком. Слово шире строки
    остаётся группой из одного слова, его вписывает `fit_text`."""
    for k in range(math.ceil(len(seg) / MAX_WORDS), len(seg) + 1):
        base, extra = divmod(len(seg), k)
        parts, pos = [], 0
        for g in range(k):
            size = base + (1 if g < extra else 0)
            parts.append(seg[pos : pos + size])
            pos += size
        if all(
            len(p) == 1
            or count_lines(" ".join(w["w"] for w in p), style.caption_size, style=style) == 1
            for p in parts
        ):
            return parts
    return [[w] for w in seg]


def first_phrase(
    words: list[dict[str, Any]], breaks: list[tuple[float, float]] | tuple = (), fps: int = 30
) -> list[str]:
    """D9: первая фраза — до знака конца фразы, паузы дольше 0,3 с или стыка из `breaks`
    (`split_at_breaks`)."""
    words, after = split_at_breaks(words, fps, breaks)
    phrase: list[str] = []
    prev = None
    for n, w in enumerate(words):
        if prev is not None and (n in after or w["start"] - prev["end"] > PAUSE_BREAK_S):
            break
        phrase.append(w["w"])
        prev = w
        if measure.ends_sentence(w["w"]):
            break
    return phrase


def phrase_breaks(cut_dir: Path) -> list[tuple[float, float]]:
    """Стыки нарезки из `cut_dir`, где рвётся фраза. Папка без `cutlist.json` — ни одного."""
    path = cut_dir / "cutlist.json"
    if not path.is_file():
        return []
    try:
        return cut.pause_breaks(json.loads(path.read_text(encoding="utf-8")), PAUSE_BREAK_S)
    except (OSError, ValueError, cut.CutError) as exc:
        raise AssembleError(f"cutlist.json не прочитался: {exc}") from exc


def auto_hook(
    words: list[dict[str, Any]], breaks: list[tuple[float, float]] | tuple = (), fps: int = 30
) -> str | None:
    """Начало первой фразы, не длиннее `HOOK_MAX_WORDS` слов."""
    text = " ".join(first_phrase(words, breaks, fps)[:HOOK_MAX_WORDS]).rstrip(" ,;:.")
    return text or None


def hook_note(
    own: str | None,
    words: list[dict[str, Any]],
    shown: str | None = None,
    breaks: list[tuple[float, float]] | tuple = (),
    fps: int = 30,
) -> str | None:
    """Строка отчёта о длине хука: авто обрезал фразу или владелец задал длинный текст. `shown` —
    что вышло после `fit_text`: обрезанный текст «как задан» не называется."""
    if own is None:
        if len(first_phrase(words, breaks, fps)) > HOOK_MAX_WORDS:
            return f"хук обрезан, задайте текст (первая фраза длиннее {HOOK_MAX_WORDS} слов)"
    elif len(own.split()) > HOOK_MAX_WORDS:
        fate = "показан как задан" if shown in (None, own) else "не помещается и показан обрезанным («…»)"
        return f"хук длиннее {HOOK_MAX_WORDS} слов, {fate}"
    return None


# --- место текста относительно лица --------------------------------------------------------------


def _hook_box(hook: dict[str, Any], zone_top: float, style: Style = CALM) -> tuple[float, float]:
    size = hook["fontSize"]
    lines = count_lines(hook["text"], size, style=style)
    return placement.text_box(hook_top_px(size, zone_top, style), size, lines, style)


def shrink_hook(
    hook: dict[str, Any],
    zone_top: float,
    hair: list[placement.Area],
    forehead: list[placement.Area],
    usual: list[placement.Area] | None = None,
    style: Style = CALM,
) -> str | None:
    """Кегль титра и заметка о нём. `hair` — области лица с волосами, `forehead` — от лба (их
    проверяет приёмка), обе по всем замерам под титром; `usual` — от лба только на кадрах, что
    смотрит приёмка.

    Берётся наибольший кегль не меньше `hair_size` стиля, не задевающий волосы; если такого нет —
    наибольший, не задевающий лоб. Если лоб не обойти по всем замерам, но можно по кадрам приёмки,
    берётся самый мелкий из таких (заезжает меньше всего). Не выходит и так — кегль остаётся.
    """
    size = hook["fontSize"]
    sizes = range(size, MIN_SIZE - 1, -SIZE_STEP)

    def clear(value: int, where: list[placement.Area]) -> bool:
        return placement.fits(_hook_box({**hook, "fontSize": value}, zone_top, style), where)

    def use(value: int) -> str:
        hook.update(fontSize=value, topPx=round(hook_top_px(value, zone_top, style), 1))
        return f"кегль {size} → {value} px"

    for value in sizes:
        if value >= style.hair_size and clear(value, hair):
            note = use(value)
            return None if value == size else f"{note}, чтобы не закрыть лицо и волосы"
    for value in sizes:
        if clear(value, forehead):
            note = use(value)
            if clear(value, hair):
                return None if value == size else f"{note}, чтобы не закрыть лицо"
            shrunk = "" if value == size else f" ({note})"
            return f"лёг на волосы, потому что над головой тесно; лоб и лицо открыты{shrunk}"
    if usual is not None and (passing := [value for value in sizes if clear(value, usual)]):
        return (
            f"{use(passing[-1])}, чтобы не закрыть лицо; между замерами приёмки всё равно чуть "
            "задевает лоб — задайте текст короче"
        )
    return "закрывает лицо: над головой не помещается даже мелким кеглем, задайте текст короче"


def place_captions(
    groups: list[dict[str, Any]],
    hook: dict[str, Any] | None,
    faces: list[dict[str, Any]],
    segments: list[tuple[int, int]],
    zone: dict[str, Any],
    headroom: float,
    forehead: float,
    style: Style = CALM,
) -> tuple[list[dict[str, Any]], list[placement.Place], list[tuple[int, int]]]:
    """Ставит группы субтитров мимо лица. Возвращает (группы, места по кадрам, скрытые отрезки).

    Место под подбородком — прежнее, внизу зоны; над головой — вверху зоны. Пока висит титр,
    верхние субтитры встают под него и стоят там до ближайшей склейки (без склейки — до конца
    ролика): место не меняется вместе с исчезновением титра. Если хоть на одном кадре до склейки
    там лоб или лицо — скрыты до конца титра. Группа, через которую проходит смена места, делится.

    Над головой и под титром волосы (`headroom`) обходятся, пока есть куда: вместо запасного места
    на лице и вместо скрытия субтитры ложатся на волосы, но не выше линии лба (`forehead`).
    `faces` — ответ `vision` по кадрам, `segments` — клипы в кадрах ролика. Места в ответе — те, где
    субтитры стоят на самом деле («под титром» тоже); отрезки, где они скрыты, в них не входят.
    """
    hair = {f["frame"]: placement.closed_areas(f, headroom) for f in faces if f["face"]}
    brow = {f["frame"]: placement.closed_areas(f, forehead) for f in faces if f["face"]}
    hook_end = hook["endFrame"] if hook else 0
    in_title = {n for n in hair if n < hook_end}

    def lines(group: dict[str, Any]) -> int:
        return count_lines(" ".join(w["text"] for w in group["words"]), group["fontSize"], style=style)

    def envelope(top_of: Any) -> tuple[float, float]:
        boxes = [placement.text_box(top_of(g), g["fontSize"], lines(g), style) for g in groups]
        return min(b[0] for b in boxes), max(b[1] for b in boxes)

    def low(g: dict[str, Any]) -> float:
        return placement.block_top(g["bottomPx"], g["fontSize"], lines(g), style)

    def high(g: dict[str, Any]) -> float:
        return hook_top_px(g["fontSize"], zone["top"], style)

    def under(g: dict[str, Any]) -> float:
        assert hook is not None
        title_bottom = _hook_box(hook, zone["top"], style)[1]
        return title_bottom + style.title_gap_px + style.above_em * g["fontSize"]

    if not groups:
        return [], [], []
    places = placement.choose(
        segments,
        [
            (placement.BOTTOM, envelope(low), set(), hair),
            (placement.TOP, envelope(high), in_title, hair),
            (placement.TOP_HAIR, envelope(high), in_title, brow),
        ],
    )

    def clear_under(closed: dict[int, list[placement.Area]], a: int, b: int) -> bool:
        return placement.fits(envelope(under), [x for n in closed if a <= n < b for x in closed[n]])

    # (начало, конец, место, закрывает лицо); место None — скрыты
    spans: list[tuple[int, int, str | None, bool]] = []
    for place in places:
        for first, last in segments:
            a, b = max(first, place.start), min(last, place.end)
            if a >= b:
                continue
            if place.name == placement.BOTTOM or a >= hook_end:
                spans.append((a, b, place.name, place.covers))
            elif clear_under(hair, a, b):
                spans.append((a, b, placement.UNDER_TITLE, False))
            elif clear_under(brow, a, b):
                spans.append((a, b, placement.UNDER_TITLE_HAIR, False))
            else:
                spans.append((a, min(b, hook_end), None, False))
                if b > hook_end:
                    spans.append((hook_end, b, place.name, place.covers))
    merged: list[tuple[int, int, str | None, bool]] = []
    for a, b, name, covers in spans:
        if merged and merged[-1][2:] == (name, covers):
            merged[-1] = (merged[-1][0], b, name, covers)
        else:
            merged.append((a, b, name, covers))
    out: list[dict[str, Any]] = []
    hidden: list[tuple[int, int]] = []
    for group in groups:
        size, n = group["fontSize"], lines(group)
        for a, b, name, _ in merged:
            start, end = max(group["startFrame"], a), min(group["endFrame"], b)
            if start >= end:
                continue
            if name is None:
                hidden.append((start, end))
                continue
            piece = {**group, "startFrame": start, "endFrame": end, "place": name}
            if name != placement.BOTTOM:
                below = name in (placement.UNDER_TITLE, placement.UNDER_TITLE_HAIR)
                top = under(group) if below else high(group)
                piece["bottomPx"] = round(placement.block_bottom_px(top, size, n, style), 1)
            out.append(piece)
    shown_places = [placement.Place(*span) for span in merged if span[2] is not None]
    return out, shown_places, hidden


def one_line_over_digits(
    pieces: list[dict[str, Any]],
    digits: list[tuple[int, int]],
    zone_bottom: float,
    style: Style,
    notes: list[str],
    fps: int,
) -> list[dict[str, Any]]:
    """Под крупной цифрой место на одну строку (`_captions_top`): слово шире строки, оставшееся в двух,
    уменьшается до одной, а не помещается и кеглем `MIN_SIZE` — обрезается («…»)."""
    out = []
    for piece in pieces:
        text = " ".join(w["text"] for w in piece["words"])
        size = piece["fontSize"]
        under = any(a < piece["endFrame"] and piece["startFrame"] < b for a, b in digits)
        if not under or count_lines(text, size, style=style) == 1:
            out.append(piece)
            continue
        while count_lines(text, size, style=style) > 1 and size - SIZE_STEP >= MIN_SIZE:
            size -= SIZE_STEP
        fitted = text
        while count_lines(fitted, size, style=style) > 1:
            fitted = fitted.rstrip("…")[:-1] + "…"
        words = piece["words"]
        if fitted != text:
            words = [{**words[0], "text": fitted}]
            notes.append(f"субтитры с {piece['startFrame'] / fps:.2f} с: под цифрой слово обрезано («…»)")
        bottom = round(caption_bottom_px(size, zone_bottom, style), 1)
        out.append({**piece, "fontSize": size, "bottomPx": bottom, "words": words})
    return out


def over_inserts(
    groups: list[dict[str, Any]],
    placed: list[dict[str, Any]],
    spans: list[tuple[int, int]],
    plates: list[tuple[int, int]] | None = None,
    layer: list[dict[str, Any]] | None = None,
    style: Style = CALM,
    fps: int = 30,
    busy: list[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """D10д: над вставкой (`spans`) головы не видно — там группы `groups` стоят внизу зоны, как
    разложены; вне вставок — как их поставил `place_captions` (`placed`). Пока на экране плашка
    (`plates`), субтитров нет (D10а). Группа, которую край режет, делится по этому кадру; слова
    остаются в обеих частях. Показы, которые от этого мелькнули бы, убирает `settle`. `layer` —
    вставки из файлов: по ним видно, где под подписью плашка (`plate_captions`). `busy` — отрезки,
    где верх кадра занят: крупные цифры и титр."""
    plates = plates or []
    end = max((g["endFrame"] for g in groups), default=0)
    free = timeline.free_spans(sorted([*spans, *plates]), end)

    def clip(item: dict[str, Any], windows: list[tuple[int, int]]) -> list[dict[str, Any]]:
        parts = [(max(item["startFrame"], a), min(item["endFrame"], b)) for a, b in windows]
        return [{**item, "startFrame": a, "endFrame": b} for a, b in parts if a < b]

    pieces: list[dict[str, Any]] = []
    whole: set[int] = set()  # группы, видимые на всём своём отрезке (по `id` списка слов)
    for group in groups:
        own = [p for g in placed if g["words"] is group["words"] for p in clip(g, free)]
        own += [{**p, "place": placement.BOTTOM} for p in clip(group, spans)]
        if sum(p["endFrame"] - p["startFrame"] for p in own) == group["endFrame"] - group["startFrame"]:
            whole.add(id(group["words"]))
        pieces += own
    pieces.sort(key=lambda p: p["startFrame"])
    # вставки без цифр и титра: только там `settle` волен выбирать место
    # цифра и титр пересекаются, а `free_spans` ждёт отрезки без пересечений
    unused = timeline.free_spans(measure.merge_spans(busy or [], 0), end)
    bare = [(max(a, c), min(b, d)) for a, b in spans for c, d in unused if max(a, c) < min(b, d)]
    pieces = settle(pieces, whole, bare, plates, round(PAUSE_BREAK_S * fps))

    def spot(piece: dict[str, Any]) -> tuple[Any, ...]:
        return *position(piece), "plate" in plate_captions([piece], layer or [], style)[0]

    # по обе стороны края подпись стоит на одном месте: это один кусок, а не два. Иная подложка
    # (начался скриншот) — отдельный кусок: она появляется вместе со скриншотом, а не раньше
    out: list[dict[str, Any]] = []
    for piece in pieces:
        last = out[-1] if out else None
        if last and joined(last, piece) and spot(last) == spot(piece):
            out[-1] = {**last, "endFrame": piece["endFrame"]}
        else:
            out.append(piece)
    # группа, начавшаяся раньше своего первого слова, подсвечивает его с самого начала
    words: dict[int, list[dict[str, Any]]] = {}
    for piece in out:
        first, *rest = own_words = piece["words"]
        if id(own_words) not in words:
            early = piece["startFrame"] < first["startFrame"]
            moved = [{**first, "startFrame": piece["startFrame"]}, *rest]
            words[id(own_words)] = moved if early else own_words
    return [{**p, "words": words[id(p["words"])]} for p in out]


def position(piece: dict[str, Any]) -> tuple[str | None, float]:
    """Где стоит подпись: имя места и отступ снизу."""
    return piece.get("place"), piece["bottomPx"]


def joined(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Куски одной группы встык."""
    return a["words"] is b["words"] and a["endFrame"] == b["startFrame"]


def settle(
    pieces: list[dict[str, Any]],
    whole: set[int],
    bare: list[tuple[int, int]],
    plates: list[tuple[int, int]],
    longest_gap: int,
) -> list[dict[str, Any]]:
    """Убирает мелькания: показы (куски одной группы встык на одном месте) короче
    `MIN_PIECE_FRAMES`. Главное — лицо, цифра и титр открыты: вне `bare` (вставки без крупных цифр
    и без отрезка титра) подпись стоит только на том месте, что выбрано для этих кадров; «под
    вставкой» ниже — это кадры из `bare`. Самый длинный показ группы из `whole` остаётся всегда —
    иначе пропали бы слова. Для остальных, по порядку:

    1. кадры под вставкой, рядом та же группа, а без них осталась бы дыра — они встают на её место;
    2. соседняя группа забирает кадры: прошлая держится дольше, следующая начинается раньше —
       если её место то же самое или кадры под вставкой;
    3. показ убирается, если от этого не будет дыры не длиннее `longest_gap` кадров или рядом
       плашка;
    4. та же группа под вставкой переезжает на место этого показа;
    5. иначе показ остаётся: короткий кусок лучше дыры и лучше текста на лице.
    """

    def under(run: list[dict[str, Any]]) -> bool:
        a, b = run[0]["startFrame"], run[-1]["endFrame"]
        return all(timeline.covered(bare, n) for n in range(a, b))

    def length(run: list[dict[str, Any]]) -> int:
        return run[-1]["endFrame"] - run[0]["startFrame"]

    def moved(run: list[dict[str, Any]], to: dict[str, Any]) -> list[dict[str, Any]]:
        where, bottom = position(to)
        return [{**p, "place": where, "bottomPx": bottom} for p in run]

    def taken(run: list[dict[str, Any]], by: dict[str, Any]) -> list[dict[str, Any]]:
        return [{**by, "startFrame": run[0]["startFrame"], "endFrame": run[-1]["endFrame"]}]

    Runs = list[list[dict[str, Any]]]

    def sides(runs: Runs, n: int) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]] | None]:
        """Показы встык слева и справа."""
        run = runs[n]
        left = runs[n - 1] if n and runs[n - 1][-1]["endFrame"] == run[0]["startFrame"] else None
        right = runs[n + 1] if n + 1 < len(runs) else None
        if right is not None and right[0]["startFrame"] != run[-1]["endFrame"]:
            right = None
        return left, right

    def first_choice(runs: Runs, n: int) -> list[dict[str, Any]] | None:
        run = runs[n]
        words = run[0]["words"]
        left, right = sides(runs, n)
        a, b = run[0]["startFrame"], run[-1]["endFrame"]
        # можно ли показ просто убрать: дыры от этого не будет или рядом плашка
        droppable = (
            n == 0
            or n + 1 == len(runs)
            or any(a == end or b == start for start, end in plates)
            or runs[n + 1][0]["startFrame"] - runs[n - 1][-1]["endFrame"] > longest_gap
        )
        for side, edge in ((left, -1), (right, 0)):
            if side and side[edge]["words"] is words and under(run) and not droppable:
                return moved(run, side[edge])  # правило 1
        for side, edge in ((left, -1), (right, 0)):
            fits = side and (under(run) or position(side[edge])[0] == position(run[0])[0])
            if fits and side[edge]["words"] is not words:
                return taken(run, side[edge])  # правило 2
        return [] if droppable else None  # правило 3

    def last_choice(runs: Runs, n: int) -> list[dict[str, Any]] | None:
        run = runs[n]
        left, right = sides(runs, n)
        for side, at, edge in ((left, n - 1, -1), (right, n + 1, 0)):
            if side and side[edge]["words"] is run[0]["words"] and under(side):
                runs[at] = moved(side, run[0])  # правило 4
                return run
        return None  # правило 5

    while True:
        runs: Runs = []
        for piece in pieces:
            last = runs[-1][-1] if runs else None
            if last and joined(last, piece) and position(last) == position(piece):
                runs[-1].append(piece)
            else:
                runs.append([piece])
        longest: dict[int, int] = {}
        for n, run in enumerate(runs):
            key = id(run[0]["words"])
            if key in whole and (key not in longest or length(run) > length(runs[longest[key]])):
                longest[key] = n
        short = [
            n for n, run in enumerate(runs)
            if length(run) < MIN_PIECE_FRAMES and n not in longest.values()
        ]  # fmt: skip
        # каждая замена уменьшает число показов, поэтому цикл конечен
        for choose in (first_choice, last_choice):
            found = next(((n, new) for n in short if (new := choose(runs, n)) is not None), None)
            if found:
                break
        else:
            return pieces
        runs[found[0]] = found[1]
        pieces = [p for run in runs for p in run]


def places_under_inserts(
    places: list[placement.Place],
    hidden: list[tuple[int, int]],
    spans: list[tuple[int, int]],
    total: int,
    plates: list[tuple[int, int]] | None = None,
) -> tuple[list[placement.Place], list[tuple[int, int]]]:
    """Места и скрытые отрезки для отчёта и таймлайна: под вставкой и цифрой субтитры внизу зоны и
    видны (`OVER_INSERT`), под плашкой (`plates`) их нет — ни места, ни строки «скрыты под титром»."""
    if not spans and not plates:
        return places, hidden
    free = timeline.free_spans(sorted([*spans, *(plates or [])]), total)

    def clip(start: int, end: int) -> list[tuple[int, int]]:
        return [(max(start, a), min(end, b)) for a, b in free if max(start, a) < min(end, b)]

    cut = [placement.Place(a, b, p.name, p.covers) for p in places for a, b in clip(p.start, p.end)]
    cut += [placement.Place(a, b, placement.OVER_INSERT, False) for a, b in spans]
    out: list[placement.Place] = []
    for p in sorted(cut, key=lambda p: p.start):
        if out and (out[-1].end, out[-1].name, out[-1].covers) == (p.start, p.name, p.covers):
            out[-1] = placement.Place(out[-1].start, p.end, p.name, p.covers)
        else:
            out.append(p)
    return out, [x for span in hidden for x in clip(*span)]


def plate_captions(
    groups: list[dict[str, Any]], layer: list[dict[str, Any]], style: Style = CALM
) -> list[dict[str, Any]]:
    """Группам, которые ложатся на скриншот (в конце наезда), — плашка под текстом: буквы страницы
    мешают читать."""

    def over(group: dict[str, Any], shot: dict[str, Any]) -> bool:
        if not (group["startFrame"] < shot["endFrame"] and group["endFrame"] > shot["startFrame"]):
            return False
        box, zoom_to = shot["box"], shot["zoomTo"]
        top = box["top"] + shot.get("zoomOrigin", 0.5) * box["height"] * (1 - zoom_to)
        a, b = (y * FRAME_H for y in _box_share(group, style))
        return a < top + box["height"] * zoom_to and b > top

    shots = [i for i in layer if i["media"] == "screenshot"]
    return [{**g, "plate": True} if any(over(g, s) for s in shots) else g for g in groups]


def place_notes(
    status: str,
    reason: str | None,
    places: list[placement.Place],
    hidden: list[tuple[int, int]],
    fps: int,
) -> list[str]:
    def span(a: int, b: int) -> str:
        return qa.span(a / fps, b / fps)

    if status == "failed":
        return [f"лицо не проверено: {reason}; субтитры внизу зоны"]
    if status == "none":
        return ["лица в кадре нет: субтитры внизу зоны"]
    out = [f"{p.name}, {span(p.start, p.end)}" for p in places if not p.covers]
    out += [
        f"{span(p.start, p.end)}: не помещаются ни под подбородком, ни над головой — оставлены внизу "
        "зоны и закрывают лицо; снимите чуть дальше или поправьте «сдвиг кадра»"
        for p in places
        if p.covers
    ]
    if hidden:
        out.append(
            f"скрыты, пока висит титр ({span(min(a for a, _ in hidden), max(b for _, b in hidden))}): "
            "под титром до ближайшей склейки лицо"
        )
    return out


# --- крупность («динамика») --------------------------------------------------------------------


def zoom_points(
    tolerances: dict[str, Any],
    fps: int,
    total: int,
    segments: list[tuple[int, int]],
    spoken: list[dict[str, Any]],
    spans: list[tuple[int, int]] | None = None,
    plates: list[tuple[int, int]] | None = None,
) -> list[int]:
    """Кадры смены крупности: по склейкам, фразам и словам. `spans` — вставки, `plates` — плашки:
    внутри них крупность не меняется, отрезки между ними планируются порознь, а конец вставки и оба
    края плашки (на ней общий план) — тоже смена плана."""
    starts = [round(w["start"] * fps) for w in spoken]
    phrases = [
        round(w["start"] * fps) for prev, w in itertools.pairwise(spoken) if starts_phrase(prev, w)
    ]
    cuts = [a for a, _ in segments[1:]]
    blocked = sorted([*(spans or []), *(plates or [])])
    out = {b for _, b in blocked if b < total} | {a for a, _ in plates or [] if a > 0}
    for a, b in timeline.free_spans(blocked, total):
        inner = [[n - a for n in frames if a < n < b] for frames in (cuts, starts, phrases)]
        out.update(
            a + n
            for n in zoom.change_points(
                b - a, *inner, round(zoom.MIN_GAP_S * fps),
                int(float(tolerances["dynamics"]["max_static_s"]) * fps),
            )
        )
    return sorted(out)


def plan_zooms(
    tolerances: dict[str, Any],
    fps: int,
    total: int,
    segments: list[tuple[int, int]],
    spoken: list[dict[str, Any]],
    faces: list[dict[str, Any]],
    places: list[placement.Place],
    spans: list[tuple[int, int]] | None = None,
    plates: list[tuple[int, int]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Планы крупности ролика и строки отчёта о них."""
    limits = tolerances["dynamics"]
    cuts = [a for a, _ in segments[1:]]
    points = zoom_points(tolerances, fps, total, segments, spoken, spans, plates)
    ends = [b for _, b in [*(spans or []), *(plates or [])]]
    crowded: list[int] = []
    shots, stuck = zoom.plan(
        total, points, [*cuts, *ends], faces, places, float(tolerances["face"]["headroom"]),
        float(limits["max_scale"]), float(limits["min_scale_step"]), crowded, plates,
    )  # fmt: skip
    # вставка на весь экран закрывает голову: крупность видна только в кадрах вне `spans`
    visible = []
    for shot in shots:
        at = shot["startFrame"]
        for a, b in sorted(spans or []):
            if a <= at < b:
                at = b
        if at < shot["endFrame"]:
            visible.append((at, shot["scale"]))
    changes = [f"{at / fps:.2f} с → {scale:g}" for (_, was), (at, scale) in itertools.pairwise(visible)
               if was != scale]  # fmt: skip
    notes = [f"Крупность: смен {len(changes)}: {', '.join(changes) or 'нет'}"]
    hidden = [
        f"{b['startFrame'] / fps:.2f} с → {b['scale']:g}"
        for a, b in itertools.pairwise(shots)
        if a["scale"] != b["scale"]
        and any(x <= b["startFrame"] and b["endFrame"] <= y for x, y in spans or [])
    ]
    if hidden:
        notes.append(f"Крупность: под вставкой не видно: {', '.join(hidden)}")
    if not any(f["face"] for f in faces):
        notes.append("Крупность: лица не видно, наезд к середине верхней части кадра")
    reasons = (
        ([n for n in stuck if n not in crowded], "лицо слишком крупно, наезд вывел бы его из кадра"),
        (crowded, "в кадре два лица далеко друг от друга, наезд вывел бы одно из них"),
    )
    for frames, reason in reasons:
        if frames:
            notes.append(
                f"Крупность: не сменилась на {', '.join(f'{n / fps:.2f}' for n in frames)} с — {reason}"
            )
    return shots, notes


# --- вставки («динамика») ----------------------------------------------------------------------


def clip_spans(clips: list[tuple[str, int, int]], total: int) -> list[tuple[int, int]]:
    """Клипы в кадрах ролика: [(начало, конец)], последний тянется до конца ролика."""
    starts = list(itertools.accumulate((b - a for _, a, b in clips), initial=0))
    spans = [(a, min(b, total)) for a, b in itertools.pairwise(starts) if a < total]
    spans[-1] = (spans[-1][0], total)
    return spans


def place_inserts(
    paths: dict[str, Any], cut_dir: Path, items: list[inserts.Insert], tolerances: dict[str, Any]
) -> tuple[list[inserts.Placed], list[str], list[str]]:
    """`inserts.place` по нарезке из `cut_dir`: (вставки в кадрах, чего не поставить, заметки).
    Одна и та же функция решает до траты версии (`reel run`) и при сборке."""
    fps = int(tolerances["format"]["fps"])
    try:
        words = clean_words(transcribe.read_words(cut_dir / "words.cut.json"))
    except (OSError, ValueError, TypeError) as exc:
        raise AssembleError(f"words.cut.json не прочитался: {exc}") from exc
    total = round(probe.probe(paths, cut_dir / "rough.mp4")["duration_s"] * fps)
    cuts = [a for a, _ in clip_spans(timeline.source_clips(cut_dir, total), total)[1:]]
    return inserts.place(
        items, words, fps, total, cuts, round(zoom.MIN_GAP_S * fps),
        float(tolerances["dynamics"]["max_static_s"]),
    )  # fmt: skip


# --- плашки, цифры и звуки («динамика») ----------------------------------------------------------


def card_layer(
    planned: list[inserts.Placed],
    faces: list[dict[str, Any]],
    hook: dict[str, Any] | None,
    tolerances: dict[str, Any],
    fps: int,
    style: Style = CALM,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Слой `cards` таймлайна и строки отчёта. `faces` — лица на базовой картинке (плашка идёт на
    общем плане, поэтому наезды их не сдвигают), `hook` — титр после раскладки. Верх зоны в
    `tolerances` — уже под шапкой, если она есть."""
    zone = tolerances["safe_zone"]
    zone_top, zone_bottom = (float(zone[k]) * FRAME_H for k in ("top", "bottom"))
    face = tolerances["face"]
    captions_top = _captions_top(zone["bottom"], style)
    out, notes = [], []
    for p in planned:
        item = p.insert
        if item.kind in inserts.MEDIA:
            continue
        under = hook is not None and p.start < hook["endFrame"]
        title = _hook_box(hook, zone["top"], style) if hook and under else None
        when = qa.span(p.start / fps, p.end / fps)
        if item.kind == inserts.PLATE:
            assert item.text is not None
            seen = [f for f in faces if p.start <= f["frame"] < p.end]
            drawn, where, covers = cards.plate_layout(
                item.text, seen, title, zone_top, zone_bottom,
                float(face["headroom"]), float(face["forehead"]), style,
            )  # fmt: skip
            text = item.text
            notes.append(f"Плашка {code_span(text, 60)}, {when}: {where}")
            if covers:
                notes.append(
                    f"Плашка {code_span(text, 60)} не помещается ни под подбородком, ни над головой и "
                    "закрывает лицо: сократите текст или снимите чуть дальше"
                )
        else:
            assert item.value is not None
            top = zone_top + cards.PLATE_GAP_PX
            if title:
                top = max(top, title[1] + placement.MARGIN_PX + cards.PLATE_GAP_PX)
            drawn = cards.digit_layout(
                item.value, item.caption, p.end - p.start, fps, top,
                captions_top - cards.PLATE_GAP_PX, style,
            )  # fmt: skip
            text = " ".join(x for x in (item.value, item.caption) if x)
            notes.append(f"Цифра {code_span(item.value, 40)}, {when}")
        out.append(
            {"startFrame": p.start, "endFrame": p.end, "kind": item.kind, "phrase": item.phrase,
             "text": text, **drawn}
        )  # fmt: skip
    return out, notes


def _captions_top(zone_bottom: float, style: Style) -> float:
    """Верх блока подписи в одну строку внизу зоны, px: ниже него цифры и скриншоты не заходят."""
    size = style.caption_size
    return placement.block_top(caption_bottom_px(size, zone_bottom, style), size, 1, style)


def sound_layer(
    paths: dict[str, Any],
    planned: list[inserts.Placed],
    card_items: list[dict[str, Any]],
    rough: Path,
    has_audio: bool,
    fps: int,
    total: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Звуки появления: по одному на вставку, с кадра появления; тиканье — пока идёт счёт."""
    if not planned:
        return [], []
    voice = audio.loudness(paths, rough)["lufs"] if has_audio else None
    if voice is None:
        return [], ["Звуков появления нет: громкость голоса не измерить"]
    # тиканье — пока число меняется: маленькое доходит до значения раньше конца счёта (торможение и
    # округление); ноль кадров — число не менялось, звука нет
    steps = {
        c["startFrame"]: next((i for i, s in enumerate(c["steps"]) if s == c["number"]), len(c["steps"]))
        for c in card_items
        if c["kind"] == inserts.DIGIT
    }
    out = sounds.layer(
        [(p.insert.kind, p.start, steps.get(p.start)) for p in planned], fps, total, voice
    )
    return out, [
        f"Звуки появления: {len(out)}, на {sounds.BELOW_VOICE_DB:g} дБ тише голоса ({voice:g} LUFS)"
    ]


# --- музыка ------------------------------------------------------------------------------------


def speech_intervals(words: list[dict[str, Any]], gap: float = PAUSE_BREAK_S) -> list[tuple[float, float]]:
    return measure.merge_spans([(w["start"], w["end"]) for w in words], gap)


def db_to_gain(db: float) -> float:
    return 10 ** (db / 20)


def duck_keyframes(
    speech: list[tuple[float, float]],
    duration: float,
    base_db: float = MUSIC_BASE_DB,
    duck_db: float = DUCK_DB,
    ramp: float = RAMP_S,
) -> list[tuple[float, float]]:
    """Громкость музыки (время с, множитель амплитуды): `base_db` вне речи, на `duck_db` ниже внутри.

    Спад — за `ramp` до речи (к её началу уже −15 дБ), подъём — `ramp` после неё. Множители, а не
    дБ: Remotion `interpolate` идёт между ними линейно по амплитуде, и `gain_at` считает так же.
    """
    high, low = db_to_gain(base_db), db_to_gain(base_db - duck_db)
    points: list[tuple[float, float]] = [(0.0, high)]
    for a, b in speech:
        points += [(a - ramp, high), (a, low), (b, low), (b + ramp, high)]
    points.append((duration, high))
    out: list[tuple[float, float]] = []
    for t, gain in points:
        t = min(max(t, 0.0), duration)
        if out and t < out[-1][0]:
            t = out[-1][0]
        t = round(t, 4)
        if out and t == out[-1][0]:  # Remotion `interpolate` требует строго растущих времён
            out[-1] = (t, gain)
        else:
            out.append((t, gain))
    return out


def gain_at(keyframes: list[tuple[float, float]], t: float) -> float:
    """Множитель громкости музыки в момент `t`: линейно по амплитуде, как `interpolate` в Remotion."""
    if t <= keyframes[0][0]:
        return keyframes[0][1]
    for (t0, g0), (t1, g1) in itertools.pairwise(keyframes):
        if t0 <= t <= t1:
            return g0 if t1 == t0 else g0 + (g1 - g0) * (t - t0) / (t1 - t0)
    return keyframes[-1][1]


def music_gain(keyframes: list[tuple[float, float]]) -> list[list[float]]:
    """Ключевые кадры для Remotion: [секунды, множитель]."""
    return [[t, round(g, 6)] for t, g in keyframes]


# --- сборка --------------------------------------------------------------------------------------


def fit_frame(
    paths: dict[str, Any], video: Path, req: request.Request, work: Path
) -> tuple[Path, str | None, dict[str, Any] | None]:
    """D11: кроп `fit.py --aspect 9:16 --fit crop` только для записи не 9:16. Возвращает (файл, заметка,
    окно кропа из ответа `fit.py` — в пикселях исходного кадра и после масштаба)."""
    info = probe.probe(paths, video)
    if abs(info["width"] * 16 - info["height"] * 9) <= max(info["width"], 16):
        return video, None, None
    crop_x = 0.5 + req.frame_shift / 200
    dest = work / "fitted.mp4"
    try:
        done = ffskill.run_script(
            paths,
            "fit",
            str(video),
            "--aspect",
            "9:16",
            "--fit",
            "crop",
            "--crop-x",
            f"{crop_x:g}",
            "--width",
            "1080",
            "-o",
            str(dest),
            "--overwrite",
            timeout=1800,
        )
    except ffskill.FfSkillError as exc:
        raise AssembleError(f"кроп 9:16: {exc}") from exc
    if not dest.is_file():
        raise AssembleError("кроп 9:16: fit.py не создал файл")
    if not isinstance(done.get("crop"), dict):
        raise AssembleError("кроп 9:16: fit.py не сообщил окно кропа")
    return dest, f"кроп 9:16 по центру со сдвигом {req.frame_shift:g}%", done["crop"]


def remotion_dir(paths: dict[str, Any]) -> Path:
    path = Path(paths["remotion_dir"])
    return path if path.is_absolute() else config.REPO_ROOT / path


def render(
    paths: dict[str, Any], props: dict[str, Any], public: Path, dest: Path, work: Path
) -> None:
    """`npx remotion render` в `remotion/` с props JSON и временной public-папкой."""
    props_file = work / "props.json"
    props_file.write_text(json.dumps(props, ensure_ascii=False), encoding="utf-8")
    cmd = [
        "npx",
        "remotion",
        "render",
        "src/index.ts",
        COMPOSITION,
        str(dest),
        f"--props={props_file}",
        f"--public-dir={public}",
        "--codec=h264",
        "--audio-codec=aac",
        f"--audio-bitrate={audio.AAC_BITRATE}",
        "--pixel-format=yuv420p",
        "--color-space=bt709",
        "--log=warn",
    ]
    _remotion(paths, cmd[2:], dest, "рендер Remotion")


def _remotion(paths: dict[str, Any], args: list[str], dest: Path, what: str) -> None:
    """`npx remotion <args>` в `remotion/`; нет файла `dest` или код не 0 — `AssembleError`."""
    env = audio.ffmpeg_env(paths)
    try:
        proc = subprocess.run(
            ["npx", "remotion", *args],
            cwd=remotion_dir(paths),
            env=env,
            capture_output=True,
            text=True,
            timeout=RENDER_TIMEOUT_S,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssembleError(f"{what} не отработал: {exc}") from exc
    if proc.returncode != 0 or not dest.is_file():
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        raise AssembleError(f"{what}: код {proc.returncode}: {' | '.join(tail)[:400]}")


def stills(
    paths: dict[str, Any], doc: dict[str, Any], video: Path, numbers: list[int], work: Path,
    scale: float = 0.4,
) -> list[Path]:  # fmt: skip
    """Кадры `numbers` ролика из таймлайна (`remotion still`) без полного рендера."""
    public = make_public(doc, video, work)
    props_file = work / "props.json"
    props_file.write_text(json.dumps(timeline.props(doc), ensure_ascii=False), encoding="utf-8")
    out = []
    for n in numbers:
        dest = work / f"still-{n}.png"
        _remotion(
            paths,
            ["still", "src/index.ts", COMPOSITION, str(dest), f"--props={props_file}",
             f"--public-dir={public}", f"--frame={n}", f"--scale={scale:g}", "--log=warn"],
            dest,
            "кадр Remotion",
        )  # fmt: skip
        out.append(dest)
    return out


def normalize(
    paths: dict[str, Any], src: Path, dest: Path, target_lufs: float, target_tp: float
) -> None:
    """После рендера — `loudness.py -I <цель> --tp <цель пика>`; звук AAC 48 кГц 128 кбит/с."""
    try:
        ffskill.run_script(
            paths,
            "loudness",
            str(src),
            "-I",
            f"{target_lufs:g}",
            "--tp",
            f"{target_tp:g}",
            "-o",
            str(dest),
            "--audio-bitrate",
            audio.AAC_BITRATE,
            "--sample-rate",
            audio.SAMPLE_RATE,
            "--overwrite",
            timeout=900,
        )
    except ffskill.FfSkillError as exc:
        raise AssembleError(f"громкость: {exc}") from exc
    if not dest.is_file():
        raise AssembleError("громкость: loudness.py не создал файл")


def level_gains(levels: list[float | None], integrated: float | None) -> list[float]:
    """Усиление окна, дБ: к интегральной, если окно отошло от неё больше чем на `LEVEL_FROM_LU`
    и не больше чем на `LEVEL_MAX_DB`; иначе 0 (и для окна без замера)."""
    gains = []
    for level in levels:
        diff = 0.0 if level is None or integrated is None else integrated - level
        gains.append(round(diff, 2) if LEVEL_FROM_LU < abs(diff) <= LEVEL_MAX_DB else 0.0)
    return gains


def gain_curve(spans: list[tuple[float, float]], gains: list[float]) -> str:
    """Выражение ffmpeg `volume` (eval=frame): усиление каждого окна, переход на стыке окон —
    линейно в дБ за `LEVEL_RAMP_S` с центром на стыке."""
    terms = [f"{gains[0]:g}"]
    for (start, _end), prev, gain in zip(spans[1:], gains, gains[1:]):
        if gain != prev:
            terms.append(f"{gain - prev:+g}*clip((t-{start:g})/{LEVEL_RAMP_S:g}+0.5,0,1)")
    return f"pow(10,({''.join(terms)})/20)"


def level_speech(paths: dict[str, Any], src: Path, work: Path) -> tuple[Path, list[str]]:
    """Ровняет громкость по 5-секундным окнам приёмки (`audio.windows`, `qa` считает отход от
    интегральной по ним же): говорящий, сказавший концовку тише, иначе проваливает приёмку,
    а общая нормализация меняет всё одинаково и отход не убирает. Возвращает (файл, строки для
    отчёта): без окон с отходом — `src` и пустой список, файл не пересобирается."""
    whole = audio.loudness(paths, src)
    spans = audio.windows(probe.probe(paths, src)["duration_s"])
    gains = level_gains(audio.segment_loudness(paths, src, spans), whole["lufs"])
    if not any(gains):
        return src, []
    dest = work / "leveled.mkv"
    curve = gain_curve(spans, gains)
    cmd = [*audio.ffmpeg_cmd(paths), "-i", str(src), "-map", "0:v", "-map", "0:a", "-c:v", "copy",
           "-af", f"volume=volume='{curve}':eval=frame", "-c:a", "pcm_s24le", str(dest)]
    try:
        audio.run_ffmpeg(cmd, 900, "выравнивание громкости")
    except audio.FfmpegError as exc:
        raise AssembleError(str(exc)) from exc
    return dest, [f"окно {a:.2f}–{b:.2f} с: {g:+.1f} дБ" for (a, b), g in zip(spans, gains) if g]


def normalize_measured(
    paths: dict[str, Any], src: Path, dest: Path, loudness_tol: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    """Нормализация с замером результата: цель пика на `TP_MARGIN_DB` ниже допуска; если готовый
    файл всё равно выше — второй проход с целью ниже на превышение и запас. Возвращает (проходов,
    замер); не уложились в допуск за `MAX_LOUDNESS_PASSES` — `AssembleError` с числами."""
    target = float(loudness_tol["target_lufs"])
    tolerance = float(loudness_tol["tolerance_lu"])
    peak_max = float(loudness_tol["true_peak_max_dbtp"])
    tp = peak_max - TP_MARGIN_DB
    for done in range(1, MAX_LOUDNESS_PASSES + 1):
        normalize(paths, src, dest, target, tp)
        loud = audio.loudness(paths, dest)
        peak, lufs = loud["true_peak"], loud["lufs"]
        if peak is None or lufs is None:
            raise AssembleError("громкость: после нормализации не измерилась")
        if peak <= peak_max and abs(lufs - target) <= tolerance:
            return done, loud
        if peak > peak_max:
            tp -= peak - peak_max + TP_MARGIN_DB
    raise AssembleError(
        f"громкость: за {MAX_LOUDNESS_PASSES} прохода {lufs} LUFS (цель {target:g} ±{tolerance:g}), "
        f"true peak {peak} dBTP (не выше {peak_max:g})"
    )


def _box_share(group: dict[str, Any], style: Style = CALM) -> list[float]:
    """Рамка текста группы по раскладке, доли высоты: `qa` проверяет по ней и то, что не прочитала."""
    size = group["fontSize"]
    n = count_lines(" ".join(w["text"] for w in group["words"]), size, style=style)
    box = placement.text_box(placement.block_top(group["bottomPx"], size, n, style), size, n, style)
    return [round(y / FRAME_H, 4) for y in box]


def render_report(res: dict[str, Any]) -> str:
    loud = res["loudness"]
    lines = [
        "# Отчёт сборки",
        "",
        f"- Режим: {res['mode']}",
        f"- Стиль: {res['style']}",
        (
            f"- Ролик: {res['reel']}, {res['width']}×{res['height']}, {res['fps']:g} кадров/с, "
            f"{res['duration_s']:.2f} с (нарезка {res['rough_duration_s']:.2f} с)"
        ),
        f"- Кадр: {res['frame_note'] or 'без кропа (запись уже 9:16)'}",
        (f"- Субтитры: {request.SUBTITLES_LABELS.get(res['subtitles_mode'], res['subtitles_mode'])}, "
         f"слов {res['caption_words']}, групп {res['groups']}"),
        f"- Титр: {code_span(res['hook'], 300) if res['hook'] else 'нет'}",
        f"- Музыка: {code_span(res['music']) if res['music'] else 'без музыки'}",
        (
            f"- Громкость: {loud['lufs']} LUFS, true peak {loud['true_peak']} dBTP "
            f"(цель {res['target_lufs']:g} LUFS, пик не выше {res['peak_max']:g}); "
            f"проходов нормализации {res['loudness_passes']}"
        ),
    ]
    lines += [f"- Выравнивание громкости: {n}" for n in res.get("leveled") or []]
    lines += [f"- {n}" for n in layout_notes(res)]
    if res["timeline_note"]:
        lines.append(f"- Таймлайн: {res['timeline_note']}")
    if not res["verified"]:
        lines.append(
            f"- Язык {res['language'] or 'не определён'}: субтитры поставлены как распознались, не проверено "
            "(только паузы, `captions.json: verified=false`)"
        )
    return "\n".join(lines) + "\n"


def layout_notes(res: dict[str, Any]) -> list[str]:
    """Что раскладка говорит о тексте и вставках: одни и те же строки в отчёте сборки и в
    `reel styles`."""
    return [
        *(res.get("style_notes") or []),
        *(res.get("mode_notes") or []),
        *(res.get("insert_notes") or []),
        *(f"Вписывание текста: {n}" for n in res["notes"]),
        *(f"Место субтитров: {n}" for n in res["place_notes"]),
        *([f"Хук: {res['hook_note']}"] if res["hook_note"] else []),
    ]


def _lost_names(names: set[str]) -> str:
    """«титру» называется один раз: уточнения в скобках собираются вместе."""
    why = sorted(n.removeprefix("титру (").removesuffix(")") for n in names if n.startswith("титру ("))
    if why:
        names = {n for n in names if not n.startswith("титру")} | {f"титру ({', '.join(why)})"}
    return ", ".join(sorted(names))


def choose_header(
    title: str | None,
    zone_top: float,
    style: Style,
    brow: list[placement.Area],
    lay_out: Any,
    short_of_room: Any,
) -> tuple[dict[str, Any] | None, tuple[Any, ...], list[str]]:
    """(шапка или None, раскладка под ней, строки отчёта). Ступени: строка названия с полосой, одна
    полоса, ничего — берётся первая, что не ложится на лоб (`brow`) и ничего не отнимает у текста
    против раскладки без шапки (`lay_out(None)`, `short_of_room(шапка, раскладка, раскладка без
    неё)`). `zone_top` — px."""
    full, cut_note = cards.header_layout(title, zone_top, style)
    bare = lay_out(None)
    without = short_of_room(None, bare, bare)
    tiers = [full, *([cards.header_layout(None, zone_top, style)[0]] if full["text"] else [])]
    refused: list[str] = []
    for head in tiers:
        laid = lay_out(head)
        lost = short_of_room(head, laid, bare) - without
        row = "строка названия" if head["text"] else "полоса прогресса"
        if not placement.fits((head["box"][0], head["box"][1]), brow):
            refused.append(f"{row} легла бы на лицо")
        elif lost:
            what = _lost_names({what for what, _ in lost})
            refused.append(f"{row} отнимает место {what}")
        elif not refused:
            return head, laid, [f"Шапка: {cut_note}"] if cut_note else []
        else:
            note = "Шапка: названия нет, оставлена только полоса прогресса: над головой тесно, "
            return head, laid, [note + refused[0]]
    return None, bare, [f"Шапка не показана: над головой тесно, {'; '.join(refused)}"]


def make_public(doc: dict[str, Any], video: Path, work: Path) -> Path:
    """Временная public-папка Remotion с файлами таймлайна."""
    props = timeline.props(doc)
    public = work / "public"
    public.mkdir()
    transcribe.link_or_copy(video, public / props["videoSrc"])
    for n, item in enumerate(doc["layers"]["inserts"]):
        transcribe.link_or_copy(Path(item["file"]), public / timeline.insert_name(n, item))
    for name, file in {timeline.sound_name(x): x["file"] for x in doc["layers"]["sounds"]}.items():
        transcribe.link_or_copy(Path(file), public / name)
    if props["music"] is not None:
        transcribe.link_or_copy(Path(doc["layers"]["music"]["file"]), public / props["music"]["src"])
    return public


def render_timeline(
    paths: dict[str, Any],
    doc: dict[str, Any],
    video: Path,
    work: Path,
    reel: Path,
    tolerances: dict[str, Any],
) -> tuple[int, list[str]]:
    """Props из таймлайна → рендер Remotion → громкость в `reel`. `video` — базовая картинка
    (`rough.mp4` или её кроп). Возвращает (проходов нормализации, строки выравнивания).

    Негодный таймлайн — `timeline.TimelineError` до рендера.
    """
    props = timeline.props(doc)
    public = make_public(doc, video, work)
    rendered = work / "render.mp4"
    render(paths, props, public, rendered, work)
    if not probe.probe(paths, rendered)["has_audio"]:
        shutil.copyfile(rendered, reel)
        return 0, []
    source, leveled = level_speech(paths, rendered, work)
    passes, _ = normalize_measured(paths, source, reel, tolerances["loudness"])
    return passes, leveled


def video_copy(video: Path, work: Path, keep: Path | None) -> Path:
    """Кроп 9:16 лежит во временной папке раскладки: после неё нужна его копия в `keep`."""
    if video.parent != work:
        return video
    assert keep is not None
    dest = keep / video.name
    transcribe.link_or_copy(video, dest)
    return dest


def run_assemble(
    paths: dict[str, Any],
    cut_dir: Path,
    out: Path | None = None,
    *,
    req: request.Request | None = None,
    work_root: Path | None = None,
    cache_dir: Path | None = None,
    draft_only: bool = False,
    seen_faces: dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Весь `assemble`. `cut_dir` — папка `harness cut`; `out` — путь `reel.mp4` (по умолчанию в ней).

    В «динамике» вставки берутся из `inserts.yaml` в папке заявки; приведённые копии их файлов —
    в `cache_dir` (по умолчанию `<папка нарезки>/inserts-cache`).

    `draft_only` — только раскладка, без рендера и без записи в папку ролика: {"doc": таймлайн,
    "video": базовая картинка, "notes"} (`reel styles`). `seen_faces` — кэш лиц между такими
    вызовами: кадры у стилей одни и те же."""
    req = req or request.Request()
    if found := request.choice_problems(req):
        raise AssembleError("; ".join(found))
    cut_dir = cut_dir.resolve()  # пути в `timeline.json` — полные
    rough = cut_dir / "rough.mp4"
    words_path = cut_dir / "words.cut.json"
    if not rough.is_file() or not words_path.is_file():
        raise AssembleError(f"в {cut_dir} нет rough.mp4 и words.cut.json: сначала `harness cut`")
    try:
        doc = transcribe.read_words(words_path)
    except (OSError, ValueError, TypeError) as exc:
        raise AssembleError(f"words.cut.json не прочитался: {exc}") from exc
    tolerances = config.load_tolerances()
    cfg = config.load_cut()
    fmt = tolerances["format"]
    fps = int(fmt["fps"])
    zone = tolerances["safe_zone"]
    similarity = float(tolerances["subtitles"]["name_similarity"])
    style = styles.of(req.style)
    if problem := styles.font_problem(style):
        raise AssembleError(problem)
    reel = (out or cut_dir / "reel.mp4").expanduser().resolve()
    if not draft_only:
        reel.parent.mkdir(parents=True, exist_ok=True)

    info = probe.probe(paths, rough)
    total = round(info["duration_s"] * fps)
    spoken = clean_words(doc)
    words = caption_words(req, doc, similarity)
    box = BOX_SHARE * (zone["bottom"] - zone["top"]) * FRAME_H
    notes: list[str] = []
    breaks = phrase_breaks(cut_dir)
    groups = layout_groups(words, fps, total, box, notes, zone["bottom"], style, breaks)
    hook_text = req.hook if req.hook is not None else auto_hook(spoken, breaks, fps)
    hook = None
    if hook_text:
        size, hook_text, note = fit_text(hook_text, style.hook_size, box, style)
        if note:
            notes.append(f"титр: {note}")
        window = round(float(tolerances["hook"]["window_s"]) * fps)
        hook = {
            "text": hook_text,
            "endFrame": min(window, total),
            "fontSize": size,
            "topPx": round(hook_top_px(size, zone["top"], style), 1),
        }
    language = req.language or doc.get("language")
    # режим решает `cut` (`full` в words.cut.json); без него (старая папка) — по языку и порогам
    verified = bool(doc["full"]) if "full" in doc else language in cfg["full_languages"]
    clips = timeline.source_clips(cut_dir, total)
    segments = clip_spans(clips, total)
    # вставки: фразы ищутся по словам этой нарезки — после `--set` кадры другие
    max_s = float(tolerances["dynamics"]["max_static_s"])
    planned, lost, insert_notes = [], [], []
    if req.base is not None and (req.base / inserts.FILE_NAME).is_file():
        if req.mode != request.MODE_DYNAMIC:
            insert_notes = [f"{inserts.FILE_NAME} не читается: режим «{req.mode}»"]
        else:
            items = inserts.load(paths, req.base, max_s, style)
            planned, lost, insert_notes = place_inserts(paths, cut_dir, items, tolerances)
            insert_notes += [f"Вставка не поставлена: {x}" for x in lost]
    if req.mode == request.MODE_DYNAMIC and not planned and not lost:
        insert_notes.append("Вставок нет")
    media = [p for p in planned if p.insert.kind in inserts.MEDIA]
    plates = [(p.start, p.end) for p in planned if p.insert.kind == inserts.PLATE]
    # где головы не видно: вставки из файлов и крупные цифры
    spans = [(p.start, p.end) for p in planned if p.insert.kind != inserts.PLATE]

    work = Path(tempfile.mkdtemp(prefix="assemble-", dir=work_root))
    try:
        video, frame_note, crop = fit_frame(paths, rough, req, work)
        music = None
        if req.music is not None:
            if not req.music.is_file():
                raise AssembleError(f"музыка {req.music} не найдена")
            keyframes = duck_keyframes(speech_intervals(spoken), info["duration_s"])
            music = (req.music.resolve(), music_gain(keyframes))
        # шапка стоит у верха зоны, остальной текст и скриншоты считают верхом зоны её низ
        head = cards.header_layout(req.title, zone["top"] * FRAME_H, style)[0] if style.header else None

        def zone_of(header: dict[str, Any] | None) -> dict[str, Any]:
            if header is None:
                return zone
            return {**zone, "top": (header["box"][1] + placement.MARGIN_PX) / FRAME_H}
        # 1. лицо на кадрах базовой картинки и место текста
        face = tolerances["face"]
        usual = vision.sample_numbers(
            total,
            max(1, round(fps / float(face["samples_per_second"]))),
            [n for a, b in segments for n in (a, b - 1)] + [n for a, b in spans for n in (a - 1, b)]
            + [n for a, b in plates for n in (*range(a, b, HOOK_SAMPLE_STEP * 2), a - 1, b - 1, b)],
        )
        dense = range(0, hook["endFrame"] if hook else 0, HOOK_SAMPLE_STEP)
        edges: list[int] = []
        if req.mode == request.MODE_DYNAMIC:
            points = zoom_points(tolerances, fps, total, segments, spoken, spans, plates)
            edges = zoom.edge_numbers(points, total)
        numbers = sorted({*usual, *dense, *edges})
        faces, status, reason = [], "ok", None
        try:
            # ключ — по чему кадры сняты: приведённая копия лежит каждый раз в новой временной папке
            key = (str(rough), tuple(sorted((crop or {}).get("scaled", {}).items())), tuple(numbers))
            found = None if seen_faces is None else seen_faces.get(key)
            if found is None:
                try:
                    found = vision.video_frames(paths, video, numbers, work)
                except vision.VisionError as exc:
                    found = exc  # отказ тоже запоминается: второй раз попытки не тратятся
                if seen_faces is not None:
                    seen_faces[key] = found
            if isinstance(found, vision.VisionError):
                raise found
            faces = found
        except vision.VisionError as exc:
            status, reason = "failed", str(exc)
        if status == "ok" and not any(f["face"] for f in faces):
            status = "none"
        headroom, forehead = float(face["headroom"]), float(face["forehead"])

        def lay_out(seen: list[dict[str, Any]], header: dict[str, Any] | None) -> tuple[Any, ...]:
            """Титр и субтитры мимо лиц `seen` под шапкой `header`: (титр, заметки о нём, группы,
            места, скрытое). Под вставкой лица не видно: те кадры не в счёт; под плашкой субтитров
            нет, её кадры спрашиваются только для титра."""
            visible = [f for f in seen if not timeline.covered(spans, f["frame"])]
            area = zone_of(header)
            title, fit = dict(hook) if hook else None, []
            if title:
                title["topPx"] = round(hook_top_px(title["fontSize"], area["top"], style), 1)
                window = [f for f in visible if f["frame"] < title["endFrame"]]
                hair = [a for f in window for a in placement.closed_areas(f, headroom)]
                brow = [a for f in window for a in placement.closed_areas(f, forehead)]
                sampled = [
                    a for f in window if f["frame"] in usual for a in placement.closed_areas(f, forehead)
                ]
                if hair and (note := shrink_hook(title, area["top"], hair, brow, sampled, style)):
                    fit.append(f"титр: {note}")
            placed_groups, places, hidden = place_captions(
                groups, title, [f for f in visible if not timeline.covered(plates, f["frame"])],
                segments, area, headroom, forehead, style,
            )  # fmt: skip
            return title, fit, placed_groups, places, hidden

        def short_of_room(
            seen: list[dict[str, Any]],
            header: dict[str, Any] | None,
            laid: tuple[Any, ...],
            bare: tuple[Any, ...],
        ) -> set[tuple[str, Any]]:
            """Что при такой раскладке не поместилось мимо лица: кадры субтитров (на лице или
            скрыты), титр, плашки (по строкам отчёта о них). `bare` — раскладка без шапки: против
            неё считается, что титр стал мельче или заехал на лоб глубже."""
            title, _, _, places, hidden = laid
            visible = [f for f in seen if not timeline.covered(spans, f["frame"])]
            off = [*((p.start, p.end) for p in places if p.covers), *hidden]
            out = {
                ("субтитрам", n)
                for a, b in off for n in range(a, b)
                if not timeline.covered(spans, n) and not timeline.covered(plates, n)
            }  # fmt: skip
            area = zone_of(header)
            if title:
                brow = [
                    a for f in visible if f["frame"] < title["endFrame"]
                    for a in placement.closed_areas(f, forehead)
                ]  # fmt: skip
                hair = [
                    a for f in visible if f["frame"] < title["endFrame"]
                    for a in placement.closed_areas(f, headroom)
                ]  # fmt: skip
                box = _hook_box(title, area["top"], style)
                plain = bare[0]
                if not placement.fits(box, brow):
                    out.add(("титру", 0))
                    # на лбу он и без шапки: шапка не вправе опускать его ещё ниже
                    bare_box = _hook_box(plain, zone["top"], style)
                    if header and not placement.fits(bare_box, brow) and box[1] > bare_box[1]:
                        out.add(("титру (заедет на лоб сильнее)", 0))
                if title["fontSize"] < plain["fontSize"]:
                    out.add(("титру (станет мельче)", 0))
                # на волосах вместо свободного места над ними — тоже потеря
                if not placement.fits(box, hair):
                    out.add(("титру (ляжет на волосы)", 0))
            _, plate_notes = card_layer(
                [p for p in planned if p.insert.kind == inserts.PLATE], faces, title,
                {**tolerances, "safe_zone": area}, fps, style,
            )  # fmt: skip
            out |= {("плашке", x) for x in plate_notes if "закрывает лицо" in x}
            return out

        shots, mode_notes, seen = [], [], faces
        if req.mode == request.MODE_DYNAMIC and status == "failed":
            # лицо не искали: наезд вслепую мог бы вывести его из кадра
            mode_notes = [f"Крупность: наездов нет, потому что Vision не ответил: {reason}"]
        elif req.mode == request.MODE_DYNAMIC:
            # раскладка без наездов говорит, где субтитры: от этого зависит опорная точка (D8а)
            shots, mode_notes = plan_zooms(
                tolerances, fps, total, segments, spoken,
                [f for f in faces if not timeline.covered(spans, f["frame"])], lay_out(faces, head)[3],
                spans, plates,
            )  # fmt: skip
            seen = zoom.zoomed_faces(faces, shots)
        style_notes: list[str] = []
        if head is None:
            laid = lay_out(seen, None)
        else:  # субтитры и титр важнее шапки
            brow = [
                a for f in seen if not timeline.covered(spans, f["frame"])
                for a in placement.closed_areas(f, forehead)
            ]  # fmt: skip
            head, laid, style_notes = choose_header(
                req.title, zone["top"] * FRAME_H, style, brow,
                lambda header: lay_out(seen, header),
                lambda header, found, plain: short_of_room(seen, header, found, plain),
            )  # fmt: skip
        area = zone_of(head)
        hook, fit, placed_groups, places, hidden = laid
        insert_layer, made = inserts.layer(
            paths, media, cache_dir or cut_dir / "inserts-cache", work, fps, max_s,
            area["top"], _captions_top(zone["bottom"], style),
            (hook["endFrame"], _hook_box(hook, area["top"], style)[1]) if hook else None,
            header=head is not None,
        )  # fmt: skip
        insert_notes += made
        notes += fit
        # крупная цифра и титр занимают верх: подпись туда не переносится и не растягивается
        digits = [(p.start, p.end) for p in planned if p.insert.kind == inserts.DIGIT]
        busy = [*digits, *([(0, hook["endFrame"])] if hook else [])]
        shown = over_inserts(groups, placed_groups, spans, plates, insert_layer, style, fps, busy)
        shown = one_line_over_digits(shown, digits, zone["bottom"], style, notes, fps)
        shown = plate_captions(shown, insert_layer, style)
        places, hidden = places_under_inserts(places, hidden, spans, total, plates)
        card_items, card_notes = card_layer(
            planned, faces, hook, {**tolerances, "safe_zone": area}, fps, style
        )
        sound_items: list[dict[str, Any]] = []
        sound_notes: list[str] = []
        if req.sounds_on:
            sound_items, sound_notes = sound_layer(
                paths, planned, card_items, rough, info["has_audio"], fps, total
            )
        insert_notes += card_notes + sound_notes
        # 2. таймлайн
        in_clips = sum(b - a for _, a, b in clips)
        timeline_note = (
            None if in_clips == total else f"в клипах {in_clips} кадров, в rough.mp4 {total}"
        )
        doc_timeline = timeline.build(
            fps=fps, width=FRAME_W, height=FRAME_H, total_frames=total, base=rough, crop=crop,
            clips=clips, groups=shown, hook=hook, music=music, mode=req.mode, zooms=shots,
            inserts=insert_layer, lost=lost, cards=card_items, sounds=sound_items, style=style,
            header=None if head is None else {**head, "startFrame": 0, "endFrame": total},
            face={
                "status": status, "reason": reason, "headroom": headroom, "forehead": forehead,
                "frames": [
                    {"frame": f["frame"], **f["face"], **({"others": f["others"]} if f.get("others") else {})}
                    for f in faces
                    if f["face"]
                ],
            },
            places=[
                {"startFrame": p.start, "endFrame": p.end, "place": p.name, "covers": p.covers}
                for p in places
            ],
        )  # fmt: skip
        text_notes = {
            "style_notes": style_notes,
            "mode_notes": mode_notes,
            "insert_notes": insert_notes,
            "notes": notes,
            "place_notes": place_notes(status, reason, places, hidden, fps) if groups or hook else [],
            "hook_note": hook_note(req.hook, spoken, hook_text, breaks, fps) if hook else None,
        }
        if draft_only:
            video = video_copy(video, work, work_root)
            return {"doc": doc_timeline, "video": video, "notes": layout_notes(text_notes)}
        timeline_path = reel.parent / timeline.FILE_NAME
        timeline.save(doc_timeline, timeline_path)
        # 3. props из таймлайна, 4. рендер и громкость
        passes, leveled = render_timeline(paths, doc_timeline, video, work, reel, tolerances)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    captions = {
        "language": language,
        "source": reel.name,
        "verified": verified,
        "words": [{"w": w["w"], "start": round(w["start"], 3), "end": round(w["end"], 3)} for w in words],
        "segments": [],
        # что реально нарисовано (для `qa`: отличить наш текст от чужого в кадре); схема аддитивна
        "groups": [
            {
                "start": round(g["startFrame"] / fps, 3),
                "end": round(g["endFrame"] / fps, 3),
                "text": " ".join(w["text"] for w in g["words"]),
                "box": _box_share(g, style),
            }
            for g in shown
        ],
        "hook": (
            {
                "text": hook_text, "start": 0.0, "end": round(hook["endFrame"] / fps, 3),
                "box": [round(y / FRAME_H, 4) for y in _hook_box(hook, area["top"], style)],
            }
            if hook
            else None
        ),
        # шапка: тоже наш текст, весь ролик
        **(
            {
                "header": {
                    "text": head["text"], "start": 0.0, "end": round(total / fps, 3),
                    "box": [round(y / FRAME_H, 4) for y in head["box"]],
                }
            }
            if head
            else {}
        ),
        # где головы не видно (`qa`: лицо там не проверяется, чужой текст — на вставке)
        **({"inserts": [{"start": a / fps, "end": b / fps} for a, b in spans]} if spans else {}),
        # плашки и цифры: тоже наш текст, нарисованный в ролике
        **(
            {
                "cards": [
                    {"kind": c["kind"], "start": round(c["startFrame"] / fps, 3),
                     "end": round(c["endFrame"] / fps, 3), "text": c["text"],
                     "box": [round(y / FRAME_H, 4) for y in c["box"]]}
                    for c in card_items
                ]
            }
            if card_items
            else {}
        ),
    }
    captions_path = reel.parent / "captions.json"
    captions_path.write_text(json.dumps(captions, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    final = probe.probe(paths, reel)
    loud = audio.loudness(paths, reel) if final["has_audio"] else {"lufs": None, "true_peak": None}
    res = {
        "reel": str(reel),
        "captions": str(captions_path),
        "timeline": str(timeline_path),
        "timeline_note": timeline_note,
        "width": final["width"],
        "height": final["height"],
        "fps": final["fps"],
        "duration_s": final["duration_s"],
        "rough_duration_s": info["duration_s"],
        "frame_note": frame_note,
        "subtitles_mode": req.subtitles_mode,
        "caption_words": len(words),
        "groups": len(shown),
        **text_notes,
        "hook": hook_text,
        "music": req.music.name if req.music else None,
        "language": language,
        "verified": verified,
        "mode": req.mode,
        "style": style.name,
        "face_status": status,
        "lost": lost,
        "loudness_passes": passes,
        "leveled": leveled,
        "target_lufs": float(tolerances["loudness"]["target_lufs"]),
        "peak_max": float(tolerances["loudness"]["true_peak_max_dbtp"]),
        "loudness": {"lufs": loud["lufs"], "true_peak": loud["true_peak"]},
    }
    report_path = reel.parent / "assemble-report.md"
    report_path.write_text(render_report(res), encoding="utf-8")
    res["report"] = str(report_path)
    return res

