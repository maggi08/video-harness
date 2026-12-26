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

from harness import audio, config, ffskill, measure, probe, qa, request, timeline, transcribe
from harness.text import code_span

PAUSE_BREAK_S = 0.3  # D6: группа рвётся на паузе дольше этого или на знаке конца фразы
MAX_WORDS = 4
HOOK_MAX_WORDS = 7  # D9
FRAME_W = 1080
FRAME_H = 1920
SIDE_PX = 80  # поля текста слева и справа (как в `TalkingHead.tsx`)
TEXT_WIDTH_PX = FRAME_W - 2 * SIDE_PX
LINE_HEIGHT = 1.15
CAPTION_SIZE = 84
HOOK_SIZE = 76
MIN_SIZE = 48  # ниже кегль не сжимается: дальше текст обрезается
SIZE_STEP = 4
BOX_SHARE = 0.4  # доля высоты безопасной зоны под титр и под подпись (вместе 0,8: не сходятся)
# Зазор текста от границы безопасной зоны считается от кегля: qa меряет рамки OCR (`.frames.json`),
# а рамка шире глифов. Откалибровано на IMG_8388 v1: у подписи кегля 84 «отырамыз,» рамка OCR
# выходила на 25 px ниже нижнего края блока <p> (хвосты р/у/д/щ и запятая, тень, поле рамки).
DESCENT_EM = 0.25  # хвосты букв и запятая ниже базовой линии (р у д щ ү ң қ ғ), доля кегля
ACCENT_EM = 0.06  # знаки над заглавными (Й, Ё, казахские Ә Ө Ү Ұ Қ Ғ Ң Һ І) выше строки, доля кегля
OCR_PAD_EM = 0.12  # поле рамки OCR вокруг глифов, доля кегля
SHADOW_PX = 11  # тень текста в `TalkingHead.tsx`: смещение 3 px и размытие 8 px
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


_WIDE = set("WMЖШЩЮЫФmwшщжюыфм@%")


def _char_em(ch: str) -> float:
    """Ширина знака жирного шрифта в em — с запасом, чтобы строка не вылезла из поля."""
    if ch == " ":
        return 0.3
    if ch.isupper():
        return 0.98 if ch in _WIDE else 0.76
    if ch.isalpha():
        return 0.88 if ch in _WIDE else 0.62
    if ch.isdigit():
        return 0.62
    return 0.36


def count_lines(text: str, size: float, width: float = TEXT_WIDTH_PX) -> int:
    """Число строк текста при переносе по словам; слово шире строки рвётся (`overflow-wrap`)."""
    lines, cur = 1, 0.0
    space = _char_em(" ") * size
    for word in text.split():
        w = sum(_char_em(c) for c in word) * size
        if w > width:
            extra = math.ceil(w / width) - 1
            lines += extra + (1 if cur else 0)
            cur = w - extra * width
        elif cur and cur + space + w > width:
            lines += 1
            cur = w
        else:
            cur += (space if cur else 0.0) + w
    return lines


def caption_bottom_px(size: float, zone_bottom: float) -> float:
    """Отступ нижнего края блока подписи от низа кадра, px: рамка OCR с хвостами букв — внутри зоны."""
    gap = (DESCENT_EM + OCR_PAD_EM) * size + SHADOW_PX + GAP_SAFETY_PX
    return FRAME_H * (1 - zone_bottom) + gap


def hook_top_px(size: float, zone_top: float) -> float:
    """Отступ верхнего края блока титра от верха кадра, px: знаки над заглавными — внутри зоны."""
    gap = (ACCENT_EM + OCR_PAD_EM) * size + SHADOW_PX + GAP_SAFETY_PX
    return FRAME_H * zone_top + gap


def fit_text(text: str, base: int, max_height: float) -> tuple[int, str, str | None]:
    """Вписывает текст в высоту `max_height`: перенос по ширине, кегль вниз до `MIN_SIZE`, иначе
    обрезка с «…». Возвращает (кегль, текст, заметка или None)."""

    def fits(t: str, size: int) -> bool:
        return count_lines(t, size) * size * LINE_HEIGHT <= max_height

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


def layout_groups(
    words: list[dict[str, Any]],
    fps: int,
    total_frames: int,
    max_height: float = BOX_SHARE * 0.6 * FRAME_H,
    notes: list[str] | None = None,
    zone_bottom: float = 0.75,
) -> list[dict[str, Any]]:
    """Группы по 1–4 слова: `{"startFrame", "endFrame", "fontSize", "bottomPx", "words": [{"text", "startFrame"}]}`.

    Слово выделяется с кадра `round(start * fps)` (AC-6.2); кадры начала слов строго растут, и
    каждое слово держится хотя бы кадр: если слов больше, чем кадров, начала сжимаются к концу
    группы, а следующая группа начинается не раньше конца предыдущей. Кегль группы — по высоте
    `max_height` (`fit_text`); что не влезло, пишется в `notes`.
    """
    segments: list[list[dict[str, Any]]] = []
    for w in words:
        prev = segments[-1][-1] if segments else None
        if (
            prev is None
            or w["start"] - prev["end"] > PAUSE_BREAK_S
            or measure.ends_sentence(prev["w"])
        ):
            segments.append([])
        segments[-1].append(w)
    chunks: list[tuple[list[dict[str, Any]], bool]] = []  # (слова, за группой пауза или конец)
    for seg in segments:
        parts = one_line_chunks(seg)
        chunks += [(part, g == len(parts) - 1) for g, part in enumerate(parts)]
    groups: list[dict[str, Any]] = []
    prev_end = 0
    for idx, (chunk, last_of_segment) in enumerate(chunks):
        start = max(round(chunk[0]["start"] * fps), prev_end)
        end = round(chunk[-1]["end"] * fps)
        nxt = chunks[idx + 1][0][0] if idx + 1 < len(chunks) else None
        if nxt is not None and not last_of_segment:
            end = round(nxt["start"] * fps)  # внутри фразы подпись не гаснет между группами
        elif nxt is not None and nxt["start"] - chunk[-1]["end"] <= PAUSE_BREAK_S:
            end = round(nxt["start"] * fps)  # фраза кончилась без паузы: сразу следующая
        end = min(max(end, start + len(chunk)), total_frames)
        frames = [max(round(w["start"] * fps), start) for w in chunk]
        for i in range(1, len(frames)):
            frames[i] = max(frames[i], frames[i - 1] + 1)  # строго растут: слово видно хоть кадр
        frames[-1] = min(frames[-1], end - 1)
        for i in range(len(frames) - 2, -1, -1):
            frames[i] = min(frames[i], frames[i + 1] - 1)  # не дальше конца группы
        texts = [w["w"] for w in chunk]
        size, fitted, note = fit_text(" ".join(texts), CAPTION_SIZE, max_height)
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
                "bottomPx": round(caption_bottom_px(size, zone_bottom), 1),
                "words": [{"text": t, "startFrame": f} for t, f in zip(texts, frames, strict=True)],
            }
        )
        prev_end = end
    return groups


def one_line_chunks(seg: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Фраза, поделённая поровну на наименьшее число групп по 1–`MAX_WORDS` слов, каждая из
    которых умещается в одну строку кеглем `CAPTION_SIZE`.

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
        if all(len(p) == 1 or count_lines(" ".join(w["w"] for w in p), CAPTION_SIZE) == 1 for p in parts):
            return parts
    return [[w] for w in seg]


def auto_hook(words: list[dict[str, Any]]) -> str | None:
    """D9: первая фраза — до знака конца фразы или паузы дольше 0,3 с, не длиннее 7 слов."""
    phrase: list[str] = []
    prev = None
    for w in words:
        if prev is not None and w["start"] - prev["end"] > PAUSE_BREAK_S:
            break
        phrase.append(w["w"])
        prev = w
        if measure.ends_sentence(w["w"]) or len(phrase) >= HOOK_MAX_WORDS:
            break
    text = " ".join(phrase).rstrip(" ,;:.")
    return text or None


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
) -> tuple[Path, str | None]:
    """D11: кроп `fit.py --aspect 9:16 --fit crop` только для записи не 9:16. Возвращает (файл, заметка)."""
    info = probe.probe(paths, video)
    if abs(info["width"] * 16 - info["height"] * 9) <= max(info["width"], 16):
        return video, None
    crop_x = 0.5 + req.frame_shift / 200
    dest = work / "fitted.mp4"
    try:
        ffskill.run_script(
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
    return dest, f"кроп 9:16 по центру со сдвигом {req.frame_shift:g}%"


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
    env = audio.ffmpeg_env(paths)
    try:
        proc = subprocess.run(
            cmd,
            cwd=remotion_dir(paths),
            env=env,
            capture_output=True,
            text=True,
            timeout=RENDER_TIMEOUT_S,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssembleError(f"рендер Remotion не отработал: {exc}") from exc
    if proc.returncode != 0 or not dest.is_file():
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        raise AssembleError(f"рендер Remotion: код {proc.returncode}: {' | '.join(tail)[:400]}")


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


def render_report(res: dict[str, Any]) -> str:
    loud = res["loudness"]
    lines = [
        "# Отчёт сборки",
        "",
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
    lines += [f"- Вписывание текста: {n}" for n in res["notes"]]
    if res["timeline_note"]:
        lines.append(f"- Таймлайн: {res['timeline_note']}")
    if not res["verified"]:
        lines.append(
            f"- Язык {res['language'] or 'не определён'}: субтитры поставлены как распознались, не проверено "
            "(только паузы, `captions.json: verified=false`)"
        )
    return "\n".join(lines) + "\n"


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
    public = work / "public"
    public.mkdir()
    transcribe.link_or_copy(video, public / props["videoSrc"])
    if props["music"] is not None:
        transcribe.link_or_copy(Path(doc["layers"]["music"]["file"]), public / props["music"]["src"])
    rendered = work / "render.mp4"
    render(paths, props, public, rendered, work)
    if not probe.probe(paths, rendered)["has_audio"]:
        shutil.copyfile(rendered, reel)
        return 0, []
    source, leveled = level_speech(paths, rendered, work)
    passes, _ = normalize_measured(paths, source, reel, tolerances["loudness"])
    return passes, leveled


def run_assemble(
    paths: dict[str, Any],
    cut_dir: Path,
    out: Path | None = None,
    *,
    req: request.Request | None = None,
    work_root: Path | None = None,
) -> dict[str, Any]:
    """Весь `assemble`. `cut_dir` — папка `harness cut`; `out` — путь `reel.mp4` (по умолчанию в ней)."""
    req = req or request.Request()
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
    reel = (out or cut_dir / "reel.mp4").expanduser().resolve()
    reel.parent.mkdir(parents=True, exist_ok=True)

    info = probe.probe(paths, rough)
    total = round(info["duration_s"] * fps)
    spoken = clean_words(doc)
    words = caption_words(req, doc, similarity)
    box = BOX_SHARE * (zone["bottom"] - zone["top"]) * FRAME_H
    notes: list[str] = []
    groups = layout_groups(words, fps, total, box, notes, zone["bottom"])
    hook_text = req.hook if req.hook is not None else auto_hook(spoken)
    hook = None
    if hook_text:
        size, hook_text, note = fit_text(hook_text, HOOK_SIZE, box)
        if note:
            notes.append(f"титр: {note}")
        window = round(float(tolerances["hook"]["window_s"]) * fps)
        hook = {
            "text": hook_text,
            "endFrame": min(window, total),
            "fontSize": size,
            "topPx": round(hook_top_px(size, zone["top"]), 1),
        }
    language = req.language or doc.get("language")
    # режим решает `cut` (`full` в words.cut.json); без него (старая папка) — по языку и порогам
    verified = bool(doc["full"]) if "full" in doc else language in cfg["full_languages"]

    work = Path(tempfile.mkdtemp(prefix="assemble-", dir=work_root))
    try:
        video, frame_note = fit_frame(paths, rough, req, work)
        music = None
        if req.music is not None:
            if not req.music.is_file():
                raise AssembleError(f"музыка {req.music} не найдена")
            keyframes = duck_keyframes(speech_intervals(spoken), info["duration_s"])
            music = (req.music.resolve(), music_gain(keyframes))
        # 1. таймлайн
        clips = timeline.source_clips(cut_dir, total)
        in_clips = sum(b - a for _, a, b in clips)
        timeline_note = (
            None if in_clips == total else f"в клипах {in_clips} кадров, в rough.mp4 {total}"
        )
        doc_timeline = timeline.build(
            fps=fps, width=FRAME_W, height=FRAME_H, total_frames=total, base=rough,
            clips=clips, groups=groups, hook=hook, music=music,
        )  # fmt: skip
        timeline_path = reel.parent / timeline.FILE_NAME
        timeline.save(doc_timeline, timeline_path)
        # 2. props из таймлайна, 3. рендер и громкость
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
            }
            for g in groups
        ],
        "hook": (
            {"text": hook_text, "start": 0.0, "end": round(hook["endFrame"] / fps, 3)} if hook else None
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
        "groups": len(groups),
        "hook": hook_text,
        "music": req.music.name if req.music else None,
        "language": language,
        "verified": verified,
        "notes": notes,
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

