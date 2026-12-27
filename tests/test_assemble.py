"""AC-6.1–6.6: `harness assemble` на фикстуре: раскладка субтитров, музыка, рендер Remotion, громкость."""

import itertools
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from harness import (
    assemble,
    audio,
    cli,
    config,
    cut,
    placement,
    probe,
    qa,
    request,
    styles,
    transcribe,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cut import OUT, _doc, needs_media
from test_measure import WHISPER_WORDS

PATHS = config.load_paths()
TOL = config.load_tolerances()
FPS = 30
KK_LETTERS = "ӘҚҮҰҒҢӨІҺ"
KK_TEXT = "Қазақстан Үшін Ұлы Ғұмыр Өнер Һәм Ңқ Інжу"
LONG_HOOK = (
    "Три ошибки которые совершают почти все новички при монтаже первого ролика "
    "и из-за которых зритель уходит на третьей секунде"
)


def _w(spec: list[tuple[str, float, float]]) -> list[dict]:
    return [{"w": w, "start": a, "end": b} for w, a, b in spec]


# --- раскладка и режимы (без рендера) ---------------------------------------------------------


def test_ac_6_2_every_word_highlighted_within_a_frame_of_its_start():
    words = _w([(w, a, b) for w, a, b in WHISPER_WORDS if w != "Ээээ,"])
    groups = assemble.layout_groups(words, FPS, 400)
    shown = [w for g in groups for w in g["words"]]
    assert [w["text"] for w in shown] == [w["w"] for w in words]
    for shown_word, word in zip(shown, words, strict=True):
        assert abs(shown_word["startFrame"] - word["start"] * FPS) <= 1
    for g in groups:
        assert 1 <= len(g["words"]) <= 4
        assert g["startFrame"] < g["endFrame"] <= 400


def _strictly_growing(groups: list[dict]) -> None:
    for g in groups:
        frames = [w["startFrame"] for w in g["words"]]
        assert all(a < b for a, b in itertools.pairwise(frames)), frames
        assert g["startFrame"] <= frames[0] and frames[-1] < g["endFrame"]


def test_ac_6_2_words_shorter_than_a_frame_are_still_highlighted():
    words = _w([("и", 1.00, 1.02), ("я", 1.02, 1.04), ("тут", 1.04, 1.5)])
    groups = assemble.layout_groups(words, FPS, 100)
    _strictly_growing(groups)
    assert [w["startFrame"] for w in groups[0]["words"]] == [30, 31, 32]


def test_ac_6_2_text_longer_than_speech_gives_every_word_a_frame(tmp_path):
    (tmp_path / "t.txt").write_text(" ".join(f"слово{i}" for i in range(60)), encoding="utf-8")
    req = request.parse("субтитры: t.txt\n", tmp_path)
    spoken = _w([("раз", 0.0, 0.4), ("два", 0.5, 0.9)])
    words = assemble.caption_words(req, {"words": spoken}, 0.65)
    groups = assemble.layout_groups(words, FPS, 400)
    _strictly_growing(groups)
    shown = [w for g in groups for w in g["words"]]
    assert len(shown) == 60
    assert all(a["endFrame"] <= b["startFrame"] for a, b in itertools.pairwise(groups))
    hit = {w["startFrame"] for w in shown}
    assert len(hit) == 60  # у каждого слова свой кадр выделения


def test_groups_break_on_pause_and_sentence_end_and_stay_balanced():
    words = _w(
        [("раз", 0.0, 0.2), ("два", 0.25, 0.4), ("три.", 0.45, 0.6), ("четыре", 0.65, 0.8)]
        + [(f"w{i}", 2.0 + i * 0.2, 2.15 + i * 0.2) for i in range(5)]
    )
    groups = assemble.layout_groups(words, FPS, 300)
    sizes = [len(g["words"]) for g in groups]
    assert sizes == [3, 1, 3, 2]  # конец фразы, пауза 1,2 с, пять слов — 3 + 2, не 4 + 1
    assert groups[1]["endFrame"] == round(0.8 * FPS)  # перед паузой подпись гаснет с речью


def test_auto_hook_is_first_phrase_up_to_five_words():
    words = _w([(w, a, b) for w, a, b in WHISPER_WORDS])
    assert assemble.auto_hook(words) == "Привет друзья, сегодня покажу монтаж"
    long = _w([(f"слово{i}", i * 0.2, i * 0.2 + 0.15) for i in range(12)])
    assert len(assemble.auto_hook(long).split()) == 5
    assert assemble.auto_hook([]) is None


def _db(gain: float) -> float:
    return 20 * math.log10(gain)


def test_ac_6_4_music_is_15_db_lower_in_speech_with_015_ramps():
    speech = [(1.0, 2.0), (3.0, 4.0)]
    keys = assemble.duck_keyframes(speech, 5.0)
    base = assemble.MUSIC_BASE_DB
    for a, b in speech:
        for t in (a, (a + b) / 2, b):
            assert _db(assemble.gain_at(keys, t)) == pytest.approx(base - 15)
        assert _db(assemble.gain_at(keys, a - 0.15)) == pytest.approx(base)
        assert _db(assemble.gain_at(keys, b + 0.15)) == pytest.approx(base)
        # середина перехода: линейно по амплитуде (так считает `interpolate` в Remotion)
        high, low = 10 ** (base / 20), 10 ** ((base - 15) / 20)
        assert assemble.gain_at(keys, a - 0.075) == pytest.approx((high + low) / 2)
    for t in (0.0, 0.5, 2.5, 4.5, 5.0):
        assert _db(assemble.gain_at(keys, t)) == pytest.approx(base)
    assert all(a[0] < b[0] for a, b in itertools.pairwise(keys))
    early = assemble.duck_keyframes([(0.0, 1.0)], 5.0)  # речь с первой секунды: времена не повторяются
    assert all(a[0] < b[0] for a, b in itertools.pairwise(early))
    assert _db(assemble.gain_at(early, 0.0)) == pytest.approx(base - 15)
    assert assemble.music_gain(keys)[0][1] == pytest.approx(10 ** (base / 20), abs=1e-5)


def test_speech_intervals_merge_short_gaps_only():
    words = _w([("а", 0.0, 0.5), ("б", 0.7, 1.0), ("в", 2.0, 2.5)])
    assert assemble.speech_intervals(words) == [(0.0, 1.0), (2.0, 2.5)]


SPOKEN = _w([("раз", 0.0, 0.4), ("два", 0.5, 0.9), ("три", 1.0, 1.4)])


def _mode(tmp_path: Path, text: str, names: str = "") -> list[dict]:
    path = tmp_path / "request.md"
    path.write_text(text + names, encoding="utf-8")
    req = request.load(path)
    return assemble.caption_words(req, {"words": SPOKEN}, TOL["subtitles"]["name_similarity"])


def test_ac_6_6_without_subtitles_the_track_is_empty(tmp_path):
    assert _mode(tmp_path, "субтитры: без\n") == []


def test_ac_6_6_own_srt_matches_the_srt(tmp_path):
    (tmp_path / "my.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nПервый кусок\n\n2\n00:00:01,500 --> 00:00:02,000\nвторой\n",
        encoding="utf-8",
    )
    words = _mode(tmp_path, "субтитры: my.srt\n")
    assert [w["w"] for w in words] == ["Первый", "кусок", "второй"]
    assert [(w["start"], w["end"]) for w in words] == [(0.0, 0.5), (0.5, 1.0), (1.5, 2.0)]


def test_ac_6_6_text_is_split_by_words_over_the_speech(tmp_path):
    (tmp_path / "t.txt").write_text("Один\nдва  три", encoding="utf-8")
    same = _mode(tmp_path, "субтитры: t.txt\n")
    assert [w["w"] for w in same] == ["Один", "два", "три"]
    assert [(w["start"], w["end"]) for w in same] == [(w["start"], w["end"]) for w in SPOKEN]
    (tmp_path / "t.txt").write_text("а б в г", encoding="utf-8")
    more = _mode(tmp_path, "субтитры: t.txt\n")
    assert [w["w"] for w in more] == ["а", "б", "в", "г"]
    assert more[0]["start"] == 0.0 and more[-1]["end"] == 1.4
    assert all(a["end"] <= b["start"] + 1e-9 for a, b in itertools.pairwise(more))


def test_text_mode_without_speech_words_is_an_error(tmp_path):
    (tmp_path / "t.txt").write_text("слова", encoding="utf-8")
    req = request.parse("субтитры: t.txt\n", tmp_path)
    with pytest.raises(assemble.AssembleError):
        assemble.caption_words(req, {"words": []}, 0.65)


def test_names_from_request_are_written_as_in_request_and_qa_agrees(tmp_path):
    words = _w([("сегодня", 0.0, 0.3), ("claud", 0.3, 0.6), ("code", 0.6, 0.9), ("remotion,", 1.0, 1.4)])
    out = assemble.apply_names(words, ["Claude Code", "Remotion"], TOL["subtitles"]["name_similarity"])
    assert [w["w"] for w in out] == ["сегодня", "Claude", "Code", "Remotion,"]
    tokens = qa.tokens_from_words({"words": out})
    assert qa.name_mismatches(["Claude Code", "Remotion"], tokens, 0.65) == []
    assert [w["w"] for w in words][1] == "claud"  # вход не меняется


def test_request_fields_of_stage_6(tmp_path):
    req = request.parse(
        "субтитры: sub.srt\nхук: Три ошибки: первая\nмузыка: m/track.mp3\nсдвиг кадра: -25\n",
        tmp_path,
    )
    assert (req.subtitles, req.subtitles_mode) == (True, "srt")
    assert req.subtitles_file == tmp_path / "sub.srt"
    assert req.hook == "Три ошибки: первая"
    assert req.music == tmp_path / "m" / "track.mp3"
    assert req.frame_shift == -25
    auto = request.parse("хук: авто\nмузыка: без\nсубтитры: без\n")
    assert auto.hook is None and auto.music is None and auto.subtitles is False
    for word in ("сгенерировать", "да", "вкл", "yes", "on", "Да"):
        assert request.parse(f"субтитры: {word}\n").subtitles_mode == "generate"
    for word in ("без", "нет", "no", "off", "Без"):
        with pytest.raises(request.RequestError, match="хук обязателен"):
            request.parse(f"хук: {word}\n")
    with pytest.raises(request.RequestError):
        request.parse("сдвиг кадра: 150\n")
    with pytest.raises(request.RequestError):
        request.parse("субтитры: красивые\n")


def test_assemble_without_cut_dir_files_fails_with_hint(tmp_path):
    with pytest.raises(assemble.AssembleError, match="harness cut"):
        assemble.run_assemble(PATHS, tmp_path)


def test_cli_assemble_reports_error(tmp_path, capsys):
    assert cli.main(["assemble", str(tmp_path)]) == 2  # нет входных файлов — плохой ввод
    assert "harness assemble" in capsys.readouterr().err


def test_fit_text_wraps_shrinks_and_truncates_with_ellipsis():
    box = assemble.BOX_SHARE * (TOL["safe_zone"]["bottom"] - TOL["safe_zone"]["top"]) * 1920
    size, text, note = assemble.fit_text("Привет", styles.CALM.hook_size, box)
    assert (size, text, note) == (styles.CALM.hook_size, "Привет", None)
    size, text, note = assemble.fit_text(LONG_HOOK, styles.CALM.hook_size, box)
    assert assemble.MIN_SIZE <= size < styles.CALM.hook_size and text == LONG_HOOK and note
    assert assemble.count_lines(text, size) * size * styles.CALM.line_height <= box
    size, text, note = assemble.fit_text(LONG_HOOK * 6, styles.CALM.hook_size, box)
    assert size == assemble.MIN_SIZE and text.endswith("…") and "обрезано" in note
    assert assemble.count_lines(text, size) * size * styles.CALM.line_height <= box
    # слово шире строки рвётся, а не выходит за поля
    assert assemble.count_lines("щ" * 80, 48) >= 3


def test_long_caption_group_shrinks_inside_its_box():
    notes: list[str] = []
    # одно слово шире строки: группой остаётся оно одно, кегль уменьшается
    words = _w([("Многословнейшеесловобезпробелов" * 2, 0.0, 0.4)])
    groups = assemble.layout_groups(words, FPS, 200, 300.0, notes)
    assert all(g["fontSize"] >= assemble.MIN_SIZE for g in groups)
    assert notes and all("субтитры" in n for n in notes)
    assert groups[0]["fontSize"] < styles.CALM.caption_size


def test_hook_window_comes_from_tolerances_not_a_constant():
    assert not hasattr(assemble, "HOOK_WINDOW_S")
    assert TOL["hook"]["window_s"] == 3.0


# --- рендер ----------------------------------------------------------------------------------------


def _tone(dest: Path, seconds: float = 12.0) -> Path:
    subprocess.run(
        [PATHS["ffmpeg"], "-v", "error", "-y", "-f", "lavfi", "-i",
         f"sine=frequency=220:sample_rate=48000:duration={seconds}", "-ac", "2", str(dest)],
        check=True,
    )  # fmt: skip
    return dest


@pytest.fixture(scope="module")
def cut_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("assemble")
    src = root / "src"
    src.mkdir()
    shutil.copyfile(OUT / "talk_raw.mp4", src / "talk_raw.mp4")
    out = root / "cut"
    cut.run_cut(
        PATHS, src / "talk_raw.mp4", out, req=request.parse("язык: ru"),
        words_doc=_doc(WHISPER_WORDS, "ru"), verify=False,
    )  # fmt: skip
    return out


@pytest.fixture(scope="module")
def reel(cut_dir, tmp_path_factory):
    folder = tmp_path_factory.mktemp("request")
    _tone(folder / "tone.wav")
    (folder / "request.md").write_text(
        "язык: ru\nимена и термины: Монтаж\nмузыка: tone.wav\nхук: авто\n", encoding="utf-8"
    )
    out = cut_dir / "reel.mp4"
    res = assemble.run_assemble(
        PATHS, cut_dir, out, req=request.load(folder / "request.md"), work_root=folder
    )
    return {"res": res, "reel": out, "cut_dir": cut_dir}


@needs_media
def test_ac_6_1_format_codecs_and_duration(reel):
    info = probe.probe(PATHS, reel["reel"])
    rough = probe.probe(PATHS, reel["cut_dir"] / "rough.mp4")
    assert (info["width"], info["height"]) == (1080, 1920)
    assert info["fps"] == pytest.approx(30, abs=0.01)
    assert (info["video_codec"], info["audio_codec"]) == ("h264", "aac")
    assert abs(info["duration_s"] - rough["duration_s"]) <= 1 / FPS + 1e-3
    streams = json.loads(
        subprocess.run(
            [PATHS["ffprobe"], "-v", "error", "-select_streams", "a", "-show_entries",
             "stream=bit_rate,sample_rate", "-of", "json", str(reel["reel"])],
            capture_output=True, text=True, check=True,
        ).stdout
    )["streams"][0]  # fmt: skip
    assert streams["sample_rate"] == "48000"
    assert 100_000 <= int(streams["bit_rate"]) <= 160_000  # AAC 128 кбит/с (D10)


@needs_media
def test_ac_6_3_captions_and_hook_inside_safe_zone(reel, tmp_path):
    sc = transcribe.prepare(
        PATHS, reel["reel"], tmp_path / "work", want_words=False, want_frames=True, use_beside=False
    )
    frames = transcribe.read_frames(sc.frames)
    row = qa.zone_rows(frames, "", TOL)[0]
    lines = [ln["text"] for f in frames["frames"] for ln in f.get("lines") or []]
    assert lines, "OCR не нашёл ни субтитров, ни титра"
    assert any("Привет" in t for t in lines), "титр-хук не прочитан"
    assert row["verdict"] == qa.PASS, row["details"]


@needs_media
def test_captions_json_tells_qa_what_was_drawn_and_qa_recognizes_it_in_the_frames(reel, tmp_path):
    captions = reel["reel"].parent / "captions.json"
    doc = json.loads(captions.read_text(encoding="utf-8"))
    hook = doc["hook"]
    assert hook["text"] == reel["res"]["hook"] and hook["start"] == 0.0
    assert hook["end"] == pytest.approx(TOL["hook"]["window_s"], abs=0.05)
    assert doc["groups"] and all(g["end"] > g["start"] and g["text"] for g in doc["groups"])
    assert " ".join(g["text"] for g in doc["groups"]).split() == [w["w"] for w in doc["words"]]
    sc = transcribe.prepare(
        PATHS, reel["reel"], tmp_path / "work", want_words=False, want_frames=True, use_beside=False,
        frames_args=qa.FRAMES_ARGS,
    )
    frames = transcribe.read_frames(sc.frames)
    ours, other = qa._split_lines(frames, TOL, qa.read_own_text(captions))
    assert ours and any("Привет" in ln["text"] for ln in ours), "титр и подписи опознаны как наш текст"
    assert not other, other


@needs_media
def test_assemble_takes_verified_from_cut_not_from_the_language_of_whisper(cut_dir, tmp_path):
    # `harness cut` без заявки режет только паузы (full: false), хотя Whisper определил ru
    work = tmp_path / "nocut"
    work.mkdir()
    shutil.copyfile(cut_dir / "rough.mp4", work / "rough.mp4")
    doc = json.loads((cut_dir / "words.cut.json").read_text(encoding="utf-8"))
    assert doc["full"] is True and doc["language_from"] == "заявка"
    doc.update(full=False, language_from="whisper", language="ru")
    (work / "words.cut.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    res = assemble.run_assemble(PATHS, work, work / "reel.mp4", work_root=tmp_path)
    assert res["verified"] is False and res["language"] == "ru"
    captions = json.loads((work / "captions.json").read_text(encoding="utf-8"))
    assert captions["verified"] is False
    report = (work / "assemble-report.md").read_text(encoding="utf-8")
    assert "субтитры не проверены" in report or "не проверено" in report
    assert "Субтитры: сгенерировать" in report and "generate" not in report


@needs_media
def test_ac_6_5_final_loudness(reel):
    loud = audio.loudness(PATHS, reel["reel"])
    assert abs(loud["lufs"] - (-14)) <= 1.0
    assert loud["true_peak"] <= -1.5


@needs_media
def test_captions_json_is_read_by_qa_and_carries_names_and_verified(reel):
    captions = reel["reel"].parent / "captions.json"
    doc = json.loads(captions.read_text(encoding="utf-8"))
    assert doc["verified"] is True and doc["language"] == "ru"
    assert "Монтаж." in [w["w"] for w in doc["words"]]
    tokens = qa.read_tokens(captions)
    assert tokens
    req = request.parse("язык: ru\nимена и термины: Монтаж\n")
    rows = qa.subtitle_rows(req, captions, transcribe.Sidecars(), TOL)
    by_id = {r["id"]: r for r in rows}
    assert by_id["subs"]["verdict"] == qa.PASS
    assert by_id["names"]["verdict"] == qa.PASS
    assert (reel["reel"].parent / "assemble-report.md").is_file()


@needs_media
def test_kazakh_letters_render_without_tofu_and_captions_are_unverified(cut_dir, tmp_path):
    work = tmp_path / "kk"
    work.mkdir()
    shutil.copyfile(cut_dir / "rough.mp4", work / "rough.mp4")
    doc = json.loads((cut_dir / "words.cut.json").read_text(encoding="utf-8"))
    doc["language"], doc["full"] = "kk", False  # так `cut` записал бы нарезку казахской речи
    (work / "words.cut.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    (work / "kk.txt").write_text(KK_TEXT, encoding="utf-8")
    (work / "request.md").write_text(
        f"язык: kk\nсубтитры: kk.txt\nхук: Әріптер {KK_LETTERS}\n", encoding="utf-8"
    )
    res = assemble.run_assemble(
        PATHS, work, work / "reel.mp4", req=request.load(work / "request.md"), work_root=tmp_path
    )
    assert res["verified"] is False
    captions = json.loads((work / "captions.json").read_text(encoding="utf-8"))
    assert captions["verified"] is False
    assert [w["w"] for w in captions["words"]] == KK_TEXT.split()
    sc = transcribe.prepare(
        PATHS, work / "reel.mp4", tmp_path / "w2", want_words=False, want_frames=True,
        use_beside=False, language="kk",
    )  # fmt: skip
    text = " ".join(
        ln["text"] for f in transcribe.read_frames(sc.frames)["frames"] for ln in f.get("lines") or []
    )
    # OCR читает `kk` как ru-RU и сводит Ә Қ Ү Ұ Ғ Ң Ө к русским похожим буквам, поэтому «тофу» ловится
    # только глазами (кадр — отдельной ручной командой, не тестом); тут проверено, что строки с
    # казахским текстом нарисованы и прочитаны целиком, а не обрезаны пустыми квадратами.
    # «Ғұмыр» OCR на подложке читает по-разному от положения подписи (после F9 она на 28 px выше):
    # проверяем слова, которые читаются устойчиво, по обеим строкам группы.
    assert "Ушін" in text and "Онер" in text and "Інжу" in text, f"строки не прочитаны: «{text}»"


# --- кроп 9:16, приглушение музыки и вписывание титра на настоящем рендере -----------------------


def _ff(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [PATHS["ffmpeg"], "-v", "info", "-y", *args], capture_output=True, text=True, check=True
    )


def _mean_db(path: Path, start: float, dur: float) -> float:
    out = _ff("-ss", f"{start}", "-t", f"{dur}", "-i", str(path), "-af", "volumedetect", "-f", "null", "-")
    return float(re.search(r"mean_volume: (-?[\d.]+) dB", out.stderr).group(1))


def test_fit_frame_crops_16_9_to_9_16_and_shift_moves_the_crop(tmp_path):
    src = tmp_path / "wide.mp4"
    _ff(
        "-f", "lavfi", "-i", "color=c=red:s=960x1080:r=30:d=1",
        "-f", "lavfi", "-i", "color=c=blue:s=960x1080:r=30:d=1",
        "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000:duration=1",
        "-filter_complex", "[0:v][1:v]hstack[v]", "-map", "[v]", "-map", "2:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src),
    )  # fmt: skip

    def halves(video: Path) -> tuple[bytes, bytes]:
        def pixel(x: int) -> bytes:
            return subprocess.run(
                [PATHS["ffmpeg"], "-v", "error", "-i", str(video), "-frames:v", "1", "-vf",
                 f"crop=2:2:{x}:900,scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                capture_output=True, check=True,
            ).stdout[:3]  # fmt: skip

        return pixel(100), pixel(980)

    shots = {}
    for shift in (0.0, 60.0):
        work = tmp_path / f"w{int(shift)}"
        work.mkdir()
        fitted, note, _ = assemble.fit_frame(PATHS, src, request.Request(frame_shift=shift), work)
        info = probe.probe(PATHS, fitted)
        assert (info["width"], info["height"]) == (1080, 1920)
        assert info["fps"] == pytest.approx(30, abs=0.01) and info["has_audio"]
        assert note and f"{shift:g}" in note
        shots[shift] = halves(fitted)
    (l0, r0), (l60, r60) = shots[0.0], shots[60.0]
    assert l0[0] > l0[2] and r0[2] > r0[0]  # по центру: слева красное, справа синее
    assert l60[2] > l60[0] and r60[2] > r60[0]  # сдвиг 60: окно ушло в синюю половину


def test_fit_frame_leaves_a_vertical_recording_alone(tmp_path):
    path = tmp_path / "vertical.mp4"
    _ff("-f", "lavfi", "-i", "color=c=black:s=1080x1920:r=30:d=1", "-pix_fmt", "yuv420p", str(path))
    same, note, crop = assemble.fit_frame(PATHS, path, request.Request(), tmp_path)
    assert same == path and note is None and crop is None


def test_ac_6_4_music_level_in_the_render_is_15_db_lower_inside_speech(tmp_path):
    video = tmp_path / "silent.mp4"
    _ff(
        "-f", "lavfi", "-i", "color=c=black:s=1080x1920:r=30:d=3.5",
        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-shortest",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video),
    )  # fmt: skip
    public = tmp_path / "public"
    public.mkdir()
    transcribe.link_or_copy(video, public / "video.mp4")
    _tone(public / "music.wav", 6.0)
    keys = assemble.duck_keyframes([(1.0, 2.0)], 3.5)
    props = {
        "videoSrc": "video.mp4",
        "durationInFrames": 105,
        "groups": [],
        "hook": None,
        "music": {"src": "music.wav", "gain": assemble.music_gain(keys)},
    }
    out = tmp_path / "render.mp4"
    assemble.render(PATHS, props, public, out, tmp_path)
    outside = _mean_db(out, 2.4, 0.5)
    inside = _mean_db(out, 1.2, 0.6)
    assert outside - inside == pytest.approx(15, abs=1.0)
    assert _mean_db(out, 0.3, 0.5) == pytest.approx(outside, abs=1.0)
    # переход 0,15 с: до его начала (0,85 с) база, через 0,05 с после конца (речь с 1,0 с) — −15 дБ
    assert _mean_db(out, 0.7, 0.1) == pytest.approx(outside, abs=1.0)
    assert _mean_db(out, 1.05, 0.1) == pytest.approx(inside, abs=1.0)
    # середина спада (кодек AAC сдвигает звук примерно на 25 мс): по амплитуде −4,6…−9 дБ от базы
    ramp = _mean_db(out, 0.95, 0.05)
    assert outside - 10 < ramp < outside - 2


@needs_media
def test_ac_6_3_long_hook_is_fitted_inside_safe_zone(cut_dir, tmp_path):
    work = tmp_path / "long"
    work.mkdir()
    shutil.copyfile(cut_dir / "rough.mp4", work / "rough.mp4")
    shutil.copyfile(cut_dir / "words.cut.json", work / "words.cut.json")
    (work / "request.md").write_text(f"язык: ru\nхук: {LONG_HOOK}\n", encoding="utf-8")
    res = assemble.run_assemble(
        PATHS, work, work / "reel.mp4", req=request.load(work / "request.md"), work_root=tmp_path
    )
    assert res["notes"] and "титр" in res["notes"][0]
    assert "Вписывание текста" in (work / "assemble-report.md").read_text(encoding="utf-8")
    sc = transcribe.prepare(
        PATHS, work / "reel.mp4", tmp_path / "w", want_words=False, want_frames=True, use_beside=False
    )
    frames = transcribe.read_frames(sc.frames)
    row = qa.zone_rows(frames, "", TOL)[0]
    lines = [ln["text"] for f in frames["frames"] for ln in f.get("lines") or []]
    assert any("ошибки" in t for t in lines), "длинный титр не прочитан"
    assert row["verdict"] == qa.PASS, row["details"]


# --- громкость: цель пика с запасом и повторный проход ------------------------------------------


def _transient_clip(dest: Path) -> Path:
    """Тихая речь-синус с редкими громкими щелчками: пик у loudnorm выше, чем после AAC."""
    _ff(
        "-f", "lavfi", "-i", "color=c=black:s=1080x1920:r=30:d=6",
        "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000:duration=6",
        "-f", "lavfi", "-i", "aevalsrc='if(lt(mod(t,0.7),0.0005),0.98,0)':s=48000:d=6",
        "-filter_complex", "[1:a][2:a]amix=inputs=2:weights=0.3 1:normalize=0[a]",
        "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        str(dest),
    )  # fmt: skip
    return dest


def test_ac_6_5_peaks_after_aac_stay_under_the_limit_on_loud_transients(tmp_path):
    src = _transient_clip(tmp_path / "clicks.mp4")
    passes, _ = assemble.normalize_measured(PATHS, src, tmp_path / "out.mp4", TOL["loudness"])
    final = audio.loudness(PATHS, tmp_path / "out.mp4")
    assert passes in (1, 2)
    assert final["true_peak"] <= TOL["loudness"]["true_peak_max_dbtp"]
    assert abs(final["lufs"] - TOL["loudness"]["target_lufs"]) <= TOL["loudness"]["tolerance_lu"]


def test_normalize_aims_below_the_limit_and_repeats_once_when_still_over(tmp_path, monkeypatch):
    targets = []
    monkeypatch.setattr(
        assemble, "normalize", lambda paths, src, dest, lufs, tp: (targets.append((lufs, tp)), dest.write_bytes(b"x"))
    )
    peaks = iter([-1.1, -1.9])
    monkeypatch.setattr(
        audio, "loudness", lambda paths, path: {"lufs": -14.2, "true_peak": next(peaks)}
    )
    passes, _ = assemble.normalize_measured(PATHS, tmp_path / "a", tmp_path / "b", TOL["loudness"])
    assert passes == 2
    assert targets[0] == (-14.0, -2.0)  # допуск −1,5 минус запас 0,5 дБ, значения из tolerances.yaml
    assert targets[1][1] == pytest.approx(-2.0 - 0.4 - 0.5)


def test_normalize_fails_with_numbers_after_two_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "normalize", lambda paths, src, dest, lufs, tp: dest.write_bytes(b"x"))
    monkeypatch.setattr(audio, "loudness", lambda paths, path: {"lufs": -14.0, "true_peak": -0.8})
    with pytest.raises(assemble.AssembleError, match=r"-0\.8"):
        assemble.normalize_measured(PATHS, tmp_path / "a", tmp_path / "b", TOL["loudness"])


# --- безопасная зона: рамка OCR с хвостами букв остаётся внутри (F9) -----------------------------

OBSERVED_OCR_BELOW_BLOCK_PX = 25  # IMG_8388 v1: рамка «отырамыз,» (кегль 84) ниже блока <p> на 25 px
DESCENDER_TEXT = "руқ, щедрый уд,"


def test_caption_ocr_box_with_descenders_stays_above_the_zone_bottom_with_margin():
    zone_bottom = TOL["safe_zone"]["bottom"]
    words = _w([(w, i * 0.4, i * 0.4 + 0.3) for i, w in enumerate(DESCENDER_TEXT.split())])
    groups = assemble.layout_groups(words, FPS, 200, zone_bottom=zone_bottom)
    assert groups
    for g in groups:
        size = g["fontSize"]
        block_bottom = assemble.FRAME_H - g["bottomPx"]
        ocr_bottom = block_bottom + OBSERVED_OCR_BELOW_BLOCK_PX * size / 84
        assert ocr_bottom <= zone_bottom * assemble.FRAME_H - 10, (size, ocr_bottom)


def test_caption_gap_grows_with_the_font_size_and_beats_the_old_fixed_24px():
    zone_bottom = 0.75
    base = assemble.FRAME_H * (1 - zone_bottom)
    gaps = [assemble.caption_bottom_px(s, zone_bottom) - base for s in (48, 66, 84)]
    assert gaps == sorted(gaps) and gaps[-1] > 24 + OBSERVED_OCR_BELOW_BLOCK_PX


def test_hook_title_top_gap_covers_capital_diacritics_and_ocr_pad():
    zone_top = TOL["safe_zone"]["top"]
    for size in (48, 76):
        top = assemble.hook_top_px(size, zone_top)
        assert top - zone_top * assemble.FRAME_H >= (styles.CALM.accent_em + styles.CALM.ocr_pad_em) * size
    hook_props = assemble.hook_top_px(styles.CALM.hook_size, zone_top)
    assert hook_props > assemble.FRAME_H * zone_top + 24


slow = pytest.mark.skipif(
    os.environ.get("HARNESS_SLOW") != "1", reason="настоящий OCR и рендер: HARNESS_SLOW=1"
)


@slow
@needs_media
def test_long_draft_without_subtitles_has_dense_ocr_frames_and_hook_passes(cut_dir, tmp_path):
    # черновик > 18 с, субтитров нет, есть титр: qa видит титр с первого кадра и кадр в секунду
    work = tmp_path / "long"
    work.mkdir()
    _ff("-stream_loop", "2", "-i", str(cut_dir / "rough.mp4"), "-c", "copy", str(work / "rough.mp4"))
    shutil.copyfile(cut_dir / "words.cut.json", work / "words.cut.json")
    (work / "request.md").write_text("язык: ru\nсубтитры: без\nхук: Привет мир\n", encoding="utf-8")
    res = assemble.run_assemble(
        PATHS, work, work / "reel.mp4", req=request.load(work / "request.md"), work_root=tmp_path
    )
    assert res["duration_s"] > 18
    qa_work = tmp_path / "qa-work"
    identity = transcribe.work_identity(PATHS, work / "reel.mp4")
    transcribe.claim_work_dir(work / "reel.mp4", qa_work, transcribe.Sidecars(), identity=identity)
    (qa_work / "reel.words.json").write_text(  # слова засеяны: Whisper не нужен
        json.dumps(_doc(WHISPER_WORDS, "ru")), encoding="utf-8"
    )
    report = qa.run_qa(PATHS, work / "reel.mp4", work_dir=qa_work)
    rows = {r["id"]: r for r in report["rows"]}
    assert rows["hook"]["verdict"] == qa.PASS, rows["hook"]["details"]


@slow
def test_qa_frames_of_a_thirty_second_draft_are_at_least_one_per_second(tmp_path):
    # яркость кадра плывёт: frames.py не сводит кадры в один как повтор экрана
    video = tmp_path / "moving.mp4"
    _ff("-f", "lavfi", "-i",
        "color=c=gray:s=360x640:r=30:d=30,geq=lum='128+120*sin(2*PI*T/2.5)':cb=128:cr=128",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(video))  # fmt: skip
    sc = transcribe.prepare(
        PATHS, video, tmp_path / "work", want_words=False, use_beside=False,
        frames_args=qa.FRAMES_ARGS,
    )  # fmt: skip
    times = [f["t"] for f in transcribe.read_frames(sc.frames)["frames"]]
    assert len(times) >= 29, times
    assert max(b - a for a, b in itertools.pairwise(times)) <= 1.5


# --- подпись в одну строку: вторая строка поднимается на лицо ---

def test_caption_groups_fit_one_line():
    words = _w([(t, i * 0.4, i * 0.4 + 0.3) for i, t in enumerate(
        ["келмейді", "ештеңе", "көргің", "де", "келмейді", "не", "істерін", "білмей"])])
    groups = assemble.layout_groups(words, FPS, 400)
    for g in groups:
        text = " ".join(w["text"] for w in g["words"])
        assert assemble.count_lines(text, g["fontSize"]) == 1 and len(g["words"]) <= assemble.MAX_WORDS
    assert [w["text"] for g in groups for w in g["words"]] == [w["w"] for w in words]


def test_short_words_still_go_four_to_a_group():
    words = _w([(t, i * 0.3, i * 0.3 + 0.2) for i, t in enumerate(["а", "б", "в", "г", "д", "е", "ж", "з"])])
    assert [len(g["words"]) for g in assemble.layout_groups(words, FPS, 400)] == [4, 4]


# --- выравнивание громкости по окнам приёмки ---

def test_level_gains_lift_only_windows_beyond_two_lu_and_leave_non_speech():
    gains = assemble.level_gains([-14.0, -15.5, -18.4, -25.0, None], -14.2)
    assert gains == [0.0, 0.0, 4.2, 0.0, 0.0]          # 1.3 LU — в допуске, 10.8 LU — не речь


def test_gain_curve_ramps_across_the_window_edge():
    curve = assemble.gain_curve([(0.0, 5.0), (5.0, 10.0), (10.0, 12.7)], [0.0, 0.0, 4.2])
    assert curve == "pow(10,(0+4.2*clip((t-10)/0.3+0.5,0,1))/20)"
    assert assemble.gain_curve([(0.0, 5.0)], [0.0]) == "pow(10,(0)/20)"


def test_level_speech_raises_a_quiet_ending_to_the_rest(tmp_path):
    ff = PATHS["ffmpeg"]
    src = tmp_path / "src.mp4"
    tone = "sine=f=440:d={d}"
    graph = (f"{tone.format(d=10)},volume=0.5[a];{tone.format(d=3)},volume=0.2[b];[a][b]concat=n=2:v=0:a=1[out]")
    subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=13:r=30",
                    "-filter_complex", graph, "-map", "0:v", "-map", "[out]", "-c:v", "libx264",
                    "-c:a", "aac", "-shortest", str(src)], check=True)
    out, notes = assemble.level_speech(PATHS, src, tmp_path)
    assert out != src and len(notes) == 1 and notes[0].startswith("окно 10.00–13.0")
    whole = audio.loudness(PATHS, out)["lufs"]
    tail = audio.loudness(PATHS, out, 10.4, 2.4)["lufs"]
    assert abs(tail - whole) < 2.0


def test_level_speech_leaves_an_even_file_alone(tmp_path):
    ff = PATHS["ffmpeg"]
    src = tmp_path / "even.mp4"
    subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=12:r=30",
                    "-f", "lavfi", "-i", "sine=f=440:d=12", "-c:v", "libx264", "-c:a", "aac",
                    "-shortest", str(src)], check=True)
    assert assemble.level_speech(PATHS, src, tmp_path) == (src, [])


# --- группа не идёт через стык, на котором кончилась фраза -----------------------------------------

# как на записи: Whisper растянул «Спасибо» на вырезанную паузу, зазоров между словами нет
JOINED = _w([("так", 1.0, 1.5), ("вот", 1.5, 2.0), ("Да", 2.0, 2.33), ("и", 2.33, 2.6), ("всё", 2.6, 2.9)])


def _cutlist(*removals: tuple[str, float, float]) -> dict:
    """Два куска записи, стык на 2,2 с ролика; вырезано 2,2–3,4 с записи."""
    return {
        "keep_frames": [[0, 66], [102, 150]],
        "thresholds": {"pause_keep_s": 0.25},
        "removals": [{"kind": k, "start": a, "end": b} for k, a, b in removals],
    }


@pytest.mark.parametrize(
    ("removals", "breaks"),
    [
        ([("пауза", 2.3, 3.3)], [2.2]),
        ([("дубль", 2.2, 3.4)], [2.2]),
        ([("пауза по словам", 2.3, 3.3)], [2.2]),
        ([("запинка", 2.2, 3.4)], []),  # запинка внутри фразы её не рвёт
        ([("звук без слова", 2.3, 3.0)], []),
        ([("пауза", 2.3, 2.33)], []),  # в записи 0,28 с — не дольше PAUSE_BREAK_S
        ([("пауза", 6.0, 7.0)], []),  # вырез не на этом стыке
    ],
)
def test_a_cut_ends_the_phrase_only_on_a_pause_or_a_retake(removals, breaks):
    found = cut.pause_breaks(_cutlist(*removals), assemble.PAUSE_BREAK_S)
    assert [at for at, _ in found] == pytest.approx(breaks)
    assert all(end == pytest.approx(at - 0.125) for at, end in found)


def test_a_group_does_not_run_over_the_cut_and_does_not_show_the_word_early():
    def texts(groups: list[dict]) -> list[str]:
        return [" ".join(w["text"] for w in g["words"]) for g in groups]

    assert any("вот Да" in t for t in texts(assemble.layout_groups(JOINED, FPS, 120)))
    groups = assemble.layout_groups(JOINED, FPS, 120, breaks=[(2.2, 2.075)])
    assert texts(groups) == ["так вот", "Да и всё"]
    assert groups[1]["startFrame"] == groups[1]["words"][0]["startFrame"] == 66
    assert groups[0]["endFrame"] == 66
    _strictly_growing(groups)


def test_a_word_before_the_pause_with_a_stretched_end_stays_before_the_cut():
    words = _w([("так", 1.0, 1.5), ("вот", 1.5, 2.33), ("Да", 2.33, 2.6)])
    groups = assemble.layout_groups(words, FPS, 120, breaks=[(2.2, 2.075)])
    assert [" ".join(w["text"] for w in g["words"]) for g in groups] == ["так вот", "Да"]


def _holes(groups: list[dict]) -> list[tuple[int, int]]:
    """Отрезки без субтитра от 1 кадра до `PAUSE_BREAK_S` между соседними кусками."""
    longest = round(assemble.PAUSE_BREAK_S * FPS)
    return [
        (a["endFrame"], b["startFrame"])
        for a, b in itertools.pairwise(groups)
        if 0 < b["startFrame"] - a["endFrame"] <= longest
    ]


def _shown(words: list[dict], breaks: list, spans: list, plates: list | None = None) -> list[dict]:
    groups = assemble.layout_groups(words, FPS, 200, breaks=breaks)
    placed = [{**g, "place": "над головой", "bottomPx": 1500.0} for g in groups]
    return assemble.over_inserts(groups, placed, spans, plates)


# слово после паузы растянуто назад и сдвинуто на стык: 2,2 с, кадр 66, а вставка — по старому слову
MOVED = _w([("так", 1.0, 1.5), ("вот", 1.5, 2.0), ("Да", 2.0, 2.6), ("всё", 2.6, 3.4)])


@pytest.mark.parametrize("edge", range(58, 67))
def test_a_cut_word_leaves_no_short_hole_at_an_insert_edge(edge):
    for span in ((edge, 120), (10, edge)):
        groups = _shown(MOVED, [(2.2, 2.075)], [span])
        assert _holes(groups) == [], span
        assert all(a["endFrame"] <= b["startFrame"] for a, b in itertools.pairwise(groups)), span


def test_after_an_insert_the_next_group_starts_early_instead_of_a_flash():
    low = assemble.layout_groups(MOVED, FPS, 200)[0]["bottomPx"]
    out = _shown(MOVED, [(2.2, 2.075)], [(20, 61)])
    assert [(g["startFrame"], g["endFrame"], g["bottomPx"]) for g in out[:2]] == [(30, 61, low), (61, out[1]["endFrame"], 1500.0)]
    assert out[1]["words"][0]["startFrame"] == 61


@pytest.mark.parametrize("edge", range(67, 75))
def test_a_dropped_piece_before_a_plate_leaves_no_hole(edge):
    groups = _shown(MOVED, [(2.2, 2.075)], [], [(edge, 150)])
    before = [g for g in groups if g["startFrame"] < edge]
    assert before[-1]["endFrame"] == edge


@pytest.mark.parametrize("moved_to", [2.29, 2.31])
def test_the_previous_group_holds_until_the_moved_word(moved_to):
    words = _w([("так", 1.0, 1.5), ("вот", 1.5, 2.0), ("Да", 2.0, 2.6)])
    groups = assemble.layout_groups(words, FPS, 200, breaks=[(moved_to, moved_to - 0.4)])
    assert groups[1]["startFrame"] == round(moved_to * FPS), "слово сдвинуто на стык"
    assert _holes(groups) == []


def test_the_held_piece_takes_the_plate_only_with_the_screenshot():
    shot = {
        "media": "screenshot", "startFrame": 60, "endFrame": 120, "zoomTo": 1.0,
        "box": {"top": 0.0, "height": 1920.0},
    }  # fmt: skip
    groups = assemble.layout_groups(MOVED, FPS, 200, breaks=[(2.2, 2.075)])
    placed = [{**g, "place": "над головой", "bottomPx": 1500.0} for g in groups]
    out = assemble.over_inserts(groups, placed, [(60, 120)], layer=[shot])
    held = [g for g in out if g["words"] is groups[0]["words"]]
    assert [(g["startFrame"], g["endFrame"]) for g in held] == [(30, 60), (60, 66)]
    assert [g["bottomPx"] for g in held] == [1500.0, 1500.0]


def test_the_phrase_breaks_come_from_the_cutlist_of_the_folder(tmp_path):
    assert assemble.phrase_breaks(tmp_path) == []
    (tmp_path / "cutlist.json").write_text(json.dumps(_cutlist(("пауза", 2.3, 3.3))), encoding="utf-8")
    assert [at for at, _ in assemble.phrase_breaks(tmp_path)] == pytest.approx([2.2])


# --- показы у вставок, плашек и склеек со сменой места (ревью этапа 8, M-1 и m-1) ----------------

TOTAL = 200
BOUNDS = (30, 78, 126, 174)  # три группы встык
OFFSETS = [d for d in range(-9, 10) if d]
PLACES = {"под подбородком": 300.0, "над головой": 1500.0}


def _layouts():
    """(вставки, плашки, склейка или None, места до и после неё, конец титра) у границы 78."""
    pairs = [tuple(PLACES), tuple(PLACES)[::-1]]
    far = (150, 190)
    for d in OFFSETS:
        edge = 78 + d
        for span in ((edge, 110), (40, edge)):
            yield [span], [], None, pairs[0], 0
            yield [], [span], None, pairs[0], 0
            for places in pairs:
                yield [span], [], edge + 40 if edge < 78 else edge - 40, places, 0
        yield [(50, edge), (edge, 110)], [], None, pairs[0], 0
        yield [(50, edge)], [(edge, 110)], None, pairs[0], 0
        yield [], [], None, pairs[0], edge
        for places in pairs:
            yield [], [], edge, places, 0
            yield [far], [], edge, places, 0
            for e in OFFSETS:
                yield [(78 + e, 110)], [], edge, places, 0
                yield [(40, 78 + e)], [], edge, places, 0


def _check(spans, plates, cut_at, places, title, digits=()):
    """`spans` — вставки, среди них крупные цифры `digits`; `title` — конец титра."""
    groups = [
        {"startFrame": a, "endFrame": b, "bottomPx": PLACES["под подбородком"],
         "words": [{"text": f"с{n}", "startFrame": a}]}
        for n, (a, b) in enumerate(itertools.pairwise(BOUNDS))
    ]  # fmt: skip

    def place(n: int) -> str:
        return places[0] if cut_at is None or n < cut_at else places[1]

    placed = []
    for g in groups:
        a, b = max(g["startFrame"], title), g["endFrame"]
        edges = [a, *([cut_at] if cut_at is not None and a < cut_at < b else []), b]
        placed += [
            {**g, "startFrame": x, "endFrame": y, "place": place(x), "bottomPx": PLACES[place(x)]}
            for x, y in itertools.pairwise(edges) if x < y
        ]  # fmt: skip
    busy = [*digits, (0, title)]
    out = assemble.over_inserts(groups, placed, spans, plates, busy=busy)

    def inside(windows: list, n: int) -> bool:
        return any(a <= n < b for a, b in windows)

    shown: dict[int, tuple] = {}
    for p in out:
        for n in range(p["startFrame"], p["endFrame"]):
            assert n not in shown, f"две подписи на кадре {n}"
            shown[n] = (p["words"][0]["text"], p["place"])
    for n, (_, where) in shown.items():
        assert not inside(plates, n), f"подпись под плашкой, кадр {n}"
        # под вставкой лица не видно: там годится любое место, кроме цифры и титра
        if inside(busy, n):
            assert where != "над головой", f"подпись на цифре или титре, кадр {n}"
        assert inside(spans, n) or where == place(n), f"подпись на лице, кадр {n}"
    for g in groups:
        word = g["words"][0]["text"]
        lost = not any(name == word for name, _ in shown.values())
        covered = any(a < g["endFrame"] and b > g["startFrame"] for a, b in plates) or g["startFrame"] < title
        assert not lost or covered, f"пропали слова {word}"

    # два события ближе `MIN_PIECE_FRAMES` оставляют отрезок, где (а) и (б) спорят с открытым лицом
    events = sorted({x for s in [*spans, *plates] for x in s} | ({cut_at} if cut_at else set()))
    crowded = any(0 < b - a < assemble.MIN_PIECE_FRAMES for a, b in itertools.pairwise(events))
    if crowded:
        return
    start = 0
    for n in range(1, TOTAL + 1):
        if shown.get(n) != shown.get(start):
            if start in shown:
                assert n - start >= 5, f"мелькание {start}–{n}"
            elif BOUNDS[0] < start and n < BOUNDS[-1]:
                by_design = inside(plates, start) or inside(plates, n) or start < title
                by_design = by_design or any(a - 9 <= n and start <= b + 9 for a, b in digits)
                assert by_design or n - start > 9, f"дыра {start}–{n}"
            start = n


def test_captions_neither_flash_nor_gap_nor_cover_the_face_near_any_edge():
    failed = []
    for layout in _layouts():
        for digits in ((), tuple(layout[0])) if layout[0] else ((),):
            try:
                _check(*layout, digits)
            except AssertionError as exc:
                failed.append((layout, digits, str(exc).splitlines()[0]))
    assert not failed, f"{len(failed)}: {failed[:8]}"


def _pieces(spans, places, busy, bounds=BOUNDS):
    groups = [
        {"startFrame": a, "endFrame": b, "bottomPx": PLACES["под подбородком"],
         "words": [{"text": f"с{n}", "startFrame": a}]}
        for n, (a, b) in enumerate(itertools.pairwise(bounds))
    ]  # fmt: skip
    title = max((b for a, b in busy if a == 0), default=0)  # над титром `place_captions` не ставит
    placed = [
        {**g, "startFrame": max(g["startFrame"], title), "place": p, "bottomPx": PLACES[p]}
        for g, p in zip(groups, places, strict=True) if g["endFrame"] > title
    ]  # fmt: skip
    out = assemble.over_inserts(groups, placed, spans, busy=busy)
    return [(p["startFrame"], p["endFrame"], p["place"]) for p in out]


@pytest.mark.parametrize("edge", [r for r in range(70, 87) if r != 78])
def test_a_caption_above_the_head_does_not_run_onto_a_digit(edge):
    top = ["над головой"] * 3
    for digit in ((edge, 150), (40, edge)):  # вход в цифру и выход из неё
        for a, b, where in _pieces([digit], top, [digit]):
            over = max(a, digit[0]) < min(b, digit[1])
            assert where == ("под подбородком" if over else "над головой"), (digit, a, b)


@pytest.mark.parametrize("end", [84, 90])
def test_a_caption_above_the_head_does_not_run_onto_the_title_at_the_end_of_an_insert(end):
    top = ["над головой"] * 3
    title = 90
    bounds = (30, 60, end, 174)
    out = _pieces([(20, title)], top, [(0, title)], bounds)
    assert all(where == "под подбородком" for a, _, where in out if a < title), out


def test_a_digit_inside_the_title_does_not_free_the_rest_of_the_title():
    top = ["под подбородком"] * 5
    top[3] = "над головой"
    digit, insert, title = (26, 62), (74, 107), 90
    out = _pieces([digit, insert], top, [digit, (0, title)], (12, 66, 72, 78, 114, 124))
    assert all(where == "под подбородком" for a, _, where in out if a < title), out


@pytest.mark.parametrize("seed", range(1, 13))
def test_no_caption_lands_on_a_digit_or_the_title_in_random_layouts(seed):
    rng = random.Random(seed)
    for trial in range(4000):
        cuts = sorted(rng.sample(range(10, 190, 2), 6))
        bounds = tuple(cuts)
        places = [rng.choice(list(PLACES)) for _ in bounds[1:]]
        edges = sorted(rng.sample(range(200), 4))
        spans = [(edges[0], edges[1]), (edges[2], edges[3])]
        digits = [s for s in spans if rng.random() < 0.6]
        title = rng.choice([0, 90, edges[1]])
        busy = [*digits, (0, title)]
        chosen = {
            n: p for (a, b), p in zip(itertools.pairwise(bounds), places, strict=True) for n in range(a, b)
        }
        seen: set[int] = set()
        for a, b, where in _pieces(spans, places, busy, bounds):
            for n in range(a, b):
                context = (trial, n, bounds, places, spans, digits, title)
                assert n not in seen, context
                seen.add(n)
                under = any(x <= n < y for x, y in spans)
                if any(x <= n < y for x, y in busy) and under:
                    assert where == "под подбородком", context
                elif not under:
                    assert where == chosen[n], context


def test_the_auto_hook_ends_at_a_cut_out_pause():
    words = _w([("сезім", 0.6, 1.0), ("болады", 1.0, 1.4), ("ма", 1.4, 1.6), ("сол", 1.6, 2.0),
                ("кезде", 2.0, 2.4), ("біз", 2.4, 2.8)])  # fmt: skip
    breaks = [(1.6, 1.5)]
    assert assemble.auto_hook(words, breaks, FPS) == "сезім болады ма"
    assert assemble.hook_note(None, words, breaks=breaks, fps=FPS) is None
    assert assemble.hook_note(None, words) is not None, "без стыка фраза длиннее пяти слов"


# --- длинное слово под цифрой ----------------------------------------------------------------------

LONG_WORD = "достопримечательности,"


@pytest.mark.parametrize("name", list(styles.BY_NAME))
def test_a_long_word_under_a_digit_is_shrunk_to_one_line(name):
    style = styles.of(name)
    words = _w([(LONG_WORD, 1.0, 2.0), ("Ж" * 60, 4.0, 5.0)])
    groups = assemble.layout_groups(words, FPS, 300, zone_bottom=0.75, style=style)
    notes: list[str] = []
    long, endless = assemble.one_line_over_digits(groups, [(0, 300)], 0.75, style, notes, FPS)
    captions_top = assemble._captions_top(0.75, style)
    for piece in (long, endless):
        text = " ".join(w["text"] for w in piece["words"])
        size = piece["fontSize"]
        assert assemble.count_lines(text, size, style=style) == 1
        assert placement.block_top(piece["bottomPx"], size, 1, style) >= captions_top
    assert long["words"][0]["text"] == LONG_WORD, "слово уменьшено, а не обрезано"
    assert endless["words"][0]["text"].endswith("…") and len(notes) == 1
    # вне цифры подпись прежняя
    assert assemble.one_line_over_digits(groups, [(200, 300)], 0.75, style, [], FPS) == groups
