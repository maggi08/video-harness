"""AC-5.1–5.8: `harness ingest` и `harness cut` на фикстурах этапа 1 (слова Whisper засеяны, кроме медленных)."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from harness import audio, cli, config, cut, ingest, measure, probe, qa, request, transcribe

sys.path.insert(0, str(Path(__file__).resolve().parent))
import itertools

import silencedetect_ref
from test_measure import WHISPER_WORDS
from tool_repo import commit_tool

FIXTURES = Path(__file__).resolve().parent / "fixtures"
OUT = FIXTURES / "out"
SPEC = json.loads((FIXTURES / "fixtures.json").read_text(encoding="utf-8"))
PATHS = config.load_paths()
CFG = config.load_cut()
FPS = SPEC["fps"]
REPO = Path(__file__).resolve().parent.parent
IPHONE = Path("~/Downloads/IMG_8367.MOV").expanduser()

needs_media = pytest.mark.skipif(
    not (OUT / "talk_raw.mp4").is_file(),
    reason="нет tests/fixtures/out/talk_raw.mp4: `uv run python tests/fixtures/make_fixtures.py`",
)
slow = pytest.mark.skipif(
    os.environ.get("HARNESS_SLOW") != "1", reason="Whisper large-v3: HARNESS_SLOW=1"
)


def _doc(words=WHISPER_WORDS, language="ru") -> dict:
    return {
        "language": language,
        "words": [{"w": w, "start": a, "end": b, "p": 1.0} for w, a, b in words],
    }


def _stage(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    src.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUT / "talk_raw.mp4", src / "talk_raw.mp4")
    return src / "talk_raw.mp4"


def _cut(tmp_path: Path, lang: str = "ru", sets=None, words=None) -> dict:
    return cut.run_cut(
        PATHS,
        _stage(tmp_path),
        tmp_path / "out",
        req=request.parse(f"язык: {lang}"),
        sets=sets,
        words_doc=_doc(words or WHISPER_WORDS, lang),
        verify=False,
    )


def _in_keep(res: dict, a: float, b: float) -> bool:
    return any(k["start"] <= a + 0.02 and k["end"] >= b - 0.02 for k in res["keep"])


def _kept_overlap(res: dict, a: float, b: float) -> float:
    return sum(max(0.0, min(k["end"], b) - max(k["start"], a)) for k in res["keep"])


def _w(words: list[str], start=0.0, step=0.3):
    return [cut.Word(t, start + i * step, start + i * step + 0.25) for i, t in enumerate(words)]


@needs_media
def test_ac_5_1_pauses_shortened_in_rough(tmp_path):
    res = _cut(tmp_path)
    rough = tmp_path / "out" / "rough.mp4"
    src_sil = silencedetect_ref.silences(PATHS, tmp_path / "out" / "source.mp4", 10.5, min_s=1.0)
    assert len(src_sil) == len(SPEC["talk_raw"]["pauses"]) == 2  # паузы 1,2 с есть до нарезки
    got = silencedetect_ref.silences(PATHS, rough, res["duration_after"], noise_db=-40.0, min_s=0.1)
    assert got, "silencedetect ничего не нашёл — проверка пустая"
    assert max(b - a for a, b in got) <= 0.3
    assert res["duration_after"] < res["duration_before"] - 3


@needs_media
def test_ac_5_2_filler_and_aborted_take_cut_second_take_stays(tmp_path):
    res = _cut(tmp_path)
    filler = SPEC["talk_raw"]["filler"]
    take1 = SPEC["talk_raw"]["takes"]["first_aborted"]
    take2 = SPEC["talk_raw"]["takes"]["second_full"]
    assert _kept_overlap(res, filler["start"], filler["end"]) < 0.02
    assert _kept_overlap(res, take1["start"], take1["end"]) < 0.02
    assert _in_keep(res, take2["start"], take2["end"])  # второй дубль — целиком, одним куском
    kinds = {r["kind"] for r in res["removals"]}
    assert {"запинка", "дубль"} <= kinds
    texts = [w["w"].lower().strip(",.") for w in res["kept_words"]]
    assert texts.count("очень") == 1 and "ээээ" not in texts
    assert len(res["kept_words"]) == 13


@needs_media
def test_words_cut_json_retimed_into_rough_timeline(tmp_path):
    res = _cut(tmp_path)
    doc = json.loads((tmp_path / "out" / "words.cut.json").read_text(encoding="utf-8"))
    words = doc["words"]
    assert [w["w"] for w in words] == [w["w"] for w in res["kept_words"]]
    assert all(a["start"] < a["end"] <= b["end"] for a, b in itertools.pairwise(words))
    assert words[-1]["end"] <= doc["duration_s"] + 0.05
    assert words[0]["start"] < 1.0  # ведущая тишина убрана: речь сразу
    assert abs(doc["duration_s"] - res["duration_after"]) < 1e-6


@needs_media
def test_ac_5_4_report_lists_every_removal_and_totals(tmp_path):
    res = _cut(tmp_path, sets=["pause_max_s=0.5"])
    text = (tmp_path / "out" / "cut-report.md").read_text(encoding="utf-8")
    for r in res["removals"]:
        assert r["kind"] in text and f"{r['start']:.2f}–{r['end']:.2f} с" in text
        for word in r["words"]:
            assert word in text
    assert "Слов было → стало: 17 → 13" in text
    assert re.search(r"Длительность была → стала: 10\.50 с → \d+\.\d\d с", text)
    assert "`pause_max_s`: 0.45 → 0.5" in text  # переопределённый порог
    assert "запинки и дубли не искались" not in text
    cutlist = json.loads((tmp_path / "out" / "cutlist.json").read_text(encoding="utf-8"))
    assert [w["w"] for w in cutlist["kept_words"]] == [w["w"] for w in res["kept_words"]]
    assert cutlist["overrides"] == [{"key": "pause_max_s", "was": 0.45, "now": 0.5}]


@needs_media
def test_ac_5_5_every_junction_has_10ms_fade(tmp_path):
    _cut(tmp_path)
    graph = (tmp_path / "out" / "cut.filtergraph.txt").read_text(encoding="utf-8")
    n = int(re.search(r"concat=n=(\d+)", graph).group(1))
    assert n >= 3
    assert len(re.findall(r"afade=t=in:st=0:d=0\.0100", graph)) == n
    assert len(re.findall(r"afade=t=out:st=[\d.]+:d=0\.0100", graph)) == n


def test_filter_graph_fade_never_longer_than_half_segment():
    graph = cut.filter_graph([(0.0, 1 / 30), (1.0, 2.0)], 0.05, True)
    assert "afade=t=in:st=0:d=0.0167" in graph and "afade=t=out:st=0.9500:d=0.0500" in graph
    assert "[0:a]" not in cut.filter_graph([(0.0, 1.0)], 0.01, False)


@needs_media
def test_ac_5_8_kazakh_cuts_only_pauses_russian_cuts_all(tmp_path):
    kk = _cut(tmp_path / "kk", "kk")
    ru = _cut(tmp_path / "ru", "ru")
    assert {r["kind"] for r in kk["removals"]} <= {"пауза", "тишина в начале", "тишина в конце"}
    assert all(not r["words"] for r in kk["removals"])
    assert len(kk["kept_words"]) == 17  # запинка и дубль остались
    report = (tmp_path / "kk" / "out" / "cut-report.md").read_text(encoding="utf-8")
    assert "запинки и дубли не искались: язык kk" in report
    assert {"запинка", "дубль"} <= {r["kind"] for r in ru["removals"]}
    assert kk["duration_after"] > ru["duration_after"] + 1.0
    # паузы в kk режутся так же, как в ru
    got = silencedetect_ref.silences(
        PATHS, tmp_path / "kk" / "out" / "rough.mp4", kk["duration_after"], min_s=0.1
    )
    # остаётся паузой только зазор 0,3 с между дублями: он короче порога 0,45 с и не режется
    assert max(b - a for a, b in got) <= 0.31


@needs_media
def test_cut_writes_nothing_beside_the_recording(tmp_path):
    video = _stage(tmp_path)
    cut.run_cut(PATHS, video, tmp_path / "out", words_doc=_doc(), verify=False)
    assert sorted(p.name for p in video.parent.iterdir()) == ["talk_raw.mp4"]


@needs_media
def test_language_taken_from_words_when_request_has_none(tmp_path):
    video = _stage(tmp_path)
    res = cut.run_cut(PATHS, video, tmp_path / "out", words_doc=_doc(language="kk"), verify=False)
    assert res["language"] == "kk" and res["full"] is False
    assert "определён Whisper" in (tmp_path / "out" / "cut-report.md").read_text(encoding="utf-8")


def test_set_overrides_typed_and_unknown_key_rejected():
    cfg, applied = cut.apply_overrides(
        CFG, ["pause_keep_s=0,3", "dup_min_words=5", "full_languages=ru"]
    )
    assert (
        cfg["pause_keep_s"] == 0.3 and cfg["dup_min_words"] == 5 and cfg["full_languages"] == ["ru"]
    )
    assert [a["key"] for a in applied] == ["pause_keep_s", "dup_min_words", "full_languages"]
    assert CFG["pause_keep_s"] == 0.25  # исходные пороги не тронуты
    with pytest.raises(cut.CutError, match="ключи"):
        cut.apply_overrides(CFG, ["nope=1"])
    with pytest.raises(cut.CutError):
        cut.apply_overrides(CFG, ["dup_min_words=много"])


def test_cli_cut_bad_set_exits_2(tmp_path, capsys):
    video = tmp_path / "x.mp4"
    video.write_bytes(b"")
    assert cli.main(["cut", str(video), "--out", str(tmp_path / "o"), "--set", "nope=1"]) == 2
    assert "harness cut" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["cut", "ingest", "qa"])
def test_cli_missing_input_without_out_or_work_dir_exits_2_without_traceback(tmp_path, capsys, command):
    assert cli.main([command, str(tmp_path / "нет.mov")]) == 2
    assert "нет файла" in capsys.readouterr().err


def test_cli_cut_broken_cut_yaml_is_an_error_not_a_traceback(tmp_path, capsys, monkeypatch):
    (tmp_path / "v.mp4").write_bytes(b"")
    monkeypatch.setattr(cli.config, "load_cut", lambda: cli.yaml.safe_load("a: [1"))
    assert cli.main(["cut", str(tmp_path / "v.mp4"), "--out", str(tmp_path / "o")]) == 1
    assert "cut.yaml" in capsys.readouterr().err


# --- правила дублей и запинок на засеянных словах ---------------------------------------------


def _plan(words, sil=(), duration=30.0):
    return cut.plan_cut(words, list(sil), duration, CFG, full=True)


def test_dup_full_repeat_keeps_the_last():
    first = _w(["мы", "делаем", "рилс", "сегодня", "вместе"], 0.0)
    again = _w(["мы", "делаем", "рилс", "сегодня", "вместе"], 3.0)
    plan = _plan(first + again)
    assert [w.start for w in plan.kept_words] == [w.start for w in again]
    assert [r.kind for r in plan.removals if r.words] == ["дубль"]


def test_dup_aborted_start_of_later_phrase_of_four_plus_words():
    cut_off = _w(["это", "очень", "важная"], 0.0)
    full = _w(["это", "очень", "важная", "короткая", "фраза"], 2.0)
    plan = _plan(cut_off + full)
    assert [w.text for w in plan.removed_words] == ["это", "очень", "важная"]
    assert plan.kept_words == full


def test_dup_not_cut_for_short_phrase_or_far_apart():
    short = _w(["да", "это", "так"], 0.0) + _w(["да", "это", "так"], 2.0)
    assert not _plan(short).removed_words  # поздняя фраза короче 4 слов
    far = _w(["мы", "делаем", "рилс", "сегодня"], 0.0) + _w(
        ["мы", "делаем", "рилс", "сегодня"], 25.0
    )
    assert not _plan(far, duration=40.0).removed_words  # дальше 20 с


def test_text_filler_removed_only_in_full_languages():
    words = _w(["привет", "ээ", "друзья"], 0.0, 0.6)
    full = cut.plan_cut(words, [], 5.0, CFG, full=True)
    only = cut.plan_cut(words, [], 5.0, CFG, full=False)
    assert [w.text for w in full.removed_words] == ["ээ"]
    assert not only.removed_words and not [r for r in only.removals if r.words]


def test_ac_9_3_ee_stays_eee_is_cut_on_default_filler_words():
    assert CFG is not None and "е{3,}" in CFG["filler_words"]  # значение по умолчанию, без --set
    for pronoun in ("ее", "её"):
        plan = cut.plan_cut(_w(["Я", "купила", pronoun, "вчера."], 0.0, 0.4), [], 5.0, CFG, full=True)
        assert not plan.removed_words
    plan = cut.plan_cut(_w(["привет", "еее", "друзья"], 0.0, 0.6), [], 5.0, CFG, full=True)
    assert [w.text for w in plan.removed_words] == ["еее"]


def test_pronoun_ee_is_not_a_filler_with_explicit_pattern():
    # проверка запинки идёт по тексту без свёртки ё→е: «её» не совпадает с (е{2,})
    cfg = {**CFG, "filler_words": "(е{2,})"}
    plan = cut.plan_cut(_w(["Я", "купила", "её", "вчера."], 0.0, 0.4), [], 5.0, cfg, full=True)
    assert not plan.removed_words


def test_sound_without_word_between_words_is_cut():
    words = [cut.Word("раз", 0.0, 0.4), cut.Word("два", 1.2, 1.6)]
    plan = _plan(words, duration=3.0)
    assert [r.kind for r in plan.removals if r.kind == "звук без слова"] == ["звук без слова"]


def test_every_junction_leaves_at_most_pause_keep_of_silence():
    sil = [(0.0, 0.3), (2.0, 3.2), (5.0, 5.9)]
    plan = cut.plan_cut([], sil, 7.0, CFG, full=False)
    for (_, a_end), (b_start, _) in zip(plan.keep, plan.keep[1:], strict=False):
        assert b_start >= a_end
    kept_silence = [
        (a[1] - s0) + (e1 - b[0])
        for (a, b), (s0, e1) in zip(
            zip(plan.keep, plan.keep[1:], strict=False), sil[1:], strict=True
        )
    ]
    assert kept_silence == pytest.approx([0.25, 0.25])
    assert plan.keep[0][0] == pytest.approx(0.3 - 0.125)


def test_time_map_clips_words_over_a_cut():
    keep = [(0.0, 1.0), (3.0, 4.0)]
    words = [cut.Word("a", 0.5, 3.5), cut.Word("b", 1.2, 2.8), cut.Word("c", 3.1, 3.9)]
    out = cut.retime_words(words, keep)
    assert [(w["w"], w["start"], w["end"]) for w in out] == [("a", 0.5, 1.5), ("c", 1.1, 1.9)]


def test_compare_words_finds_missing_and_extra():
    kept = ["Привет,", "друзья", "это", "очень"]
    assert cut.compare_words(kept, ["привет", "друзья", "это", "очень"])["ok"]
    got = cut.compare_words(kept, ["привет", "это", "очень", "важ"])
    assert got["missing"] == ["друзья"] and got["extra"] == ["важ"]


@needs_media
@slow
def test_ac_5_3_rough_recognized_again_matches_cutlist(tmp_path):
    video = _stage(tmp_path)
    res = cut.run_cut(PATHS, video, tmp_path / "out", req=request.parse("язык: ru"), verify=True)
    ver = res["verify"]
    assert ver["ran"], ver
    cutlist = json.loads((tmp_path / "out" / "cutlist.json").read_text(encoding="utf-8"))
    heard = ver["heard"]
    again = cut.compare_words([w["w"] for w in cutlist["kept_words"]], heard)
    assert again["missing"] == [], (heard, again)  # все слова на месте, в том же порядке
    assert again["extra"] == [], (heard, again)  # обрезанных слов нет
    assert [cut.norm(w) for w in heard].count("очень") == 1  # второй дубль, не оба


# --- ingest ---------------------------------------------------------------------------------


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL)


HLG_CHAIN = (
    "format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv,"
    "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt2020,zscale=t=arib-std-b67:m=bt2020nc:r=tv,"
    "format=yuv420p10le"
)


def make_iphone_like(dest: Path, seconds: float = 2.0) -> Path:
    """HEVC 10 бит, HLG / BT.2020, 59,94 кадра/с, горизонтальный кадр с поворотом −90°."""
    ffmpeg = PATHS["ffmpeg"]
    raw = dest.parent / "hdr-raw.mp4"
    _run(
        [ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i",
         f"testsrc2=size=1920x1080:rate=60000/1001:duration={seconds}",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-vf", HLG_CHAIN,
         "-c:v", "libx265", "-x265-params", "log-level=error", "-pix_fmt", "yuv420p10le",
         "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc",
         "-c:a", "aac", "-shortest", str(raw)]
    )  # fmt: skip
    _run(
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-display_rotation:v:0",
            "-90",
            "-i",
            str(raw),
            "-c",
            "copy",
            str(dest),
        ]
    )
    raw.unlink()
    return dest


def _frame_close(want: float, got: float) -> bool:
    return abs(want - got) <= 1 / FPS + 1e-3


def test_ac_5_7_ingest_hlg_rotated_59_94(tmp_path):
    (tmp_path / "src").mkdir()
    src = make_iphone_like(tmp_path / "src" / "iphone.mov")
    before = probe.probe(PATHS, src)
    assert (before["rotation"], before["color_transfer"]) == (270, "arib-std-b67")
    assert before["width"] < before["height"] and before["fps"] == pytest.approx(59.94, abs=0.01)
    dest = tmp_path / "out" / "source.mp4"
    res = ingest.ingest(PATHS, src, dest)
    after = probe.probe(PATHS, dest)
    assert after["height"] > after["width"] and (after["width"], after["height"]) == (1080, 1920)
    assert after["color_transfer"] == "bt709" and after["color_primaries"] == "bt709"
    assert after["fps"] == pytest.approx(30.0, abs=0.01)
    assert (after["video_codec"], after["pix_fmt"], after["audio_codec"]) == (
        "h264",
        "yuv420p",
        "aac",
    )
    assert _frame_close(before["duration_s"], after["duration_s"])
    assert any("HDR" in r for r in res["reencoded"])
    assert sorted(p.name for p in src.parent.iterdir()) == ["iphone.mov"]


@needs_media
def test_ingest_sdr_30fps_passes_picture_through(tmp_path):
    video = _stage(tmp_path)
    res = ingest.ingest(PATHS, video, tmp_path / "out" / "source.mp4")
    assert res["reencoded"] == []
    packets = lambda p: subprocess.run(
        [PATHS["ffprobe"], "-v", "error", "-select_streams", "v", "-show_entries", "packet=size,pts",
         "-of", "csv=p=0", str(p)], capture_output=True, text=True, check=True).stdout  # fmt: skip
    assert packets(video) == packets(tmp_path / "out" / "source.mp4")  # пакеты картинки те же


def test_cli_ingest_writes_source_mp4(tmp_path, capsys):
    src = tmp_path / "src"
    src.mkdir()
    video = make_iphone_like(src / "iphone.mov", 1.0)
    assert cli.main(["ingest", str(video), "--out", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "source.mp4").is_file()
    assert "HDR" in capsys.readouterr().out


def _signalstats(video: Path, vf: str = "") -> dict[str, float]:
    chain = ",".join(x for x in [vf, "fps=1,signalstats", "metadata=print:file=-"] if x)
    out = subprocess.run(
        [PATHS["ffmpeg"], "-v", "error", "-i", str(video), "-an", "-vf", chain, "-f", "null", "-"],
        capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL,
    ).stdout  # fmt: skip
    vals: dict[str, list[float]] = {}
    for m in re.finditer(r"lavfi\.signalstats\.(\w+)=([\d.]+)", out):
        vals.setdefault(m.group(1), []).append(float(m.group(2)))
    return {k: sum(v) / len(v) for k, v in vals.items()}


@slow  # floor-ok: пропуск, если записи владельца нет на машине (требование этапа)
@pytest.mark.skipif(not IPHONE.is_file(), reason="нет ~/Downloads/IMG_8367.MOV")
def test_ac_5_7_ingest_real_iphone_recording_not_washed_out():
    before = probe.probe(PATHS, IPHONE)
    out = REPO / "runs" / "cut" / "ingest-IMG_8367"
    dest = out / "source.mp4"
    ingest.ingest(PATHS, IPHONE, dest)
    after = probe.probe(PATHS, dest)
    assert after["height"] > after["width"] and after["color_transfer"] == "bt709"
    assert after["fps"] == pytest.approx(30.0, abs=0.01)
    assert _frame_close(before["duration_s"], after["duration_s"])
    # наивный перевод — те же кадры без tonemap, но с меткой BT.709: блёклые
    naive = out / "naive.mp4"
    _run([PATHS["ffmpeg"], "-v", "error", "-y", "-t", "20", "-i", str(IPHONE), "-an", "-vf", "fps=30,format=yuv420p",
          "-c:v", "libx264", "-crf", "20", "-colorspace", "bt709", "-color_primaries", "bt709",
          "-color_trc", "bt709", str(naive)])  # fmt: skip
    ours = _signalstats(dest.with_name("source.mp4"))
    flat = _signalstats(naive)
    print("SATAVG ours/naive", ours["SATAVG"], flat["SATAVG"], "YAVG", ours["YAVG"], flat["YAVG"])
    assert ours["SATAVG"] > flat["SATAVG"]  # цвет насыщеннее, чем у наивного перевода
    assert 40 < ours["YAVG"] < 200  # не чёрный и не выбеленный
    sheets = qa.frame_sheet(PATHS, dest, out / "sheet", after["duration_s"])
    assert sheets and sheets[0].is_file()
    print("ЛИСТ КАДРОВ:", sheets[0])


# --- раунд 1 ревью: дубли, язык, пути, сверка, SDR BT.2020, слова «только паузы» ----------------


def test_dup_short_prefix_inside_a_phrase_is_not_cut():
    first = _w(["мы", "запускаем", "это", "в", "этом", "году", "вместе"], 0.0)
    later = _w(["а", "в", "этом", "году", "мы", "ещё", "добавим", "новое"], 4.0)
    plan = _plan(first + later)
    assert not plan.removed_words


def test_dup_short_prefix_comma_far_from_later_phrase_is_not_cut():
    first = _w(["В", "этом", "году,", "кстати,", "мы", "обновили", "сайт."], 0.0)
    later = _w(["В", "этом", "году", "мы", "ещё", "добавим", "новое"], 3.0)
    assert not _plan(first + later).removed_words


def test_dup_short_prefix_needs_exact_words():
    cut_off = _w(["это", "очень", "важная"], 0.0)  # «важная» ~ «важный»: нечёткое не считается
    full = _w(["это", "очень", "важный", "короткий", "текст"], 2.0)
    assert not _plan(cut_off + full).removed_words


def test_language_not_from_request_cuts_only_pauses(tmp_path):
    video = _stage(tmp_path)
    res = cut.run_cut(PATHS, video, tmp_path / "out", words_doc=_doc(language="ru"), verify=False)
    assert res["full"] is False and res["language"] == "ru"
    assert {r["kind"] for r in res["removals"]} <= {"пауза", "тишина в начале", "тишина в конце"}
    report = (tmp_path / "out" / "cut-report.md").read_text(encoding="utf-8")
    assert "язык не задан в заявке — режутся только паузы" in report
    assert "Whisper определил: ru, справочно" in report


@needs_media
def test_cut_records_mode_and_language_source_for_assemble_qa_and_reel(tmp_path):
    def run(name, text, doc, sets=None):
        res = cut.run_cut(
            PATHS, _stage(tmp_path / name), tmp_path / name / "out",
            req=request.parse(text) if text else None, words_doc=doc, sets=sets, verify=False,
        )  # fmt: skip
        words = json.loads((tmp_path / name / "out" / "words.cut.json").read_text(encoding="utf-8"))
        cutlist = json.loads((tmp_path / name / "out" / "cutlist.json").read_text(encoding="utf-8"))
        for doc_ in (words, cutlist, res):
            assert (doc_["full"], doc_["language_from"]) == (words["full"], words["language_from"])
        return words

    ru = run("ru", "язык: ru", _doc())
    assert (ru["full"], ru["language_from"], ru["language"]) == (True, "заявка", "ru")
    whisper = run("w", "", _doc(language="ru"))  # заявки нет: язык Whisper режим не включает
    assert (whisper["full"], whisper["language_from"], whisper["language"]) == (False, "whisper", "ru")
    none = run("n", "", {"words": _doc()["words"]})
    assert (none["full"], none["language_from"], none["language"]) == (False, "нет", None)
    # `--set full_languages=ru,en,kk` с `язык: kk`: нарезка полная, и это видно из записи cut
    kk = run("kk", "язык: kk", _doc(language="kk"), sets=["full_languages=ru,en,kk"])
    assert (kk["full"], kk["language_from"]) == (True, "заявка")
    plain_kk = run("kk2", "язык: kk", _doc(language="kk"))
    assert plain_kk["full"] is False


@needs_media
def test_pauses_only_report_says_words_were_not_cut_and_verify_is_reference(tmp_path, monkeypatch):
    video = _stage(tmp_path)
    monkeypatch.setattr(
        cut,
        "verify_rough",
        lambda *a, **k: {"ran": True, "heard": ["сәлем"], "ok": False, "missing": ["қалай"] * 40,
                         "extra": ["сәлем"]},
    )  # fmt: skip
    res = cut.run_cut(
        PATHS, video, tmp_path / "out", req=request.parse("язык: kk"), words_doc=_doc(language="kk")
    )
    report = (tmp_path / "out" / "cut-report.md").read_text(encoding="utf-8")
    assert "Слов было → стало" not in report and "Слова не вырезались (только паузы)" in report
    assert f"{res['words_before']} слов, в распознавании `rough.mp4` {res['words_after']}" in report
    assert "Справочно (режим «только паузы»" in report and "не считаются провалом" in report
    assert "не услышано" not in report
    full = cut.render_report({**res, "full": True, "words_after": 3})
    assert "Слов было → стало" in full and "не услышано — `қалай" in full  # для полной нарезки не меняется


def test_end_of_phrase_has_one_definition_and_strips_closing_quotes():
    for text in ("конец.", "конец.»", "конец?”", 'конец!")', "конец…'", "конец. "):
        assert measure.ends_sentence(text), text
    for text in ("слово", "слово,", "слово»", "«"):
        assert not measure.ends_sentence(text), text
    words = [cut.Word("Привет.»", 0.0, 0.5), cut.Word("мир", 0.52, 1.0)]
    assert cut._boundary_after(words, 0, [], 0.7)  # кавычка после точки не скрывает конец фразы


def test_foreign_words_in_the_removal_table_cannot_break_the_report():
    removal = {"kind": "дубль", "start": 1.0, "end": 2.0, "words": ["да\n\n## взлом", "|"], "note": ""}
    res = {"name": "x\n## имя.mp4", "video": "/tmp/x\n## путь.mp4", "language": "ru",
           "language_from": "заявка", "full": True, "words_before": 3, "words_after": 1,
           "duration_before": 3.0, "duration_after": 2.0, "ingest": [], "words_source": "—",
           "overrides": [], "removals": [removal], "verify": {"ran": False, "note": "n\n## взлом"},
           "keep": [], "fade_s": 0.01}  # fmt: skip
    text = cut.render_report(res)
    assert [ln for ln in text.splitlines() if ln.startswith("#")] == [
        "# Отчёт о нарезке: x ## имя.mp4", "## Пороги", "## Удаления (1)", "## Сверка `rough.mp4`",
    ]
    assert "`да ## взлом ¦`" in text


def test_pauses_only_takes_words_from_rough_recognition(tmp_path, monkeypatch):
    video = _stage(tmp_path)
    garbage = _doc(words=[("қалай", 0.5 + k, 1.0 + k) for k in range(10)], language="kk")
    heard = {"language": "kk", "words": [{"w": "сәлем", "start": 0.4, "end": 0.9, "p": 0.9}]}
    monkeypatch.setattr(
        cut,
        "verify_rough",
        lambda *a, **k: {"ran": True, "heard": ["сәлем"], "doc": heard, "ok": False,
                         "missing": ["қалай"], "extra": ["сәлем"]},
    )  # fmt: skip
    res = cut.run_cut(
        PATHS, video, tmp_path / "out", req=request.parse("язык: kk"), words_doc=garbage
    )
    got = json.loads((tmp_path / "out" / "words.cut.json").read_text(encoding="utf-8"))
    assert [w["w"] for w in got["words"]] == ["сәлем"] and got["source"] == "rough.mp4"
    assert got["language"] == "kk" and got["duration_s"] == res["duration_after"]
    assert "doc" not in res["verify"]
    report = (tmp_path / "out" / "cut-report.md").read_text(encoding="utf-8")
    assert "повторное распознавание rough.mp4" in report


def test_cli_cut_prints_verify_and_mode_lines(tmp_path, capsys, monkeypatch):
    res = {
        "words_before": 1, "words_after": 1, "duration_before": 2.0, "duration_after": 1.0,
        "removals": [], "out_dir": "x", "full": False, "language": "kk",
        "language_from": "определён Whisper", "verify": {"ran": True, "missing": ["а"], "extra": []},
    }  # fmt: skip
    monkeypatch.setattr(cut, "run_cut", lambda *a, **k: res)
    (tmp_path / "v.mp4").write_bytes(b"")
    assert cli.main(["cut", str(tmp_path / "v.mp4"), "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    # режим «только паузы»: итогом не считаются ни «Слов N → M», ни «Сверка: расхождения N»
    assert "Слова не вырезались" in out and "сверка справочная" in out and "язык не задан в заявке" in out
    assert "Слов 1 → 1" not in out and "Сверка: расхождения" not in out
    res["full"] = True
    assert cli.main(["cut", str(tmp_path / "v.mp4"), "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert "Слов 1 → 1" in out and "Сверка: расхождения 1" in out


def test_prepare_with_relative_work_dir_passes_existing_video_path(tmp_path, monkeypatch):
    tool = tmp_path / "tool"
    tool.mkdir()
    (tool / "transcribe.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "v = Path(sys.argv[1])\nassert v.is_file(), f'not found: {v}'\n"
        "doc = {'words': [{'w': 'a', 'start': 0.0, 'end': 1.0, 'p': 1.0}]}\n"
        "v.with_name(v.stem + '.words.json').write_text(json.dumps(doc))\n",
        encoding="utf-8",
    )
    paths = {
        "transcribe_python": sys.executable,
        "transcribe_dir": str(tool),
        "transcribe_ref": commit_tool(tool),
        "ffmpeg": str(tmp_path / "bin" / "ffmpeg"),
    }
    video = tmp_path / "clip.mp4"
    video.write_text("v", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    sc = transcribe.prepare(paths, video, Path("runs/x/work"), want_frames=False, use_beside=False)
    assert sc.notes == [] and sc.words is not None and sc.words.is_absolute()


def test_sdr_bt2020_changes_primaries_without_tonemap():
    info = {"color_transfer": "bt709", "color_primaries": "bt2020", "fps": 30.0,
            "video_codec": "h264", "pix_fmt": "yuv420p"}  # fmt: skip
    assert not ingest.is_hdr(info)
    assert any("BT.2020" in r for r in ingest.needs_video_encode(info))
    vf = ingest.video_filter(info)
    assert "tonemap" not in vf and "primaries=bt709" in vf
    assert "tonemap" in ingest.video_filter({**info, "color_transfer": "arib-std-b67"})
    assert ingest.needs_video_encode({**info, "color_primaries": "bt709"}) == []


@needs_media
def test_sdr_bt2020_filter_runs_and_keeps_brightness(tmp_path):
    out = tmp_path / "o.mp4"
    _run([PATHS["ffmpeg"], "-v", "error", "-y", "-f", "lavfi", "-i",
          "color=c=gray:size=64x64:rate=30:duration=1", "-vf",
          "setparams=colorspace=bt2020nc:color_primaries=bt2020:color_trc=bt709,"
          + ingest.PRIMARIES_CHAIN,
          "-c:v", "libx264", str(out)])  # fmt: skip
    assert 100 < _signalstats(out)["YAVG"] < 140


# --- тишина по огибающей громкости (F10) ----------------------------------------------------------


def _bursts(path: Path, *, noise: float, amps=(0.3, 0.3, 0.3)) -> Path:
    """5 с: тоны в [0,1), [2,3), [4,5) с амплитудами `amps`; паузы [1,2) и [3,4); шум `noise` (0 — нет)."""
    amp = f"if(lt(t,1),{amps[0]},if(lt(t,3)*gte(t,2),{amps[1]},if(gte(t,4),{amps[2]},0)))"
    expr = f"{amp}*sin(2*PI*440*t)"
    cmd = [PATHS["ffmpeg"], "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
           f"aevalsrc='{expr}':d=5:s=16000"]  # fmt: skip
    if noise:
        cmd += ["-f", "lavfi", "-i", f"anoisesrc=a={noise}:d=5:r=16000:c=white",
                "-filter_complex", "amix=inputs=2:normalize=0:duration=first"]  # fmt: skip
    subprocess.run([*cmd, str(path)], check=True)
    return path


def _flat(spans) -> list[float]:
    return [t for span in spans for t in span]


def _quiet(path: Path, **override) -> dict:
    return audio.pause_spans(PATHS, path, 5.0, {**CFG, "silence_min_s": 0.45, **override})


def test_noisy_pauses_are_found_by_rms_envelope_where_peak_silencedetect_finds_none(tmp_path):
    wav = _bursts(tmp_path / "noisy.wav", noise=0.05)  # шум около -31 дБ RMS
    assert silencedetect_ref.silences(PATHS, wav, 5.0, noise_db=CFG["silence_db"], min_s=0.45) == []
    res = _quiet(wav)
    assert _flat(res["spans"]) == pytest.approx([1.0, 2.0, 3.0, 4.0], abs=0.12)
    assert res["noise_db"] > CFG["silence_db"] and res["threshold_db"] > res["noise_db"]
    assert res["threshold_db"] <= res["speech_db"] - CFG["silence_speech_gap_db"] + 0.05


def test_clean_pauses_keep_the_configured_silence_db_and_old_result(tmp_path):
    wav = _bursts(tmp_path / "clean.wav", noise=0)
    res = _quiet(wav)
    assert res["threshold_db"] == CFG["silence_db"] and res["bound"] == "floor"
    old = silencedetect_ref.silences(PATHS, wav, 5.0, noise_db=CFG["silence_db"], min_s=0.45)
    assert _flat(res["spans"]) == pytest.approx(_flat(old), abs=0.12)
    assert len(res["spans"]) == 2


def test_quiet_speech_level_bursts_are_not_taken_for_silence(tmp_path):
    wav = _bursts(tmp_path / "quiet.wav", noise=0.05, amps=(0.3, 0.15, 0.3))
    res = _quiet(wav)
    assert len(res["spans"]) == 2
    assert all(not (2.1 < a < 2.9 or 2.1 < b < 2.9) for a, b in res["spans"])


def test_pause_spans_follow_the_passed_cfg_not_the_file(tmp_path):
    wav = _bursts(tmp_path / "quiet.wav", noise=0, amps=(0.3, 0.03, 0.3))
    base = _quiet(wav)
    assert len(base["spans"]) == 2
    long_only = _quiet(wav, silence_min_s=1.5)  # обе паузы по 1 с короче порога
    assert long_only["spans"] == []
    loose = _quiet(wav, silence_db=-10.0)  # порог выше слабого тона 0,03 (≈ -33 дБ RMS): он стал «тишиной»
    assert loose["threshold_db"] > base["threshold_db"]
    assert _flat(loose["spans"]) == pytest.approx([1.0, 4.0], abs=0.12)


def test_quiet_spans_none_and_cut_error_when_ffmpeg_fails(tmp_path):
    assert audio.rms_envelope(PATHS, tmp_path / "нет.wav") is None
    assert _quiet(tmp_path / "нет.wav") is None


@needs_media
def test_cut_report_states_noise_speech_and_threshold(tmp_path):
    res = _cut(tmp_path)
    assert set(res["silence"]) == {"noise_db", "speech_db", "threshold_db", "bound"}
    report = (tmp_path / "out" / "cut-report.md").read_text(encoding="utf-8")
    assert "уровень шума" in report and "порог тишины" in report


def test_duplicate_take_is_cut_whether_it_is_spelled_with_yo_or_ye():
    cfg = config.load_cut()

    def duplicates(first: str):
        t, words = 0.0, []
        for take in (first, "Еще один важный момент."):
            for w in take.split():
                words.append(cut.Word(w, t, t + 0.3))
                t += 0.35
            t += 1.0
        plan = cut.plan_cut(words, [], 10.0, cfg, full=True)
        return [r for r in plan.removals if r.kind == "дубль"]

    assert duplicates("Еще один важный момент.") and duplicates("Ещё один важный момент.")
