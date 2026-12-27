"""AC-1.1, 1.2, 1.4, 1.6, 1.7: `timeline.json`, props из него и резка по номерам кадров."""

import array
import itertools
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from harness import assemble, audio, config, cut, motion, probe, qa, reel, request, timeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cut import OUT, _doc, needs_media

PATHS = config.load_paths()
TOL = config.load_tolerances()
REPO = Path(__file__).resolve().parent.parent
FPS = 30
# props, снятые с `run_assemble` v0.2.0 на этой же папке нарезки (рендер подменён)
BASELINE = Path(__file__).resolve().parent / "fixtures" / "props_v020"
EXPECTED = json.loads((BASELINE / "props.json").read_text(encoding="utf-8"))
RUNS_CUT = REPO / "runs" / "editing-modes" / "IMG_8388" / "cut"

# `keep` старой нарезки IMG_8388 (4 знака, признака точной резки нет) и настоящие кадры склеек её
# `rough.mp4`: на каждом из них скачок картинки
IMG_8388_KEEP = [
    (0.1333, 1.5), (2.4333, 3.8667), (4.9, 8.5667), (9.4, 10.7667), (11.9333, 13.8667),
    (14.1333, 15.6667), (16.7, 18.2667), (18.8333, 19.5), (20.8, 23.3667), (23.6, 24.1667),
    (25.8, 28.2), (29.2333, 32.2), (32.7333, 36.1), (36.4333, 37.4667), (39.1333, 44.4),
    (45.5, 46.1667),
]  # fmt: skip
IMG_8388_JOINS = [41, 85, 196, 238, 297, 344, 392, 412, 490, 508, 580, 669, 770, 802, 960]
IMG_8388_FRAMES = 981


def _old_cutlist() -> dict:
    return {"keep": [{"start": a, "end": b} for a, b in IMG_8388_KEEP]}


def _ffmpeg(*args: str) -> bytes:
    cmd = [PATHS["ffmpeg"], "-v", "error", "-y", *args]
    return subprocess.run(cmd, capture_output=True, check=True, timeout=600).stdout


def _color_video(path: Path, frames: int) -> None:
    _ffmpeg(
        "-f", "lavfi", "-i", "color=c=gray:s=108x192:r=30", "-frames:v", str(frames),
        "-pix_fmt", "yuv420p", str(path),
    )  # fmt: skip


def _md5s(text: bytes) -> list[str]:
    return [ln.rsplit(",", 1)[1].strip() for ln in text.decode().splitlines() if not ln.startswith("#")]


@pytest.fixture(scope="module")
def numbered(tmp_path_factory):
    """Запись 46,8 с, где каждый кадр не похож на другие: номер кадра находится по его md5."""
    path = tmp_path_factory.mktemp("numbered") / "source.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=s=96x96:r=30:d=46.8", "-f", "lavfi", "-i",
        "sine=f=440:r=48000:d=46.8", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "aac", str(path),
    )  # fmt: skip
    md5 = _md5s(_ffmpeg("-i", str(path), "-map", "0:v", "-f", "framemd5", "-"))
    assert len(set(md5)) == len(md5), "кадры источника должны различаться"
    return path, {m: n for n, m in enumerate(md5)}


def _taken(path: Path, graph: str, work: Path, numbers: dict[str, int]) -> list[int]:
    """Номера кадров источника, прошедших через граф фильтров."""
    script = work / "graph.txt"
    script.write_text(graph, encoding="utf-8")
    out = _ffmpeg("-i", str(path), "-/filter_complex", str(script), "-map", "[v]",
                  "-fps_mode", "passthrough", "-f", "framemd5", "-", "-map", "[a]", "-f", "null", "-")  # fmt: skip
    return [numbers[m] for m in _md5s(out)]


def _ranges(frames: list[tuple[int, int]]) -> list[int]:
    return [n for a, b in frames for n in range(a, b)]


# --- AC-1.1: props из таймлайна ----------------------------------------------------------------


@pytest.mark.parametrize("case", sorted(EXPECTED["cases"]))
def test_ac_1_1_props_equal_v020_field_by_field(case, tmp_path, monkeypatch):
    _color_video(tmp_path / "rough.mp4", EXPECTED["frames"])
    shutil.copyfile(BASELINE / "words.cut.json", tmp_path / "words.cut.json")
    (tmp_path / "tone.wav").write_bytes(b"")
    (tmp_path / "request.md").write_text(EXPECTED["cases"][case]["request"], encoding="utf-8")
    seen: dict = {}

    def render(paths, props, public, dest, work):
        seen.update(props=props, public=sorted(p.name for p in public.iterdir()))
        shutil.copyfile(public / props["videoSrc"], dest)

    monkeypatch.setattr(assemble, "render", render)
    res = assemble.run_assemble(
        PATHS, tmp_path, tmp_path / "out" / "reel.mp4", req=request.load(tmp_path / "request.md")
    )
    want = EXPECTED["cases"][case]["props"]
    assert seen["props"] == want
    # AC-1.2: рендер получает те же входы — props и файлы public-папки
    music = [want["music"]["src"]] if want["music"] else []
    assert seen["public"] == sorted(["video.mp4", *music])
    saved = timeline.load(Path(res["timeline"]))
    assert Path(res["timeline"]) == tmp_path / "out" / "timeline.json"
    assert timeline.props(saved) == want  # и после записи в файл
    assert saved["mode"] == "голова" and saved["fps"] == FPS
    words = [w for g in saved["layers"]["subtitles"] for w in g["words"]]
    assert all(w["start"] == round(w["startFrame"] / FPS, 4) for w in words)  # D2
    assert [saved["layers"][n] for n in timeline.LIST_LAYERS] == [[], [], [], []]
    # без cutlist.json — один клип: rough.mp4 целиком
    assert [(c["inFrame"], c["outFrame"]) for c in saved["clips"]] == [(0, EXPECTED["frames"])]


def test_relative_request_and_frame_mismatch_reach_the_timeline_and_both_reports(
    tmp_path, monkeypatch
):
    total = EXPECTED["frames"]
    _color_video(tmp_path / "rough.mp4", total)
    shutil.copyfile(BASELINE / "words.cut.json", tmp_path / "words.cut.json")
    (tmp_path / "tone.wav").write_bytes(b"")
    (tmp_path / "cutlist.json").write_text(
        json.dumps({"keep_frames": [[0, total - 3]]}), encoding="utf-8"
    )
    (tmp_path / "request.md").write_text("музыка: tone.wav\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    def render(paths, props, public, dest, work):
        shutil.copyfile(public / props["videoSrc"], dest)

    monkeypatch.setattr(assemble, "render", render)
    req = request.load(Path("request.md"))
    res = assemble.run_assemble(PATHS, Path("."), Path("out/reel.mp4"), req=req)
    music = timeline.load(Path(res["timeline"]))["layers"]["music"]["file"]
    assert music == str((tmp_path / "tone.wav").resolve())
    line = f"- Таймлайн: в клипах {total - 3} кадров, в rough.mp4 {total}"
    own = Path(res["report"]).read_text(encoding="utf-8")
    ctx = {
        "req": req, "folder": "ролик", "version": 1, "history": [{"n": 1, "sets": [], "passed": True}],
        "qa": None, "cut": None, "assemble": res, "style_source": "нет", "stopped": "", "verified": True,
    }  # fmt: skip
    for report in (own, reel.render_report(ctx)):
        assert line in report
        assert "Вписывание текста: таймлайн" not in report


# --- AC-1.4: негодный таймлайн -----------------------------------------------------------------


def _timeline() -> dict:
    group = {
        "startFrame": 0, "endFrame": 10, "fontSize": 84, "bottomPx": 500.0,
        "words": [{"text": "раз", "startFrame": 0}],
    }  # fmt: skip
    return timeline.build(
        fps=FPS, width=1080, height=1920, total_frames=30, base=Path("rough.mp4"),
        clips=[("source.mp4", 3, 33)], groups=[group],
        hook={"text": "Титр", "endFrame": 20, "fontSize": 76, "topPx": 300.0},
        music=(Path("m.mp3"), [[0.0, 0.25], [1.0, 0.25]]),
    )  # fmt: skip


@pytest.mark.parametrize(
    ("spoil", "named"),
    [
        (lambda d: d.update(version=2), "version"),
        (lambda d: d.pop("version"), "version"),
        (lambda d: d.pop("fps"), "fps"),
        (lambda d: d.update(durationFrames="30"), "durationFrames"),
        (lambda d: d["clips"][0].pop("inFrame"), r"clips\[0\]\.inFrame"),
        (lambda d: d["layers"].pop("zooms"), r"layers\.zooms"),
        (lambda d: d["layers"].pop("title"), r"layers\.title"),
        (lambda d: d["layers"]["subtitles"][0].pop("bottomPx"), r"subtitles\[0\]\.bottomPx"),
        (lambda d: d["layers"]["music"]["keyframes"][1].pop("gain"), r"keyframes\[1\]\.gain"),
    ],
)
def test_ac_1_4_bad_timeline_names_the_field_and_nothing_is_rendered(
    spoil, named, tmp_path, monkeypatch
):
    monkeypatch.setattr(assemble, "render", lambda *a: pytest.fail("рендер запущен"))
    doc = _timeline()
    timeline.validate(doc)
    spoil(doc)
    with pytest.raises(timeline.TimelineError, match=named):
        assemble.render_timeline(PATHS, doc, tmp_path / "v.mp4", tmp_path, tmp_path / "r.mp4", TOL)
    path = tmp_path / "timeline.json"
    timeline.save(doc, path)
    with pytest.raises(timeline.TimelineError, match=named):
        timeline.load(path)


# --- AC-1.6: старая папка нарезки --------------------------------------------------------------


def _joins(doc: dict) -> list[int]:
    return [c["startFrame"] for c in doc["clips"][1:]]


def _built(cut_dir: Path) -> dict:
    return timeline.build(
        fps=FPS, width=1080, height=1920, total_frames=IMG_8388_FRAMES, base=cut_dir / "rough.mp4",
        clips=timeline.source_clips(cut_dir, IMG_8388_FRAMES), groups=[], hook=None, music=None,
    )  # fmt: skip


def test_ac_1_6_old_cut_folder_places_clips_by_the_four_digit_rule(tmp_path):
    (tmp_path / "cutlist.json").write_text(json.dumps(_old_cutlist()), encoding="utf-8")
    doc = _built(tmp_path)
    assert _joins(doc) == IMG_8388_JOINS
    assert sum(c["outFrame"] - c["inFrame"] for c in doc["clips"]) == IMG_8388_FRAMES


def test_ac_1_6_the_rule_is_what_the_old_filter_graph_really_took(tmp_path, numbered):
    """Граф v0.2.0 (секунды с 4 знаками) на настоящем ffmpeg берёт ровно эти кадры."""
    source, numbers = numbered
    lines, pads = [], ""
    for n, (a, b) in enumerate(IMG_8388_KEEP):
        lines.append(f"[0:v]trim=start={a:.4f}:end={b:.4f},setpts=PTS-STARTPTS[v{n}]")
        lines.append(f"[0:a]atrim=start={a:.4f}:end={b:.4f},asetpts=PTS-STARTPTS[a{n}]")
        pads += f"[v{n}][a{n}]"
    lines.append(f"{pads}concat=n={len(IMG_8388_KEEP)}:v=1:a=1[v][a]")
    taken = _taken(source, ";\n".join(lines), tmp_path, numbers)
    assert taken == _ranges(cut.clip_frames(_old_cutlist()))
    assert len(taken) == IMG_8388_FRAMES


@pytest.mark.skipif(  # floor-ok: runs/ не в git; суть AC-1.6 проверяют два теста выше без неё
    not (RUNS_CUT / "cutlist.json").is_file(),
    reason="нет runs/editing-modes/IMG_8388/cut: копия настоящей нарезки (runs/ не в git)",
)
def test_ac_1_6_joins_are_where_the_real_rough_jumps():
    doc = _built(RUNS_CUT)
    w, h = 90, 160
    raw = _ffmpeg("-i", str(RUNS_CUT / "rough.mp4"), "-vf", f"scale={w}:{h},format=gray", "-f", "rawvideo", "-")
    frames = [raw[i : i + w * h] for i in range(0, len(raw), w * h)]
    assert len(frames) == IMG_8388_FRAMES
    diff = [0.0] + [
        sum(abs(x - y) for x, y in zip(a, b, strict=True)) / (w * h) for a, b in itertools.pairwise(frames)
    ]
    assert _joins(doc) == IMG_8388_JOINS
    for join in _joins(doc):  # скачок именно здесь: в полтора раза сильнее соседних переходов
        assert diff[join] > 1.5 * max(diff[join - 2], diff[join - 1], diff[join + 1], diff[join + 2]), join


# --- точная резка ------------------------------------------------------------------------------


def test_exact_cut_takes_frames_by_number_and_sound_to_the_sample(tmp_path, numbered):
    source, numbers = numbered
    keep = cut.frame_align(IMG_8388_KEEP)
    frames = cut.frame_numbers(keep)
    graph = cut.filter_graph(keep, 0.01, True)
    taken = _taken(source, graph, tmp_path, numbers)
    assert taken == _ranges(frames)
    script = tmp_path / "graph.txt"
    pcm = _ffmpeg("-i", str(source), "-/filter_complex", str(script), "-map", "[a]", "-f", "s16le",
                  "-ac", "1", "-c:a", "pcm_s16le", "-", "-map", "[v]", "-f", "null", "-")  # fmt: skip
    samples = array.array("h", pcm)
    assert len(samples) == len(taken) * int(audio.SAMPLE_RATE) // FPS


@needs_media
def test_ac_1_7_full_cut_retimes_words_by_the_same_frames_as_the_video(tmp_path):
    (tmp_path / "src").mkdir()
    shutil.copyfile(OUT / "talk_raw.mp4", tmp_path / "src" / "talk_raw.mp4")
    res = cut.run_cut(
        PATHS, tmp_path / "src" / "talk_raw.mp4", tmp_path / "cut", req=request.parse("язык: ru"),
        words_doc=_doc(), verify=False,
    )  # fmt: skip
    assert res["full"] is True
    cutlist = json.loads((tmp_path / "cut" / "cutlist.json").read_text(encoding="utf-8"))
    frames = [tuple(k) for k in cutlist["keep_frames"]]
    assert cutlist["fps"] == FPS
    total = sum(b - a for a, b in frames)
    assert round(probe.probe(PATHS, tmp_path / "cut" / "rough.mp4")["video_duration_s"] * FPS) == total
    keep = [(a / FPS, b / FPS) for a, b in frames]
    kept = [cut.Word(w["w"], w["start"], w["end"], 1.0) for w in cutlist["kept_words"]]
    words = json.loads((tmp_path / "cut" / "words.cut.json").read_text(encoding="utf-8"))["words"]
    assert words == cut.retime_words(kept, keep)
    assert [w["w"] for w in words] == [k.text for k in kept]
    assert words[-1]["end"] <= total / FPS


# --- дорожки разной длины и со смещённым стартом -----------------------------------------------


@pytest.mark.parametrize(
    ("video_delay", "audio_delay", "audio_s"),
    [(0.5, 0.0, 4), (0.5, 0.0, 6), (0.0, 0.0, 6), (0.0, 0.5, 4)],
    ids=["picture_late", "picture_late_sound_long", "sound_long", "sound_late"],
)
def test_cut_keeps_the_picture_to_its_last_frame_and_no_further(
    video_delay, audio_delay, audio_s, tmp_path
):
    video, sound, raw = tmp_path / "v.mp4", tmp_path / "a.m4a", tmp_path / "raw.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=96x96:r=30:d=4", "-c:v", "libx264", "-preset", "ultrafast",
            "-pix_fmt", "yuv420p", str(video))  # fmt: skip
    _ffmpeg("-f", "lavfi", "-i", f"sine=f=440:r=48000:d={audio_s}", "-af",
            "volume=0:enable='between(t,1.5,2.5)'", "-c:a", "aac", str(sound))  # fmt: skip
    _ffmpeg("-itsoffset", str(video_delay), "-i", str(video), "-itsoffset", str(audio_delay),
            "-i", str(sound), "-map", "0:v", "-map", "1:a", "-c", "copy", str(raw))  # fmt: skip
    md5 = _md5s(_ffmpeg("-i", str(video), "-map", "0:v", "-f", "framemd5", "-"))
    numbers = {m: n for n, m in enumerate(md5)}
    assert len(numbers) == 120

    out = tmp_path / "cut"
    cut.run_cut(
        PATHS, raw, out, req=request.parse("язык: kk"), words_doc={"language": "kk", "words": []},
        verify=False,
    )  # fmt: skip
    cutlist = json.loads((out / "cutlist.json").read_text(encoding="utf-8"))
    frames = [(a, b) for a, b in cutlist["keep_frames"]]
    graph = (out / "cut.filtergraph.txt").read_text(encoding="utf-8")
    taken = _taken(out / "source.mp4", graph, tmp_path, numbers)
    # пока картинка не началась, сетка повторяет первый кадр
    lead = round(video_delay * FPS)
    assert taken == [max(n - lead, 0) for n in _ranges(frames)]
    assert taken[-1] == 119 and frames[-1][1] == lead + 120
    rough = _md5s(_ffmpeg("-i", str(out / "rough.mp4"), "-map", "0:v", "-f", "framemd5", "-"))
    assert len(rough) == len(taken)


# --- чужой `timeline.json`: в фильтры ffmpeg идут только проверенные числа --------------------------


CROP = {"x": 0, "y": 0, "width": 2, "height": 2, "source_width": 108, "source_height": 192}


def _no_ffmpeg(monkeypatch) -> None:
    monkeypatch.setattr(audio, "run_ffmpeg", lambda *a: pytest.fail("ffmpeg запущен"))


def _injected(marker: Path) -> str:
    return f"2:2:0:0,metadata=mode=print:file={marker}"


@pytest.mark.parametrize(
    ("spoil", "named"),
    [
        (lambda d, m: d["base"]["crop"].update(width=_injected(m)), r"base\.crop\.width"),
        (lambda d, m: d["base"]["crop"].update(y=_injected(m)), r"base\.crop\.y"),
        (lambda d, m: d["base"]["crop"].update(height=2.5), r"base\.crop\.height"),
        (lambda d, m: d["base"]["crop"].update(x=True), r"base\.crop\.x"),
        (lambda d, m: d["base"]["crop"].pop("x"), r"base\.crop\.x"),
        (lambda d, m: d["base"].update(crop=_injected(m)), r"base\.crop"),
        (lambda d, m: d["base"]["crop"].update(x=-1), r"base\.crop"),
        (lambda d, m: d["base"]["crop"].update(width=0), r"base\.crop"),
        (lambda d, m: d["base"]["crop"].update(x=108), r"base\.crop"),
        (lambda d, m: d["base"]["crop"].update(height=193), r"base\.crop"),
        (lambda d, m: d.update(width=10**9), "width"),
        (lambda d, m: d.update(fps=0), "fps"),
        (lambda d, m: d["clips"][0].update(startFrame=-5), r"clips\[0\]\.startFrame"),
        (lambda d, m: d["layers"]["title"].update(endFrame=10**30), r"title\.endFrame"),
        (lambda d, m: d["layers"]["subtitles"][0].update(bottomPx=float("inf")), "bottomPx"),
    ],
)
def test_a_forged_timeline_is_refused_before_ffmpeg(spoil, named, tmp_path, monkeypatch):
    _no_ffmpeg(monkeypatch)
    marker = tmp_path / "marker.txt"
    doc = _timeline()
    doc["mode"] = request.MODE_DYNAMIC
    doc["base"] = {"file": str(tmp_path / "reel.mp4"), "crop": dict(CROP)}
    timeline.validate(doc)
    spoil(doc, marker)
    timeline.save(doc, tmp_path / timeline.FILE_NAME)
    (tmp_path / "reel.mp4").write_bytes(b"")

    with pytest.raises(timeline.TimelineError, match=named):
        timeline.load(tmp_path / timeline.FILE_NAME)
    (row,) = qa.static_row(
        PATHS, tmp_path / "reel.mp4", {"fps": FPS, "duration_s": 1.0}, tmp_path / "work",
        request.MODE_DYNAMIC, TOL,
    )  # fmt: skip
    assert row["verdict"] != qa.PASS
    assert not marker.exists()


def test_the_frame_reader_takes_only_whole_numbers_from_the_crop(tmp_path, monkeypatch):
    _no_ffmpeg(monkeypatch)
    crop = {**CROP, "width": _injected(tmp_path / "marker.txt")}
    with pytest.raises(motion.MotionError, match="не целые"):
        motion.gray_frames(PATHS, tmp_path / "v.mp4", [0], motion.GRID, tmp_path, crop)
    assert not (tmp_path / "marker.txt").exists()


def test_a_relative_base_is_not_handed_to_ffmpeg(tmp_path, monkeypatch):
    _no_ffmpeg(monkeypatch)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "concat:a").write_bytes(b"")
    doc = _timeline()
    doc["base"] = {"file": "concat:a"}
    with pytest.raises(motion.MotionError, match="нет базовой картинки"):
        motion.confirm(PATHS, tmp_path / "v.mp4", doc, tmp_path, TOL["dynamics"])
