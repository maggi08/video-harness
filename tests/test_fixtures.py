"""AC-1.3: повтор make_fixtures.py даёт тот же fixtures.json; значения сходятся с ffprobe/ffmpeg."""

import json
import re
import shutil
import subprocess

import pytest
import silencedetect_ref
from fixtures import make_fixtures

from harness import config


def _has_milena() -> bool:
    if shutil.which("say") is None:
        return False
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=False).stdout
    return any(line.split()[:1] == [make_fixtures.VOICE] for line in out.splitlines())


pytestmark = pytest.mark.skipif(not _has_milena(), reason="нужен macOS `say` с голосом Milena")

FFMPEG = config.load_paths()["ffmpeg"]
FFPROBE = config.load_paths()["ffprobe"]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    base = tmp_path_factory.mktemp("fx")
    first = make_fixtures.build(base / "out1", base / "one.json")
    make_fixtures.build(base / "out2", base / "two.json")
    return base, first


def test_two_runs_give_identical_json(built):
    base, _ = built
    assert (base / "one.json").read_bytes() == (base / "two.json").read_bytes()


def _assert_close(want, got, tol, where="$"):
    """Структура и строки равны, дробные числа (времена) — с допуском tol, целые — точно."""
    if isinstance(want, dict):
        assert isinstance(got, dict) and want.keys() == got.keys(), where
        for key in want:
            _assert_close(want[key], got[key], tol, f"{where}.{key}")
    elif isinstance(want, list):
        assert isinstance(got, list) and len(want) == len(got), where
        for i, (w, g) in enumerate(zip(want, got)):
            _assert_close(w, g, tol, f"{where}[{i}]")
    elif isinstance(want, float):
        assert abs(want - got) <= tol, f"{where}: {want} vs {got}"
    else:
        assert want == got, where


def test_committed_json_matches_fresh_run(built):
    base, _ = built
    committed = json.loads((make_fixtures.HERE / "fixtures.json").read_text(encoding="utf-8"))
    fresh = json.loads((base / "one.json").read_text(encoding="utf-8"))
    _assert_close(committed, fresh, 1 / committed["fps"] + 1e-9)


def _duration(path):
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return float(out)


def _stderr(args):
    cmd = [FFMPEG, "-hide_banner", "-nostats", *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=False).stderr


def test_durations_and_format(built):
    base, data = built
    frame = 1 / data["fps"]
    for key, name in (("talk_raw", "talk_raw.mp4"), ("reel_ref", "reel_ref.mp4")):
        path = base / "out1" / name
        assert abs(_duration(path) - data[key]["duration_s"]) <= frame
        info = subprocess.run(
            [FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,r_frame_rate", "-of", "json", str(path)],
            capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
        stream = json.loads(info)["streams"][0]
        assert (stream["width"], stream["height"], stream["r_frame_rate"]) == (1080, 1920, "30/1")


def test_pauses_match_silencedetect(built):
    base, data = built
    frame = 1 / data["fps"]
    det = data["talk_raw"]["silencedetect"]
    found = silencedetect_ref.silences(
        {"ffmpeg": FFMPEG},
        base / "out1" / "talk_raw.mp4",
        data["talk_raw"]["duration_s"],
        noise_db=det["noise_db"],
        min_s=det["min_duration_s"],
    )
    assert found is not None
    starts, ends = [a for a, _ in found], [b for _, b in found]
    pauses = data["talk_raw"]["pauses"]
    assert len(starts) == len(ends) == len(pauses)
    for p, s, e in zip(pauses, starts, ends):
        assert abs(s - p["start"]) <= frame and abs(e - p["end"]) <= frame
        assert abs((e - s) - p["duration"]) <= 2 * frame


def test_plan_boundaries_match_scene_changes(built):
    base, data = built
    frame = 1 / data["fps"]
    log = _stderr(
        ["-i", str(base / "out1" / "reel_ref.mp4"), "-vf", "select='gt(scene,0.3)',showinfo",
         "-an", "-f", "null", "-"]
    )  # fmt: skip
    found = [float(x) for x in re.findall(r"pts_time:([\d.]+)", log)]
    cuts = data["reel_ref"]["cuts"]
    assert len(found) == len(cuts)
    for want, got in zip(cuts, found):
        assert abs(want - got) <= frame


def test_reel_ref_loudness(built):
    base, data = built
    log = _stderr(["-i", str(base / "out1" / "reel_ref.mp4"), "-af", "ebur128", "-f", "null", "-"])
    measured = float(re.findall(r"I:\s+(-?\d+\.\d+) LUFS", log)[-1])
    ref = data["reel_ref"]
    assert abs(measured - ref["loudness_lufs"]) <= ref["loudness_tolerance_lu"]
