"""AC-3.1–3.5: режим «динамика» — отказ по режиму, план крупности и проверка на статику.

Где нужен настоящий ролик с лицом, берётся копия нарезки из `runs/` (не в git): без неё эти тесты
пропускаются, а поведение проверяется на синтетической картинке и подставных ответах Vision.
"""

import itertools
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from harness import (
    assemble,
    cli,
    config,
    motion,
    placement,
    probe,
    qa,
    reel,
    request,
    timeline,
    vision,
    zoom,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cut import needs_media
from test_face import RUNS_CUT, _assemble, _face, _reel_report, _seen, needs_render, needs_vision
from test_reel import fake_transcribe

PATHS = config.load_paths()
TOL = config.load_tolerances()
REPO = Path(__file__).resolve().parent.parent
FPS = 30
MIN_GAP, MAX_GAP = 36, 120  # 1,2 и 4 с
HEADROOM = float(TOL["face"]["headroom"])
STAGE2 = RUNS_CUT.parent / "out" / "stage2" / "timeline.json"
needs_runs = pytest.mark.skipif(
    not (RUNS_CUT / "rough.mp4").is_file(), reason="нет runs/editing-modes/IMG_8388"
)  # floor-ok: запись владельца в git не кладётся; поведение проверено и на синтетике


# --- AC-3.2: отказ по режиму до траты версии ------------------------------------------------------


def _folder(tmp_path: Path, mode: str) -> Path:
    (tmp_path / "rec.mp4").write_bytes(b"0")
    folder = tmp_path / "reel"
    folder.mkdir()
    (folder / "request.md").write_text(f"язык: ru\nroll a: ../rec.mp4\nрежим: {mode}\n", "utf-8")
    return folder


@pytest.mark.parametrize(
    ("mode", "why"),
    [("исходники", "появится позже"), ("объяснялка", "появится позже"), ("мультик", "появится позже"),
     ("нарезка", "появится позже"), ("танцы", "такого нет")],
)  # fmt: skip
def test_ac_3_2_an_unready_mode_is_refused_before_a_version_is_spent(tmp_path, mode, why):
    folder = _folder(tmp_path, mode)
    res = reel.run_reel(PATHS, folder)
    text = "\n".join(res["lines"])
    assert res["code"] == 2 and res["version"] is None
    assert f"режим «{mode}»: {why}. Доступные: голова, динамика" in text
    assert not (folder / "out").exists() and not (folder / "work").exists()


def test_ac_3_2_assemble_refuses_the_mode_with_code_2(tmp_path, capsys):
    for name in ("rough.mp4", "words.cut.json"):
        (tmp_path / name).write_bytes(b"0")
    (tmp_path / "request.md").write_text("режим: мультик\n", "utf-8")
    code = cli.main(["assemble", str(tmp_path), "--request", str(tmp_path / "request.md")])
    assert code == 2 and "Доступные: голова, динамика" in capsys.readouterr().err
    assert not (tmp_path / "reel.mp4").exists()


@pytest.mark.parametrize("line", ["", "режим:\n", "режим: Голова\n", "режим: динамика\n"])
def test_the_ready_modes_are_accepted(line):
    req = request.parse(f"язык: ru\n{line}")
    assert request.choice_problems(req) == []
    assert req.mode == (request.MODE_DYNAMIC if "динамика" in line else request.MODE_HEAD)


# --- AC-3.1: «голова» не меняется ------------------------------------------------------------------


def _without_paths(doc: dict, root: Path) -> str:
    return json.dumps(doc, ensure_ascii=False, sort_keys=True).replace(str(root.resolve()), "")


def test_ac_3_1_the_head_mode_has_no_zooms_and_dynamics_has(tmp_path, monkeypatch):
    seen = _seen((0, (0.40, 0.70)))
    docs = {
        name: _assemble(tmp_path / name, monkeypatch, seen, f"язык: ru\n{line}")["timeline_doc"]
        for name, line in (("none", ""), ("head", "режим: голова\n"), ("dyn", "режим: динамика\n"))
    }
    assert _without_paths(docs["none"], tmp_path / "none") == _without_paths(docs["head"], tmp_path / "head")
    assert docs["none"]["mode"] == "голова" and docs["none"]["layers"]["zooms"] == []
    assert "zooms" not in timeline.props(docs["none"])
    assert docs["dyn"]["mode"] == "динамика" and timeline.props(docs["dyn"])["zooms"]


@needs_runs
@pytest.mark.skipif(not STAGE2.is_file(), reason="нет черновика этапа 2")  # floor-ok: тот же runs/
def test_ac_3_1_the_head_timeline_of_img_8388_equals_the_one_of_stage_2(tmp_path, monkeypatch):
    before = json.loads(STAGE2.read_text(encoding="utf-8"))

    def copy(paths, props, public, dest, work):
        shutil.copyfile(public / props["videoSrc"], dest)

    monkeypatch.setattr(assemble, "render", copy)
    # группы этапа 2 шли через склейки: разрыв на паузе стыка (этап 8) проверен отдельно в test_assemble
    monkeypatch.setattr(assemble, "phrase_breaks", lambda cut_dir: [])
    faces = {f["frame"]: f for f in before["face"]["frames"]}

    def recorded(paths, video, numbers, work, *, text=False):
        return [
            {"frame": n, "face": faces.get(n), "others": (faces.get(n) or {}).get("others"), "lines": []}
            for n in numbers
        ]

    monkeypatch.setattr(vision, "video_frames", recorded)
    req = request.parse((RUNS_CUT.parent / "request.md").read_text(encoding="utf-8"), RUNS_CUT.parent)
    res = assemble.run_assemble(PATHS, RUNS_CUT, tmp_path / "reel.mp4", req=req)
    doc = json.loads(Path(res["timeline"]).read_text(encoding="utf-8"))
    assert doc["layers"] == before["layers"] and doc["places"] == before["places"]
    assert doc["clips"] == before["clips"] and doc["mode"] == before["mode"]


def test_assemble_breaks_the_groups_on_a_cut_out_pause(tmp_path, monkeypatch):
    """Стыки из `cutlist.json` доходят до раскладки: на кадре 105 стоит стык с вырезанной паузой."""
    cutlist = {
        "keep_frames": [[0, 105], [135, 210]],
        "thresholds": {"pause_keep_s": 0.25},
        "removals": [{"kind": "пауза", "start": 3.5, "end": 4.5}],
    }
    seen = _seen((0, (0.40, 0.70)))
    plain = _assemble(tmp_path / "plain", monkeypatch, seen)["timeline_doc"]
    cut = _assemble(tmp_path / "cut", monkeypatch, seen, cutlist=cutlist)["timeline_doc"]

    def across(doc: dict) -> list[dict]:
        """Группы, в которых есть слова по обе стороны кадра 105."""
        return [
            g for g in doc["layers"]["subtitles"]
            if g["words"][0]["startFrame"] < 105 <= g["words"][-1]["startFrame"]
        ]  # fmt: skip

    assert across(plain), "без стыка группа идёт через кадр 105"
    assert across(cut) == []


# --- план крупности --------------------------------------------------------------------------------


def _gaps(points: list[int], total: int) -> list[int]:
    return [b - a for a, b in itertools.pairwise([0, *points, total])]


def test_changes_stand_on_cuts_and_frequent_cuts_hold_the_scale():
    cuts = [41, 44, 85, 100, 130, 196]
    points = zoom.change_points(260, cuts, [], [], MIN_GAP, MAX_GAP)
    assert set(points) <= set(cuts)
    assert all(MIN_GAP <= g <= MAX_GAP for g in _gaps(points, 260))
    assert len(points) >= 4


def test_a_long_clip_changes_at_a_phrase_and_else_at_a_word():
    words = list(range(10, 300, 10))
    phrase = zoom.change_points(200, [], words, [90], MIN_GAP, MAX_GAP)
    assert phrase == [90]
    plain = zoom.change_points(200, [], words, [], MIN_GAP, MAX_GAP)
    assert plain == [100]  # без фраз — слово ближе всего к середине
    assert zoom.change_points(200, [], [], [], MIN_GAP, MAX_GAP) == [100]


def test_a_very_short_reel_does_not_change():
    assert zoom.change_points(70, [35], [], [], MIN_GAP, MAX_GAP) == []


def _faces(total: int, span: tuple[float, float], box_x: tuple[float, float] = (0.3, 0.7)) -> list[dict]:
    face = {**_face(span), "box": [box_x[0], span[0], box_x[1], span[1]]}
    return [{"frame": n, "face": face, "lines": []} for n in range(0, total, 15)]


def _plan(faces, places=(), total=600, cuts=(60, 120, 300, 360)):
    points = zoom.change_points(total, list(cuts), [], [], MIN_GAP, MAX_GAP)
    return zoom.plan(total, points, list(cuts), faces, list(places), HEADROOM, 1.25, 0.08)


@pytest.mark.parametrize("box_x", [(0.3, 0.7), (0.05, 0.85), (0.2, 0.98)])
@pytest.mark.parametrize("span", [(0.3, 0.6), (0.55, 0.93), (0.05, 0.6)])
def test_ac_3_5_the_face_box_stays_in_the_frame(span, box_x):
    faces = _faces(600, span, box_x)
    shots, _ = _plan(faces)
    assert max(s["scale"] for s in shots) <= 1.25
    for n in range(600):
        s, tx, ty = zoom.transform_at(shots, n)
        assert s >= 1 and -1080 * (s - 1) - 1e-6 <= tx <= 1e-6  # пустых полей по краям нет
        assert -1920 * (s - 1) - 1e-6 <= ty <= 1e-6
    for f in zoom.zoomed_faces(faces, shots):
        x0, y0, x1, y1 = f["face"]["box"]
        assert x0 >= 0 and y0 >= 0 and x1 <= 1 and max(y1, f["face"]["chin"]) <= 1


def test_neighbour_shots_differ_and_inner_changes_ramp():
    shots, stuck = _plan(_faces(600, (0.3, 0.6)))
    assert stuck == []
    for a, b in itertools.pairwise(shots):
        assert abs(a["scale"] - b["scale"]) >= 0.08 - 1e-9
        assert b["rampFrames"] == (0 if b["startFrame"] in (60, 120, 300, 360) else zoom.RAMP_FRAMES)
    assert {s["scale"] for s in shots} == {1.0, 1.12, 1.2}
    inner = next(i for i, s in enumerate(shots) if s["rampFrames"])
    start = shots[inner]["startFrame"]
    steps = [zoom.transform_at(shots, start + k)[0] for k in range(-1, zoom.RAMP_FRAMES)]
    assert len(set(steps)) > 3 and steps[-1] == shots[inner]["scale"]


def test_a_face_too_big_to_zoom_is_reported():
    shots, stuck = _plan(_faces(600, (0.02, 0.99), (0.01, 0.99)))
    assert {s["scale"] for s in shots} == {1.0} and stuck


def test_the_anchor_is_the_hair_and_the_chin_when_the_captions_are_under_it():
    faces = _faces(600, (0.3, 0.6))
    area = placement.closed_area(faces[0]["face"], HEADROOM)
    above, _ = _plan(faces, [placement.Place(0, 600, placement.TOP)])
    under, _ = _plan(faces, [placement.Place(0, 600, placement.BOTTOM)])
    assert {s["y"] for s in above} == {round(area.y0, 1)}
    assert {s["y"] for s in under} == {round(area.y1, 1)}
    for shots, keep in ((above, "y0"), (under, "y1")):
        for f in zoom.zoomed_faces(faces, shots):
            moved = placement.closed_area(f["face"], HEADROOM)
            if keep == "y0":
                assert moved.y0 >= area.y0 - 0.2  # над головой место то же
            else:
                assert moved.y1 <= area.y1 + 0.2  # под подбородком место то же


@needs_runs
def test_ac_3_3_the_plan_for_img_8388_never_stands_still_longer_than_4_s():
    words = assemble.clean_words(json.loads((RUNS_CUT / "words.cut.json").read_text("utf-8")))
    total = round(probe.probe(PATHS, RUNS_CUT / "rough.mp4")["duration_s"] * FPS)
    clips = timeline.source_clips(RUNS_CUT, total)
    starts = list(itertools.accumulate((b - a for _, a, b in clips), initial=0))
    assert max(b - a for _, a, b in clips) > MAX_GAP  # клип 5,3 с
    shots, _ = assemble.plan_zooms(
        TOL, FPS, total, list(itertools.pairwise(starts)), words, [], []
    )
    changes = [b["startFrame"] for a, b in itertools.pairwise(shots) if a["scale"] != b["scale"]]
    assert all(MIN_GAP <= g <= MAX_GAP for g in _gaps(changes, total))


# --- проверка на статику: таймлайну на слово не верят ----------------------------------------------


def _static(video: Path, work: Path, mode: str = "динамика") -> list[dict]:
    return qa.static_row(PATHS, video, probe.probe(PATHS, video), work, mode, TOL)


def _rerender(doc: dict, rough: Path, out: Path) -> Path:
    out.mkdir(parents=True)
    work = out / "work"
    work.mkdir()
    timeline.save(doc, out / timeline.FILE_NAME)
    assemble.render_timeline(PATHS, doc, rough, work, out / "reel.mp4", TOL)
    return out / "reel.mp4"


def _textured(folder: Path) -> None:
    """Нарезка с неодноцветной картинкой: клип 2 с и клип 7 с, склейки в самой картинке нет."""
    folder.mkdir()
    subprocess.run(
        [PATHS["ffmpeg"], "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=1080x1920:r=30:d=9",
         "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
         "-color_trc", "bt709", "-color_range", "tv",  # как `rough.mp4` настоящей нарезки
         str(folder / "rough.mp4")],
        check=True,
    )  # fmt: skip
    words = [{"w": f"слово{i}", "start": i * 0.5, "end": i * 0.5 + 0.45} for i in range(18)]
    (folder / "words.cut.json").write_text(
        json.dumps({"language": "ru", "full": True, "words": words}), encoding="utf-8"
    )
    (folder / "cutlist.json").write_text(json.dumps({"keep_frames": [[0, 60], [60, 270]]}), "utf-8")


@needs_render
def test_ac_3_4_removed_or_unrendered_zooms_fail_and_name_the_stretch(tmp_path, monkeypatch):
    cut_dir = tmp_path / "cut"
    _textured(cut_dir)
    faces = _seen((0, (0.35, 0.6)))
    monkeypatch.setattr(vision, "video_frames", faces)
    req = request.parse("язык: ru\nрежим: динамика\n")
    res = assemble.run_assemble(PATHS, cut_dir, tmp_path / "good" / "reel.mp4", req=req)
    (row,) = _static(Path(res["reel"]), tmp_path / "w1")
    assert row["verdict"] == qa.PASS, row["details"]
    doc = timeline.load(Path(res["timeline"]))

    # смены в длинном клипе убраны и из ролика: таймлайн и ролик согласны, но картинка стоит
    cut_down = json.loads(json.dumps(doc))
    cut_down["layers"]["zooms"] = [z for z in doc["layers"]["zooms"] if z["startFrame"] <= 60]
    (row,) = _static(_rerender(cut_down, cut_dir / "rough.mp4", tmp_path / "removed"), tmp_path / "w2")
    assert row["verdict"] == qa.FAIL and row["blocking"]
    assert qa.span(2.0, 9.0) in row["details"][0], row["details"]

    # ролик без смен, а таймлайн их обещает
    lying = _rerender(cut_down, cut_dir / "rough.mp4", tmp_path / "lying")
    timeline.save(doc, lying.parent / timeline.FILE_NAME)
    (row,) = _static(lying, tmp_path / "w3")
    assert row["verdict"] == qa.FAIL
    assert any("крупность из таймлайна в ролике не видна" in d for d in row["details"])


@needs_runs
@needs_render
@needs_vision
def test_ac_3_3_and_3_5_the_dynamic_reel_of_img_8388(tmp_path):
    req = request.parse("язык: kk\nрежим: динамика\n")
    res = assemble.run_assemble(PATHS, RUNS_CUT, tmp_path / "reel.mp4", req=req)
    video = Path(res["reel"])
    (row,) = _static(video, tmp_path / "work")
    assert row["verdict"] == qa.PASS and row["data"]["longest_s"] <= 4.0, row["details"]
    captions = Path(res["captions"])
    face = qa.check_face(
        PATHS, video, probe.probe(PATHS, video), tmp_path / "work", qa.read_own_text(captions),
        qa.read_shown(captions), TOL,
    )  # fmt: skip
    assert face["verdict"] == qa.PASS, face["details"]
    doc = timeline.load(Path(res["timeline"]))
    assert max(z["scale"] for z in doc["layers"]["zooms"]) > 1
    numbers = list(range(0, doc["durationFrames"], 15))
    for f in vision.video_frames(PATHS, video, numbers, tmp_path / "work"):
        if f["face"]:
            x0, y0, x1, y1 = f["face"]["box"]
            # 0,01 — дрожание рамки Vision: на самой записи лицо местами касается края
            assert x0 >= -0.01 and y0 >= -0.01 and x1 <= 1.01 and y1 <= 1.01


def _gray(path: Path) -> None:
    subprocess.run(
        [PATHS["ffmpeg"], "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=1080x1920:r=30:d=6",
         "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )  # fmt: skip


def test_dynamics_without_a_timeline_is_not_passed(tmp_path):
    video = tmp_path / "reel.mp4"
    _gray(video)
    (row,) = _static(video, tmp_path / "w")
    assert row["verdict"] == qa.FAIL and "нет timeline.json" in row["details"][0]
    assert _static(video, tmp_path / "w", "голова") == []
    (tmp_path / timeline.FILE_NAME).write_text("{}", encoding="utf-8")
    assert _static(video, tmp_path / "w")[0]["verdict"] == qa.FAIL
    assert _static(video, tmp_path / "w", "голова") == []


@needs_media
@needs_vision
def test_run_qa_adds_the_static_row_only_in_dynamics(tmp_path, monkeypatch):
    fake_transcribe(monkeypatch)
    video = tmp_path / "x.mp4"
    _gray(video)
    rows = {}
    for mode in ("голова", "динамика"):
        req = tmp_path / f"{mode}.md"
        req.write_text(f"язык: ru\nрежим: {mode}\n", encoding="utf-8")
        report = qa.run_qa(PATHS, video, work_dir=tmp_path / mode, request_path=req)
        rows[mode] = {r["id"]: r for r in report["rows"]}
    assert "static" not in rows["голова"] and rows["динамика"]["static"]["verdict"] == qa.FAIL


# --- находки проверки этапа 3 ----------------------------------------------------------------------


@pytest.mark.parametrize("color", ["black", "gray", "white"])
def test_a_solid_picture_shows_no_change_and_fails(tmp_path, color):
    """Масштаб одноцветного кадра не виден: near = far = 0 — не подтверждение."""
    video = tmp_path / "reel.mp4"
    subprocess.run(
        [PATHS["ffmpeg"], "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={color}:s=1080x1920:r=30:d=9",
         "-pix_fmt", "yuv420p", str(video)],
        check=True,
    )  # fmt: skip
    shots = [
        {"startFrame": a, "endFrame": b, "scale": k, "x": 540.0, "y": 768.0, "rampFrames": 0}
        for a, b, k in ((0, 90, 1.0), (90, 180, 1.2), (180, 270, 1.0))
    ]
    doc = timeline.build(
        fps=FPS, width=1080, height=1920, total_frames=270, base=video, clips=[(str(video), 0, 270)],
        groups=[], hook=None, music=None, mode="динамика", zooms=shots,
    )  # fmt: skip
    timeline.save(doc, tmp_path / timeline.FILE_NAME)
    (row,) = _static(video, tmp_path / "w")
    assert row["verdict"] == qa.FAIL
    assert [e["seen"] for e in row["data"]["events"]] == [False, False]


def test_ac_3_5_a_second_large_face_stays_in_the_frame():
    main = {**_face((0.3, 0.6)), "box": [0.4, 0.3, 0.6, 0.6]}
    second = {**_face((0.35, 0.55)), "box": [0.02, 0.35, 0.2, 0.55]}
    faces = [{"frame": n, "face": main, "others": [second], "lines": []} for n in range(0, 600, 15)]
    shots, _ = _plan(faces)
    assert max(s["scale"] for s in shots) > 1
    for f in zoom.zoomed_faces(faces, shots):
        for face in (f["face"], *f["others"]):
            assert face["box"][0] >= 0 and face["box"][2] <= 1


DYNAMIC = "язык: ru\nрежим: динамика\n"


def test_vision_failure_at_assembly_means_no_blind_zoom(tmp_path, monkeypatch):
    def broken(paths, video, numbers, work, *, text=False):
        raise vision.VisionError("Vision не запустился")

    res = _assemble(tmp_path, monkeypatch, broken, DYNAMIC)
    assert res["timeline_doc"]["layers"]["zooms"] == []
    assert "Крупность: наездов нет, потому что Vision не ответил: Vision не запустился" in res["report_text"]
    assert "лица не видно" not in res["report_text"]


@pytest.mark.parametrize("mode", ["голова", "динамика"])
def test_both_reports_name_the_mode(tmp_path, monkeypatch, mode):
    res = _assemble(tmp_path, monkeypatch, _seen((0, (0.35, 0.6))), f"язык: ru\nрежим: {mode}\n")
    assert f"- Режим: {mode}\n" in res["report_text"]
    assert f"- Режим: {mode}\n" in _reel_report(res, request.Request(language="ru", mode=mode))


def test_a_long_title_is_left_out_of_the_comparison_whole():
    text = " ".join(["длинный"] * 14)
    title = {"text": text, "startFrame": 0, "endFrame": 90, "fontSize": 68, "topPx": 300.0}
    lines = assemble.count_lines(text, 68)
    assert lines >= 5
    top, bottom = placement.text_box(300.0, 68, lines)
    rows = motion.text_rows({"layers": {"subtitles": [], "title": title}}, (0,))
    scale = motion.GRID[1] / placement.FRAME_H
    assert set(range(int(top * scale), int(bottom * scale) + 1)) <= rows


def test_the_face_is_sampled_at_the_edges_of_every_shot(tmp_path, monkeypatch):
    """Соседний со склейкой кадр: лицо шире, чем на кадре самой смены, и в замер раз в полсекунды
    не попадает — потолок масштаба должен его учесть."""
    asked: list[int] = []

    def seen(paths, video, numbers, work, *, text=False):
        asked.extend(numbers)
        out = []
        for n in numbers:
            face = _face((0.35, 0.6))
            if n == 106:
                face["box"] = [0.1, 0.35, 0.97, 0.6]
            out.append({"frame": n, "face": face, "lines": []})
        return out

    res = _assemble(tmp_path, monkeypatch, seen, DYNAMIC)
    shots = res["timeline_doc"]["layers"]["zooms"]
    assert any(s["startFrame"] == 105 for s in shots)
    for s in shots:
        a, b = s["startFrame"], s["endFrame"]
        assert {a, a + 1, a + 2, b - 3, b - 2, b - 1} <= set(asked)
    scale, tx, _ = zoom.transform_at(shots, 106)
    assert tx + scale * 0.97 * 1080 <= 1080


# наезд, целиком закрытый вставкой на весь экран, зрителю не виден — отчёт не называет его сделанным
@pytest.mark.parametrize(
    ("scales", "told", "hidden"),
    [
        ((1.0, 1.12, 1.0), "Крупность: смен 0: нет", "2.47 с → 1.12"),
        ((1.0, 1.12, 1.2), "Крупность: смен 1: 4.53 с → 1.2", "2.47 с → 1.12"),
    ],
)
def test_a_zoom_wholly_under_an_insert_is_not_told_as_done(monkeypatch, scales, told, hidden):
    edges = (0, 74, 136, 185)
    shots = [{"startFrame": a, "endFrame": b, "scale": s}
             for (a, b), s in zip(itertools.pairwise(edges), scales, strict=True)]  # fmt: skip
    monkeypatch.setattr(zoom, "plan", lambda *a, **k: (shots, []))
    _, notes = assemble.plan_zooms(TOL, FPS, 185, [(0, 185)], [], [], [], [(74, 136)])
    assert notes[0] == told
    assert f"Крупность: под вставкой не видно: {hidden}" in notes


def test_a_zoom_partly_under_an_insert_is_told_at_the_frame_it_shows(monkeypatch):
    shots = [{"startFrame": 0, "endFrame": 74, "scale": 1.0},
             {"startFrame": 74, "endFrame": 185, "scale": 1.12}]  # fmt: skip
    monkeypatch.setattr(zoom, "plan", lambda *a, **k: (shots, []))
    _, notes = assemble.plan_zooms(TOL, FPS, 185, [(0, 185)], [], [], [], [(74, 136)])
    assert notes[:1] == ["Крупность: смен 1: 4.53 с → 1.12"]
    assert not any("под вставкой" in n for n in notes)
