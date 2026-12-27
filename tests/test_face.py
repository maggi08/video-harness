"""AC-2.1–2.7, 2.9: субтитры мимо лица, короткий хук, приёмка «лицо не закрыто».

Где нужен настоящий ролик с лицом, берётся копия нарезки из `runs/` (не в git): без неё эти тесты
пропускаются, а поведение проверяется на подставных ответах Vision.
"""

import importlib.util
import itertools
import json
import shutil
import stat
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from harness import assemble, config, placement, probe, qa, reel, request, styles, vision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cut import needs_media
from test_reel import _studio, fake_transcribe

PATHS = config.load_paths()
TOL = config.load_tolerances()
REPO = Path(__file__).resolve().parent.parent
FPS = 30
HEADROOM = float(TOL["face"]["headroom"])
FOREHEAD = float(TOL["face"]["forehead"])
RUNS_CUT = REPO / "runs" / "editing-modes" / "IMG_8388" / "cut"
OLD_DRAFT = REPO / "runs" / "IMG_8388-2026-12-17" / "out" / "v2"
needs_vision = pytest.mark.skipif(
    not Path(PATHS["transcribe_python"]).is_file(), reason="нет venv TranscribeTool (Vision)"
)

# лицо ответом Vision: верх и низ рамки — доли высоты кадра
LOW = (0.45, 0.75)  # голова в нижней половине: место только над головой
HIGH = (0.16, 0.55)  # лицо вверху: место только под подбородком
MIDDLE = (0.40, 0.70)  # под коротким титром хватает места
TIGHT = (0.33, 0.75)  # над головой место есть, под титром в две строки — нет
BIG = (0.16, 0.75)  # лицо во весь кадр: места нет нигде


def _face(span: tuple[float, float]) -> dict:
    return {"box": [0.1, span[0], 0.9, span[1]], "chin": span[1], "lips": span[1] - 0.05}


def _frames(total: int, *spans: tuple[int, tuple[float, float] | None]) -> list[dict]:
    """Ответ `vision.video_frames`: `spans` — (с какого кадра, лицо или None)."""
    out = []
    for n in range(0, total, 15):
        span = [s for start, s in spans if n >= start][-1]
        out.append({"frame": n, "face": None if span is None else _face(span), "lines": []})
    return out


def _group(start: int, end: int, text: str = "раз два") -> dict:
    words = text.split()
    step = max(1, (end - start) // len(words))
    return {
        "startFrame": start,
        "endFrame": end,
        "fontSize": 84,
        "bottomPx": round(assemble.caption_bottom_px(84, 0.75), 1),
        "words": [{"text": w, "startFrame": start + i * step} for i, w in enumerate(words)],
    }


def _hook(end: int = 90, text: str = "Титр") -> dict:
    top = round(assemble.hook_top_px(76, 0.15), 1)
    return {"text": text, "endFrame": end, "fontSize": 76, "topPx": top}


def _place(groups, hook, faces, segments):
    zone = TOL["safe_zone"]
    return assemble.place_captions(groups, hook, faces, segments, zone, HEADROOM, FOREHEAD)


def _box(group: dict) -> tuple[float, float]:
    top = placement.block_top(group["bottomPx"], group["fontSize"], 1)
    return placement.text_box(top, group["fontSize"], 1)


def _area(span: tuple[float, float]) -> placement.Area:
    return placement.closed_area(_face(span), HEADROOM)


def _brow(span: tuple[float, float]) -> placement.Area:
    return placement.closed_area(_face(span), FOREHEAD)


def _clear(group: dict, span: tuple[float, float]) -> bool:
    return placement.fits(_box(group), [_area(span)])


# --- место текста -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("span", "name"), [(LOW, placement.TOP), (HIGH, placement.BOTTOM), (None, placement.BOTTOM)]
)
def test_one_place_for_the_whole_reel_when_it_fits_every_frame(span, name):
    groups = [_group(0, 30), _group(30, 60)]
    shown, places, hidden = _place(groups, None, _frames(60, (0, span)), [(0, 60)])
    assert [p.name for p in places] == [name] and hidden == []
    assert all(g["place"] == name for g in shown)
    if span is not None:
        for g in shown:
            assert _clear(g, span)
            assert 0.15 * 1920 <= _box(g)[0] and _box(g)[1] <= 0.75 * 1920


HAIRY = (0.31, 0.81)  # над головой субтитры задевают волосы, лоб свободен; под подбородком тесно


def test_the_captions_lie_on_the_hair_rather_than_on_the_face():
    shown, places, hidden = _place([_group(0, 60)], None, _frames(60, (0, HAIRY)), [(0, 60)])
    assert [(p.name, p.covers) for p in places] == [(placement.TOP_HAIR, False)] and hidden == []
    assert not _clear(shown[0], HAIRY) and placement.fits(_box(shown[0]), [_brow(HAIRY)])
    assert assemble.place_notes("ok", None, places, hidden, FPS) == [
        f"над головой, на волосах, {qa.span(0.0, 2.0)}"
    ]


def test_hair_in_one_clip_is_named_only_there_and_the_text_does_not_move():
    faces = _frames(225, (0, LOW), (75, HAIRY), (150, BIG))
    groups = [_group(0, 75), _group(75, 150), _group(150, 225)]
    shown, places, _ = _place(groups, None, faces, [(0, 75), (75, 150), (150, 225)])
    assert [(p.start, p.name, p.covers) for p in places] == [
        (0, placement.TOP, False), (75, placement.TOP_HAIR, False), (150, placement.BOTTOM, True),
    ]  # fmt: skip
    assert shown[0]["bottomPx"] == shown[1]["bottomPx"] != shown[2]["bottomPx"]


def test_captions_under_the_title_lie_on_the_hair_before_they_are_hidden():
    span = (0.35, 0.75)
    shown, places, hidden = _place([_group(0, 60)], _hook(), _frames(60, (0, span)), [(0, 60)])
    assert hidden == [] and [g["place"] for g in shown] == [placement.UNDER_TITLE_HAIR]
    assert [p.name for p in places] == [placement.UNDER_TITLE_HAIR]
    assert not _clear(shown[0], span) and placement.fits(_box(shown[0]), [_brow(span)])
    assert _box(shown[0])[0] > assemble._hook_box(_hook(), 0.15)[1]


def test_ac_2_5_place_changes_only_on_a_cut_and_the_group_is_split_there():
    faces = _frames(150, (0, LOW), (75, HIGH))
    groups = [_group(0, 40), _group(60, 100), _group(120, 150)]
    shown, places, _ = _place(groups, None, faces, [(0, 75), (75, 150)])
    assert [(p.start, p.end, p.name) for p in places] == [
        (0, 75, placement.TOP), (75, 150, placement.BOTTOM),
    ]  # fmt: skip
    changes = [b["startFrame"] for a, b in itertools.pairwise(shown) if a["bottomPx"] != b["bottomPx"]]
    assert changes == [75]
    split = [g for g in shown if g["words"] == groups[1]["words"]]
    assert [(g["startFrame"], g["endFrame"]) for g in split] == [(60, 75), (75, 100)]
    assert all(_clear(g, LOW if g["startFrame"] < 75 else HIGH) for g in shown)


def test_a_clip_without_a_face_does_not_move_the_captions():
    faces = _frames(225, (0, LOW), (75, None), (150, HIGH))
    _, places, _ = _place([_group(0, 225)], None, faces, [(0, 75), (75, 150), (150, 225)])
    assert [(p.start, p.name) for p in places] == [(0, placement.TOP), (150, placement.BOTTOM)]


def test_no_room_keeps_the_captions_at_the_bottom_and_says_so():
    shown, places, _ = _place([_group(0, 60)], None, _frames(60, (0, BIG)), [(0, 60)])
    assert [(p.name, p.covers) for p in places] == [(placement.BOTTOM, True)]
    assert shown[0]["bottomPx"] == round(assemble.caption_bottom_px(84, 0.75), 1)
    note = assemble.place_notes("ok", None, places, [], FPS)
    assert len(note) == 1 and "сдвиг кадра" in note[0] and qa.span(0.0, 2.0) in note[0]


def test_ac_2_9_captions_wait_for_the_title_to_end_and_come_back_on_the_next_frame():
    hook = _hook(text="Очень длинный титр который займёт две строки")
    groups = [_group(0, 45), _group(75, 120), _group(120, 150)]
    shown, _, hidden = _place(groups, hook, _frames(150, (0, TIGHT)), [(0, 150)])
    assert [(g["startFrame"], g["endFrame"]) for g in shown] == [(90, 120), (120, 150)]
    assert shown[0]["words"] == groups[1]["words"]
    assert hidden == [(0, 45), (75, 90)]


def test_captions_stand_under_a_short_title_when_the_face_leaves_room():
    hook = _hook()
    shown, _, hidden = _place([_group(0, 120)], hook, _frames(120, (0, MIDDLE)), [(0, 120)])
    assert hidden == []
    # один клип, склейки нет: конец титра место не меняет
    assert [(g["startFrame"], g["endFrame"], g["place"]) for g in shown] == [
        (0, 120, placement.UNDER_TITLE)
    ]
    title_bottom = assemble._hook_box(hook, 0.15)[1]
    assert _box(shown[0])[0] > title_bottom and _clear(shown[0], MIDDLE)


def test_ac_2_5_the_place_under_the_title_is_held_until_the_next_cut():
    groups = [_group(0, 60), _group(60, 120), _group(120, 180)]
    faces = _frames(180, (0, MIDDLE))
    shown, _, hidden = _place(groups, _hook(), faces, [(0, 105), (105, 180)])
    assert hidden == []
    moved = [b["startFrame"] for a, b in itertools.pairwise(shown) if a["bottomPx"] != b["bottomPx"]]
    assert moved == [105]
    assert [g["place"] for g in shown if g["startFrame"] < 105] == [placement.UNDER_TITLE] * 2
    assert {g["place"] for g in shown if g["startFrame"] >= 105} == {placement.TOP}


def test_ac_2_5_a_face_after_the_title_but_before_the_cut_hides_the_captions():
    faces = _frames(150, (0, MIDDLE), (90, TIGHT))  # под титром хорошо, дальше в том же клипе — лицо
    shown, _, hidden = _place([_group(0, 60), _group(60, 150)], _hook(), faces, [(0, 150)])
    assert [(g["startFrame"], g["endFrame"], g["place"]) for g in shown] == [(90, 150, placement.TOP)]
    assert hidden == [(0, 60), (60, 90)]


def _shrink(*spans: tuple[float, float]) -> tuple[dict, str | None]:
    hook = _hook(text=TITLE)
    note = assemble.shrink_hook(hook, 0.15, [_area(x) for x in spans], [_brow(x) for x in spans])
    return hook, note


def test_the_title_shrinks_to_stay_off_the_hair_while_it_stays_big():
    hook, note = _shrink((0.33, 0.63))
    assert styles.CALM.hair_size <= hook["fontSize"] < 76 and "волосы" in note
    assert placement.fits(assemble._hook_box(hook, 0.15), [_area((0.33, 0.63))])
    assert _shrink((0.40, 0.70))[1] is None


def test_the_title_lies_on_the_hair_rather_than_get_small_but_never_on_the_forehead():
    span = (0.31, 0.61)  # мимо волос проходит только кегль меньше 64
    hook, note = _shrink(span)
    assert hook["fontSize"] == 72 and "лёг на волосы" in note and "над головой тесно" in note
    box = assemble._hook_box(hook, 0.15)
    assert placement.fits(box, [_brow(span)]) and not placement.fits(box, [_area(span)])
    assert not placement.fits(assemble._hook_box({**hook, "fontSize": 76}, 0.15), [_brow(span)])
    assert hook["topPx"] == round(assemble.hook_top_px(72, 0.15), 1)


def test_a_title_that_cannot_clear_the_forehead_keeps_its_size():
    hook, note = _shrink(BIG)
    assert "закрывает лицо" in note and hook["fontSize"] == 76  # вид не портим, приёмка даст FAIL


def test_the_places_name_the_spot_under_the_title_where_the_captions_really_stand():
    groups = [_group(0, 60), _group(300, 600)]
    shown, places, hidden = _place(groups, _hook(), _frames(600, (0, MIDDLE)), [(0, 600)])
    assert hidden == [] and {g["place"] for g in shown} == {placement.UNDER_TITLE}
    assert [(p.start, p.end, p.name, p.covers) for p in places] == [
        (0, 600, placement.UNDER_TITLE, False)
    ]
    assert assemble.place_notes("ok", None, places, hidden, FPS) == [
        f"{placement.UNDER_TITLE}, {qa.span(0.0, 20.0)}"
    ]


# --- сборка целиком на подставном Vision ------------------------------------------------------

PHRASE = "мы сегодня очень быстро соберём новый ролик из одной записи"
WORDS = [
    {"w": w, "start": round(i * 0.5, 2), "end": round(i * 0.5 + 0.45, 2)}
    for i, w in enumerate(PHRASE.split())
]


def _assemble(
    tmp_path: Path,
    monkeypatch,
    faces,
    request_text: str = "язык: ru\n",
    size: str = "1080x1920",
    render=None,
    cutlist: dict | None = None,
) -> dict:
    tmp_path.mkdir(exist_ok=True)
    subprocess.run(
        [PATHS["ffmpeg"], "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=gray:s={size}:r=30:d=6",
         "-pix_fmt", "yuv420p", str(tmp_path / "rough.mp4")],
        check=True,
    )  # fmt: skip
    (tmp_path / "words.cut.json").write_text(
        json.dumps({"language": "ru", "full": True, "words": WORDS}), encoding="utf-8"
    )
    (tmp_path / "cutlist.json").write_text(
        json.dumps(cutlist or {"keep_frames": [[0, 105], [105, 180]]}), encoding="utf-8"
    )
    (tmp_path / "request.md").write_text(request_text, encoding="utf-8")

    def copy(paths, props, public, dest, work):
        shutil.copyfile(public / props["videoSrc"], dest)

    monkeypatch.setattr(assemble, "render", render or copy)
    if faces is not None:
        monkeypatch.setattr(vision, "video_frames", faces)
    res = assemble.run_assemble(
        PATHS, tmp_path, tmp_path / "out" / "reel.mp4", req=request.load(tmp_path / "request.md")
    )
    res["captions_doc"] = json.loads(Path(res["captions"]).read_text(encoding="utf-8"))
    res["timeline_doc"] = json.loads(Path(res["timeline"]).read_text(encoding="utf-8"))
    res["report_text"] = Path(res["report"]).read_text(encoding="utf-8")
    return res


def _seen(*spans):
    def video_frames(paths, video, numbers, work, *, text=False):
        out = []
        for n in numbers:
            span = [s for start, s in spans if n >= start][-1]
            out.append({"frame": n, "face": None if span is None else _face(span), "lines": []})
        return out

    return video_frames


def _check(res: dict, work: Path) -> dict:
    captions = Path(res["captions"])
    video = Path(res["reel"])
    return qa.check_face(
        PATHS, video, probe.probe(PATHS, video), work, qa.read_own_text(captions),
        qa.read_shown(captions), TOL,
    )  # fmt: skip


@needs_vision
def test_ac_2_3_without_a_face_the_captions_stand_as_before_and_the_row_does_not_block(
    tmp_path, monkeypatch
):
    res = _assemble(tmp_path, monkeypatch, None)  # настоящий Vision на сером кадре
    groups = res["timeline_doc"]["layers"]["subtitles"]
    assert res["timeline_doc"]["face"]["status"] == "none"
    assert {g["bottomPx"] for g in groups} == {round(assemble.caption_bottom_px(84, 0.75), 1)}
    assert "лица в кадре нет" in res["report_text"]
    row = _check(res, tmp_path / "work")
    assert row["verdict"] == qa.INFO and row["ours"] == "лица нет" and not row["blocking"]


def test_faces_and_places_are_kept_in_the_timeline_and_change_on_the_cut(tmp_path, monkeypatch):
    res = _assemble(tmp_path, monkeypatch, _seen((0, LOW), (105, HIGH)), "язык: ru\nхук: Титр\n")
    doc = res["timeline_doc"]
    assert doc["face"]["status"] == "ok" and doc["face"]["frames"][0]["box"] == _face(LOW)["box"]
    cuts = [c["startFrame"] for c in doc["clips"]]
    assert cuts == [0, 105]
    assert [p["startFrame"] for p in doc["places"]] == cuts
    groups = doc["layers"]["subtitles"]
    moved = [b["startFrame"] for a, b in itertools.pairwise(groups) if a["bottomPx"] != b["bottomPx"]]
    assert moved == [105]  # только склейка: конец титра (кадр 90) место не меняет


def test_captions_on_the_hair_pass_acceptance(tmp_path, monkeypatch):
    res = _assemble(tmp_path, monkeypatch, _seen((0, HAIRY)), "язык: ru\nсубтитры: сгенерировать\n")
    places = res["timeline_doc"]["places"]
    assert [(p["place"], p["covers"]) for p in places] == [(placement.TOP_HAIR, False)]
    assert "Место субтитров: над головой, на волосах" in res["report_text"]
    silent = [{"frame": 120, "face": _face(HAIRY), "lines": []}]
    row = _row(Path(res["captions"]), silent)
    assert row["verdict"] == qa.PASS, row["details"]


def test_ac_2_9_hidden_captions_stay_in_captions_json_words(tmp_path, monkeypatch):
    long_title = "язык: ru\nхук: Очень длинный титр который займёт две строки\n"
    res = _assemble(tmp_path, monkeypatch, _seen((0, TIGHT)), long_title)
    captions = res["captions_doc"]
    assert [w["w"] for w in captions["words"]] == [w["w"] for w in WORDS]
    assert min(g["start"] for g in captions["groups"]) == captions["hook"]["end"] == 3.0
    assert res["timeline_doc"]["layers"]["subtitles"][0]["startFrame"] == 90
    assert "пока висит титр" in res["report_text"]


def _reel_report(res: dict, req: request.Request | None = None) -> str:
    ctx = {
        "req": req or request.Request(language="ru"), "folder": "ролик", "version": 1,
        "history": [{"n": 1, "sets": [], "passed": True}], "qa": None, "cut": None,
        "assemble": res, "style_source": "нет", "stopped": "", "verified": True,
    }  # fmt: skip
    return reel.render_report(ctx)


def test_ac_2_6_auto_hook_is_at_most_five_words_and_the_cut_is_reported(tmp_path, monkeypatch):
    res = _assemble(tmp_path, monkeypatch, _seen((0, None)))
    assert res["hook"] == "мы сегодня очень быстро соберём"
    for report in (res["report_text"], _reel_report(res)):
        assert "хук обрезан, задайте текст" in report
    assert assemble.hook_note(None, [{"w": "Всё.", "start": 0.0, "end": 0.5}]) is None


def test_ac_2_7_a_long_hook_from_the_owner_is_shown_as_is_with_a_note(tmp_path, monkeypatch):
    text = "раз два три четыре пять шесть семь"
    res = _assemble(tmp_path, monkeypatch, _seen((0, None)), f"язык: ru\nхук: {text}\n")
    assert res["hook"] == res["captions_doc"]["hook"]["text"] == text
    assert "показан как задан" in _reel_report(res) and "хук обрезан" not in res["report_text"]


# --- титр: ровные строки ------------------------------------------------------------------------

TITLE = "сіздерде мынандай сезім болады ма"
needs_render = pytest.mark.skipif(
    not (REPO / "remotion" / "node_modules").is_dir(), reason="нет npm-пакетов remotion"
)  # floor-ok: без `npm ci` рендерить нечем


@needs_media
@needs_vision
@needs_render
@pytest.mark.parametrize(
    "title",
    # вторая фраза без `textWrap: "balance"` оставляет «сам» на отдельной строке
    ["Привет друзья, сегодня покажу монтаж", "как я монтирую ролики сам", TITLE],
)
def test_the_rendered_title_has_two_lines_and_no_lonely_word(tmp_path, monkeypatch, title):
    real = assemble.render
    res = _assemble(tmp_path, monkeypatch, _seen((0, None)), f"язык: ru\nхук: {title}\n", render=real)
    layer = res["timeline_doc"]["layers"]["title"]
    assert layer["text"] == res["captions_doc"]["hook"]["text"] == res["hook"] == title
    images = vision.extract(PATHS, Path(res["reel"]), [0], tmp_path / "frame")
    (read,) = vision.analyze(PATHS, images, text=True)
    box = res["captions_doc"]["hook"]["box"]
    lines = sorted((x for x in read["lines"] if x["box"][1] < box[1]), key=lambda x: x["box"][1])
    assert len(lines) == 2, read["lines"]
    assert all(len(line["text"].split()) >= 2 for line in lines), read["lines"]
    assert box[0] <= lines[0]["box"][1] and lines[-1]["box"][3] <= box[1]  # рамка накрывает


# --- несколько лиц, кадры между замерами, кроп ----------------------------------------------------


def _two_faces(main: tuple[float, float], second: tuple[float, float]):
    def video_frames(paths, video, numbers, work, *, text=False):
        return [{"frame": n, "face": _face(main), "others": [_face(second)], "lines": []} for n in numbers]

    return video_frames


def test_the_captions_keep_every_big_face_open(tmp_path, monkeypatch):
    # под подбородком главного лица стоит лицо второго человека, а над ними обоими свободно
    main, second = (0.35, 0.55), (0.62, 0.76)
    res = _assemble(tmp_path, monkeypatch, _two_faces(main, second), "язык: ru\nсубтитры: сгенерировать\n")
    assert [p["place"] for p in res["timeline_doc"]["places"]] == [placement.TOP]
    assert res["timeline_doc"]["face"]["frames"][0]["others"] == [_face(second)]
    path = _captions(tmp_path, [0.67, 0.73])
    frame = {"frame": 30, "face": _face(HIGH), "others": [_face((0.65, 0.85))], "lines": []}
    assert _row(path, [frame])["verdict"] == qa.FAIL
    assert _row(path, [{**frame, "others": []}])["verdict"] == qa.PASS


def test_the_worker_keeps_faces_at_least_half_as_tall_as_the_main_one(monkeypatch):
    monkeypatch.setitem(sys.modules, "Vision", types.ModuleType("Vision"))
    foundation = types.ModuleType("Foundation")
    foundation.NSURL = None
    monkeypatch.setitem(sys.modules, "Foundation", foundation)
    spec = importlib.util.spec_from_file_location("vision_worker_under_test", vision.WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)

    def face(height):
        box = types.SimpleNamespace(size=types.SimpleNamespace(height=height))
        return types.SimpleNamespace(boundingBox=lambda: box, height=height)

    main, others = worker._pick([face(0.1), face(0.4), face(0.2), face(0.19)])
    assert main.height == 0.4 and [f.height for f in others] == [0.2]
    assert worker._pick([]) == (None, [])


def test_the_title_sees_a_face_between_the_usual_samples(tmp_path, monkeypatch):
    text = f"язык: ru\nхук: {TITLE}\n"
    calm = _assemble(tmp_path / "calm", monkeypatch, _seen((0, (0.40, 0.70))), text)
    moved = _assemble(
        tmp_path / "moved", monkeypatch, _seen((0, (0.40, 0.70)), (18, (0.31, 0.61)), (27, (0.40, 0.70))), text
    )
    assert calm["timeline_doc"]["layers"]["title"]["fontSize"] == 76
    assert moved["timeline_doc"]["layers"]["title"]["fontSize"] < 76
    assert "титр: лёг на волосы, потому что над головой тесно" in moved["report_text"]
    assert moved["timeline_doc"]["face"]["forehead"] == FOREHEAD < HEADROOM


def test_a_title_that_no_size_clears_between_samples_takes_the_smallest_that_passes_acceptance():
    hook = _hook(text=TITLE)
    usual, between = _brow((0.28, 0.58)), _brow((0.24, 0.54))
    note = assemble.shrink_hook(hook, 0.15, [usual, between], [usual, between], [usual])
    assert hook["fontSize"] == assemble.MIN_SIZE and "между замерами" in note
    assert placement.fits(assemble._hook_box(hook, 0.15), [usual])


def test_the_crop_of_a_landscape_recording_is_kept_next_to_the_base(tmp_path, monkeypatch):
    res = _assemble(tmp_path, monkeypatch, _seen((0, None)), "язык: ru\nсдвиг кадра: 20\n", "1920x1080")
    base = res["timeline_doc"]["base"]
    crop = base["crop"]
    assert base["file"].endswith("rough.mp4")
    assert (crop["source_width"], crop["source_height"]) == (1920, 1080)
    assert crop["width"] / crop["height"] == pytest.approx(9 / 16, abs=0.01)
    assert crop["x"] > (1920 - crop["width"]) / 2  # сдвиг вправо
    assert (crop["scaled"]["width"], crop["scaled"]["height"]) == (1080, 1920)


def test_an_upright_recording_has_no_crop_in_the_timeline(tmp_path, monkeypatch):
    res = _assemble(tmp_path, monkeypatch, _seen((0, None)))
    assert set(res["timeline_doc"]["base"]) == {"file"}


# --- кадры, отчёт, шаблон ------------------------------------------------------------------------


def test_a_video_cut_short_is_not_checked_silently(tmp_path):
    video = tmp_path / "short.mp4"
    subprocess.run(
        [PATHS["ffmpeg"], "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=64x64:r=30",
         "-frames:v", "45", "-pix_fmt", "yuv420p", str(video)],
        check=True,
    )  # fmt: skip
    # звук длиннее видео на пару кадров: нет только хвостовых
    assert len(vision.extract(PATHS, video, [0, 15, 30, 44, 45], tmp_path / "a")) == 3 + 1
    with pytest.raises(vision.VisionError, match="получено 3 из 5"):
        vision.extract(PATHS, video, [0, 15, 30, 45, 60], tmp_path / "b")


def test_a_hook_that_was_cut_to_fit_is_not_reported_as_shown_as_set(tmp_path, monkeypatch):
    text = " ".join(["длинноеслово"] * 60)
    res = _assemble(tmp_path, monkeypatch, _seen((0, None)), f"язык: ru\nхук: {text}\n")
    assert res["hook"].endswith("…")
    report = _reel_report(res)
    assert "показан обрезанным" in report and "показан как задан" not in report


def test_the_request_template_names_the_length_of_the_auto_hook():
    text = (REPO / "templates" / "request.md").read_text(encoding="utf-8")
    assert f"начало первой фразы, до {assemble.HOOK_MAX_WORDS} слов" in text


# --- AC-2.4: Vision завис или упал --------------------------------------------------------------


def _fake_python(tmp_path: Path, body: str) -> tuple[dict, Path]:
    """paths, где вместо python из venv TranscribeTool — скрипт: пишет строку на каждую попытку."""
    log = tmp_path / "attempts.log"
    script = tmp_path / "python"
    script.write_text(f"#!/bin/sh\necho x >> '{log}'\n{body}\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return {**PATHS, "transcribe_python": str(script)}, log


@pytest.mark.parametrize(
    ("body", "why"), [("exec sleep 30", "не ответил за 1 с"), ("echo boom >&2; exit 3", "boom")]
)
def test_ac_2_4_vision_is_tried_twice_and_each_attempt_is_bounded(tmp_path, monkeypatch, body, why):
    assert vision.ATTEMPT_TIMEOUT_S <= 30 < vision.FIRST_TIMEOUT_S <= 180
    monkeypatch.setattr(vision, "ATTEMPT_TIMEOUT_S", 1)
    monkeypatch.setattr(vision, "FIRST_TIMEOUT_S", 1)
    paths, log = _fake_python(tmp_path, body)
    started = time.monotonic()
    with pytest.raises(vision.VisionError, match=why):
        vision.analyze(paths, [tmp_path / "a.jpg"])
    assert log.read_text().count("x") == 2 and time.monotonic() - started < 10


@needs_media
def test_ac_2_4_failed_vision_leaves_a_draft_fails_qa_and_blocks_export(tmp_path, monkeypatch):
    fake_transcribe(monkeypatch)
    folder, _ = _studio(tmp_path)
    paths, _log = _fake_python(tmp_path, "echo boom >&2; exit 3")
    res = reel.run_reel(paths, folder)
    v1 = folder / "out" / "v1"
    assert res["code"] == 1 and probe.probe(PATHS, v1 / "draft.mp4")["width"] == 1080
    rows = {r["id"]: r for r in json.loads((v1 / "qa.json").read_text(encoding="utf-8"))["rows"]}
    assert rows["face"]["verdict"] == qa.FAIL
    assert "лицо не проверено" in rows["face"]["details"][0] and "boom" in rows["face"]["details"][0]
    assert [r for r in rows.values() if r["verdict"] == qa.FAIL] == [rows["face"]]
    assert "лицо не проверено" in (v1 / "report.md").read_text(encoding="utf-8")
    export = reel.run_export(PATHS, folder)
    assert export["code"] == 1 and any("лицо не закрыто" in line for line in export["lines"])
    assert not (v1 / "final.mp4").exists()


# --- приёмка: строка «лицо не закрыто» ----------------------------------------------------------


def _read(text: str, y0: float, y1: float) -> list[dict]:
    line = {"text": text, "box": [0.2, y0, 0.8, y1]}
    return [{"frame": 30, "face": _face(MIDDLE), "lines": [line]}]


def _captions(tmp_path: Path, box: list[float] | None, text: str = "өмір қызық") -> Path:
    path = tmp_path / "captions.json"
    group = {"start": 0.0, "end": 2.0, "text": text, **({"box": box} if box else {})}
    path.write_text(json.dumps({"words": [], "groups": [group], "hook": None}), encoding="utf-8")
    return path


def _row(path: Path, frames: list[dict]) -> dict:
    return qa.face_row(frames, 30.0, qa.read_own_text(path), qa.read_shown(path), TOL)


def test_ac_2_2_text_on_the_chin_fails_with_the_time(tmp_path):
    path = _captions(tmp_path, None)
    row = _row(path, _read("омір кызык", 0.66, 0.72))  # Vision читает казахский с подменой букв
    assert row["verdict"] == qa.FAIL and row["data"]["covered"] == [{"t": 1.0, "text": "омір кызык"}]
    assert "с 1,00 с" in row["details"][0] and "сдвиг кадра" in row["details"][-1]
    assert _row(path, _read("омір кызык", 0.17, 0.22))["verdict"] == qa.PASS


def test_text_that_is_not_ours_is_ignored_and_our_unread_text_does_not_pass(tmp_path):
    path = _captions(tmp_path, None)
    row = _row(path, _read("NIKE 1653", 0.55, 0.65))  # надпись на одежде
    assert row["data"]["covered"] == []
    assert row["data"]["unread"] == [{"t": 1.0, "text": "өмір қызық"}]
    assert row["verdict"] == qa.FAIL and "проверить нечем" in row["details"][0]


def test_the_layout_box_is_checked_even_when_nothing_was_read(tmp_path):
    silent = [{"frame": 30, "face": _face(MIDDLE), "lines": []}]
    assert _row(_captions(tmp_path, [0.17, 0.23]), silent)["verdict"] == qa.PASS
    assert _row(_captions(tmp_path, [0.67, 0.73]), silent)["verdict"] == qa.FAIL
    late = [{**silent[0], "frame": 60}]  # группа уже кончилась
    assert _row(_captions(tmp_path, [0.67, 0.73]), late)["verdict"] == qa.PASS


def test_an_unboxed_two_line_group_needs_most_of_its_words_read(tmp_path):
    path = _captions(tmp_path, None, "раз два три четыре")
    top_line = _row(path, _read("раз два", 0.17, 0.22))  # нижняя строка на лице не прочитана
    assert top_line["verdict"] == qa.FAIL and top_line["data"]["unread"]
    both = _read("раз два", 0.17, 0.22)
    both[0]["lines"].append({"text": "три", "box": [0.2, 0.23, 0.8, 0.26]})
    partly = _row(path, both)  # три слова из четырёх: где четвёртое — неизвестно
    assert partly["verdict"] == qa.UNCHECKED and partly["data"]["partial"]
    both[0]["lines"].append({"text": "четыре", "box": [0.2, 0.27, 0.8, 0.30]})
    assert _row(path, both)["verdict"] == qa.PASS


def test_an_unboxed_short_second_line_left_unread_is_not_a_pass(tmp_path):
    row = _row(_captions(tmp_path, None, "раз два три"), _read("раз два", 0.17, 0.22))
    assert row["verdict"] == qa.UNCHECKED and "не целиком" in row["details"][0]


def test_an_srt_cue_shown_in_portions_counts_as_read_by_one_line(tmp_path):
    path = tmp_path / "x.srt"
    text = "раз два три четыре пять шесть семь восемь"
    path.write_text(f"1\n00:00:00,000 --> 00:00:04,000\n{text}\n", encoding="utf-8")
    row = _row(path, _read("раз два три", 0.17, 0.22))
    assert row["verdict"] == qa.PASS, row["details"]
    assert _row(path, _read("раз два три", 0.55, 0.65))["verdict"] == qa.FAIL
    silent = [{"frame": 30, "face": _face(MIDDLE), "lines": []}]
    assert _row(path, silent)["data"]["unread"] == [{"t": 1.0, "text": text}]


def test_acceptance_closes_the_face_from_the_hairline_down_not_the_hair(tmp_path):
    # лицо MIDDLE: волосы с 0,34 высоты кадра, лоб — с 0,364
    silent = [{"frame": 30, "face": _face(MIDDLE), "lines": []}]
    assert _row(_captions(tmp_path, [0.30, 0.355]), silent)["verdict"] == qa.PASS
    assert _row(_captions(tmp_path, [0.30, 0.375]), silent)["verdict"] == qa.FAIL


def test_without_subs_and_without_read_text_the_face_row_is_not_a_pass(tmp_path):
    silent = [{"frame": 30, "face": _face(MIDDLE), "lines": []}]
    row = qa.face_row(silent, 30.0, None, [], TOL)
    assert row["verdict"] == qa.UNCHECKED and "--subs" in row["details"][0] and not row["blocking"]
    # текста не заказывали (субтитры «без», титра нет): сведения есть, закрывать нечем
    path = tmp_path / "captions.json"
    path.write_text(json.dumps({"words": [], "groups": [], "hook": None}), encoding="utf-8")
    assert _row(path, silent)["verdict"] == qa.PASS


@needs_vision
def test_the_worker_reads_text_with_boxes_from_the_top_left(tmp_path):
    font = next(f for f in qa.FONT_CANDIDATES if Path(f).is_file())
    image = tmp_path / "a.jpg"
    draw = f"drawtext=fontfile={font}:text='Привет мир':fontsize=90:fontcolor=white:x=200:y=300"
    subprocess.run(
        [PATHS["ffmpeg"], "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=1080x1920",
         "-vf", draw, "-frames:v", "1", str(image)],
        check=True,
    )  # fmt: skip
    (read,) = vision.analyze(PATHS, [image], text=True)
    assert read["face"] is None
    (line,) = read["lines"]
    assert "Привет" in line["text"] and 0.13 < line["box"][1] < line["box"][3] < 0.24


# --- настоящая запись (вне git) ------------------------------------------------------------------


@needs_vision
@pytest.mark.skipif(not (RUNS_CUT / "rough.mp4").is_file(), reason="нет копии нарезки IMG_8388 в runs/")  # floor-ok: запись владельца вне git, поведение проверено и без неё
def test_ac_2_1_draft_of_the_real_recording_keeps_the_face_open(tmp_path):
    res = assemble.run_assemble(
        PATHS, RUNS_CUT, tmp_path / "reel.mp4",
        req=request.load(RUNS_CUT.parent / "request.md"), work_root=tmp_path,
    )  # fmt: skip
    row = _check(res, tmp_path / "work")
    assert row["verdict"] == qa.PASS, row["details"]
    # и без рамок раскладки, по одному прочитанному с ролика
    captions = Path(res["captions"])
    bare = [qa.Shown(s.start, s.end, s.words, s.text, None, s.title) for s in qa.read_shown(captions)]
    video = Path(res["reel"])
    read_only = qa.check_face(
        PATHS, video, probe.probe(PATHS, video), tmp_path / "work", qa.read_own_text(captions), bare, TOL
    )
    assert read_only["data"]["covered"] == [], read_only["details"]


@needs_vision
@pytest.mark.skipif(not (OLD_DRAFT / "draft.mp4").is_file(), reason="нет черновика v0.2.0 в runs/")  # floor-ok: ролик владельца вне git, FAIL проверен и без него
def test_ac_2_2_the_old_draft_of_the_real_recording_fails(tmp_path):
    captions = OLD_DRAFT / "captions.json"
    video = OLD_DRAFT / "draft.mp4"
    row = qa.check_face(
        PATHS, video, probe.probe(PATHS, video), tmp_path, qa.read_own_text(captions),
        qa.read_shown(captions), TOL,
    )  # fmt: skip
    assert row["verdict"] == qa.FAIL and len(row["data"]["covered"]) > 30
    assert row["details"][0].startswith("с 0,00 с")


def test_frames_of_a_five_minute_reel_are_extracted_by_number(tmp_path):
    video = tmp_path / "long.mp4"
    subprocess.run(
        [PATHS["ffmpeg"], "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=64x64:r=30:d=300",
         "-pix_fmt", "yuv420p", str(video)],
        check=True,
    )  # fmt: skip
    numbers = vision.sample_numbers(9000, 15, [8999])
    assert len(vision.extract(PATHS, video, numbers, tmp_path / "frames")) == len(numbers) == 601
