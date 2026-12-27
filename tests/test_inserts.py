"""AC-4.1–4.7, 4.9: `inserts.yaml` — перебивки и скриншоты режима «динамика».

Ролики синтетические: картинка `testsrc2` со звуком, вставки нарисованы ffmpeg, слова заданы здесь.
Рендер Remotion и Vision настоящие там, где проверяется готовый кадр.
"""

import array
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from harness import (
    assemble,
    cli,
    config,
    inserts,
    placement,
    probe,
    qa,
    reel,
    request,
    timeline,
    transcribe,
    vision,
    zoom,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cut import _doc, make_iphone_like, needs_media
from test_face import _assemble, _face, _seen, needs_render, needs_vision
from test_measure import WHISPER_WORDS
from test_reel import _studio, fake_transcribe

PATHS = config.load_paths()
TOL = config.load_tolerances()
FPS = 30
MAX_S = float(TOL["dynamics"]["max_static_s"])
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
TEXT = ("сегодня покажу как монтировать ролики быстро. Берём запись телефона, режем паузы, ставим "
        "субтитры крупно. Готовый черновик смотрит владелец.")  # fmt: skip
WORDS = [{"w": w, "start": i * 0.5, "end": i * 0.5 + 0.45} for i, w in enumerate(TEXT.split())]
DYNAMIC = "язык: ru\nрежим: динамика\n"
BT709 = ["-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
         "-color_trc", "bt709", "-color_range", "tv"]  # fmt: skip


def _ffmpeg(*args: str) -> None:
    subprocess.run([PATHS["ffmpeg"], "-v", "error", "-y", *args], check=True, stdin=subprocess.DEVNULL)


def _image(path: Path, color: str = "0xd03030", size: str = "1080x1920") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ffmpeg("-f", "lavfi", "-i", f"color=c={color}:s={size}", "-frames:v", "1", str(path))
    return path


def _video(path: Path, seconds: float, *, size: str = "1920x1080", rate: int = 60) -> Path:
    """Горизонтальная перебивка со своим громким звуком."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _ffmpeg("-f", "lavfi", "-i", f"testsrc2=s={size}:r={rate}:d={seconds}", "-f", "lavfi", "-i",
            f"anoisesrc=a=0.9:d={seconds}", "-vf", "negate", *BT709, "-c:a", "aac", "-shortest",
            str(path))  # fmt: skip
    return path


def _page(path: Path, lines: list[str]) -> Path:
    """«Скриншот»: светлая страница с текстом."""
    path.parent.mkdir(parents=True, exist_ok=True)
    draw = []
    for i, line in enumerate(lines):
        text = path.parent / f"{path.stem}-{i}.txt"
        text.write_text(line, encoding="utf-8")
        draw.append(f"drawtext=fontfile={FONT}:textfile={text}:fontsize=64:fontcolor=0x141414:"
                    f"x=80:y={120 + 150 * i}")  # fmt: skip
    _ffmpeg("-f", "lavfi", "-i", "color=c=0xf4f2ec:s=1080x1100", "-vf", ",".join(draw),
            "-frames:v", "1", str(path))  # fmt: skip
    return path


def _plan_file(folder: Path, *entries: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rows = ["вставки:"] + [
        "  - " + "\n    ".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in e.items())
        for e in entries
    ]
    (folder / inserts.FILE_NAME).write_text("\n".join(rows) + "\n", encoding="utf-8")


def _broll(phrase: str, file: str, **extra) -> dict:
    return {"вид": "перебивка", "фраза": phrase, "файл": file, **extra}


def _insert(phrase: str, *, n: int = 1, occurrence: int | None = None, duration: float = 2.0,
            source_s: float | None = None) -> inserts.Insert:  # fmt: skip
    return inserts.Insert(n, inserts.BROLL, phrase, occurrence, Path(f"{n}.mp4"), duration, None,
                          source_s is not None, source_s)  # fmt: skip


def _place(items, words=WORDS, total=600, cuts=()):
    return inserts.place(items, words, FPS, total, list(cuts), round(zoom.MIN_GAP_S * FPS), MAX_S)


def _cut_dir(folder: Path, seconds: int = 10, words=WORDS) -> Path:
    cut_dir = folder / "cut"
    cut_dir.mkdir(parents=True, exist_ok=True)
    _ffmpeg("-f", "lavfi", "-i", f"testsrc2=s=1080x1920:r=30:d={seconds}", "-f", "lavfi", "-i",
            f"sine=frequency=330:duration={seconds}", *BT709, "-c:a", "aac",
            str(cut_dir / "rough.mp4"))  # fmt: skip
    (cut_dir / "words.cut.json").write_text(
        json.dumps({"language": "ru", "full": True, "words": words}), encoding="utf-8"
    )
    return cut_dir


def _build(folder: Path, cut_dir: Path, monkeypatch=None, faces=None, head: str = DYNAMIC) -> dict:
    """`run_assemble` папки ролика `folder`; `faces` — подставные ответы Vision."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "request.md").write_text(head, encoding="utf-8")
    if monkeypatch is not None:
        monkeypatch.setattr(vision, "video_frames", faces or _seen((0, (0.35, 0.6))))
    res = assemble.run_assemble(
        PATHS, cut_dir, folder / "out" / "reel.mp4", req=request.load(folder / "request.md"),
        cache_dir=folder / "cache",
    )  # fmt: skip
    res["doc"] = timeline.load(Path(res["timeline"]))
    res["captions_doc"] = json.loads(Path(res["captions"]).read_text(encoding="utf-8"))
    res["report_text"] = Path(res["report"]).read_text(encoding="utf-8")
    return res


def _copy_render(paths, props, public, dest, work):
    for item in props.get("inserts") or []:
        assert (public / item["src"]).is_file()
    shutil.copyfile(public / props["videoSrc"], dest)


# --- AC-4.1: место по фразе ------------------------------------------------------------------------


def test_ac_4_1_the_insert_starts_on_the_first_word_of_the_phrase():
    words = [{**w, "start": w["start"] + 0.017} for w in WORDS]
    placed, lost, _ = _place([_insert("режем паузы")], words)
    assert not lost and placed[0].start == round(words[9]["start"] * FPS) == 136
    assert placed[0].end == placed[0].start + 60


@pytest.mark.parametrize(
    "phrase",
    ["Режем, паузы!", "режем пауза", "режемпаузы", "режем паузы"],
)
def test_the_phrase_tolerates_punctuation_case_and_small_recognition_errors(phrase):
    placed, lost, _ = _place([_insert(phrase)])
    assert not lost and placed[0].start == 135, lost


def test_a_missing_phrase_names_the_insert_and_the_closest_words():
    _, lost, _ = _place([_insert("режем огурцы на салат")])
    assert "вставка 1 (перебивка, «режем огурцы на салат»): такой фразы в речи нет" in lost[0]
    assert "ближайшая похожая — «" in lost[0] and "режем паузы" in lost[0]


def test_a_repeated_phrase_takes_the_first_and_the_number_picks_another():
    words = [{"w": w, "start": i * 1.0, "end": i + 0.5} for i, w in enumerate(["раз", "стоп", "два", "три", "раз", "стоп"])]
    first, _, notes = _place([_insert("раз стоп")], words)
    second, _, quiet = _place([_insert("раз стоп", occurrence=2)], words)
    assert (first[0].start, second[0].start) == (0, 120)
    assert "фраза звучит 2 раза" in notes[0] and "номер" in notes[0] and not quiet
    _, lost, _ = _place([_insert("раз стоп", occurrence=3)], words)
    assert "вхождения 3 нет" in lost[0]


def test_a_video_shorter_than_asked_ends_with_the_file():
    placed, _, notes = _place([_insert("режем паузы", duration=3.0, source_s=1.5)])
    assert placed[0].end - placed[0].start == 45 and "видео короче" in notes[0]


def test_the_end_moves_to_a_nearby_cut_so_the_face_does_not_flash():
    placed, _, notes = _place([_insert("режем паузы")], cuts=[225])
    assert placed[0].end == 225 and "конец перенесён" in notes[0]
    # вторая вставка через 15 кадров после первой: первая дотягивается до неё
    placed, _, _ = _place([_insert("режем паузы", duration=1.5), _insert("крупно", n=2, duration=1.0)])
    assert placed[0].end == placed[1].start == 195


@needs_media
def test_ac_4_1_the_start_follows_the_word_after_set_changed_the_cut(tmp_path, monkeypatch):
    fake_transcribe(monkeypatch)
    monkeypatch.setattr(assemble, "render", _copy_render)
    monkeypatch.setattr(vision, "video_frames", _seen((0, None)))
    monkeypatch.setattr(qa, "check_face", lambda *a, **k: qa._face_row("лица нет", qa.INFO, []))
    folder, _ = _studio(tmp_path, "язык: ru\nрежим: динамика\nroll a: {roll}\n")
    _image(folder / "a.png")
    _plan_file(folder, _broll("очень важная короткая", "a.png"))
    starts = []
    for sets in ([], ["pause_keep_s=0.05"]):
        res = reel.run_reel(PATHS, folder, sets=sets)
        assert res["version"], res["lines"]
        words = assemble.clean_words(json.loads((folder / "work/cut/words.cut.json").read_text("utf-8")))
        word = next(w for i, w in enumerate(words) if w["w"] == "очень" and words[i + 2]["w"] == "короткая")
        doc = timeline.load(folder / "out" / f"v{res['version']}" / timeline.FILE_NAME)
        (item,) = doc["layers"]["inserts"]
        assert abs(item["startFrame"] - word["start"] * FPS) <= 1
        starts.append(item["startFrame"])
    assert starts[0] != starts[1], "--set не изменил нарезку: тест ничего не проверил"


# --- AC-4.2: отказ до рендера и до траты версии ---------------------------------------------------


def _refused(folder: Path, monkeypatch, *, words_needed: bool) -> str:
    def forbidden(*a, **k):
        raise AssertionError("этого шага быть не должно")

    monkeypatch.setattr(assemble, "render", forbidden)
    monkeypatch.setattr(vision, "video_frames", forbidden)
    if not words_needed:
        monkeypatch.setattr(reel.ingest, "ingest", forbidden)
        monkeypatch.setattr(transcribe, "prepare", forbidden)
    res = reel.run_reel(PATHS, folder)
    assert res["code"] == 2 and res["version"] is None, res["lines"]
    assert not (folder / "out").exists()
    return "\n".join(res["lines"])


@needs_media
@pytest.mark.parametrize(
    ("entry", "want"),
    [
        (_broll("это", "нет.mp4"), ["вставка 1 (перебивка)", "нет.mp4 нет"]),
        (_broll("это", "broken.mp4"), ["broken.mp4 не читается"]),
        (_broll("это", "a.png", длительность=5), ["разбейте на две"]),
        (_broll("это", "a.png", длительность=0.5), ["меньше 1 с"]),
        (_broll("это", "a.png", цвет="red"), ["незнакомое поле «цвет»"]),
        ({"вид": "мем", "фраза": "это", "файл": "a.png"}, ["вид «мем»"]),
        (_broll("это", "a.png", маркер="это"), ["только у скриншота"]),
        ({"вид": "скриншот", "фраза": "это", "файл": "broken.mp4"}, ["для вида «скриншот»"]),
    ],
)
def test_ac_4_2_a_bad_file_is_refused_before_ingest(tmp_path, monkeypatch, entry, want):
    fake_transcribe(monkeypatch)
    folder, _ = _studio(tmp_path, "язык: ru\nрежим: динамика\nroll a: {roll}\n")
    _image(folder / "a.png")
    (folder / "broken.mp4").write_bytes(b"not a video")
    _plan_file(folder, entry)
    text = _refused(folder, monkeypatch, words_needed=False)
    assert all(w in text for w in want), text


@needs_media
@pytest.mark.parametrize(
    ("entries", "want"),
    [
        ([_broll("купил слона вчера", "a.png")], ["вставка 1", "такой фразы в речи нет"]),
        (
            [_broll("сегодня покажу", "a.png"), _broll("покажу монтаж", "a.png")],
            ["вставка 1 (перебивка, «сегодня покажу»)", "вставка 2 (перебивка, «покажу монтаж»)", "пересекаются"],
        ),
    ],
)
def test_ac_4_2_a_phrase_problem_spends_no_version_and_does_not_render(tmp_path, monkeypatch, entries, want):
    fake_transcribe(monkeypatch)
    folder, _ = _studio(tmp_path, "язык: ru\nрежим: динамика\nroll a: {roll}\n")
    _image(folder / "a.png")
    _plan_file(folder, *entries)
    text = _refused(folder, monkeypatch, words_needed=True)
    assert all(w in text for w in want), text


def test_ac_4_2_assemble_refuses_a_bad_inserts_file_with_code_2(tmp_path, capsys):
    for name in ("rough.mp4", "words.cut.json"):
        (tmp_path / name).write_bytes(b"0")
    (tmp_path / "request.md").write_text(DYNAMIC, encoding="utf-8")
    (tmp_path / inserts.FILE_NAME).write_text("вставки: [:", encoding="utf-8")
    code = cli.main(["assemble", str(tmp_path), "--request", str(tmp_path / "request.md")])
    assert code == 2 and "inserts.yaml не прочитался" in capsys.readouterr().err


def test_the_head_mode_does_not_read_the_file(tmp_path, monkeypatch):
    (tmp_path / "h").mkdir()
    (tmp_path / "h" / inserts.FILE_NAME).write_text("это не yaml: [", encoding="utf-8")
    res = _assemble(tmp_path / "h", monkeypatch, _seen((0, None)))
    assert "inserts.yaml не читается: режим «голова»" in res["report_text"]
    assert res["timeline_doc"]["layers"]["inserts"] == [] and "inserts" not in res["captions_doc"]


def test_dynamics_without_the_file_reports_no_inserts(tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "render", _copy_render)
    res = _build(tmp_path, _cut_dir(tmp_path), monkeypatch)
    assert "- Вставок нет" in res["report_text"] and res["doc"]["layers"]["inserts"] == []


# --- слой таймлайна: крупность, субтитры, события -------------------------------------------------


@needs_media
def test_captions_split_at_the_edges_and_stand_low_only_over_the_insert(tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "render", _copy_render)
    cut_dir = _cut_dir(tmp_path)
    _image(tmp_path / "r" / "a.png")
    _plan_file(tmp_path / "r", _broll("запись телефона", "a.png", длительность=2.3))
    # лицо внизу: вне вставки субтитры над головой
    res = _build(tmp_path / "r", cut_dir, monkeypatch, _seen((0, (0.45, 0.75))))
    plain = _build(tmp_path / "plain", cut_dir, monkeypatch, _seen((0, (0.45, 0.75))))
    (item,) = res["doc"]["layers"]["inserts"]
    a, b = item["startFrame"], item["endFrame"]
    low = round(assemble.caption_bottom_px(84, 0.75), 1)
    groups = res["doc"]["layers"]["subtitles"]
    inside = [g for g in groups if g["startFrame"] < b and g["endFrame"] > a]
    # обрезок группы у начала вставки выброшен: подпись не гаснет, а держится на прежнем месте
    held = [g for g in inside if g["startFrame"] < a]
    assert all(g["endFrame"] - a <= round(assemble.PAUSE_BREAK_S * FPS) and g["bottomPx"] > low for g in held)
    own = [g for g in inside if g not in held]
    assert own and all(g["endFrame"] <= b and g["bottomPx"] == low for g in own)
    assert all(g["bottomPx"] > low for g in groups if g not in inside), "после вставки место прежнее"
    said = {w["text"] for g in groups for w in g["words"]}
    assert said == {w["text"] for g in plain["doc"]["layers"]["subtitles"] for w in g["words"]}
    assert any(g["endFrame"] == a or g["startFrame"] == b for g in groups)
    assert res["captions_doc"]["inserts"] == [{"start": a / FPS, "end": b / FPS}]
    under = [x for x in res["doc"]["places"] if x["startFrame"] < b and x["endFrame"] > a]
    assert [(x["startFrame"], x["endFrame"], x["place"]) for x in under] == [(a, b, "внизу, поверх вставки")]
    assert f"внизу, поверх вставки, {qa.span(a / FPS, b / FPS)}" in res["report_text"]


@needs_media
def test_the_zoom_does_not_change_under_an_insert_and_keeps_its_distance(tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "render", _copy_render)
    _image(tmp_path / "r" / "a.png")
    _plan_file(tmp_path / "r", _broll("берём запись", "a.png", длительность=4))
    res = _build(tmp_path / "r", _cut_dir(tmp_path), monkeypatch)
    doc = res["doc"]
    (item,) = doc["layers"]["inserts"]
    a, b = item["startFrame"], item["endFrame"]
    starts = [z["startFrame"] for z in doc["layers"]["zooms"]][1:]
    assert b in starts and not [n for n in starts if a - 36 < n < b or b < n < b + 36]
    events = timeline.events(doc, TOL["dynamics"]["min_scale_step"])
    assert [e["frame"] for e in events if e["kind"] == timeline.INSERT] == [a, b]
    assert not [e for e in events if e["kind"] != timeline.INSERT and a <= e["frame"] <= b]


# --- AC-4.6, AC-4.9: приёмка ----------------------------------------------------------------------


def _captions(path: Path, inserted: list[dict]) -> Path:
    path.write_text(
        json.dumps(
            {
                "groups": [{"start": 0.0, "end": 4.0, "text": "режем паузы", "box": [0.66, 0.72]}],
                "hook": None,
                "inserts": inserted,
                "words": [],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_ac_4_6_the_face_is_not_checked_where_an_insert_covers_the_head(tmp_path):
    face = {**_face((0.55, 0.9)), "box": [0.1, 0.55, 0.9, 0.9]}
    frames = [{"frame": n, "face": face, "lines": []} for n in (30, 60)]
    frames.append({"frame": 100, "face": {**_face((0.2, 0.4)), "box": [0.3, 0.2, 0.7, 0.4]},
                   "lines": [{"text": "режем паузы", "box": [0.2, 0.67, 0.8, 0.71]}]})  # fmt: skip

    def row(inserted: list[dict]) -> dict:
        path = _captions(tmp_path / f"{len(inserted)}.json", inserted)
        return qa.face_row(frames, FPS, qa.read_own_text(path), qa.read_shown(path), TOL)

    assert row([])["verdict"] == qa.FAIL
    covered = row([{"start": 1.0, "end": 3.0}])
    assert covered["verdict"] == qa.PASS and "из 1 кадров" in covered["ours"]


def _ocr(*lines: tuple[float, str, float, float]) -> dict:
    return {"ocr": True, "frames": [{"t": t, "lines": [{"text": x, "box": [0.1, a, 0.9, b]}]} for t, x, a, b in lines]}


def test_ac_4_9_screenshot_text_outside_the_zone_is_other_text(tmp_path):
    frames = _ocr((2.0, "режем паузы", 0.82, 0.86), (2.0, "режем паузы", 0.67, 0.71))
    own = qa.read_own_text(_captions(tmp_path / "c.json", [{"start": 1.0, "end": 3.0}]))
    zone, other = qa.zone_rows(frames, "", TOL, own)
    assert zone["verdict"] == qa.PASS and "0 из 1" in zone["ours"]
    assert other["id"] == "safe_zone_other" and "1 из 1" in other["ours"]
    # без вставки та же строка — наша подпись вне зоны
    bare = qa.read_own_text(_captions(tmp_path / "d.json", []))
    assert qa.zone_rows(frames, "", TOL, bare)[0]["verdict"] == qa.FAIL


def test_a_lost_insert_is_a_fail_row_naming_it(tmp_path, monkeypatch):
    """Второй проход сменил нарезку и фразы больше нет: не исключение, а FAIL в отчёте."""
    monkeypatch.setattr(assemble, "render", _copy_render)
    _image(tmp_path / "r" / "a.png")
    _plan_file(tmp_path / "r", _broll("купил слона", "a.png"))
    res = _build(tmp_path / "r", _cut_dir(tmp_path), monkeypatch)
    assert "Вставка не поставлена: вставка 1 (перебивка, «купил слона»)" in res["report_text"]
    (row,) = qa.inserts_row(Path(res["reel"]))
    assert row["verdict"] == qa.FAIL and row["blocking"] and "купил слона" in row["details"][0]


def test_two_far_faces_are_named_as_the_reason_of_no_zoom():
    main = {**_face((0.3, 0.6)), "box": [0.7, 0.3, 0.95, 0.6]}
    second = {**_face((0.3, 0.6)), "box": [0.02, 0.3, 0.2, 0.6]}
    faces = [{"frame": n, "face": main, "others": [second], "lines": []} for n in range(0, 600, 15)]
    _, notes = assemble.plan_zooms(TOL, FPS, 600, [(0, 600)], [], faces, [])
    assert "два лица далеко друг от друга" in notes[-1] and "слишком крупно" not in "".join(notes)


# --- AC-4.4: приведение ----------------------------------------------------------------------------


@needs_media
@pytest.mark.parametrize("kind", ["hdr", "landscape"])
def test_ac_4_4_hdr_60_fps_and_landscape_become_a_full_vertical_sdr_clip(tmp_path, kind):
    if kind == "hdr":
        src = make_iphone_like(tmp_path / "iphone.mov")
    else:
        src = _video(tmp_path / "wide.mp4", 2.0)
    item = inserts.Insert(1, inserts.BROLL, "а", None, src, 2.0, None, True, 2.0)
    before = src.stat().st_mtime_ns
    out = inserts.prepare(PATHS, item, tmp_path / "cache", MAX_S)
    info = probe.probe(PATHS, out)
    assert (info["width"], info["height"], info["fps"]) == (1080, 1920, 30)
    assert info["pix_fmt"] == "yuv420p" and info["color_transfer"] == "bt709" and not info["has_audio"]
    stamp = out.stat().st_mtime_ns
    assert inserts.prepare(PATHS, item, tmp_path / "cache", MAX_S) == out and out.stat().st_mtime_ns == stamp
    assert src.stat().st_mtime_ns == before


# --- AC-4.7: распознавание не повторяется ----------------------------------------------------------


@needs_media
def test_ac_4_7_plan_then_run_recognizes_once_and_plan_keeps_the_owners_file(tmp_path, monkeypatch):
    calls: list[str] = []
    real_prepare = transcribe.prepare
    fake_transcribe(monkeypatch)
    fake_prepare = transcribe.prepare

    def prepare(paths, video, work_dir, **kw):  # исходник и rough.mp4 — через настоящие рабочие папки
        return (fake_prepare if video.name == "draft.mp4" else real_prepare)(paths, video, work_dir, **kw)

    def whisper(paths, script, args, cwd, timeout):
        staged = Path(args[0])
        calls.append(staged.name)
        doc = _doc(WHISPER_WORDS, "ru")
        staged.with_name(staged.stem + ".words.json").write_text(json.dumps(doc), encoding="utf-8")
        return ""

    monkeypatch.setattr(transcribe, "prepare", prepare)
    monkeypatch.setattr(transcribe, "_run", whisper)
    monkeypatch.setattr(assemble, "render", _copy_render)
    monkeypatch.setattr(vision, "video_frames", _seen((0, None)))
    monkeypatch.setattr(qa, "check_face", lambda *a, **k: qa._face_row("лица нет", qa.INFO, []))
    folder, _ = _studio(tmp_path, "язык: ru\nрежим: динамика\nroll a: {roll}\n")

    assert cli.main(["reel", "plan", "--dir", str(folder)]) == 0
    target = folder / inserts.FILE_NAME
    assert "\nвставки:\n# - вид: перебивка" in target.read_text(encoding="utf-8") and not (folder / "out").exists()
    assert inserts.load(PATHS, folder, MAX_S) == []
    assert calls == ["source.mp4", "rough.mp4"]

    _image(folder / "a.png")
    _plan_file(folder, _broll("очень важная короткая", "a.png"))
    mine = target.read_text(encoding="utf-8")
    again = reel.run_plan(PATHS, folder)
    assert again["code"] == 0 and target.read_text(encoding="utf-8") == mine
    assert any("Привет друзья," in line for line in again["lines"])
    assert any("вставка 1 (перебивка" in line for line in again["lines"])
    res = reel.run_reel(PATHS, folder)
    assert res["version"] == 1, res["lines"]
    assert calls == ["source.mp4", "rough.mp4"]


# --- настоящий рендер: звук, кадр, статика, маркер -------------------------------------------------


def _pcm(video: Path, out: Path) -> array.array:
    _ffmpeg("-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", str(out))
    return array.array("h", out.read_bytes())


def _rgb(video: Path, frame: int, out: Path) -> bytes:
    _ffmpeg("-i", str(video), "-vf", f"select=eq(n\\,{frame}),format=rgb24", "-frames:v", "1",
            "-f", "rawvideo", str(out))  # fmt: skip
    return out.read_bytes()


def _pixel(data: bytes, x: int, y: int) -> tuple[int, int, int]:
    at = (y * 1080 + x) * 3
    return data[at], data[at + 1], data[at + 2]


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("inserts")
    cut_dir = _cut_dir(tmp)
    folder = tmp / "r"
    _video(folder / "wide.mp4", 3.0)
    _page(folder / "page.png", ["Қазақша мәтін бар", "Движение помогает голове", "Ставим паузы"])
    _plan_file(
        folder,
        _broll("как монтировать", "wide.mp4", длительность=2),
        {"вид": "скриншот", "фраза": "режем паузы", "файл": "page.png", "длительность": 3,
         "маркер": "Қазақша мәтін"},
    )  # fmt: skip
    mp = pytest.MonkeyPatch()
    # без звуков появления: AC-4.3 сравнивает голос с роликом без вставок
    with_inserts = _build(folder, cut_dir, mp, head=DYNAMIC + "звуки: без\n")
    bare = _build(tmp / "bare", cut_dir, mp)
    mp.undo()
    return {"tmp": tmp, "cut": cut_dir, "with": with_inserts, "bare": bare}


@needs_media
@needs_render
@needs_vision
def test_ac_4_3_the_voice_under_an_insert_with_its_own_sound_is_the_same(rendered):
    tmp = rendered["tmp"]
    a = _pcm(Path(rendered["with"]["reel"]), tmp / "a.pcm")
    b = _pcm(Path(rendered["bare"]["reel"]), tmp / "b.pcm")
    assert len(a) == len(b) and max(abs(x - y) for x, y in zip(a, b)) <= 50
    words = [rendered[k]["captions_doc"]["words"] for k in ("with", "bare")]
    assert words[0] == words[1]
    assert rendered["with"]["loudness"] == rendered["bare"]["loudness"]


@needs_media
@needs_render
@needs_vision
def test_ac_4_4_and_4_5_the_rendered_inserts_fill_the_frame_and_mark_the_words(rendered):
    res, tmp = rendered["with"], rendered["tmp"]
    video = Path(res["reel"])
    info = probe.probe(PATHS, video)
    assert (info["width"], info["height"], info["fps"]) == (1080, 1920, 30)
    broll, shot = res["doc"]["layers"]["inserts"]
    frame = _rgb(video, broll["startFrame"] + 30, tmp / "b.rgb")
    for x, y in ((2, 2), (1077, 2), (2, 1917), (1077, 1917)):
        assert max(_pixel(frame, x, y)) > 40, "поля по краям"

    # маркер — на нижней трети нет, на первой строке страницы есть
    (rect,) = shot["markers"]
    assert rect["top"] < 0.2 and rect["left"] < 0.12 and 0.3 < rect["width"] < 0.6 and shot["blend"] == "multiply"
    last = shot["endFrame"] - shot["startFrame"] - 1
    frame = _rgb(video, shot["endFrame"] - 1, tmp / "s.rgb")
    box, zoom_to = shot["box"], shot["zoomTo"]
    assert last > 12 and box["width"] * zoom_to == pytest.approx(1080, abs=1)

    def yellow(fx: float, fy: float) -> int:
        cx = box["left"] + box["width"] / 2
        cy = box["top"] + box["height"] * shot.get("zoomOrigin", 0.5)
        x = cx + (box["left"] + fx * box["width"] - cx) * zoom_to
        y = cy + (box["top"] + fy * box["height"] - cy) * zoom_to
        hits = 0
        for dx in range(0, 60, 3):
            r, g, b = _pixel(frame, int(x) + dx, int(y))
            hits += r > 170 and g > 140 and b < 110
        return hits

    assert yellow(rect["left"], rect["top"] + 0.05 * rect["height"]) >= 10
    assert yellow(rect["left"] + rect["width"] * 0.8, rect["top"] + 0.05 * rect["height"]) >= 10
    assert yellow(rect["left"], 0.9) == 0


@needs_media
@needs_render
@needs_vision
def test_the_edges_of_the_inserts_are_confirmed_by_the_reel(rendered, tmp_path):
    res = rendered["with"]
    video = Path(res["reel"])
    (row,) = qa.static_row(PATHS, video, probe.probe(PATHS, video), tmp_path / "w", "динамика", TOL)
    edges = [e for e in row["data"]["events"] if e["kind"] == timeline.INSERT]
    assert len(edges) == 4 and all(e["seen"] for e in edges), row["details"]
    assert row["verdict"] == qa.PASS, row["details"]
    assert qa.inserts_row(video) == []

    # таймлайн обещает вставки, а в ролике их нет
    lying = tmp_path / "lying"
    lying.mkdir()
    shutil.copyfile(rendered["bare"]["reel"], lying / "reel.mp4")
    shutil.copyfile(res["timeline"], lying / timeline.FILE_NAME)
    (row,) = qa.static_row(
        PATHS, lying / "reel.mp4", probe.probe(PATHS, video), tmp_path / "w2", "динамика", TOL
    )
    assert row["verdict"] == qa.FAIL
    assert any("вставка из таймлайна в ролике не видна" in d for d in row["details"]), row["details"]


@needs_media
@needs_vision
def test_ac_4_5_a_marker_reads_kazakh_letters_loosely_and_a_missing_one_is_a_note(tmp_path, monkeypatch):
    page = _page(tmp_path / "r" / "page.png", ["Өзің үшін қозғал", "Жүгіру — денсаулық"])
    (read,) = vision.analyze(PATHS, [page], text=True, words=True)
    for phrase, row in (("Өзің үшін қозғал", 0), ("денсаулық", 1)):
        (rect,) = inserts.marker_rects(read["lines"], phrase)
        assert abs(rect["top"] - (120 + 150 * row) / 1100) < 0.04, (phrase, rect)
    assert inserts.marker_rects(read["lines"], "совсем другое") == []

    monkeypatch.setattr(assemble, "render", _copy_render)
    _plan_file(tmp_path / "r", {"вид": "скриншот", "фраза": "режем паузы", "файл": "page.png",
                                "маркер": "совсем другое"})  # fmt: skip
    res = _build(tmp_path / "r", _cut_dir(tmp_path), monkeypatch)
    assert res["doc"]["layers"]["inserts"][0]["markers"] == []
    assert "на скриншоте не найден, скриншот без маркера" in res["report_text"]


def test_ac_4_5_the_marker_lies_on_the_boxes_of_its_words_line_by_line():
    def line(y: float, *words: str) -> dict:
        boxes = [{"text": w, "box": [0.1 + 0.2 * i, y, 0.28 + 0.2 * i, y + 0.05]} for i, w in enumerate(words)]
        return {"text": " ".join(words), "box": [0.1, y, 0.9, y + 0.05], "words": boxes}

    lines = [line(0.3, "шешіп", "керініздер"), line(0.2, "Козгалыс", "—", "денсаулык")]
    assert inserts.marker_rects(lines, "денсаулық шешіп") == [
        {"left": 0.5, "top": 0.2, "width": 0.18, "height": 0.05},
        {"left": 0.1, "top": 0.3, "width": 0.18, "height": 0.05},
    ]


@needs_media
def test_two_inserts_back_to_back_are_confirmed_by_the_jump_between_them(tmp_path):
    base = tmp_path / "rough.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=1080x1920:r=30:d=4", *BT709, str(base))
    spans = [(30, 60, "red"), (60, 90, "blue")]
    for name, colors in (("both", ["red", "blue"]), ("one", ["red", "red"])):
        boxes = ",".join(
            f"drawbox=c={c}:t=fill:enable='between(n,{a},{b - 1})'" for (a, b, _), c in zip(spans, colors)
        )
        (tmp_path / name).mkdir()
        _ffmpeg("-i", str(base), "-vf", boxes, *BT709, str(tmp_path / name / "reel.mp4"))
        doc = timeline.build(
            fps=FPS, width=1080, height=1920, total_frames=120, base=base, clips=[(str(base), 0, 120)],
            groups=[], hook=None, music=None, mode="динамика",
            inserts=[{"startFrame": a, "endFrame": b, "media": "photo", "file": "x.png"} for a, b, _ in spans],
        )  # fmt: skip
        timeline.save(doc, tmp_path / name / timeline.FILE_NAME)
    seen = {}
    for name in ("both", "one"):
        video = tmp_path / name / "reel.mp4"
        (row,) = qa.static_row(PATHS, video, probe.probe(PATHS, video), tmp_path / "w", "динамика", TOL)
        seen[name] = [(e["frame"], e["seen"]) for e in row["data"]["events"]], row["verdict"]
    assert seen["both"] == ([(30, True), (60, True), (90, True)], qa.PASS)
    assert seen["one"] == ([(30, True), (60, False), (90, True)], qa.FAIL)


# --- находки pro-review 4 и решения по HEIC, высоким скриншотам и краям вставки ---------------------


def _yaml(tmp_path: Path, text: str) -> list:
    (tmp_path / inserts.FILE_NAME).write_text(text, encoding="utf-8")
    return inserts.load(PATHS, tmp_path, MAX_S)


@pytest.mark.parametrize(
    ("text", "key", "line"),
    [
        ("вставки:\n  - вид: перебивка\nвставки: []\n", "вставки", 3),
        ("вставки:\n  - вид: перебивка\n    фраза: а\n    вид: скриншот\n", "вид", 4),
    ],
)
def test_a_repeated_key_is_refused_instead_of_dropping_inserts(tmp_path, text, key, line):
    with pytest.raises(inserts.InsertsError, match=f"ключ «{key}» повторяется \\(строка {line}\\)"):
        _yaml(tmp_path, text)


@needs_media
def test_the_uncommented_example_of_the_template_is_a_list_of_every_kind(tmp_path):
    text = inserts.TEMPLATE.format(max_s=MAX_S)
    assert _yaml(tmp_path, text) == []
    head, example = text.split("\nвставки:\n")
    _video(tmp_path / "inserts" / "desk.mp4", 2.0)
    _image(tmp_path / "inserts" / "page.png")
    for marker in ("# ", "#"):  # и с пробелом, и без
        body = "".join(line.removeprefix(marker) for line in example.splitlines(True))
        found = _yaml(tmp_path, f"{head}\nвставки:\n{body}")
        assert [i.kind for i in found] == list(inserts.KINDS)


def _said(text: str) -> list[dict]:
    return [{"w": w, "start": i * 0.5, "end": i * 0.5 + 0.45} for i, w in enumerate(text.split())]


@pytest.mark.parametrize(
    ("speech", "phrase", "start"),
    [("он режет паузы мы режем паузы", "режем паузы", 60),
     ("я не снимал видео зато мы снимаем видео", "снимаем видео", 90)],
)  # fmt: skip
def test_an_exact_phrase_beats_a_similar_one_said_earlier(speech, phrase, start):
    placed, lost, notes = _place([_insert(phrase)], _said(speech))
    assert not lost and placed[0].start == start and not notes
    _, lost, _ = _place([_insert(phrase, occurrence=2)], _said(speech))
    assert "фраза звучит 1 раз" in lost[0], "похожее не считается вхождением"


def test_a_similar_phrase_is_taken_only_without_an_exact_one_and_is_named():
    placed, lost, notes = _place([_insert("режем паузы")], _said("он режет паузы быстро"))
    assert not lost and placed[0].start == 15
    assert "дословно такой фразы в речи нет" in notes[0] and "режет паузы" in notes[0]


def test_the_marker_takes_the_exact_line_over_a_similar_one_above():
    def line(y: float, *words: str) -> dict:
        boxes = [{"text": w, "box": [0.1 + 0.2 * i, y, 0.28 + 0.2 * i, y + 0.05]} for i, w in enumerate(words)]
        return {"text": " ".join(words), "box": [0.1, y, 0.9, y + 0.05], "words": boxes}

    lines = [line(0.2, "он", "режет", "паузы"), line(0.5, "мы", "режем", "паузы")]
    loose: list[str] = []
    (rect,) = inserts.marker_rects(lines, "режем паузы", loose)
    assert rect["top"] == 0.5 and loose == []
    (rect,) = inserts.marker_rects(lines[:1], "режем паузы", loose)
    assert rect["top"] == 0.2 and loose == ["режет паузы"]


def test_the_end_moves_to_the_end_of_the_reel_so_the_face_does_not_flash():
    placed, _, notes = _place([_insert("режем паузы", duration=1.5)], total=200)
    assert (placed[0].start, placed[0].end) == (135, 200)
    assert "конец перенесён" in notes[0] and len(notes) == 1


@pytest.mark.parametrize(
    ("items", "kwargs", "want"),
    [
        ([_insert("режем паузы", source_s=2.0)], {"total": 210}, "план после вставки всего 0.50 с (до конца ролика)"),
        ([_insert("режем паузы", source_s=2.0)], {"cuts": [210]}, "после вставки всего 0.50 с (до склейки)"),
        (
            [_insert("режем паузы", source_s=2.0), _insert("крупно", n=2)],
            {"words": [*WORDS[:13], {"w": "крупно", "start": 7.0, "end": 7.4}]},
            "после вставки всего 0.50 с (до следующей вставки)",
        ),
        ([_insert("режем паузы")], {"cuts": [120]}, "план перед вставкой всего 0.50 с (от склейки)"),
        ([_insert("покажу")], {}, "план перед вставкой всего 0.50 с (от начала ролика)"),
    ],
)  # fmt: skip
def test_a_gap_that_cannot_be_removed_is_named(items, kwargs, want):
    _, lost, notes = _place(items, **kwargs)
    assert not lost and sum(want in n for n in notes) == 1, notes


def test_an_insert_shorter_than_a_second_at_the_end_is_refused():
    _, lost, _ = _place([_insert("режем паузы")], total=145)
    assert "вставка 1" in lost[0] and "короче 1 с" in lost[0] and "на фразу раньше" in lost[0]
    placed, lost, _ = _place([_insert("режем паузы")], total=165)
    assert not lost and placed[0].end == 165


@needs_media
@pytest.mark.parametrize("name", ["a" * 300 + ".png", "~nosuchuser_zz/a.png", "a\0.png"])
def test_a_strange_path_is_a_named_refusal_not_a_traceback(tmp_path, name):
    _plan_file(tmp_path, _broll("это", name))
    with pytest.raises(inserts.InsertsError, match="вставка 1"):
        inserts.load(PATHS, tmp_path, MAX_S)


def test_the_report_places_under_an_insert_are_low_and_not_hidden():
    places = [placement.Place(0, 90, placement.TOP, False), placement.Place(90, 300, placement.BOTTOM, True)]
    got, hidden = assemble.places_under_inserts(places, [(0, 90)], [(60, 120)], 300)
    assert [(p.start, p.end, p.name, p.covers) for p in got] == [
        (0, 60, placement.TOP, False),
        (60, 120, placement.OVER_INSERT, False),
        (120, 300, placement.BOTTOM, True),
    ]
    assert hidden == [(0, 60)]


def _group(start: int, end: int, *words: str) -> dict:
    return {"startFrame": start, "endFrame": end, "fontSize": 84, "bottomPx": 500.0,
            "words": [{"text": w, "startFrame": start} for w in words]}  # fmt: skip


@pytest.mark.parametrize(
    ("span", "want"),
    [
        ((40, 62), [(62, 90, None)]),  # 2 кадра под вставкой в конце её — группа с края
        ((88, 120), [(60, 88, None)]),  # 2 кадра в начале вставки — группа кончается на краю
        ((40, 88), [(60, 88, placement.BOTTOM)]),  # 2 кадра после вставки
        ((62, 120), [(62, 90, placement.BOTTOM)]),
        ((40, 70), [(60, 70, placement.BOTTOM), (70, 90, None)]),  # оба куска читаются
    ],
)
def test_a_group_is_not_flashed_for_a_few_frames_on_the_other_place(span, want):
    group = _group(60, 90, "аз")
    out = assemble.over_inserts([group], [dict(group)], [span])
    assert [(g["startFrame"], g["endFrame"], g.get("place")) for g in out] == want
    assert all(g["words"] == group["words"] for g in out)


def test_a_tall_screenshot_takes_the_full_width_and_shows_its_top_or_the_marker():
    zone_top, captions_top = 0.15, 1289.0
    box, origin = inserts.shot_box(1179, 2556, zone_top, captions_top)
    assert box["width"] * inserts.ZOOM_END == pytest.approx(1080, abs=0.2)
    assert box["top"] == 288.0 and origin == 0.0

    for y in (0.05, 0.45, 0.72, 0.97):
        mark = {"left": 0.1, "top": y, "width": 0.5, "height": 0.025}
        box, origin = inserts.shot_box(1179, 2556, zone_top, captions_top, [mark])
        assert box["width"] * inserts.ZOOM_END == pytest.approx(1080, abs=0.2)
        for zoom_to in (1.0, inserts.ZOOM_END):
            pivot = box["top"] + origin * box["height"]
            a, b = (pivot + (v - origin) * box["height"] * zoom_to for v in (y, y + 0.025))
            assert 288 - 1 <= a < b <= captions_top - 30, (y, zoom_to, a, b)
        if y < 0.9:  # полосы у самого низа страницы важнее: тогда под ней размытый фон
            assert box["top"] + box["height"] >= captions_top - 0.5, "страница не кончается выше субтитров"
        if 0.4 < y < 0.8:  # продолжение выделенной строки читается над субтитрами
            assert pivot == pytest.approx((288 + captions_top - 40) / 2, abs=15)

    short, origin = inserts.shot_box(1080, 880, zone_top, captions_top)
    assert origin == 0.5 and short["top"] + short["height"] / 2 == pytest.approx((288 + captions_top) / 2, abs=0.1)


def test_captions_get_a_plate_only_over_a_screenshot_they_lie_on():
    def shot(top: float, height: float, media: str = "screenshot") -> dict:
        return {"startFrame": 0, "endFrame": 90, "media": media, "zoomTo": 1.06,
                "box": {"left": 30, "top": top, "width": 1019, "height": height}}  # fmt: skip

    group = {**_group(0, 30, "аз"), "bottomPx": 530.0}
    assert assemble.plate_captions([group], [shot(288, 2000)])[0]["plate"]
    for layer in ([shot(348, 830)], [shot(288, 2000, "video")]):
        assert "plate" not in assemble.plate_captions([group], layer)[0]
    later = {**group, "startFrame": 90, "endFrame": 120}
    assert "plate" not in assemble.plate_captions([later], [shot(288, 2000)])[0]


@needs_media
@needs_render
@needs_vision
def test_the_plate_is_drawn_under_the_captions_on_a_screenshot(rendered):
    res, tmp = rendered["with"], rendered["tmp"]
    shot = res["doc"]["layers"]["inserts"][1]
    group = next(g for g in res["doc"]["layers"]["subtitles"] if g.get("plate"))
    assert shot["startFrame"] <= group["startFrame"] < shot["endFrame"]
    assert not any(g.get("plate") for g in rendered["bare"]["doc"]["layers"]["subtitles"])
    y = int(1920 - group["bottomPx"] - group["fontSize"] * 1.15) - 6  # над буквами, в поле плашки

    def dark(video: Path, name: str) -> int:
        frame = _rgb(video, group["startFrame"], tmp / name)
        return sum(sum(_pixel(frame, x, y)) < 360 for x in range(90, 990))

    assert dark(Path(res["reel"]), "plate.rgb") > 200


def _heic(source: Path, dest: Path) -> Path:
    subprocess.run(["/usr/bin/sips", "-s", "format", "heic", str(source), "--out", str(dest)],
                   check=True, capture_output=True)  # fmt: skip
    return dest


def _corner(tmp_path: Path) -> Path:
    """Белый кадр 640×480 с красным левым верхним углом."""
    path = tmp_path / "corner.png"
    _ffmpeg("-f", "lavfi", "-i", "color=c=white:s=640x480,drawbox=x=0:y=0:w=200:h=150:c=red:t=fill",
            "-frames:v", "1", str(path))  # fmt: skip
    return path


def _turned(source: Path, dest: Path) -> Path:
    """JPEG с EXIF-поворотом 6 (на 90° по часовой): так пишет iPhone вертикальный кадр."""
    jpg = dest.with_suffix(".jpg")
    _ffmpeg("-i", str(source), str(jpg))
    tiff = b"MM\x00*\x00\x00\x00\x08" + struct.pack(">HHHIHHI", 1, 0x0112, 3, 1, 6, 0, 0)
    exif = b"Exif\x00\x00" + tiff
    data = jpg.read_bytes()
    jpg.write_bytes(data[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + data[2:])
    return _heic(jpg, dest)


@needs_media
@pytest.mark.skipif(sys.platform != "darwin", reason="sips есть только в macOS")  # floor-ok: sips есть только в macOS, на другой ОС тест не на чем выполнить
@pytest.mark.parametrize("kind", [inserts.BROLL, inserts.SCREENSHOT])
@pytest.mark.parametrize("turned", [False, True])
def test_a_heic_photo_is_converted_with_its_rotation_and_the_source_is_kept(tmp_path, kind, turned):
    source = _corner(tmp_path)
    photo = _turned(source, tmp_path / "IMG_1.HEIC") if turned else _heic(source, tmp_path / "IMG_1.HEIC")
    before = photo.read_bytes()
    _plan_file(tmp_path, {"вид": kind, "фраза": "это", "файл": photo.name})
    (item,) = inserts.load(PATHS, tmp_path, MAX_S)
    out = inserts.prepare(PATHS, item, tmp_path / "cache", MAX_S)
    assert photo.read_bytes() == before and [p.name for p in (tmp_path / "cache").iterdir()] == [out.name]
    size = inserts.image_size(PATHS, out)
    if kind == inserts.SCREENSHOT:
        assert size == ((480, 640) if turned else (640, 480))
    else:
        assert size == (1080, 1920)
    _ffmpeg("-i", str(out), "-vf", "format=rgb24", "-f", "rawvideo", str(tmp_path / "raw"))
    raw, w = (tmp_path / "raw").read_bytes(), size[0]

    def red(x: int, y: int) -> bool:
        r, g, b = raw[(y * w + x) * 3 : (y * w + x) * 3 + 3]
        return r > 180 and g < 90 and b < 90

    # повёрнутый снимок: красный угол уехал направо вверх
    assert red(w - 10, 10) if turned else not red(w - 10, 10)


@needs_media
@pytest.mark.parametrize("tool", ["/nonexistent/sips", "/usr/bin/false"])
def test_heic_without_a_working_sips_is_refused_with_the_reason(tmp_path, monkeypatch, tool):
    monkeypatch.setattr(inserts, "SIPS", tool)
    (tmp_path / "a.heic").write_bytes(b"x")
    _plan_file(tmp_path, _broll("это", "a.heic"))
    with pytest.raises(inserts.InsertsError, match="вставка 1.*a.heic.*sips.*JPEG или PNG"):
        inserts.load(PATHS, tmp_path, MAX_S)


@needs_media
def test_another_set_recognizes_the_new_rough_again(tmp_path, monkeypatch):
    calls: list[str] = []
    real_prepare = transcribe.prepare
    fake_transcribe(monkeypatch)

    def whisper(paths, script, args, cwd, timeout):
        staged = Path(args[0])
        calls.append(staged.name)
        doc = _doc(WHISPER_WORDS, "ru")
        staged.with_name(staged.stem + ".words.json").write_text(json.dumps(doc), encoding="utf-8")
        return ""

    monkeypatch.setattr(transcribe, "prepare", real_prepare)
    monkeypatch.setattr(transcribe, "_run", whisper)
    folder, _ = _studio(tmp_path, "язык: ru\nрежим: динамика\nroll a: {roll}\n")
    assert reel.run_plan(PATHS, folder)["code"] == 0
    first = json.loads((folder / "work/cut/cutlist.json").read_text("utf-8"))["keep_frames"]
    assert reel.run_plan(PATHS, folder, sets=["pause_keep_s=0.05"])["code"] == 0
    assert json.loads((folder / "work/cut/cutlist.json").read_text("utf-8"))["keep_frames"] != first
    assert calls == ["source.mp4", "rough.mp4", "rough.mp4"]


@needs_media
def test_assemble_names_the_insert_it_did_not_place(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(assemble, "render", _copy_render)
    monkeypatch.setattr(vision, "video_frames", _seen((0, None)))
    cut_dir = _cut_dir(tmp_path)
    _image(tmp_path / "a.png")
    _plan_file(tmp_path, _broll("купил слона", "a.png"))
    (tmp_path / "request.md").write_text(DYNAMIC, encoding="utf-8")
    assert cli.main(["assemble", str(cut_dir), "--request", str(tmp_path / "request.md")]) == 0
    out = capsys.readouterr().out
    assert "Вставка не поставлена: вставка 1 (перебивка, «купил слона»)" in out
    assert "Готово" not in out and "без части вставок" in out
