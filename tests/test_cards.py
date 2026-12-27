"""AC-5.1–5.6: плашки, крупная цифра и звуки появления (режим «динамика»).

Ролики синтетические (картинка `testsrc2` с тоном, слова заданы здесь), рендер Remotion и Vision —
настоящие там, где проверяется готовый кадр.
"""

import array
import itertools
import json
import math
import re
import sys
from pathlib import Path

import pytest

from harness import (
    assemble,
    audio,
    cards,
    cut,
    inserts,
    motion,
    placement,
    qa,
    reel,
    request,
    sounds,
    styles,
    timeline,
    vision,
    zoom,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cut import needs_media, slow
from test_face import _face, _seen, needs_render, needs_vision
from test_inserts import (
    BT709,
    DYNAMIC,
    PATHS,
    TOL,
    WORDS,
    _broll,
    _build,
    _copy_render,
    _cut_dir,
    _ffmpeg,
    _group,
    _image,
    _pcm,
    _plan_file,
    _yaml,
)

FPS = 30
ZONE_TOP, ZONE_BOTTOM = 0.15 * 1920, 0.75 * 1920


def _plate(phrase: str, text: str, **extra) -> dict:
    return {"вид": "плашка", "фраза": phrase, "текст": text, **extra}


def _digit(phrase: str, value: str, **extra) -> dict:
    return {"вид": "цифра", "фраза": phrase, "значение": value, **extra}


PLATE_TEXT = "Қазақша әріптер: ӘҒҚҢӨҰҮҺІ ₸"
PLAN = (
    _plate("как монтировать", PLATE_TEXT, длительность=2),
    _broll("берём запись", "desk.png", длительность=1.2),
    _digit("режем паузы", "1 250 ₸", подпись="экономия в день", длительность=2),
    _plate("готовый черновик", "Без телефона", длительность=1.5),
)


def _folder(folder: Path, *entries: dict) -> Path:
    _plan_file(folder, *entries)
    _image(folder / "desk.png", "0x2060c0")
    return folder


# --- без рендера: цифра ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "number", "shape", "start"),
    [
        ("5 трлн $", "5", r"[0-5]", "0"),
        ("1 250", "1 250", r"\d{1,3}|1 \d{3}", "0"),
        ("24 000 000", "24 000 000", r"\d{1,3}( \d{3})*", "0"),
        ("99,9 %", "99,9", r"\d{1,2},\d", "0,0"),
        ("-12,5%", "-12,5", r"-?\d{1,2},\d", "0,0"),
        ("−3 °C", "−3", r"−?[0-3]", "0"),
        ("$1,250.50", "1,250.50", r"(1,)?\d{1,3}\.\d\d", "0.00"),
        ("1.250,5 км", "1.250,5", r"(1\.)?\d{1,3},\d", "0,0"),
        ("10000 шагов", "10000", r"\d{1,5}", "0"),
        ("0,125 с", "0,125", r"0,\d{3}", "0,000"),
    ],
)
def test_ac_5_2_the_count_keeps_the_format_and_ends_on_the_value_of_the_file(value, number, shape, start):
    v = cards.parse_value(value)
    assert v.prefix + v.number + v.suffix == value and v.number == number
    steps = cards.count_steps(v, 90, FPS)
    assert len(steps) == 45 and steps[0] == start and all(re.fullmatch(shape, s) for s in steps)
    counted = [int(re.sub(r"[^0-9]", "", s)) for s in steps]
    assert counted == sorted(counted) and counted[-1] <= int(re.sub(r"[^0-9]", "", number))
    # счёт кончается раньше, чем за 0,5 с до конца вставки, и на коротких тоже
    for length in (30, 40, 120):
        assert len(cards.count_steps(v, length, FPS)) <= length - 15
    fit = cards.digit_layout(value, None, 30, FPS, 300.0, 1250.0)
    assert fit["prefix"] + fit["number"] + (fit["suffix"] or (f" {fit['unit']}" if fit["unit"] else "")) == value


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        ("10x", ("", "10", "x", "")),
        ("99,9 %", ("", "99,9", " %", "")),
        ("$5", ("$", "5", "", "")),
        ("$5K", ("$", "5", "K", "")),
        ("99,9 % людей", ("", "99,9", " %", "людей")),
        ("5 $ в день", ("", "5", " $", "в день")),
        ("5 трлн $", ("", "5", "", "трлн $")),
        ("1 250", ("", "1 250", "", "")),
        ("10 000 қадам", ("", "10 000", "", "қадам")),
        # D14б (n-1): цифры без букв остаются у числа, а не уезжают под него
        ("+7 701 123 45 67", ("+", "7 701 123", " 45 67", "")),
        ("1 000 000 / 12", ("", "1 000 000", " / 12", "")),
    ],
)
def test_ac_5_2_only_the_words_behind_the_number_go_under_it(value, shown):
    fit = cards.digit_fit(value, None)
    assert (fit["prefix"], fit["number"], fit["suffix"], fit["unit"]) == shown


@pytest.mark.parametrize(
    ("value", "number", "unit"),
    [("10-15 минут", "10-15", "минут"), ("10–15 минут", "10–15", "минут"), ("1 000 — 1 500", "1 000 — 1 500", "")],
)
def test_ac_5_2_a_range_stands_whole_and_is_not_counted(value, number, unit):
    fit = cards.digit_layout(value, None, 90, FPS, 300.0, 1250.0)
    assert (fit["prefix"], fit["number"], fit["suffix"], fit["unit"]) == ("", number, "", unit)
    assert fit["steps"] == []


# D14б (n-2): валюта или процент у первого числа диапазона не делают его счётом от нуля
@pytest.mark.parametrize(
    ("value", "prefix", "number", "suffix"),
    [
        ("10%-15%", "", "10%-15", "%"),
        ("10% - 15%", "", "10% - 15", "%"),
        ("$5 - $10", "$", "5 - $10", ""),
        ("5 000 ₸ - 10 000 ₸", "", "5 000 ₸ - 10 000", " ₸"),
        ("−10…−5 %", "", "−10…−5", " %"),
        # единица словом у первого числа
        ("$5K - $10K", "$", "5K - $10K", ""),
        ("10k-15k", "", "10k-15k", ""),
        ("5 мин - 10 мин", "", "5 мин - 10 мин", ""),
        ("10 °C - 15 °C", "", "10 °C - 15 °C", ""),
        ("10 тыс - 15 тыс", "", "10 тыс - 15 тыс", ""),
    ],
)
def test_a_range_with_signs_stands_whole(value, prefix, number, suffix):
    fit = cards.digit_layout(value, None, 90, FPS, 300.0, 1250.0)
    assert (fit["prefix"], fit["number"], fit["suffix"], fit["unit"]) == (prefix, number, suffix, "")
    assert fit["steps"] == [] and fit["fontSize"] >= cards.RANGE_MIN


# D18: диапазон — пара с одной и той же единицей или без неё
@pytest.mark.parametrize(
    ("value", "number", "unit"),
    [
        ("10 000 шагов — 5 км", "10 000", "шагов — 5 км"),
        ("5 минут - 2 раза", "5", "минут - 2 раза"),
        ("1 место — 2 года подряд", "1", "место — 2 года подряд"),
        ("5 млн тг - 10 млн долларов", "5", "млн тг - 10 млн долларов"),
        ("5 минут - 2 миль", "5", "минут - 2 миль"),
        ("5 м - 10 минут", "5", "м - 10 минут"),
        ("1 час - 2 части", "1", "час - 2 части"),
        ("1 hour - 2 days", "1", "hour - 2 days"),
    ],
)
def test_numbers_with_different_units_are_not_a_range(value, number, unit):
    fit = cards.digit_fit(value, None)
    assert (fit["number"], fit["unit"]) == (number, unit)
    assert cards.parse_value(value).counted


@pytest.mark.parametrize(
    "value",
    [
        "1 час - 2 часа", "2 дня — 5 дней", "5 мин - 10", "10-15 мин", "5 000 тг - 10 000 тг в месяц",
        "1 день - 2 дня", "1 год - 5 лет", "1 место - 5 мест", "5 слова - 10 слов", "1 слово - 2 слова",
        "1 hour - 2 hours", "1 day - 2 days", "1 box - 2 boxes", "1 minute - 5 minutes",
        "1 окно - 5 окон", "1 копейка - 5 копеек", "2 чашки - 5 чашек", "1 ребенок - 5 детей",
        "1 человек - 5 людей", "1 city - 2 cities",
        "1 story - 2 stories", "1 movie - 5 movies", "1 статья - 5 статей", "1 семья - 5 семей",
        "1 письмо - 5 писем", "2 человека - 5 человек", "1 человек - 2 человека", "21 человек — 22 человека",
        "5 мин - 10 минут", "2 минуты - 5 мин", "1 ч - 2 часа", "2 тыс - 3 тысячи", "5 сек - 10 секунд",
        "1 мес - 3 месяца", "1 foot - 2 feet", "1 кусок - 3 куска", "1 неделя - 2 недель", "1 рубль - 5 рублей",
    ],
)
def test_the_same_unit_or_one_unit_keeps_a_range(value):
    assert not cards.parse_value(value).counted


@pytest.mark.parametrize("style", styles.STYLES, ids=lambda s: s.key)
def test_a_long_range_with_words_after_it_is_not_refused(style):
    fit = cards.digit_fit("5 000 тг - 10 000 тг в месяц", None, style=style)
    shown = f"{fit['number']} {fit['unit']}".strip()
    assert shown == "5 000 тг - 10 000 тг в месяц" and fit["fontSize"] >= cards.RANGE_MIN


@pytest.mark.parametrize("style", styles.STYLES, ids=lambda s: s.key)
def test_a_long_range_moves_the_second_unit_down_instead_of_refusing(style):
    fit = cards.digit_fit("5 000 тг - 10 000 тг", None, style=style)
    shown = f"{fit['number']} {fit['unit']}".strip()
    assert shown == "5 000 тг - 10 000 тг" and fit["fontSize"] >= cards.RANGE_MIN


# D14б (n-3): у диапазона счёта нет, и две цифры встык с одним числом различаются только текстом.
# У считаемой цифры с тем же числом на стыке меняется само число: счёт снова идёт от нуля
@needs_media
@needs_render
@pytest.mark.parametrize(
    "pair",
    [
        (("10-15 минут", "утром"), ("10-15 секунд", "вечером перед сном")),
        (("10 000 қадам", None), ("10 000 қадам", None)),
        (("100 ₸", None), ("100 ₸", None)),
    ],
    ids=["range", "counted-unit", "counted-sign"],
)
def test_two_digits_with_the_same_number_back_to_back_are_confirmed(tmp_path, pair):
    public = tmp_path / "public"
    public.mkdir()
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=1080x1920:r=30:d=6", *BT709, str(public / "video.mp4"))
    drawn = [
        {"startFrame": a, "endFrame": b, "kind": "цифра",
         **cards.digit_layout(value, caption, b - a, FPS, 300.0, 1250.0)}
        for (a, b), (value, caption) in zip(((30, 90), (90, 150)), pair, strict=True)
    ]  # fmt: skip
    doc = timeline.build(
        fps=FPS, width=1080, height=1920, total_frames=180, base=public / "video.mp4",
        clips=[(str(public / "video.mp4"), 0, 180)], groups=[], hook=None, music=None, cards=drawn,
    )  # fmt: skip
    video = tmp_path / "same.mp4"
    assemble.render(PATHS, timeline.props(doc), public, video, tmp_path)
    events = motion.confirm(PATHS, video, doc, tmp_path, TOL["dynamics"])
    assert [e["frame"] for e in events] == [30, 90, 150] and all(e["seen"] for e in events), events
    bare = motion.confirm(PATHS, public / "video.mp4", doc, tmp_path, TOL["dynamics"])
    assert not [e for e in bare if e["seen"]]


@pytest.mark.parametrize("value", ["5 трлн $", "x2", "10 000", "0", "10-15 минут"])
def test_the_ticking_ends_when_the_number_stops_changing(monkeypatch, value):
    monkeypatch.setattr(audio, "loudness", lambda paths, file: {"lufs": -16.0})
    drawn = cards.digit_layout(value, None, 90, FPS, 300.0, 1250.0)
    item = inserts.Insert(1, inserts.DIGIT, "как", None, None, 3.0, None, False)
    layer, _ = assemble.sound_layer(
        PATHS, [inserts.Placed(item, 30, 120)],
        [{"startFrame": 30, "kind": inserts.DIGIT, **drawn}], Path("rough.mp4"), True, FPS, 300,
    )  # fmt: skip
    # кадр, с которого на экране стоит число из файла (после счёта — тоже оно)
    moving = [i for i, step in enumerate(drawn["steps"]) if step != drawn["number"]]
    still_from = moving[-1] + 1 if moving else 0
    assert [s["endFrame"] - s["startFrame"] for s in layer] == ([still_from] if still_from else [])
    if value == "5 трлн $":
        assert 0 < still_from < len(drawn["steps"]) - 10


def test_the_number_is_big_and_a_worded_unit_goes_under_it():
    fit = cards.digit_fit("10 000 қадам", "күніне жүру керек")
    assert fit["unit"] == "қадам" and fit["fontSize"] >= 250 and fit["captionLines"]
    assert cards.digit_fit("99,9 %", None)["unit"] == ""


@pytest.mark.parametrize(
    ("entry", "want"),
    [
        (_digit("как монтировать", "много"), "нет числа"),
        (_digit("как монтировать", ""), "пусто поле «значение»"),
        ({"вид": "цифра", "фраза": "как монтировать", "значение": 9.5}, "в кавычки"),
        (_digit("как монтировать", "1" * 40), "слишком длинное"),
        (_plate("как монтировать", "очень длинный текст плашки " * 8), "сократите"),
        (_plate("как монтировать", "а" * 60), "сократите"),
        (_plate("как монтировать", ""), "пусто поле «текст»"),
        ({**_plate("как монтировать", "Да"), "файл": "x.png"}, "нет поля «файл»"),
    ],
)
def test_a_card_that_cannot_be_shown_is_refused_before_ingest(tmp_path, monkeypatch, entry, want):
    def forbidden(*a, **k):
        raise AssertionError("до приведения дело не должно дойти")

    for name in ("_ingest", "measure_samples"):
        monkeypatch.setattr(reel, name, forbidden)
    monkeypatch.setattr(reel, "_start", lambda paths, folder, sets: reel._Start(
        folder, request.parse(DYNAMIC), folder / "request.md", {}, [], "x"
    ))  # fmt: skip
    _plan_file(tmp_path, entry)
    done = reel.run_reel(PATHS, tmp_path)
    assert done["code"] == 2 and want in "\n".join(done["lines"]), done
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("written", ["1250", "+5", "010", "1:30", "-12", "1_000"])
def test_a_number_without_quotes_is_shown_as_written(tmp_path, written):
    (found,) = _yaml(tmp_path, f"вставки:\n- вид: цифра\n  фраза: как\n  значение: {written}\n")
    assert found.value == written and found.file is None


# --- без рендера: место плашки ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("face", "title", "where"),
    [
        (None, None, placement.BOTTOM),
        ((0.3, 0.55), None, placement.BOTTOM),
        ((0.4, 0.75), None, placement.TOP),
        ((0.4, 0.75), (300.0, 420.0), placement.TOP),
    ],
)
def test_ac_5_1_the_plate_stands_in_the_zone_off_the_face_and_under_the_title(face, title, where):
    faces = [] if face is None else [{"frame": 0, "face": _face(face)}]
    drawn, name, covers = cards.plate_layout(
        "Без телефона", faces, title, ZONE_TOP, ZONE_BOTTOM, 0.2, 0.12
    )
    y0, y1 = drawn["box"]
    assert name == where and not covers and ZONE_TOP < y0 < y1 < ZONE_BOTTOM
    for area in (a for f in faces for a in placement.closed_areas(f, 0.12)):
        assert y1 < area.y0 or y0 > area.y1
    if title:
        assert y0 > title[1]


# --- сборка без рендера ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cards")
    cut_dir = _cut_dir(tmp)
    folder = _folder(tmp / "r", *PLAN)
    mp = pytest.MonkeyPatch()
    mp.setattr(assemble, "render", lambda paths, props, public, dest, work: dest.write_bytes(
        (public / props["videoSrc"]).read_bytes()
    ))  # fmt: skip
    res = _build(folder, cut_dir, mp, faces=_seen((0, (0.35, 0.6))))
    mp.undo()
    return res


@needs_media
def test_ac_5_1_under_a_plate_the_frame_is_wide_and_has_no_captions(built):
    doc = built["doc"]
    plates = timeline.plates(doc)
    assert [p["startFrame"] for p in plates] == [30, 210]
    face = {"frame": 0, "face": _face((0.35, 0.6))}
    for card in plates:
        a, b = card["startFrame"], card["endFrame"]
        for n in range(a, b):
            assert zoom.transform_at(doc["layers"]["zooms"], n) == zoom.IDENTITY, n
        assert not [g for g in doc["layers"]["subtitles"] if g["startFrame"] < b and g["endFrame"] > a]
        y0, y1 = card["box"]
        assert ZONE_TOP <= y0 < y1 <= ZONE_BOTTOM
        assert all(y1 < x.y0 or y0 > x.y1 for x in placement.closed_areas(face, 0.12))
    # после плашки субтитры и крупность возвращаются
    end = plates[0]["endFrame"]
    assert any(g["startFrame"] >= end for g in doc["layers"]["subtitles"])
    assert any(z["scale"] > 1 and z["startFrame"] >= end for z in doc["layers"]["zooms"])
    assert not [n for n in built["place_notes"] if "скрыты" in n and "1,00" in n]


@needs_media
def test_ac_5_3_cards_are_in_captions_and_count_as_our_text(built):
    captions = built["captions_doc"]
    assert [c["kind"] for c in captions["cards"]] == ["плашка", "цифра", "плашка"]
    assert captions["cards"][1]["text"] == "1 250 ₸ экономия в день"
    own = qa.read_own_text(Path(built["captions"]))
    digit = captions["cards"][1]
    t, y = digit["start"] + 0.1, (digit["box"][0] + digit["box"][1]) / 2
    # во время счёта на экране не то число, что в файле, — всё равно наш текст
    assert own.owns(t, "437", 0.65, y=y) and not own.owns(t, "437", 0.65, y=0.95)
    frames = {"frames": [{"t": t, "lines": [{"text": "437", "box": [0.3, y - 0.02, 0.7, y + 0.02]}]}]}
    (row,) = [r for r in qa.zone_rows(frames, "", TOL, own) if r["id"] == "safe_zone"]
    assert row["verdict"] == qa.PASS and row["ours"].endswith("из 1 строк вне зоны")
    shown = qa.read_shown(Path(built["captions"]))
    assert {c["text"] for c in captions["cards"]} <= {s.text for s in shown}
    # плашка на лице — не пройдёт приёмку
    low = digit["box"][0]
    card = qa.Shown(1.0, 2.0, ["Без"], "Без", (low, low + 0.1))
    face = [{"frame": 40, "face": _face((low - 0.05, low + 0.2)), "lines": []}]
    assert qa.face_row(face, FPS, own, [card], TOL)["verdict"] == qa.FAIL


@needs_media
def test_ac_5_5_dynamics_has_a_sound_for_every_insert_and_none_for_zooms(built):
    layer = built["doc"]["layers"]["sounds"]
    shown = sorted(i["startFrame"] for k in ("inserts", "cards") for i in built["doc"]["layers"][k])
    assert [s["startFrame"] for s in layer] == shown and len(layer) == 4
    assert [Path(s["file"]).stem for s in layer] == ["click", "swish", "ticks", "click"]
    digit = built["doc"]["layers"]["cards"][1]
    ticking = layer[2]["endFrame"] - layer[2]["startFrame"]
    assert digit["steps"][ticking - 1] != digit["number"], "тикает, пока число меняется"
    assert set(digit["steps"][ticking:]) <= {digit["number"]}
    assert any("Звуки появления: 4" in n for n in built["insert_notes"])


@needs_media
@pytest.mark.parametrize(
    ("head", "count"),
    [("режим: динамика\nзвуки: без\n", 0), ("режим: динамика\nзвуки: да\n", 1), ("", 0), ("звуки: да\n", 0)],
)
def test_ac_5_5_the_field_turns_the_sounds_off_and_the_head_mode_has_none(tmp_path, monkeypatch, head, count):
    cut_dir = _cut_dir(tmp_path)
    _plan_file(tmp_path / "r", _plate("режем паузы", "Без пауз"))
    (tmp_path / "r" / "request.md").write_text("язык: ru\n" + head, encoding="utf-8")
    monkeypatch.setattr(assemble, "render", lambda paths, props, public, dest, work: dest.write_bytes(
        (public / props["videoSrc"]).read_bytes()
    ))  # fmt: skip
    monkeypatch.setattr(vision, "video_frames", _seen((0, (0.35, 0.6))))
    req = request.load(tmp_path / "r" / "request.md")
    res = assemble.run_assemble(PATHS, cut_dir, tmp_path / "out" / "reel.mp4", req=req)
    doc = timeline.load(Path(res["timeline"]))
    assert len(doc["layers"]["sounds"]) == count
    assert ("sounds" in timeline.props(doc)) == bool(count)
    assert len(doc["layers"]["cards"]) == (1 if "динамика" in head else 0)


def test_ac_5_5_an_unknown_value_of_the_field_is_refused(tmp_path):
    req = request.parse("язык: ru\nзвуки: громко")
    (problem,) = request.choice_problems(req)
    assert "звуки «громко»" in problem and "Доступные: да, без" in problem
    with pytest.raises(assemble.AssembleError, match="звуки «громко»"):
        assemble.run_assemble(PATHS, tmp_path, req=req)
    assert request.parse("режим: динамика").sounds_on and not request.parse("язык: ru").sounds_on


@needs_media
def test_the_sound_files_are_rebuilt_byte_for_byte(tmp_path):
    for made in sounds.make(PATHS, tmp_path):
        assert made.read_bytes() == (sounds.SOUNDS_DIR / made.name).read_bytes(), made.name


# --- мелочи ревью этапа 4 --------------------------------------------------------------------------


def test_back_to_back_inserts_do_not_drop_the_end_of_a_group():
    group = {**_group(60, 80, "аз"), "bottomPx": 500.0}
    placed = [{**group, "place": placement.BOTTOM}]
    out = assemble.over_inserts([group], placed, [(30, 75), (75, 120)])
    assert [(g["startFrame"], g["endFrame"]) for g in out] == [(60, 80)]
    # у края вставки подпись стоит там же, где и вне её, — тоже один кусок
    out = assemble.over_inserts([group], placed, [(30, 75)])
    assert [(g["startFrame"], g["endFrame"]) for g in out] == [(60, 80)]


@pytest.mark.parametrize(
    ("plate", "want"),
    [((40, 62), [(62, 90)]), ((62, 120), []), ((70, 120), [(60, 70)]), ((60, 90), []), ((65, 85), [])],
)
def test_captions_are_hidden_under_a_plate_without_a_flash_at_its_edges(plate, want):
    group = _group(60, 90, "аз")
    out = assemble.over_inserts([group], [{**group, "place": placement.TOP}], [], [plate])
    assert [(g["startFrame"], g["endFrame"]) for g in out] == want


@needs_media
def test_a_very_long_page_keeps_its_width_and_is_cut_around_the_marker(tmp_path):
    page = _image(tmp_path / "long.png", size="1180x9000")
    item = inserts.Insert(1, inserts.SCREENSHOT, "как", None, page, 2.0, None, False)
    file = inserts.prepare(PATHS, item, tmp_path / "cache", 4.0)
    assert inserts.image_size(file) == (1180, 9000), "буквы не уменьшаются"
    mark = {"left": 0.1, "top": 0.8, "width": 0.5, "height": 0.01}
    window, (moved,) = inserts._window(PATHS, file, [mark])
    width, height = inserts.image_size(window)
    assert (width, height) == (1180, 4 * 1180)
    top = 9000 - height  # полосы у низа страницы: вырез упирается в её конец
    assert moved["top"] * height + top == pytest.approx(7200, abs=2)
    assert moved["height"] * height == pytest.approx(90, abs=1)
    assert inserts._window(PATHS, window, [moved]) == (window, [moved])


@needs_media
def test_a_screenshot_under_the_title_starts_below_it(tmp_path):
    page = _image(tmp_path / "tall.png", "0xf0f0f0", "1180x2556")
    item = inserts.Insert(1, inserts.SCREENSHOT, "как", None, page, 2.0, None, False)
    for start, clipped in ((30, True), (120, False)):
        (shot,), _ = inserts.layer(
            PATHS, [inserts.Placed(item, start, start + 60)], tmp_path / "cache", tmp_path, FPS, 4.0,
            0.15, 1289.0, (90, 530.0),
        )  # fmt: skip
        if clipped:
            assert shot["clipTop"] >= 530 and shot["box"]["top"] == pytest.approx(shot["clipTop"], abs=0.1)
        else:
            assert "clipTop" not in shot and shot["box"]["top"] == 288.0


# --- настоящий рендер ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cards-render")
    cut_dir = _cut_dir(tmp)
    folder = _folder(tmp / "r", *PLAN)
    quiet = _folder(tmp / "q", *PLAN)
    with_sounds = _build(folder, cut_dir)
    (quiet / "request.md").write_text(DYNAMIC + "звуки: без\n", encoding="utf-8")
    res = assemble.run_assemble(
        PATHS, cut_dir, quiet / "out" / "reel.mp4", req=request.load(quiet / "request.md"),
        cache_dir=quiet / "cache",
    )  # fmt: skip
    return {"tmp": tmp, "cut": cut_dir, "with": with_sounds, "quiet": res}


def _read(video: Path, numbers: list[int], work: Path) -> dict[int, list[dict]]:
    """Строки, прочитанные Vision на кадрах (`video_frames` читает текст только там, где лицо)."""
    numbers = sorted(set(numbers))  # ffmpeg отдаёт кадры по порядку
    images = vision.extract(PATHS, video, numbers, work / f"frames-{len(numbers)}")
    found = vision.analyze(PATHS, images, text=True)
    return {n: f["lines"] for n, f in zip(numbers, found, strict=True)}


def _text(lines: list[dict]) -> str:
    return " ".join(x["text"] for x in lines)


@needs_media
@needs_render
@needs_vision
def test_ac_5_2_and_5_3_the_rendered_cards_are_read_and_stay_in_the_zone(rendered, tmp_path):
    res = rendered["with"]
    video, doc = Path(res["reel"]), res["doc"]
    plate, digit = doc["layers"]["cards"][0], doc["layers"]["cards"][1]
    start, end = digit["startFrame"], digit["endFrame"]
    held = list(range(end - 15, end))
    text = _read(video, [start + 3, *held, plate["endFrame"] - 1], tmp_path)
    for n in held:
        assert "1 250" in _text(text[n]), (n, text[n])
    assert "1 250" not in _text(text[start + 3]), "счёт ещё идёт"
    said = _text(text[plate["endFrame"] - 1])
    assert "Қазақ" in said or "Казак" in said, said
    frames = _read(video, list(range(0, 300, 10)), tmp_path)
    doc_frames = {"frames": [{"t": n / FPS, "lines": lines} for n, lines in frames.items()]}
    own = qa.read_own_text(Path(res["captions"]))
    (row,) = [r for r in qa.zone_rows(doc_frames, "", TOL, own) if r["id"] == "safe_zone"]
    assert row["verdict"] == qa.PASS, row["details"]


@needs_media
@needs_render
def test_the_cards_are_confirmed_as_changes_of_the_picture(rendered, tmp_path):
    res = rendered["with"]
    events = motion.confirm(PATHS, Path(res["reel"]), res["doc"], tmp_path, TOL["dynamics"])
    plate = [e for e in events if e["kind"] == timeline.CARD]
    # уход первой плашки и появление второй совпали с краями вставок: там события вставок
    assert [e["frame"] for e in plate] == [30, 255]
    assert all(e["seen"] for e in events), [e for e in events if not e["seen"]]
    # ролик без плашек эти смены не подтверждает
    bare = motion.confirm(PATHS, rendered["cut"] / "rough.mp4", res["doc"], tmp_path, TOL["dynamics"])
    assert not [e for e in bare if e["kind"] == timeline.CARD and e["seen"]]


# (вид, первый кадр, кадр после последнего, текст): карты и вставка, стоящие встык
ABUTTING = (
    ("плашка", 30, 75, "Да"),
    ("плашка", 75, 120, "Нет"),  # плашка → плашка
    ("цифра", 120, 165, "5"),  # плашка → цифра
    ("цифра", 165, 210, "7"),  # цифра → цифра
    ("плашка", 210, 255, "Да"),  # цифра → плашка
    ("вставка", 270, 315, ""),
    ("плашка", 315, 360, "Нет"),  # вставка → плашка
)


@needs_media
@needs_render
def test_cards_back_to_back_are_confirmed_as_changes_of_the_picture(tmp_path):
    public = tmp_path / "public"
    public.mkdir()
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=1080x1920:r=30:d=13", *BT709, str(public / "video.mp4"))
    _image(public / "insert0.png", "0x2060c0")
    drawn, media = [], []
    for kind, start, end, text in ABUTTING:
        if kind == "вставка":
            media.append(
                {"startFrame": start, "endFrame": end, "media": "photo", "file": str(public / "insert0.png")}
            )
            continue
        if kind == "плашка":
            card, _, _ = cards.plate_layout(text, [], None, ZONE_TOP, ZONE_BOTTOM, 0.2, 0.12)
        else:
            card = cards.digit_layout(text, "в день", end - start, FPS, 300.0, 1250.0)
        drawn.append({"startFrame": start, "endFrame": end, "kind": kind, **card})
    doc = timeline.build(
        fps=FPS, width=1080, height=1920, total_frames=390, base=public / "video.mp4",
        clips=[(str(public / "video.mp4"), 0, 390)], groups=[], hook=None, music=None,
        cards=drawn, inserts=media,
    )  # fmt: skip
    video = tmp_path / "abutting.mp4"
    assemble.render(PATHS, timeline.props(doc), public, video, tmp_path)
    events = motion.confirm(PATHS, video, doc, tmp_path, TOL["dynamics"])
    assert [e["frame"] for e in events] == [30, 75, 120, 165, 210, 255, 270, 315, 360]
    assert not [e for e in events if not e["seen"]]
    # без карт и вставки в ролике ни одна из этих смен не подтверждается
    bare = motion.confirm(PATHS, public / "video.mp4", doc, tmp_path, TOL["dynamics"])
    assert not [e for e in bare if e["seen"]]


def _db(samples) -> float:
    return 10 * math.log10(max(1e-9, sum(x * x for x in samples) / max(1, len(samples))) / 32768**2)


@needs_media
@needs_render
def test_ac_5_4_the_sounds_are_quiet_under_the_voice_and_start_with_the_inserts(rendered):
    tmp = rendered["tmp"]
    loud, quiet = Path(rendered["with"]["reel"]), Path(rendered["quiet"]["reel"])
    voice = audio.loudness(PATHS, quiet)["lufs"]
    for video in (loud, quiet):
        m = {"loudness": audio.loudness(PATHS, video)}
        assert m["loudness"]["true_peak"] <= TOL["loudness"]["true_peak_max_dbtp"]
        assert abs(m["loudness"]["lufs"] - TOL["loudness"]["target_lufs"]) <= TOL["loudness"]["tolerance_lu"]
    a, b = _pcm(loud, tmp / "a.pcm"), _pcm(quiet, tmp / "b.pcm")
    assert len(a) == len(b)
    def at(frame: int) -> int:  # `_pcm` — моно 16 кГц
        return round(frame * 16000 / FPS)

    diff = array.array("h", (max(-32768, min(32767, x - y)) for x, y in zip(a, b)))
    window = int(sounds.WINDOW_S * 16000)
    layer = rendered["with"]["doc"]["layers"]["sounds"]
    assert len(layer) == len(PLAN)
    for s in layer:
        part = diff[at(s["startFrame"]) : at(s["endFrame"])]
        peak = max(_db(part[i : i + window]) for i in range(0, max(1, len(part) - window), window // 5))
        assert -60 < peak <= voice - 12, (s["kind"], peak, voice)
        before = diff[at(s["startFrame"] - 4) : at(s["startFrame"] - 1)]
        assert _db(before) < voice - 40, ("звук раньше кадра появления", s["kind"])


def test_ac_5_4_the_level_follows_the_loudness_of_the_voice():
    file = sounds.SOUNDS_DIR / "click.wav"
    for voice in (-30.0, -16.0):
        level = sounds.peak_window_db(file) + 20 * math.log10(sounds.gain(file, voice))
        assert level == pytest.approx(voice - sounds.BELOW_VOICE_DB, abs=0.01) and level <= voice - 12


@needs_media
@needs_render
@slow
def test_ac_5_4_the_captions_still_match_the_speech_with_sounds(tmp_path):
    from test_cut import OUT

    source = tmp_path / "talk_raw.mp4"
    source.write_bytes((OUT / "talk_raw.mp4").read_bytes())
    cut_dir = tmp_path / "cut"
    cut.run_cut(PATHS, source, cut_dir, req=request.parse("язык: ru"))
    words = assemble.clean_words(json.loads((cut_dir / "words.cut.json").read_text(encoding="utf-8")))
    said = [w["w"] for w in words]
    folder = tmp_path / "r"
    _plan_file(folder, _plate(" ".join(said[:2]), "Начало"), _digit(" ".join(said[-3:]), "1 250"))
    (folder / "request.md").write_text(DYNAMIC, encoding="utf-8")
    res = assemble.run_assemble(
        PATHS, cut_dir, folder / "out" / "reel.mp4", req=request.load(folder / "request.md")
    )
    assert len(json.loads(Path(res["timeline"]).read_text(encoding="utf-8"))["layers"]["sounds"]) == 2
    report = qa.run_qa(
        PATHS, Path(res["reel"]), work_dir=tmp_path / "qa", request_path=folder / "request.md",
        subs_path=Path(res["captions"]),
    )  # fmt: skip
    rows = {r["id"]: r for r in report["rows"]}
    for key in ("wer", "lufs", "peak", "safe_zone"):
        assert rows[key]["verdict"] == qa.PASS, rows[key]


# --- AC-5.6 ----------------------------------------------------------------------------------------

LETTERS = "ӘҒҚҢӨҰҮҺІәғқңөұүһі₸"
MISSING = "\ue000"  # знака нет ни в одном шрифте: так выглядит «квадрат»


@needs_media
@needs_render
def test_ac_5_6_kazakh_letters_and_tenge_are_drawn_in_a_plate_and_a_digit(tmp_path):
    public = tmp_path / "public"
    public.mkdir()
    chars = [*LETTERS, MISSING]
    _ffmpeg("-f", "lavfi", "-i", f"color=c=black:s=1080x1920:r=30:d={len(chars) * 12 / 30}", *BT709,
            str(public / "video.mp4"))  # fmt: skip
    drawn = []
    for i, ch in enumerate(chars):
        plate, _, _ = cards.plate_layout(ch * 3, [], None, ZONE_TOP, ZONE_BOTTOM, 0.2, 0.12)
        drawn.append({"startFrame": i * 6, "endFrame": i * 6 + 6, "kind": "плашка", **plate})
    base = len(chars) * 6
    for i, ch in enumerate(chars):
        digit = cards.digit_layout(f"5 {ch * 3}", None, 6, FPS, 300.0, 1250.0)
        drawn.append({"startFrame": base + i * 6, "endFrame": base + i * 6 + 6, "kind": "цифра", **digit})
    doc = timeline.build(
        fps=FPS, width=1080, height=1920, total_frames=len(chars) * 12, base=public / "video.mp4",
        clips=[(str(public / "video.mp4"), 0, len(chars) * 12)], groups=[], hook=None, music=None,
        cards=drawn,
    )  # fmt: skip
    video = tmp_path / "glyphs.mp4"
    assemble.render(PATHS, timeline.props(doc), public, video, tmp_path)
    last = [i * 6 + 5 for i in range(len(chars) * 2)]
    pixels = motion.gray_frames(PATHS, video, last, motion.BASE_GRID, tmp_path)

    def differ(a: int, b: int) -> int:
        return sum(abs(x - y) > 60 for x, y in zip(pixels[last[a]], pixels[last[b]]))

    for offset in (0, len(chars)):
        for a, b in itertools.combinations(range(len(chars)), 2):
            assert differ(offset + a, offset + b) > 8, (offset, chars[a], chars[b])


@pytest.mark.parametrize("style", styles.STYLES, ids=lambda s: s.key)
def test_a_long_range_with_two_word_units_and_words_after_it_is_not_refused(style):
    fit = cards.digit_fit("5 млн тг - 10 млн тг в год", None, style=style)
    assert f"{fit['number']} {fit['unit']}" == "5 млн тг - 10 млн тг в год"
    assert fit["fontSize"] >= cards.RANGE_MIN


def test_a_long_word_under_a_digit_stays_off_its_caption(tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "render", _copy_render)
    words = [{**w, "w": "достопримечательности,"} if n == 11 else w for n, w in enumerate(WORDS)]
    folder = _folder(tmp_path / "reel", _digit("режем паузы", "1 250 ₸", подпись="экономия в день", длительность=2))
    res = _build(folder, _cut_dir(tmp_path, words=words), monkeypatch, head=DYNAMIC + "стиль: новостной\n")
    (digit,) = res["doc"]["layers"]["cards"]
    style = styles.of("новостной")
    (group,) = [g for g in res["doc"]["layers"]["subtitles"] if g["words"][0]["text"] == "достопримечательности,"]
    assert digit["startFrame"] <= group["startFrame"] < digit["endFrame"]
    assert placement.count_lines(group["words"][0]["text"], group["fontSize"], style=style) == 1
    top, _ = placement.text_box(
        placement.block_top(group["bottomPx"], group["fontSize"], 1, style), group["fontSize"], 1, style
    )
    assert top >= digit["box"][1]
