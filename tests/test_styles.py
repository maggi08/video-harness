"""AC-6.1–6.4: три стиля (`стиль` в заявке), шапка «терминального» и `reel styles`.

Ролики синтетические; рендер Remotion и Vision настоящие там, где проверяется готовый кадр. Равенство
кадров `спокойного` кадрам этапа 5 (AC-6.1) замерено при разработке по framemd5; здесь — то, что его
держит: прежние ширины и props без новых полей.
"""

import dataclasses
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from harness import (
    assemble,
    cards,
    cli,
    doctor,
    inserts,
    motion,
    placement,
    qa,
    reel,
    request,
    styles,
    timeline,
    vision,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fontfile
from test_cards import _digit, _plate, _read
from test_cut import needs_media
from test_face import _face, _seen, needs_render, needs_vision
from test_inserts import (
    BT709,
    DYNAMIC,
    PATHS,
    TOL,
    _broll,
    _build,
    _cut_dir,
    _ffmpeg,
    _image,
    _plan_file,
)
from test_reel import _studio, fake_transcribe

REPO = Path(__file__).resolve().parent.parent
FPS = 30
ZONE_TOP, ZONE_BOTTOM = 0.15 * 1920, 0.75 * 1920
KAZAKH = (
    "Сәлеметсіздерме, бүгін қазақша әріптерді тексереміз. Өзіңізге ыңғайлы уақытта "
    "шығармашылықпен айналысыңыз. Күніне он мың қадам жүру керек."
)
WORDS = [{"w": w, "start": i * 0.5, "end": i * 0.5 + 0.45} for i, w in enumerate(KAZAKH.split())]
TITLE = "Шапка: қазақша әңгіме ₸"
NAMES = [s.name for s in styles.STYLES]


def _head(style: str, extra: str = "") -> str:
    return f"{DYNAMIC}стиль: {style}\n{extra}"


# --- метрики шрифтов -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "name", "style"),
    [(fontfile.DIN, "DIN Condensed Bold", styles.NEWS), (fontfile.PT_MONO, "PT Mono Bold", styles.TERMINAL)],
)
def test_the_width_tables_are_the_ones_in_the_font_files(path, name, style):
    font = fontfile.load(path, name)
    # таблица целиком — то, что печатает `tests/fontfile.py`, а не выборка из неё
    assert fontfile.table(path, name) == style.widths
    assert set("äöüéçşğİÄÖÜßñłő") <= set(style.widths)
    # казахские буквы есть в самом шрифте: запасной их не рисует
    assert set("ӘҒҚҢӨҰҮҺІәғқңөұүһі") <= set(font.widths) & set(style.widths)
    # чего в шрифте нет — берётся из Helvetica Neue
    helvetica = fontfile.load(fontfile.HELVETICA, "Helvetica Neue Bold")
    missing = [c for c in styles.FALLBACK_EM if c not in font.widths]
    assert "\u2009" in missing
    assert {c: helvetica.widths[c] for c in styles.FALLBACK_EM} == styles.FALLBACK_EM
    assert ("₸" in missing) == (style is styles.TERMINAL)


@pytest.mark.parametrize("style", styles.STYLES, ids=lambda s: s.key)
def test_the_theme_and_python_agree_on_line_height_and_plates(style):
    source = (REPO / "remotion" / "src" / "theme.ts").read_text(encoding="utf-8")
    block = re.search(rf"^  {style.key}: \{{\n(.*?)^  \}},\n", source, re.MULTILINE | re.DOTALL).group(1)
    line = re.search(r"lineHeight: \{ caption: ([\d.]+), hook: ([\d.]+) \}", block)
    assert [float(x) for x in line.groups()] == [style.line_height] * 2
    boxes = re.findall(r"spreadEm: ([\d.]+),\s+padTopEm: ([\d.]+),\s+padBottomEm: ([\d.]+)", block)
    assert [tuple(map(float, b)) for b in boxes] == ([style.plate_em] * 2 if style.plate_em else [])
    assert ('textTransform: "uppercase"' in block) == style.upper
    assert ("header: {" in block) == style.header
    bar = re.search(r"bar: \{ color: [^}]*height: (\d+), margin: (\d+) \}", block)
    assert (int(bar[1]) + 2 * int(bar[2]) if bar else 0) == style.digit_bar_px
    shift = re.search(r"textShift: ([\d.]+)", block)
    assert (float(shift[1]) if shift else 0.0) == style.text_shift
    assert style.text_shift * style.plate_size <= cards.PLATE_PAD_Y  # строки не выходят из плашки
    space = re.search(r'wordSpacing: "-([\d.]+)em"', block)
    assert (float(space[1]) if space else 0.0) == style.digit_space_cut
    family = re.search(r"fontFamily:\s+'\"([^\"]+)\"", block)[1]
    assert family == (style.font or "Helvetica Neue")
    sides = re.search(r"^export const SIDE_PX = (\d+);", source, re.MULTILINE)
    assert int(sides[1]) == placement.SIDE_PX
    for name in ("TalkingHead.tsx", "Header.tsx"):
        assert "const SIDE_PX" not in (REPO / "remotion" / "src" / name).read_text(encoding="utf-8")


def test_capitals_are_measured_as_drawn_and_an_unknown_sign_is_wide():
    assert styles.NEWS.em("ш") == styles.NEWS.em("Ш")
    assert styles.TERMINAL.em("ш") == pytest.approx(0.6 * styles.TERMINAL.safety)
    for style in (styles.NEWS, styles.TERMINAL):
        assert style.em("漢") == pytest.approx(style.safety * styles.UNKNOWN_EM)


# --- AC-6.1: пустой стиль — прежний вид ------------------------------------------------------------


@needs_media
def test_ac_6_1_an_empty_style_is_the_calm_one_and_adds_nothing(tmp_path, monkeypatch):
    cut_dir = _cut_dir(tmp_path, words=WORDS)
    _fake_render(monkeypatch)
    built = []
    for n, head in enumerate((DYNAMIC, _head("спокойный"), _head("", "название: Тема\n"))):
        folder = tmp_path / f"r{n}"
        _plan_file(folder, _plate("қазақша әріптерді", "Без телефона"))
        res = _build(folder, cut_dir, monkeypatch, head=head)
        built.append((timeline.props(res["doc"]), res["captions_doc"], res["report_text"]))
    for props, captions, report in built:
        assert "theme" not in props and "header" not in props and "header" not in captions
        assert "- Стиль: спокойный" in report
    assert built[0][0] == built[1][0] == built[2][0]
    assert "style" not in res["doc"] and "header" not in res["doc"]["layers"]
    # старый таймлайн без поля стиля остаётся рабочим, чужое имя — ошибка с названным полем
    assert timeline.validate(res["doc"])
    with pytest.raises(timeline.TimelineError, match="style"):
        timeline.validate({**res["doc"], "style": "неон"})


CALM_THEME = """  calm: {
    fontFamily:
      '"Helvetica Neue", "Arial", "Arial Unicode MS", system-ui, sans-serif',
    fontWeight: 800,
    text: "#fff",
    highlight: HIGHLIGHT,
    outline:
      "0 0 8px rgba(0,0,0,0.9), 0 3px 6px rgba(0,0,0,0.8), 3px 3px 0 #000, -3px -3px 0 #000, 3px -3px 0 #000, -3px 3px 0 #000",
    lineHeight: { caption: 1.15, hook: 1.15 },
    captionPlate: { color: "rgba(0,0,0,0.65)", radius: 8, spread: 14 },
    marker: { color: "#FFE234", opacity: { multiply: 0.9, screen: 0.4 } },
    screenshot: {
      backdrop: "blur(40px) brightness(0.55)",
      backdropScale: 1.15,
    },
    card: {
      background: "#fff",
      text: "#111",
      accent: HIGHLIGHT,
      accentHeight: 12,
      radius: 28,
      shadow: "0 12px 40px rgba(0,0,0,0.45)",
      slide: 24,
    },
    digit: {
      backdrop: "blur(28px) brightness(0.4)",
      backdropScale: 1.12,
      number: HIGHLIGHT,
      affix: "#fff",
      caption: "#fff",
      shadow: "0 6px 24px rgba(0,0,0,0.6)",
    },
  },
"""
# метрики `спокойного` на этапе 5: по ним разложены готовые ролики
CALM_METRICS = {
    "name": "спокойный", "key": "calm", "font": "", "font_file": None, "widths": {}, "upper": False,
    "safety": 1.0, "line_height": 1.15, "above_em": 0.05, "below_em": 0.27, "accent_em": 0.06,
    "descent_em": 0.25, "ocr_pad_em": 0.12, "shadow_px": 11, "plate_em": None, "caption_size": 84,
    "hook_size": 76, "hair_size": 64, "plate_size": 72, "plate_line": 1.2, "digit_line": 1.2,
    "digit_caption_size": 68, "digit_bar_px": 0, "header": False, "title_gap_px": 8,
    "text_shift": 0.0, "digit_space_cut": 0.0,
}  # fmt: skip


def test_ac_6_1_the_calm_theme_and_metrics_are_the_recorded_ones():
    source = (REPO / "remotion" / "src" / "theme.ts").read_text(encoding="utf-8")
    assert CALM_THEME in source
    assert 'const HIGHLIGHT = "#FFD600";' in source
    assert dataclasses.asdict(styles.CALM) == CALM_METRICS
    assert placement.MARGIN_PX == 8
    widths = {ch: styles.CALM.em(ch) for ch in "Ш Щқж5.%₸"}
    assert widths == {"Ш": 0.98, " ": 0.3, "Щ": 0.98, "қ": 0.62, "ж": 0.88, "5": 0.62, ".": 0.36,
                      "%": 0.36, "₸": 0.36}  # fmt: skip
    assert styles.CALM.card_em("%") == 1.0 and styles.CALM.card_em("₸") == 0.75
    assert assemble.caption_bottom_px(84, 0.75) == pytest.approx(480 + 0.37 * 84 + 11 + 12)
    assert assemble.hook_top_px(76, 0.15) == pytest.approx(288 + 0.18 * 76 + 11 + 12)


# --- AC-6.2: каждый стиль вписывает казахский текст в зону -----------------------------------------


def _plain(path: Path, seconds: int) -> None:
    _ffmpeg("-f", "lavfi", "-i", f"color=c=0x707070:s=1080x1920:r=30:d={seconds}", "-f", "lavfi", "-i",
            f"sine=frequency=330:duration={seconds}", *BT709, "-c:a", "aac", "-shortest", str(path))  # fmt: skip


@pytest.fixture(scope="module")
def three(tmp_path_factory):
    """Ролик с казахским текстом, плашкой и цифрой в трёх стилях, настоящий рендер."""
    tmp = tmp_path_factory.mktemp("styles-render")
    cut_dir = _cut_dir(tmp, seconds=10, words=WORDS)
    _plain(cut_dir / "rough.mp4", 10)  # на `testsrc2` нарисован свой счётчик: OCR принял бы его за текст
    mp = pytest.MonkeyPatch()
    mp.setattr(vision, "video_frames", _seen((0, (0.55, 0.8))))
    out = {}
    for style in styles.STYLES:
        folder = tmp / style.key
        folder.mkdir()
        _plan_file(
            folder,
            _plate("өзіңізге ыңғайлы", "Ыңғайлы уақыт: ӘҒҚҢӨҰҮҺІ ₸", длительность=2),
            _digit("он мың қадам", "10 000 ₸", подпись="күніне жүру керек", длительность=2),
        )
        head = _head(style.name, f"название: {TITLE}\nхук: Қазақша әріптер\n")
        (folder / "request.md").write_text(head, encoding="utf-8")
        res = assemble.run_assemble(
            PATHS, cut_dir, folder / "out" / "reel.mp4", req=request.load(folder / "request.md"),
            cache_dir=folder / "cache",
        )  # fmt: skip
        res["doc"] = timeline.load(Path(res["timeline"]))
        res["captions_doc"] = json.loads(Path(res["captions"]).read_text(encoding="utf-8"))
        out[style.name] = res
    mp.undo()
    return out


@needs_media
@needs_render
@needs_vision
@pytest.mark.parametrize("name", NAMES)
def test_ac_6_2_the_rendered_text_of_each_style_stays_in_the_zone(three, name, tmp_path):
    res, style = three[name], styles.of(name)
    video, doc = Path(res["reel"]), res["doc"]
    total = doc["durationFrames"]
    frames = _read(video, list(range(5, total, 15)), tmp_path)
    read = {"frames": [{"t": n / FPS, "lines": lines} for n, lines in frames.items()]}
    own = qa.read_own_text(Path(res["captions"]))
    (row,) = [r for r in qa.zone_rows(read, "", TOL, own) if r["id"] == "safe_zone"]
    assert row["verdict"] == qa.PASS, row["details"]
    for n, lines in frames.items():
        for line in lines:  # вставок-картинок нет: всё на экране — наше
            y = (line["box"][1] + line["box"][3]) / 2
            x0, x1 = line["box"][0], line["box"][2]
            assert 0.01 < x0 < x1 < 0.99, (name, n, line["text"])
            assert own.owns(n / FPS, line["text"], 0.65, qa.fold_read, y=y), (name, n, line["text"])
    said = " ".join(x["text"] for lines in frames.values() for x in lines)
    assert any(qa.fold_read(w) in qa.fold_read(said) for w in ("бүгін", "қазақша")), said
    # слова в captions — как в речи: регистр меняет только тема
    assert [w["w"] for w in res["captions_doc"]["words"]] == [w["w"] for w in WORDS]
    assert ("header" in doc["layers"]) == style.header
    assert timeline.props(doc).get("theme") == (None if style is styles.CALM else style.key)


@needs_media
@needs_render
@needs_vision
def test_ac_6_2_the_header_is_read_and_is_our_text(three, tmp_path):
    res = three["терминальный"]
    header = res["doc"]["layers"]["header"]
    assert header["text"] == TITLE and res["captions_doc"]["header"]["text"] == TITLE
    frames = _read(Path(res["reel"]), [0, 150, 299], tmp_path)
    own = qa.read_own_text(Path(res["captions"]))
    y0, y1 = res["captions_doc"]["header"]["box"]
    for n, lines in frames.items():
        top = [x for x in lines if y0 <= (x["box"][1] + x["box"][3]) / 2 <= y1]
        assert top and "әңгіме"[2:] in " ".join(x["text"] for x in top), (n, lines)
        assert all(own.owns(n / FPS, x["text"], 0.65, y=(x["box"][1] + x["box"][3]) / 2) for x in top)


@needs_media
@needs_render
def test_the_header_is_not_a_change_of_the_picture(tmp_path):
    public = tmp_path / "public"
    public.mkdir()
    _plain(public / "video.mp4", 2)
    head, _ = cards.header_layout("Тема", ZONE_TOP, styles.TERMINAL)
    doc = timeline.build(
        fps=FPS, width=1080, height=1920, total_frames=60, base=public / "video.mp4",
        clips=[(str(public / "video.mp4"), 0, 30), (str(public / "video.mp4"), 30, 60)], groups=[],
        hook=None, music=None, style=styles.TERMINAL, header={**head, "startFrame": 0, "endFrame": 60},
    )  # fmt: skip
    scale = motion.GRID[1] / placement.FRAME_H
    rows = motion.text_rows(doc, (59,))
    assert {int((head["barTop"] + 4) * scale), int((head["top"] + 30) * scale)} <= rows
    video = tmp_path / "header.mp4"
    assemble.render(PATHS, timeline.props(doc), public, video, tmp_path)
    # «склейка» на том же кадре: меняется только полоса — смены картинки нет
    (event,) = motion.confirm(PATHS, video, doc, tmp_path, TOL["dynamics"])
    assert event["kind"] == timeline.CUT and not event["seen"]


@pytest.mark.parametrize("style", styles.STYLES, ids=lambda s: s.key)
def test_ac_6_2_long_kazakh_text_is_fitted_into_the_zone_of_each_style(style):
    box = assemble.BOX_SHARE * (0.75 - 0.15) * 1920
    groups = assemble.layout_groups(WORDS, FPS, 600, box, [], 0.75, style)
    assert [w["text"] for g in groups for w in g["words"]] == [w["w"] for w in WORDS]
    for g in groups:
        text = " ".join(w["text"] for w in g["words"])
        y0, y1 = (y * 1920 for y in assemble._box_share(g, style))
        assert ZONE_TOP < y0 < y1 < ZONE_BOTTOM, (style.name, text)
        assert assemble.MIN_SIZE <= g["fontSize"] <= style.caption_size
    for text in ("ТЕКСЕРЕМІЗ ШЫҒАРМАШЫЛЫҚПЕН ЖҰМЫЛДЫРУДАН КЕЙІН",):
        drawn, _, _ = cards.plate_layout(text, [], None, ZONE_TOP, ZONE_BOTTOM, 0.2, 0.12, style)
        assert all(cards.text_width(x, drawn["fontSize"], style) <= cards.PLATE_TEXT_W for x in drawn["lines"])
    size, fitted, _ = assemble.fit_text(KAZAKH, style.hook_size, box, style)
    y0, y1 = assemble._hook_box({"text": fitted, "fontSize": size}, 0.15, style)
    assert ZONE_TOP < y0 < y1 < ZONE_BOTTOM


@pytest.mark.parametrize("style", (styles.NEWS, styles.TERMINAL), ids=lambda s: s.key)
def test_the_box_of_a_caption_includes_its_plate(style):
    spread, top, bottom = style.plate_em
    half_leading = (style.line_height - (1.0 if style is styles.NEWS else 1.12)) / 2
    y0, y1 = placement.text_box(500.0, 100, 1, style)
    assert 500.0 - y0 >= (spread + top - half_leading) * 100 - 0.5
    assert y1 - (500.0 + style.line_height * 100) >= (spread + bottom - half_leading) * 100 - 0.5


# --- AC-6.3: неизвестный стиль ---------------------------------------------------------------------


@pytest.mark.parametrize("command", ["run", "plan", "styles"])
def test_ac_6_3_an_unknown_style_exits_two_with_the_list_and_spends_no_version(
    tmp_path, capsys, monkeypatch, command
):
    fake_transcribe(monkeypatch)
    folder, _ = _studio(tmp_path, "язык: ru\nстиль: неон\nroll a: {roll}\n")
    assert cli.main(["reel", command, "--dir", str(folder)]) == 2
    out = capsys.readouterr().out
    assert "стиль «неон»" in out and "Доступные: спокойный, новостной, терминальный" in out
    assert not (folder / "out").exists() and not (folder / "work").exists()


# --- шапка -----------------------------------------------------------------------------------------


def test_without_a_name_the_header_is_only_the_bar():
    head, note = cards.header_layout(None, ZONE_TOP, styles.TERMINAL)
    assert (head["text"], head["height"], note) == ("", 0, None)
    assert ZONE_TOP < head["box"][0] == head["barTop"] < head["box"][1] < ZONE_TOP + 40


def test_a_long_name_shrinks_and_then_is_cut_by_words_and_the_report_is_told():
    short, note = cards.header_layout("Тема выпуска", ZONE_TOP, styles.TERMINAL)
    assert short["fontSize"] == cards.HEADER_SIZE and note is None
    shrunk, note = cards.header_layout("Тема выпуска про казахский язык!"[:29], ZONE_TOP, styles.TERMINAL)
    assert cards.MIN_SIZE <= shrunk["fontSize"] < cards.HEADER_SIZE and "ужато" in note
    long, note = cards.header_layout(KAZAKH, ZONE_TOP, styles.TERMINAL)
    assert long["text"].endswith("…") and "обрезано" in note and long["fontSize"] == cards.MIN_SIZE
    assert KAZAKH.startswith(long["text"][:-1]) and KAZAKH[len(long["text"]) - 1] in " ,."
    assert cards.text_width(long["text"], long["fontSize"], styles.TERMINAL) <= cards.HEADER_TEXT_W
    one, _ = cards.header_layout("ә" * 80, ZONE_TOP, styles.TERMINAL)
    assert cards.text_width(one["text"], one["fontSize"], styles.TERMINAL) <= cards.HEADER_TEXT_W


def _fake_render(monkeypatch):
    monkeypatch.setattr(assemble, "render", lambda paths, props, public, dest, work: dest.write_bytes(
        (public / props["videoSrc"]).read_bytes()
    ))  # fmt: skip


@needs_media
def test_the_title_the_plate_and_the_screenshot_start_under_the_header(tmp_path, monkeypatch):
    _fake_render(monkeypatch)
    cut_dir = _cut_dir(tmp_path, words=WORDS)
    folder = tmp_path / "r"
    _plan_file(
        folder,
        {"вид": "скриншот", "фраза": "бүгін қазақша", "файл": "tall.png", "длительность": 1.5},
        _plate("өзіңізге ыңғайлы", "Ыңғайлы уақыт"),
    )
    _image(folder / "tall.png", "0xf0f0f0", "1180x2556")
    res = _build(folder, cut_dir, monkeypatch, _seen((0, (0.55, 0.8))), _head("терминальный", "название: Тема\n"))
    layers = res["doc"]["layers"]
    bottom = layers["header"]["box"][1]
    assert assemble._hook_box(layers["title"], (bottom + placement.MARGIN_PX) / 1920, styles.TERMINAL)[0] > bottom
    (plate,) = [c for c in layers["cards"] if c["kind"] == timeline.PLATE]
    assert plate["box"][0] > bottom
    (shot,) = layers["inserts"]
    assert shot["clipTop"] > bottom and shot["box"]["top"] >= shot["clipTop"] - 0.1
    assert "Шапка" not in res["report_text"]
    # над вставкой и в обычном кадре шапка — наш текст, строка на том же месте чужой не становится
    own = qa.read_own_text(Path(res["captions"]))
    y = (layers["header"]["box"][0] + 30) / 1920
    for t in (shot["startFrame"] / FPS + 0.1, 8.0):
        assert own.owns(t, "Тема", 0.65, y=y)
    assert not own.owns(shot["startFrame"] / FPS + 0.1, "Тема", 0.65, y=0.6)
    assert "Тема" in [s.text for s in qa.read_shown(Path(res["captions"]))]


def _laid(title_top: float | None) -> tuple:
    title = None if title_top is None else {"text": "Тема", "fontSize": 68, "topPx": title_top, "endFrame": 90}
    return (title, [], [], [], [])


@pytest.mark.parametrize(
    ("lost_with", "brow_top", "shown", "note"),
    [
        ((), 900.0, "Тема", None),
        (("Тема",), 900.0, "", "оставлена только полоса прогресса: над головой тесно, строка названия отнимает место субтитрам"),
        ((), 340.0, "", "строка названия легла бы на лицо"),
        (("Тема", ""), 900.0, None, "Шапка не показана: над головой тесно, строка названия отнимает место субтитрам; полоса прогресса отнимает место субтитрам"),
        ((), 290.0, None, "полоса прогресса легла бы на лицо"),
    ],
)
def test_the_header_steps_down_to_the_bar_and_only_then_goes(lost_with, brow_top, shown, note):
    def short(header, laid, bare):
        return {("субтитрам", 1)} if header and header["text"] in lost_with else set()

    head, _, notes = assemble.choose_header(
        "Тема", ZONE_TOP, styles.TERMINAL, [placement.Area(0, brow_top, 1080, 1500)],
        lambda header: _laid(None), short,
    )  # fmt: skip
    assert (None if head is None else head["text"]) == shown
    assert (note is None and notes == []) or note in notes[0]


# D18: титр из-за шапки не заезжает на лоб глубже и не мельчает
@needs_media
@pytest.mark.parametrize(
    ("top", "why"), [(0.27, "заедет на лоб сильнее"), (0.31, "станет мельче")]
)
def test_the_header_goes_when_it_pushes_the_title_onto_the_forehead_or_shrinks_it(
    tmp_path, monkeypatch, top, why
):
    _fake_render(monkeypatch)
    cut_dir = _cut_dir(tmp_path, words=WORDS)
    faces = _seen((0, (top, 0.8)))
    hook = "хук: Қазақша әріптерді тексереміз бүгін\n"
    res = _build(tmp_path / "r", cut_dir, monkeypatch, faces, _head("терминальный", "название: Тема\n" + hook))
    # тот же шрифт без шапки: с ним титр и сравнивается
    bare = dataclasses.replace(styles.TERMINAL, header=False)
    monkeypatch.setitem(styles.BY_NAME, "терминальный", bare)
    plain = _build(tmp_path / "plain", cut_dir, monkeypatch, faces, _head("терминальный", hook))
    assert "header" not in res["doc"]["layers"]
    assert "Шапка не показана" in res["report_text"] and why in res["report_text"]
    assert res["doc"]["layers"]["title"] == plain["doc"]["layers"]["title"]


# титр лба не касался и без шапки: «сильнее» отчёт не говорит
@needs_media
def test_the_header_note_says_deeper_only_when_the_title_was_on_the_forehead(tmp_path, monkeypatch):
    _fake_render(monkeypatch)
    cut_dir = _cut_dir(tmp_path, words=WORDS)
    head = "название: Тема\nхук: Қазақша әріптерді тексереміз бүгін\n"
    res = _build(tmp_path / "r", cut_dir, monkeypatch, _seen((0, (0.34, 0.8))), _head("терминальный", head))
    assert "сильнее" not in res["report_text"] and "титру, титру" not in res["report_text"]


@needs_media
def test_only_the_bar_stays_when_the_row_takes_the_room_of_the_title(tmp_path, monkeypatch):
    _fake_render(monkeypatch)
    cut_dir = _cut_dir(tmp_path, words=WORDS)
    res = _build(tmp_path / "r", cut_dir, monkeypatch, _seen((0, (0.38, 0.8))),
                 _head("терминальный", "название: Тема\nхук: Қазақша әріптерді тексереміз бүгін\n"))  # fmt: skip
    head = res["doc"]["layers"]["header"]
    assert (head["text"], head["height"]) == ("", 0)
    assert "оставлена только полоса прогресса" in res["report_text"]
    assert "отнимает место титру (ляжет на волосы)" in res["report_text"]
    # титр не на волосах: с одной полосой место то же, что без шапки
    face = _face((0.38, 0.8))
    title = res["doc"]["layers"]["title"]
    box = assemble._hook_box(title, (head["box"][1] + placement.MARGIN_PX) / 1920, styles.TERMINAL)
    assert placement.fits(box, [placement.closed_area(face, float(TOL["face"]["headroom"]))])


@needs_media
def test_the_header_gives_way_when_even_the_bar_would_be_on_the_face(tmp_path, monkeypatch):
    _fake_render(monkeypatch)
    cut_dir = _cut_dir(tmp_path, words=WORDS)
    req = "название: Тема\nхук: Тема\n"
    res = _build(tmp_path / "r", cut_dir, monkeypatch, _seen((0, (0.18, 0.55))), _head("терминальный", req))
    assert "header" not in res["doc"]["layers"] and "header" not in res["captions_doc"]
    assert "header" not in timeline.props(res["doc"])
    assert "Шапка не показана" in res["report_text"]
    assert "полоса прогресса легла бы на лицо" in res["report_text"]
    # субтитры стоят там же, где без шапки: в стиле без неё то же место
    assert not [p for p in res["doc"]["places"] if p["covers"]]


def test_a_header_on_the_face_fails_the_face_check():
    face = [{"frame": 0, "face": _face((0.18, 0.5)), "lines": []}]
    header = qa.Shown(0.0, 10.0, [], "", (0.156, 0.2))
    assert qa.face_row(face, FPS, None, [header], TOL)["verdict"] == qa.FAIL


# --- AC-6.4: лист стилей ---------------------------------------------------------------------------


@needs_media
@needs_render
def test_ac_6_4_reel_styles_makes_a_sheet_without_a_render_or_a_version(tmp_path, capsys, monkeypatch):
    fake_transcribe(monkeypatch)
    monkeypatch.setattr(vision, "video_frames", _seen((0, (0.45, 0.75))))
    monkeypatch.setattr(assemble, "render", lambda *a: pytest.fail("полный рендер"))
    folder, _ = _studio(tmp_path, "язык: ru\nстиль: новостной\nroll a: {roll}\n")
    accepted = folder / "out" / "v1"
    accepted.mkdir(parents=True)
    (accepted / "status.json").write_text("{}", encoding="utf-8")
    sheet = folder / reel.SHEET_NAME
    for _ in range(2):  # без нарезки и с ней
        assert cli.main(["reel", "styles", "--dir", str(folder)]) == 0
        out = capsys.readouterr().out
        assert out.strip().splitlines()[-1] == f"Лист стилей: {sheet}"
        assert "титр" in out and "субтитры" in out
    assert [p.name for p in (folder / "out").iterdir()] == ["v1"]
    assert (accepted / "status.json").read_text(encoding="utf-8") == "{}"
    assert not list((folder / "work").glob("styles-*"))
    width, height = _size(sheet)
    cell = round(1080 * reel.SHEET_SCALE) + 8
    assert width == 3 * cell and height == 2 * (round(1920 * reel.SHEET_SCALE) + 8) + 56


@needs_media
@pytest.mark.parametrize("size", ["1080x1920", "1920x1080"])
@pytest.mark.parametrize("answers", [True, False])
def test_reel_styles_asks_vision_once_for_the_same_frames(size, answers, tmp_path, monkeypatch):
    cut_dir = tmp_path / "work" / "cut"
    cut_dir.mkdir(parents=True)
    _ffmpeg("-f", "lavfi", "-i", f"color=c=gray:s={size}:r=30:d=6", *BT709, str(cut_dir / "rough.mp4"))
    words = [{"w": w, "start": i * 0.5, "end": i * 0.5 + 0.45} for i, w in enumerate(["раз", "два", "три"])]
    (cut_dir / "words.cut.json").write_text(
        json.dumps({"language": "ru", "full": True, "words": words}), encoding="utf-8"
    )
    calls: list[int] = []
    seen = _seen((0, (0.35, 0.6)))

    def video_frames(paths, video, numbers, work, **kw):
        calls.append(len(numbers))
        if not answers:
            raise vision.VisionError("Vision не ответил")
        return seen(paths, video, numbers, work)

    monkeypatch.setattr(vision, "video_frames", video_frames)
    monkeypatch.setattr(assemble, "stills", lambda paths, doc, video, numbers, work: [work] * len(numbers))
    monkeypatch.setattr(reel, "style_sheet", lambda *a: None)
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    lines: list[str] = []
    reel._draw_sheet(PATHS, request.Request(), cut_dir, tmp_path / "s.jpg", tmp, lambda _: None, lines)
    assert len(calls) == 1
    # отказ из памяти виден в отчёте так же, как первый
    assert any("Vision не ответил" in line for line in lines) != answers


@needs_media
@needs_render
def test_reel_styles_takes_any_folder_name(tmp_path, capsys, monkeypatch):
    fake_transcribe(monkeypatch)
    monkeypatch.setattr(vision, "video_frames", _seen((0, (0.45, 0.75))))
    base = tmp_path / "don't 12:30, a\\b 100% %d [x]"
    base.mkdir()
    folder, _ = _studio(base, "язык: ru\nroll a: {roll}\n")
    assert cli.main(["reel", "styles", "--dir", str(folder)]) == 0, capsys.readouterr().out
    assert _size(folder / reel.SHEET_NAME)[0] == 3 * (round(1080 * reel.SHEET_SCALE) + 8)


def _size(image: Path) -> tuple[int, int]:
    from harness import probe

    info = probe.probe(PATHS, image)
    return info["width"], info["height"]


def test_a_bad_inserts_file_exits_two_for_the_sheet(tmp_path, capsys, monkeypatch):
    fake_transcribe(monkeypatch)
    folder, _ = _studio(tmp_path, "язык: ru\nрежим: динамика\nroll a: {roll}\n")
    _plan_file(folder, _broll("что-то", "нет.png"))
    assert cli.main(["reel", "styles", "--dir", str(folder)]) == 2
    assert "inserts.yaml" in capsys.readouterr().out and not (folder / "styles.jpg").exists()


def test_the_moments_are_what_the_reel_has():
    group = {"startFrame": 90, "endFrame": 120, "words": [{"startFrame": 71}, {"startFrame": 84}]}
    doc = {
        "layers": {
            "title": {"endFrame": 90}, "subtitles": [group], "inserts": [],
            "cards": [{"kind": timeline.PLATE, "startFrame": 200, "endFrame": 260}],
        }
    }  # fmt: skip
    assert reel.moments(doc) == [("титр", 45), ("субтитры", 91), ("плашка", 245)]
    assert all(a < b for a, b in itertools.pairwise(n for _, n in reel.moments(doc)))


def test_the_request_template_offers_the_style():
    assert "\nстиль:\n" in (REPO / "templates" / "request.md").read_text(encoding="utf-8")
    assert any(line.startswith("- стиль") for line in reel.field_lines())


# --- правки по проверкам этапа 6 ------------------------------------------------------------------


@needs_media
@needs_render
def test_reel_styles_cuts_again_for_another_recording_or_other_thresholds(tmp_path, capsys, monkeypatch):
    fake_transcribe(monkeypatch)
    monkeypatch.setattr(vision, "video_frames", _seen((0, (0.45, 0.75))))
    folder, rec = _studio(tmp_path, "язык: ru\nroll a: {roll}\n")
    cutlist = folder / "work" / "cut" / "cutlist.json"

    def run(*extra):
        assert cli.main(["reel", "styles", "--dir", str(folder), *extra]) == 0, capsys.readouterr().out
        return json.loads(cutlist.read_text(encoding="utf-8"))

    first = run()
    other = run("--set", "pause_keep_s=0.6")
    assert other["overrides"] and other["keep_frames"] != first["keep_frames"]
    second = rec / "second.mp4"
    _ffmpeg("-i", str(rec / "talk_raw.mp4"), "-t", "6", "-c", "copy", str(second))
    (folder / "request.md").write_text(f"язык: ru\nroll a: {second}\n", encoding="utf-8")
    third = run()
    assert third["video"] == str(second) and third["duration_before"] < first["duration_before"]


@needs_media
def test_the_draft_says_what_the_assembly_report_would(tmp_path, monkeypatch):
    def refused(*a, **k):
        raise vision.VisionError("Vision молчит")

    monkeypatch.setattr(vision, "video_frames", refused)
    cut_dir = _cut_dir(tmp_path, words=WORDS)
    folder = tmp_path / "r"
    _plan_file(folder, _plate("такой фразы в речи нет совсем", "Да"))
    (folder / "request.md").write_text(_head("терминальный", f"хук: {KAZAKH}\n"), encoding="utf-8")
    built = assemble.run_assemble(
        PATHS, cut_dir, tmp_path / "reel.mp4", req=request.load(folder / "request.md"),
        work_root=tmp_path, draft_only=True,
    )  # fmt: skip
    said = "\n".join(built["notes"])
    assert "лицо не проверено: Vision молчит" in said
    assert "Вписывание текста: титр: " in said and "Вставка не поставлена" in said


@needs_media
@needs_render
def test_reel_styles_prints_a_shared_note_once_and_the_rest_by_style(tmp_path, capsys, monkeypatch):
    fake_transcribe(monkeypatch)

    def refused(*a, **k):
        raise vision.VisionError("Vision молчит")

    monkeypatch.setattr(vision, "video_frames", refused)
    folder, _ = _studio(tmp_path, f"язык: ru\nхук: {KAZAKH}\nroll a: {{roll}}\n")
    assert cli.main(["reel", "styles", "--dir", str(folder)]) == 0
    out = capsys.readouterr().out
    assert out.count("лицо не проверено: Vision молчит") == 1
    assert "терминальный: Вписывание текста: титр: " in out


def _without_font(monkeypatch, tmp_path) -> None:
    broken = dataclasses.replace(styles.TERMINAL, font_file=tmp_path / "нет.ttc")
    monkeypatch.setitem(styles.BY_NAME, broken.name, broken)
    monkeypatch.setattr(styles, "STYLES", (styles.CALM, styles.NEWS, broken))


@pytest.mark.parametrize(
    ("command", "line"), [("run", "стиль: терминальный\n"), ("styles", "")]
)
def test_a_missing_font_is_refused_before_a_version(tmp_path, capsys, monkeypatch, command, line):
    fake_transcribe(monkeypatch)
    _without_font(monkeypatch, tmp_path)
    folder, _ = _studio(tmp_path, f"язык: ru\n{line}roll a: {{roll}}\n")
    assert cli.main(["reel", command, "--dir", str(folder)]) == 2
    out = capsys.readouterr().out
    assert "стиль «терминальный»: нет шрифта PT Mono" in out
    assert not (folder / "out").exists() and not (folder / "work").exists()


def test_the_calm_style_needs_no_font_file_and_doctor_names_the_missing_one(tmp_path, monkeypatch):
    _without_font(monkeypatch, tmp_path)
    assert styles.font_problem(styles.CALM) is None
    assert reel.problems(request.parse("язык: ru\nroll a: x.mp4\n", tmp_path)) == [
        f"roll a: файла {tmp_path / 'x.mp4'} нет"
    ]
    rows = {c.name: c for c in doctor._check_fonts()}
    assert set(rows) == {"шрифт стиля «новостной»", "шрифт стиля «терминальный»"}
    assert rows["шрифт стиля «новостной»"].status == "OK"
    broken = rows["шрифт стиля «терминальный»"]
    assert broken.status == "FAIL" and "PT Mono" in broken.detail


def test_only_the_words_of_the_header_are_ours_in_its_band(tmp_path):
    path = tmp_path / "captions.json"
    path.write_text(json.dumps({
        "words": [], "groups": [], "hook": None,
        "header": {"text": "Тема выпуска", "start": 0.0, "end": 10.0, "box": [0.156, 0.2]},
        "inserts": [{"start": 2.0, "end": 4.0}],
    }), encoding="utf-8")  # fmt: skip
    own = qa.read_own_text(path)
    for t in (1.0, 3.0):
        assert own.owns(t, "ТЕМА ВЫПУСКА", 0.65, y=0.17)
        assert not own.owns(t, "КОФЕЙНЯ НА УГЛУ", 0.65, y=0.158)
    assert not own.owns(1.0, "Тема выпуска", 0.65, y=0.6)


@pytest.mark.parametrize("name", ["новостной", "терминальный"])
def test_a_range_that_does_not_fit_names_the_style(tmp_path, name):
    _plan_file(tmp_path, _plate("что-то", "а" * 60))
    with pytest.raises(inserts.InsertsError, match=f"стиль «{name}»"):
        inserts.load(PATHS, tmp_path, 4.0, styles.of(name))
    _plan_file(tmp_path, _digit("что-то", "много"))
    with pytest.raises(inserts.InsertsError) as refused:
        inserts.load(PATHS, tmp_path, 4.0, styles.of(name))
    assert "нет числа" in str(refused.value) and "стиль" not in str(refused.value)


def test_reel_styles_refusal_names_the_style_that_does_not_fit(tmp_path, capsys, monkeypatch):
    fake_transcribe(monkeypatch)
    folder, _ = _studio(tmp_path, "язык: ru\nрежим: динамика\nroll a: {roll}\n")
    # входит крупным узким DIN и не входит широким PT Mono и Helvetica
    _plan_file(folder, _digit("что-то", "1 000 000 - 2 000 000"))
    assert cli.main(["reel", "styles", "--dir", str(folder)]) == 2
    assert "(стиль «спокойный»)" in capsys.readouterr().out


@pytest.mark.parametrize("style", styles.STYLES, ids=lambda s: s.key)
def test_captions_and_the_title_fit_the_side_margins_with_their_plates(style):
    groups = assemble.layout_groups(WORDS, FPS, 600, 500.0, [], 0.75, style)
    size, hook, _ = assemble.fit_text(KAZAKH, style.hook_size, 500.0, style)
    lines = [(" ".join(w["text"] for w in g["words"]), g["fontSize"]) for g in groups] + [(hook, size)]
    for text, at in lines:
        room = placement.TEXT_WIDTH_PX - 2 * style.spread_em() * at
        for word in text.split():
            assert len(word) == 1 or sum(map(style.em, word)) * at <= room
    # строка, что помещалась только без поля плашки, теперь переносится
    tight = "көрсетіп кетіңіздерді"
    assert placement.count_lines(tight, 72, style=styles.TERMINAL) == 2
    assert placement.count_lines(tight, 72, placement.TEXT_WIDTH_PX, styles.TERMINAL) == 1
    assert placement.count_lines(tight, 72) == placement.count_lines(tight, 72, 920)


@pytest.mark.parametrize("style", styles.STYLES, ids=lambda s: s.key)
def test_the_plates_of_the_title_and_the_caption_under_it_keep_apart(style):
    title = {"text": "Тема", "endFrame": 90, "fontSize": style.hook_size, "topPx": 330.0}
    group = {
        "startFrame": 0, "endFrame": 60, "fontSize": style.caption_size, "bottomPx": 500.0,
        "words": [{"text": "раз", "startFrame": 0}],
    }  # fmt: skip
    faces = [{"frame": 0, "face": _face((0.6, 0.95))}]
    zone = {"top": 0.15, "bottom": 0.75}
    (shown,), _, _ = assemble.place_captions(
        [group], title, faces, [(0, 90)], zone, 0.2, 0.12, style
    )
    assert shown["place"] == placement.UNDER_TITLE
    gap = assemble._box_share(shown, style)[0] * 1920 - assemble._hook_box(title, 0.15, style)[1]
    assert gap == pytest.approx(8 if style is styles.CALM else 28, abs=0.2)


def _plate_columns(image: Path, rows: range) -> tuple[int, int]:
    """Крайние столбцы кадра 1080 с тёмной плашкой `терминального` (#0D1117) в строках `rows`."""
    raw = _raw(image)
    xs = [
        x for y in rows for x in range(1080)
        if all(abs(raw[(y * 1080 + x) * 3 + k] - v) <= 6 for k, v in enumerate((13, 17, 23)))
    ]  # fmt: skip
    return min(xs), max(xs)


def _raw(image: Path) -> bytes:
    return subprocess.run(
        [PATHS["ffmpeg"], "-v", "error", "-i", str(image), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip


@needs_media
@needs_render
def test_the_drawn_plate_and_number_of_the_terminal_style(tmp_path):
    video = tmp_path / "gray.mp4"
    _plain(video, 3)
    style = styles.TERMINAL
    groups = assemble.layout_groups(
        [{"w": w, "start": i * 0.1, "end": i * 0.1 + 0.1} for i, w in enumerate(("көрсетіп", "кетіңіздерді"))],
        FPS, 30, 500.0, [], 0.75, style,
    )  # fmt: skip
    digit = cards.digit_layout("10 000", None, 60, FPS, 500.0, 1200.0, style)
    doc = timeline.build(
        fps=FPS, width=1080, height=1920, total_frames=90, base=video, clips=[(str(video), 0, 90)],
        groups=groups, hook=None, music=None, style=style,
        cards=[{"startFrame": 30, "endFrame": 90, "kind": "цифра", **digit}],
    )  # fmt: skip
    first, number = assemble.stills(PATHS, doc, video, [1, 80], tmp_path, scale=1.0)
    y0, y1 = (int(y * 1920) for y in assemble._box_share(groups[0], style))
    left, right = _plate_columns(first, range(y0, y1))
    assert 80 <= left and right < 1000
    # крупное «10 000»: зелёные столбцы — две группы цифр, между ними не больше полуцифры
    raw = _raw(number)
    top = int(digit["top"])
    green = sorted({
        x for y in range(top, top + digit["numberHeight"]) for x in range(1080)
        if raw[(y * 1080 + x) * 3 + 1] > 200 and raw[(y * 1080 + x) * 3] < 120
    })  # fmt: skip
    one = 0.6 * digit["fontSize"]
    gap = max(b - a for a, b in itertools.pairwise(green))
    assert 0.3 * one < gap <= 0.75 * one  # между краями букв: пробел 0,5 цифры и их боковые поля
    assert abs((green[0] + green[-1]) / 2 - 540) <= 0.06 * one
    assert green[-1] - green[0] <= cards.number_width("10 000", digit["fontSize"], style)
