"""AC-6.1 (D18): эталон кадров `спокойного`. Падает, если правка `remotion/src` (или раскладки)
меняет его вид.

Ролик целиком синтетический (фигуры ffmpeg), ответы Vision подставные: в эталоне нет ни лиц, ни
записей. Кадры рисует настоящий `remotion still` и сравниваются не по хешу, а по средней разнице в
клетках 8×8 уменьшенной копии: сглаживание на другой машине её почти не меняет.

Вид `спокойного` изменён намеренно — эталон перерисовывается:
`HARNESS_UPDATE_GOLDEN=1 uv run pytest tests/test_calm_golden.py`.
"""

import os
import subprocess
from pathlib import Path

import pytest
from test_cards import _digit, _plate
from test_cut import needs_media
from test_face import _seen, needs_render
from test_inserts import BT709, DYNAMIC, PATHS, _broll, _cut_dir, _ffmpeg, _plan_file

from harness import assemble, request, vision

GOLDEN = Path(__file__).resolve().parent / "golden" / "calm"
W, H = 216, 384
CELL = 8
CELL_MAX = 9.0  # средняя разница клетки (0–255): выше — вид изменился
TEXT = (
    "Сәлеметсіздерме, бүгін қазақша әріптерді тексереміз. Өзіңізге ыңғайлы уақытта "
    "шығармашылықпен айналысыңыз. Күніне он мың қадам жүру керек."
)
WORDS = [{"w": w, "start": i * 0.8, "end": i * 0.8 + 0.75} for i, w in enumerate(TEXT.split())]
# (имя кадра, секунда): что в этот момент на экране
MOMENTS = (
    ("title", 1.0),
    ("caption", 3.6),
    ("plate", 4.8),
    ("screenshot", 6.6),
    ("broll", 7.6),
    ("digit", 10.0),
    ("range", 12.2),
)


def _shapes(dest: Path, color: str, boxes: str, *extra: str) -> None:
    _ffmpeg("-f", "lavfi", "-i", f"color=c={color}:s=1080x1920:r=30", "-vf", boxes, *extra, str(dest))


def _boxes(*items: tuple[int, int, int, int, str]) -> str:
    return ",".join(f"drawbox=x={x}:y={y}:w={w}:h={h}:color={c}:t=fill" for x, y, w, h, c in items)


def _rgb(image: Path) -> bytes:
    return subprocess.run(
        [PATHS["ffmpeg"], "-v", "error", "-i", str(image), "-vf", f"scale={W}:{H}:flags=area",
         "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip


def _worst_cell(a: bytes, b: bytes) -> tuple[float, int, int]:
    worst = (0.0, 0, 0)
    for top in range(0, H, CELL):
        for left in range(0, W, CELL):
            total = 0
            for y in range(top, top + CELL):
                at = (y * W + left) * 3
                total += sum(abs(x - z) for x, z in zip(a[at : at + CELL * 3], b[at : at + CELL * 3]))
            worst = max(worst, (total / (CELL * CELL * 3), left, top))
    return worst


@pytest.fixture(scope="module")
def calm(tmp_path_factory):
    """Кадры `MOMENTS` ролика `спокойного` со всеми видами надписей и вставок."""
    tmp = tmp_path_factory.mktemp("calm")
    cut_dir = _cut_dir(tmp, seconds=14, words=WORDS)
    _shapes(
        cut_dir / "rough.mp4", "0x2e6f8e",
        _boxes((0, 0, 540, 960, "0x8e4f2e"), (600, 300, 300, 1300, "0xd8d8c0"), (120, 1200, 700, 90, "0x202020")),
        "-t", "14", *BT709, "-an",
    )  # fmt: skip
    folder = tmp / "r"
    folder.mkdir()
    _shapes(
        folder / "shot.png", "0xf4f2ec",
        # под маркером (слова на y=422–480) — светлая страница с узкими тёмными штрихами: ветка
        # `multiply`, её прозрачность видна на штрихах и на фоне
        _boxes(
            (80, 200, 900, 60, "0x141414"),
            *((x, 428, 8, 46, "0x141414") for x in range(90, 640, 34)),
            (80, 640, 760, 60, "0x606060"),
        ),
        "-frames:v", "1",
    )  # fmt: skip
    _shapes(
        folder / "desk.png", "0x3a7d44", _boxes((200, 500, 680, 900, "0xe0b040")), "-frames:v", "1"
    )
    _plan_file(
        folder,
        _plate("өзіңізге ыңғайлы", "Ыңғайлы уақыт: ӘҒҚҢӨҰҮҺІ ₸", длительность=1.5),
        {"вид": "скриншот", "фраза": "уақытта", "файл": "shot.png", "маркер": "подсветить это",
         "длительность": 1.4},
        _broll("айналысыңыз", "desk.png", длительность=1.2),
        _digit("он мың", "1 250 ₸", подпись="экономия в день", длительность=1.8),
        _digit("жүру керек", "10-15 минут", подпись="каждое утро", длительность=1.8),
    )  # fmt: skip
    (folder / "request.md").write_text(DYNAMIC + "хук: Қазақша әріптерді тексереміз\n", encoding="utf-8")
    words = [
        {"text": "подсветить", "box": [0.074, 0.22, 0.4, 0.25]},
        {"text": "это", "box": [0.42, 0.22, 0.6, 0.25]},
    ]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vision, "video_frames", _seen((0, (0.35, 0.6))))
        mp.setattr(
            vision, "analyze",
            lambda *a, **k: [{"face": None, "lines": [{"text": "подсветить это", "words": words,
                                                      "box": [0.074, 0.22, 0.6, 0.25]}]}],
        )  # fmt: skip
        built = assemble.run_assemble(
            PATHS, cut_dir, folder / "reel.mp4", req=request.load(folder / "request.md"),
            cache_dir=folder / "cache", draft_only=True,
        )  # fmt: skip
    fps = built["doc"]["fps"]
    stills = assemble.stills(
        PATHS, built["doc"], built["video"], [round(t * fps) for _, t in MOMENTS], tmp
    )
    return built["doc"], {name: image for (name, _), image in zip(MOMENTS, stills, strict=True)}


@needs_media
@needs_render
def test_the_calm_reel_of_the_golden_frames_has_every_element(calm):
    doc, _ = calm
    layers = doc["layers"]
    assert layers["title"] and layers["subtitles"] and not layers.get("header")
    assert [c["kind"] for c in layers["cards"]] == ["плашка", "цифра", "цифра"]
    assert [i["media"] for i in layers["inserts"]] == ["screenshot", "photo"]
    assert layers["inserts"][0]["markers"]


@needs_media
@needs_render
@pytest.mark.parametrize("name", [name for name, _ in MOMENTS])
def test_ac_6_1_the_drawn_calm_frame_is_the_golden_one(calm, name):
    _, stills = calm
    golden = GOLDEN / f"{name}.png"
    if os.environ.get("HARNESS_UPDATE_GOLDEN") == "1":
        golden.parent.mkdir(parents=True, exist_ok=True)
        _ffmpeg("-i", str(stills[name]), "-vf", f"scale={W}:{H}:flags=area", "-pix_fmt", "rgb24", str(golden))
    diff, x, y = _worst_cell(_rgb(stills[name]), _rgb(golden))
    assert diff <= CELL_MAX, (
        f"кадр «{name}» спокойного отличается от эталона: {diff:.1f} в клетке x={x}, y={y}; "
        "если так и задумано — HARNESS_UPDATE_GOLDEN=1"
    )
