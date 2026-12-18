"""AC-3.1–3.4: замерщик на фикстурах этапа 1; профиль и разбор по частям."""

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from tool_repo import commit_tool

from harness import audio, batch, cli, config, measure, profile, transcribe

FIXTURES = Path(__file__).resolve().parent / "fixtures"
OUT = FIXTURES / "out"
SPEC = json.loads((FIXTURES / "fixtures.json").read_text(encoding="utf-8"))
PATHS = config.load_paths()
FPS = SPEC["fps"]

needs_media = pytest.mark.skipif(
    not (OUT / "reel_ref.mp4").is_file() or not (OUT / "talk_raw.mp4").is_file(),
    reason="нет tests/fixtures/out/*.mp4: `uv run python tests/fixtures/make_fixtures.py`",
)
slow = pytest.mark.skipif(
    os.environ.get("HARNESS_SLOW") != "1", reason="Whisper large-v3: HARNESS_SLOW=1"
)

# Слова из реального прогона TranscribeTool на talk_raw.mp4 (large-v3, ru): Whisper растягивает
# слова через паузы («Спасибо» 7,5–8,96 с при тишине 7,63–8,83).
WHISPER_WORDS = [
    ("Привет", 0.0, 0.46),
    ("друзья,", 0.46, 0.7),
    ("сегодня", 0.92, 1.24),
    ("покажу", 1.24, 1.86),
    ("монтаж.", 1.86, 2.46),
    ("Ээээ,", 2.46, 4.12),
    ("это", 4.16, 4.4),
    ("очень", 4.4, 4.68),
    ("важная,", 4.68, 5.22),
    ("это", 5.22, 5.66),
    ("очень", 5.66, 5.94),
    ("важная", 5.94, 6.48),
    ("короткая", 6.48, 6.98),
    ("фраза", 6.98, 7.5),
    ("Спасибо", 7.5, 8.96),
    ("за", 8.96, 9.42),
    ("внимание", 9.42, 9.7),
]


def _words_json(path: Path, words=WHISPER_WORDS) -> None:
    doc = {
        "language": "ru",
        "model": "test",
        "words": [{"w": w, "start": a, "end": b, "p": 1.0} for w, a, b in words],
        "segments": [{"start": 0.0, "end": words[-1][2], "text": " ".join(w for w, _, _ in words)}],
    }
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")


def _true_speech_seconds(until: float | None = None) -> float:
    """Время речи по построенным сегментам fixtures.json: блоки между паузами длиннее 1 с.

    `until` — обрезка по концу слов Whisper: слова покрывают только их часть записи.
    """
    segs = [s for s in SPEC["talk_raw"]["segments"].values() if s["text"]]
    cut_at = float("inf") if until is None else until
    units = [(s["start"], min(s["end"], cut_at), 1) for s in segs if s["start"] < cut_at]
    return sum(b["end"] - b["start"] for b in measure.speech_blocks(units))


def _stage(name: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / name
    shutil.copyfile(OUT / name, target)
    return target


def _frames_close(want: float, got: float) -> bool:
    return abs(want - got) <= 1 / FPS


@needs_media
def test_ac_3_1_reel_ref_matches_fixtures(tmp_path):
    ref = SPEC["reel_ref"]
    video = _stage("reel_ref.mp4", tmp_path / "src")
    result = measure.measure_video(
        PATHS, video, work_dir=tmp_path / "w", use_speech=False, use_ocr=False
    )
    lengths = sorted(p["end"] - p["start"] for p in ref["plans"])
    assert result["shots"]["count"] == len(ref["plans"])
    assert _frames_close(lengths[len(lengths) // 2], result["shots"]["median_s"])
    assert [c for c in result["shots"]["cuts_s"]] == pytest.approx(ref["cuts"], abs=1 / FPS)
    assert _frames_close(ref["duration_s"], result["duration_s"])
    assert result["fps"] == pytest.approx(SPEC["fps"])
    assert (result["width"], result["height"]) == (SPEC["width"], SPEC["height"])
    assert result["loudness"]["integrated_lufs"] == pytest.approx(
        ref["loudness_lufs"], abs=ref["loudness_tolerance_lu"]
    )
    # рядом с исходным видео ничего не появилось
    assert sorted(p.name for p in video.parent.iterdir()) == ["reel_ref.mp4"]


@needs_media
def test_ac_3_2_speech_pace_ignores_pauses_inside_whisper_words(tmp_path):
    video = _stage("talk_raw.mp4", tmp_path / "src")
    _words_json(video.with_suffix(".words.json"))
    result = measure.measure_video(PATHS, video, work_dir=tmp_path / "w", use_ocr=False)
    speech = result["speech"]
    assert speech["words"] == len(WHISPER_WORDS) == 17  # эталон слов — константа, не замер
    # реальные звучащие куски (сегменты fixtures.json) в пределах слов Whisper: паузы — по звуку
    want = 17 / _true_speech_seconds(until=WHISPER_WORDS[-1][2]) * 60
    assert speech["wpm_speech"] == pytest.approx(want, rel=0.05)
    # без вычитания пауз получилось бы 17 слов на 9,7 с = 105 слов/мин
    assert speech["wpm_speech"] > 120
    assert len(speech["blocks"]) == 3  # intro, дубли, outro: паузы 1,2 с делят речь
    assert len(result["loudness"]["blocks"]) == 3
    assert result["hook"]["speech_in_window"] is True


@needs_media
@slow
def test_ac_3_2_real_whisper_on_talk_raw(tmp_path):
    video = _stage("talk_raw.mp4", tmp_path / "src")
    result = measure.measure_video(
        PATHS, video, work_dir=tmp_path / "w", language="ru", use_ocr=False
    )
    speech = result["speech"]
    assert speech["source"] == "words.json" and speech["words"] >= 12
    (words_file,) = (tmp_path / "w").glob("*.words.json")  # слова Whisper покрывают не всю запись
    last_end = max(w["end"] for w in transcribe.read_words(words_file)["words"])
    want = speech["words"] / _true_speech_seconds(until=last_end) * 60
    assert speech["wpm_speech"] == pytest.approx(want, rel=0.05)
    assert sorted(p.name for p in video.parent.iterdir()) == ["talk_raw.mp4"]


@needs_media
def test_ac_3_3_no_audio_track(tmp_path, capsys):
    video = tmp_path / "silent.mp4"
    subprocess.run(
        [
            PATHS["ffmpeg"],
            "-v",
            "error",
            "-i",
            str(OUT / "reel_ref.mp4"),
            "-an",
            "-c:v",
            "copy",
            str(video),
        ],
        check=True,
    )
    out = tmp_path / "m.json"
    code = cli.main(
        ["measure", str(video), "--out", str(out), "--work-dir", str(tmp_path / "w"), "--no-ocr"]
    )
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["has_audio"] is False
    loud = data["loudness"]
    assert loud["integrated_lufs"] is None and loud["true_peak_dbtp"] is None
    assert loud["windows"] == [] and "нет звуковой дорожки" in loud["reason"]
    assert (
        data["speech"]["wpm_speech"] is None and "нет звуковой дорожки" in data["speech"]["reason"]
    )
    assert data["shots"]["count"] == 3  # видео при этом замерено


def _srt(path_or_zip_entry_text: list[dict]) -> str:
    def stamp(t: float) -> str:
        ms = round(t * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    blocks = []
    for i, c in enumerate(path_or_zip_entry_text, 1):
        blocks.append(f"{i}\n{stamp(c['start'])} --> {stamp(c['end'])}\n{c['text']}\n")
    return "\n".join(blocks)


@needs_media
def test_ac_3_4_batch_zip_of_three(tmp_path):
    zdir = tmp_path / "zipdir"
    zdir.mkdir()
    archive = zdir / "reels.zip"
    segs = [s for s in SPEC["talk_raw"]["segments"].values() if s["text"]]
    talk_srt = _srt(segs)
    ref_srt = _srt([{"start": 0.5, "end": 2.5, "text": "Один два три четыре"}])
    silent = tmp_path / "silent.mp4"
    subprocess.run(
        [
            PATHS["ffmpeg"],
            "-v",
            "error",
            "-i",
            str(OUT / "reel_ref.mp4"),
            "-an",
            "-c:v",
            "copy",
            str(silent),
        ],
        check=True,
    )
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(OUT / "talk_raw.mp4", "user a 2026 [x].mp4")
        zf.writestr("user a 2026 [x].srt", talk_srt)
        zf.write(OUT / "reel_ref.mp4", "../../evil/ref.mp4")  # zip slip: имя — не путь
        zf.writestr("../../evil/ref.srt", ref_srt)
        zf.write(silent, "dir/silent.mp4")
    before = sorted(
        p.name for p in tmp_path.rglob("*") if p != archive and p.parent != tmp_path / "out"
    )
    out = tmp_path / "out"
    code = cli.main(["measure", "--batch", str(archive), "--out", str(out)])
    assert code == 0
    prof = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    assert prof["found"] == 3 and prof["measured"] == 3 and prof["failures"] == []
    for key in ("shot_median_s", "wpm_speech", "integrated_lufs", "text_share"):
        stat = prof["params"][key]
        assert stat["median"] is not None and stat["q1"] is not None and stat["q3"] is not None
    md = (out / "profile.md").read_text(encoding="utf-8")
    for param in profile.PARAMS:
        assert param.label in md
    assert "Что не замерено" in md
    # рядом с zip новых файлов нет, за пределы папок архива ничего не вышло
    assert sorted(p.name for p in zdir.iterdir()) == ["reels.zip"]
    after = sorted(p.name for p in tmp_path.rglob("*") if p != archive and p.parent != out)
    assert [
        n for n in after if n not in before and n not in {"out", "profile.json", "profile.md"}
    ] == []
    assert not (tmp_path.parent / "evil").exists()


@needs_media
def test_batch_reports_unmeasurable_file_and_goes_on(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("broken.mp4", b"not a video")
        zf.write(OUT / "reel_ref.mp4", "ok.mp4")
    out = tmp_path / "out"
    code = cli.main(
        ["measure", "--batch", str(archive), "--out", str(out), "--no-speech", "--no-ocr"]
    )
    assert code == 0
    prof = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    assert prof["measured"] == 1 and [f["source"] for f in prof["failures"]] == ["reel-001"]
    assert "reel-001" in (out / "profile.md").read_text(encoding="utf-8")
    assert "broken.mp4" not in (out / "profile.json").read_text(encoding="utf-8")
    assert "broken.mp4" not in (out / "profile.md").read_text(encoding="utf-8")


def test_batch_rejects_missing_source(tmp_path, capsys):
    assert cli.main(["measure", "--batch", str(tmp_path / "nope.zip"), "--out", str(tmp_path)]) == 2


# --- части без видео ------------------------------------------------------------------------


def test_speech_blocks_split_on_pause_longer_than_one_second():
    units = [(0.0, 1.0, 1), (1.5, 2.0, 1), (3.2, 4.0, 1)]
    blocks = measure.speech_blocks(units)
    assert [(b["start"], b["end"], b["words"]) for b in blocks] == [(0.0, 2.0, 2), (3.2, 4.0, 1)]


def test_subtract_silence_and_windows():
    assert audio.subtract((0.0, 10.0), [(2.0, 3.0), (9.0, 12.0)]) == [(0.0, 2.0), (3.0, 9.0)]
    assert audio.subtract((4.0, 5.0), [(3.0, 6.0)]) == []
    assert audio.windows(12.0) == [(0.0, 5.0), (5.0, 12.0)]  # хвост 2 с < 2,5 с — к последнему
    assert audio.windows(13.0) == [(0.0, 5.0), (5.0, 10.0), (10.0, 13.0)]


def test_srt_is_read_and_counts_words(tmp_path):
    srt = tmp_path / "a.srt"
    srt.write_text(
        "1\n00:00:01,500 --> 00:00:03,000\nПривет, мир — э-э!\n\nмусор\n", encoding="utf-8"
    )
    cues = transcribe.read_srt(srt)
    assert cues == [{"start": 1.5, "end": 3.0, "text": "Привет, мир — э-э!"}]
    assert measure.count_words(cues[0]["text"]) == 3


def test_text_share_and_zone_from_frames(tmp_path):
    frames = tmp_path / "v.frames.json"
    frames.write_text(
        json.dumps(
            {
                "version": 1,
                "ocr": True,
                "duration": 10,
                "frames": [
                    {"t": 0.0, "lines": []},
                    {"t": 4.0, "lines": [{"text": "Титр", "box": [0.1, 0.70, 0.9, 0.80]}]},
                    {"t": 8.0, "lines": []},
                ],
            }
        ),
        encoding="utf-8",
    )
    sc = transcribe.Sidecars(frames=frames)
    text, intervals = measure.text_section(sc, 10.0)
    assert text["share"] == pytest.approx(0.4) and text["zone"] == "низ"
    assert text["center_y"] == pytest.approx(0.75)
    hook = measure.hook_section([1.0, 5.0], {"start_s": 0.4, "reason": None}, text, intervals)
    assert hook == {
        "window_s": 3.0,
        "shot_changes": 1,
        "has_text": False,
        "speech_start_s": 0.4,
        "speech_in_window": True,
    }


def test_profile_md_in_plain_russian(tmp_path):
    def reel(shot_median, text_share=None):
        return {
            "source": f"r{shot_median}.mp4",
            "duration_s": 30.0,
            "notes": [],
            "shots": {"count": 10, "median_s": shot_median, "per_minute": 20.0},
            "speech": {"wpm_speech": 150.0, "wpm_total": 120.0, "speech_s": 24.0, "start_s": 0.4},
            "loudness": {
                "integrated_lufs": -14.2,
                "true_peak_dbtp": -1.0,
                "block_spread_lu": 1.5,
                "window_spread_lu": 2.0,
            },
            "text": {"share": text_share, "center_y": 0.7},
            "hook": {"shot_changes": 1, "has_text": True, "speech_in_window": True},
        }

    measures = [reel(1.0), reel(1.4, 0.5), reel(2.1), reel(1.2, 0.0), reel(1.8)]
    prof = profile.build_profile(measures, [{"source": "reel-006", "reason": "нет видео"}], "тест", 6)
    stat = prof["params"]["shot_median_s"]
    assert (stat["q1"], stat["median"], stat["q3"]) == (1.2, 1.4, 1.8)
    md = profile.render_md(prof)
    assert "длина плана: обычно 1,4 с, у половины роликов 1,2–1,8 с." in md
    assert "доля времени с текстом на экране: обычно 25%" in md and "(замерено у 2 из 5)" in md
    assert "- reel-006: нет видео" in md
    assert "текст на экране в первые 3 с: у 100% роликов." in md


def test_batch_names_reels_by_number_and_keeps_file_names_only_in_a_runs_file(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    for name in ("user a 2026 [x].mp4", "b.mp4", "c.mp4"):
        (src / name).write_bytes(b"x")

    def fake_measure(paths, video, **kw):
        if video.stat().st_size == 0:
            raise RuntimeError("пусто")
        return {"duration_s": 30.0, "notes": ["заметка"], "shots": {"count": 10, "median_s": 1.4, "per_minute": 20.0},
                "speech": {"wpm_speech": 150.0}, "loudness": {}, "text": {}, "hook": {}}  # fmt: skip

    monkeypatch.setattr(batch.measure, "measure_video", fake_measure)
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path / "repo")
    (src / "c.mp4").write_bytes(b"")  # третий не замерится: номер всё равно по порядку в источнике
    out = tmp_path / "profiles" / "demo"
    prof = batch.run_batch(PATHS, src, out, use_speech=False, use_ocr=False, log=lambda m: None)
    assert [r["source"] for r in prof["reels"]] == ["reel-001", "reel-003"]
    saved = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    assert [r["source"] for r in saved["reels"]] == ["reel-001", "reel-003"]
    for name in ("user a 2026 [x]", "b.mp4"):
        assert name not in (out / "profile.json").read_text(encoding="utf-8")
        assert name not in (out / "profile.md").read_text(encoding="utf-8")
    mapping = json.loads(
        (tmp_path / "repo" / "runs" / "batch-sources" / "demo.json").read_text(encoding="utf-8")
    )
    assert mapping == {"reel-001": "b.mp4", "reel-002": "c.mp4 — RuntimeError: пусто", "reel-003": "user a 2026 [x].mp4"}  # и незамеренный
    assert "c.mp4" not in (out / "profile.json").read_text(encoding="utf-8")
    assert "c.mp4" not in (out / "profile.md").read_text(encoding="utf-8")
    assert sorted(p.name for p in out.iterdir()) == ["profile.json", "profile.md"]


def test_batch_failure_reason_has_no_archive_file_name(tmp_path, monkeypatch):
    arc = tmp_path / "media.zip"
    with zipfile.ZipFile(arc, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("b.mp4", b"x" * 64)
        zf.writestr("aa.sample.user 2026 [Ab_12CdEf34] " + "x" * 90 + "\u2028.mp4", b"y" * 64)
    raw = bytearray(arc.read_bytes())
    raw[raw.find(b"y" * 64)] = ord("z")  # CRC записи не сойдётся
    arc.write_bytes(bytes(raw))
    measured = {"duration_s": 30.0, "notes": [], "shots": {"count": 10, "median_s": 1.4, "per_minute": 20.0},
                "speech": {"wpm_speech": 150.0}, "loudness": {}, "text": {}, "hook": {}}  # fmt: skip
    monkeypatch.setattr(batch.measure, "measure_video", lambda paths, video, **kw: dict(measured))
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path / "repo")
    out = tmp_path / "profiles" / "demo"
    logs: list[str] = []
    batch.run_batch(PATHS, arc, out, use_speech=False, use_ocr=False, log=logs.append)
    failed = next(m for m in logs if "не замерен" in m)
    assert "BadZipFile: " in failed and len(failed.split("BadZipFile: ", 1)[1]) > 3  # на консоли — текст ошибки
    saved = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    assert saved["failures"] and saved["failures"][0]["source"] == "reel-001"
    for name in ("profile.json", "profile.md"):
        text = (out / name).read_text(encoding="utf-8")
        assert "sample.user" not in text and "Ab_12" not in text and "xxxx" not in text
    assert saved["failures"][0]["reason"] == "BadZipFile"
    mapping = json.loads((tmp_path / "repo" / "runs" / "batch-sources" / "demo.json").read_text("utf-8"))
    assert "sample.user" in mapping["reel-001"] and "BadZipFile" in mapping["reel-001"]


def test_committed_profile_names_reels_by_number_not_by_account_file_names():
    doc = json.loads((config.REPO_ROOT / "profiles" / "insta-saves" / "profile.json").read_text("utf-8"))
    ids = [r["source"] for r in doc["reels"]]
    assert ids == [f"reel-{i:03d}" for i in range(1, len(ids) + 1)] and doc["measured"] == len(ids)
    assert "profile.md" in (config.REPO_ROOT / "README.md").read_text(encoding="utf-8")


# --- рабочая папка, громкость ---------------------------------------------------------------


def _fake_transcribe_tool(tmp_path: Path) -> dict:
    """TranscribeTool-заглушка: пишет .words.json с содержимым видео вместо слов."""
    tool = tmp_path / "tool"
    tool.mkdir()
    (tool / "transcribe.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(__file__).with_name('seen_path.txt').write_text(os.environ['PATH'])\n"
        "v = Path(sys.argv[1])\n"
        "doc = {'words': [{'w': v.read_text(), 'start': 0.0, 'end': 1.0, 'p': 1.0}]}\n"
        "v.with_name(v.stem + '.words.json').write_text(json.dumps(doc))\n",
        encoding="utf-8",
    )
    ffmpeg = tmp_path / "ffmpeg-bin" / "ffmpeg"
    return {
        "transcribe_python": sys.executable,
        "transcribe_dir": str(tool),
        "transcribe_ref": commit_tool(tool),
        "ffmpeg": str(ffmpeg),
    }


def test_same_name_videos_do_not_share_work_dir_sidecars(tmp_path):
    paths = _fake_transcribe_tool(tmp_path)
    first, second = tmp_path / "a" / "clip.mp4", tmp_path / "b" / "clip.mp4"
    for video, body in ((first, "первое"), (second, "второе, длиннее")):
        video.parent.mkdir()
        video.write_text(body, encoding="utf-8")
    work = tmp_path / "w"
    sc1 = transcribe.prepare(paths, first, work, want_frames=False)
    assert transcribe.read_words(sc1.words)["words"][0]["w"] == "первое" and sc1.notes == []
    sc1b = transcribe.prepare(
        paths, first, work, want_frames=False
    )  # то же видео — берётся готовое
    assert sc1b.notes == []
    sc2 = transcribe.prepare(paths, second, work, want_frames=False)
    assert transcribe.read_words(sc2.words)["words"][0]["w"] == "второе, длиннее"
    assert any("другое видео" in n for n in sc2.notes)
    assert transcribe.work_dir_name(first) != transcribe.work_dir_name(second)


def _commit_change(tool: Path, body: str) -> str:
    (tool / "transcribe.py").write_text(body, encoding="utf-8")
    git = ["git", "-C", str(tool)]
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                    "commit", "-qm", "next"], check=True)  # fmt: skip
    return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def test_pin_problem_names_what_is_off(tmp_path):
    paths = _fake_transcribe_tool(tmp_path)
    tool = Path(paths["transcribe_dir"])
    assert transcribe.pin_problem(paths) is None
    assert "transcribe_ref" in transcribe.pin_problem({**paths, "transcribe_ref": ""})
    assert "стоит на" in transcribe.pin_problem({**paths, "transcribe_ref": "0" * 40})
    assert "не git" in transcribe.pin_problem({**paths, "transcribe_dir": str(tmp_path / "nogit")})
    (tool / "transcribe.py").write_text("print('правка')\n", encoding="utf-8")
    assert "незакоммиченные" in transcribe.pin_problem(paths)
    assert transcribe.tool_commit(paths).endswith("+dirty")


def test_unpinned_tool_is_not_run(tmp_path):
    paths = {**_fake_transcribe_tool(tmp_path), "transcribe_ref": "0" * 40}
    video = tmp_path / "a" / "clip.mp4"
    video.parent.mkdir()
    video.write_text("видео", encoding="utf-8")
    sc = transcribe.prepare(paths, video, tmp_path / "w", want_frames=False, use_beside=False)
    assert sc.words is None and any("закреплённом коммите" in n for n in sc.notes)


def test_new_tool_commit_recounts_cached_words(tmp_path):
    paths = _fake_transcribe_tool(tmp_path)
    video = tmp_path / "a" / "clip.mp4"
    video.parent.mkdir()
    video.write_text("видео", encoding="utf-8")
    work = tmp_path / "w"
    sc1 = transcribe.prepare(paths, video, work, want_frames=False, use_beside=False)
    assert transcribe.read_words(sc1.words)["words"][0]["w"] == "видео"
    body = (Path(paths["transcribe_dir"]) / "transcribe.py").read_text(encoding="utf-8")
    ref = _commit_change(Path(paths["transcribe_dir"]), body.replace("v.read_text()", "'новая версия'"))
    sc2 = transcribe.prepare({**paths, "transcribe_ref": ref}, video, work, want_frames=False, use_beside=False)
    assert transcribe.read_words(sc2.words)["words"][0]["w"] == "новая версия"
    assert any("другой версией TranscribeTool" in n for n in sc2.notes)


def test_transcribe_tool_sees_paths_yaml_ffmpeg_first_in_path(tmp_path):
    paths = _fake_transcribe_tool(tmp_path)
    video = tmp_path / "a" / "clip.mp4"
    video.parent.mkdir()
    video.write_text("видео", encoding="utf-8")
    transcribe.prepare(paths, video, tmp_path / "w", want_frames=False)
    seen = (Path(paths["transcribe_dir"]) / "seen_path.txt").read_text(encoding="utf-8")
    assert seen.startswith(str(Path(paths["ffmpeg"]).parent) + os.pathsep)


def test_foreign_work_dir_without_marker_is_not_touched(tmp_path):
    paths = _fake_transcribe_tool(tmp_path)
    video = tmp_path / "a" / "clip.mp4"
    video.parent.mkdir()
    video.write_text("видео", encoding="utf-8")
    work = tmp_path / "b"
    work.mkdir()
    mine = {"clip.mp4": "чужое видео", "clip.txt": "мой текст", "clip.srt": "мои субтитры"}
    for name, body in mine.items():
        (work / name).write_text(body, encoding="utf-8")
    with pytest.raises(transcribe.TranscribeError, match="создан.* не харнесом"):
        transcribe.prepare(paths, video, work, want_frames=False)
    assert {n: (work / n).read_text(encoding="utf-8") for n in mine} == mine
    assert not (work / transcribe.MARKER).exists()


def test_harness_work_dir_with_other_marker_is_replaced(tmp_path):
    paths = _fake_transcribe_tool(tmp_path)
    video = tmp_path / "a" / "clip.mp4"
    video.parent.mkdir()
    video.write_text("новое", encoding="utf-8")
    work = tmp_path / "w"
    work.mkdir()
    (work / transcribe.MARKER).write_text('{"path": "/x/clip.mp4", "size": 1}', encoding="utf-8")
    (work / "clip.mp4").write_text("старое", encoding="utf-8")
    (work / "clip.txt").write_text("старый текст", encoding="utf-8")
    sc = transcribe.prepare(paths, video, work, want_frames=False)
    assert any("другое видео" in n for n in sc.notes)
    assert transcribe.read_words(sc.words)["words"][0]["w"] == "новое"
    assert json.loads((work / transcribe.MARKER).read_text(encoding="utf-8")) == {
        **transcribe.fingerprint(video), "transcribe": paths["transcribe_ref"]
    }


def test_empty_work_dir_without_marker_gets_marker(tmp_path):
    paths = _fake_transcribe_tool(tmp_path)
    video = tmp_path / "a" / "clip.mp4"
    video.parent.mkdir()
    video.write_text("видео", encoding="utf-8")
    work = tmp_path / "w"
    sc = transcribe.prepare(paths, video, work, want_frames=False)
    assert sc.notes == [] and sc.words is not None
    assert json.loads((work / transcribe.MARKER).read_text(encoding="utf-8")) == {
        **transcribe.fingerprint(video), "transcribe": paths["transcribe_ref"]
    }


def test_loudness_separates_failure_from_silence(tmp_path):
    bad = {"ffmpeg": str(tmp_path / "no-such-ffmpeg")}
    res = audio.loudness(bad, tmp_path / "x.wav")
    assert res["lufs"] is None and res["reason"].startswith("не отработал")
    fail = tmp_path / "fail.sh"
    fail.write_text("#!/bin/sh\necho boom >&2\nexit 3\n", encoding="utf-8")
    fail.chmod(0o755)
    res = audio.loudness({"ffmpeg": str(fail)}, tmp_path / "x.wav")
    assert res["reason"].startswith("не отработал") and "код 3" in res["reason"]
    silent = tmp_path / "silence.wav"
    subprocess.run(
        [
            PATHS["ffmpeg"],
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            "2",
            str(silent),
        ],
        check=True,
    )
    res = audio.loudness(PATHS, silent)
    assert res["lufs"] is None and res["reason"] is None
    sect = measure.loudness_section(bad, silent, 2.0, {"blocks": []}, True)
    assert "громкость не измерена" in sect["reason"]
    sect = measure.loudness_section(PATHS, silent, 2.0, {"blocks": []}, True)
    assert sect["reason"] == "звук есть, но это тишина"


def _fake_frames_tool(tmp_path: Path) -> dict:
    """frames.py-заглушка как настоящий: готовый `<имя>_frames/index.json` берёт без пересчёта."""
    paths = _fake_transcribe_tool(tmp_path)
    (Path(paths["transcribe_dir"]) / "frames.py").write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "v = Path(sys.argv[1])\n"
        "idx = v.parent / (v.stem + '_frames') / 'index.json'\n"
        "if not idx.exists():\n"
        "    idx.parent.mkdir()\n"
        "    idx.write_text(json.dumps({'text': v.read_text(), 'args': sys.argv[2:]}))\n"
        "text = json.loads(idx.read_text())['text']\n"
        "(v.parent / (v.stem + '.frames.md')).write_text(text)\n"
        "doc = {'ocr': True, 'frames': [{'t': 0.0, 'lines': [{'text': text, 'box': [0, 0, 1, 1]}]}]}\n"
        "(v.parent / (v.stem + '.frames.json')).write_text(json.dumps(doc))\n",
        encoding="utf-8",
    )
    return paths


def _first_line(sc: transcribe.Sidecars) -> str:
    return transcribe.read_frames(sc.frames)["frames"][0]["lines"][0]["text"]


def test_other_video_with_same_name_does_not_reuse_frame_cache(tmp_path):
    paths = _fake_frames_tool(tmp_path)
    first, second = tmp_path / "a" / "clip.mp4", tmp_path / "b" / "clip.mp4"
    for video, body in ((first, "первое"), (second, "второе")):
        video.parent.mkdir()
        video.write_text(body, encoding="utf-8")
    work = tmp_path / "w"
    kw = {"want_words": False, "use_beside": False}
    assert _first_line(transcribe.prepare(paths, first, work, **kw)) == "первое"
    (work / ".clip_frames.partial").mkdir()  # оборванный прошлый запуск
    (work / ".clip_chunks").mkdir()
    sc = transcribe.prepare(paths, second, work, **kw)
    assert _first_line(sc) == "второе"  # не кадры первого ролика
    assert any("другое видео" in n for n in sc.notes)
    assert not (work / ".clip_frames.partial").exists() and not (work / ".clip_chunks").exists()


def test_frames_args_are_passed_and_a_sparse_old_result_is_recomputed(tmp_path):
    paths = _fake_frames_tool(tmp_path)
    video = tmp_path / "a" / "clip.mp4"
    video.parent.mkdir()
    video.write_text("кадры", encoding="utf-8")
    work = tmp_path / "w"
    kw = {"want_words": False, "use_beside": False}
    transcribe.prepare(paths, video, work, **kw)  # прежний запуск: ключей frames.py не было
    (work / "clip_frames" / "index.json").unlink()  # у заглушки индекс — её единственный кэш
    (work / "clip_frames").rmdir()
    sc = transcribe.prepare(paths, video, work, frames_args=["--interval", "1"], **kw)
    index = json.loads((work / "clip_frames" / "index.json").read_text(encoding="utf-8"))
    assert index["args"] == ["--interval", "1"] and sc.frames is not None
    # те же ключи — готовое берётся, frames.py не запускается
    (work / "clip.frames.json").write_text("{}", encoding="utf-8")
    again = transcribe.prepare(paths, video, work, frames_args=["--interval", "1"], **kw)
    assert again.frames is not None and (work / "clip.frames.json").read_text() == "{}"


def test_merge_spans_is_one_rule_for_measure_cut_and_assemble(monkeypatch):
    from harness import assemble

    spans = [(0.0, 1.0), (1.25, 2.0), (2.3, 3.0)]
    assert measure.merge_spans(spans, 0.25) == [(0.0, 2.0), (2.3, 3.0)]  # зазор ровно gap сливается
    words = [{"start": a, "end": b} for a, b in spans]
    assert assemble.speech_intervals(words, 0.25) == measure.merge_spans(spans, 0.25)
    from harness import cut

    seen: list[tuple] = []
    real = cut.merge_spans
    monkeypatch.setattr(cut, "merge_spans", lambda sp, gap=0.25: seen.append((list(sp), gap)) or real(sp, gap))
    plan = cut.plan_cut(
        [cut.Word("а", 0.0, 0.1), cut.Word("ээ", 1.0, 1.4), cut.Word("б", 1.41, 2.0)],
        [],
        3.0,
        config.load_cut(),
        full=True,
    )
    assert seen and seen[0][1] == 0.02 and plan.keep  # `cut` склеивает вырезы тем же правилом


def test_aac_settings_have_one_source(tmp_path, monkeypatch):
    from harness import assemble, cut, ingest

    assert audio.AAC_ARGS == ["-c:a", "aac", "-b:a", audio.AAC_BITRATE, "-ar", audio.SAMPLE_RATE]
    assert audio.AAC_BITRATE == "128k"  # 192k зависает (D17 этапа 5)
    assert audio.SAMPLE_RATE == "48000"
    info = {"has_audio": True, "width": 1080, "height": 1920, "fps": 30.0, "codec": "h264"}
    ingest_cmd = ingest.build_cmd(PATHS, tmp_path / "a.mp4", tmp_path / "b.mp4", info)
    seen: list[list[str]] = []
    monkeypatch.setattr(audio, "run_ffmpeg", lambda cmd, timeout, what: seen.append(cmd))
    cut.render_rough(PATHS, tmp_path / "a.mp4", [(0.0, 1.0)], tmp_path / "r.mp4", tmp_path / "g.txt", 0.01, True)
    calls: list[tuple] = []
    monkeypatch.setattr(assemble.ffskill, "run_script", lambda paths, name, *args, **kw: calls.append(args))
    (tmp_path / "n.mp4").write_bytes(b"x")
    assemble.normalize(PATHS, tmp_path / "a.mp4", tmp_path / "n.mp4", -14.0, -1.5)
    for cmd in (ingest_cmd, seen[0]):
        i = cmd.index("-c:a")
        assert cmd[i : i + len(audio.AAC_ARGS)] == audio.AAC_ARGS
    args = list(calls[0])
    assert args[args.index("--audio-bitrate") + 1] == audio.AAC_BITRATE
    assert args[args.index("--sample-rate") + 1] == audio.SAMPLE_RATE
    from harness import reel

    monkeypatch.setattr(reel.ingest, "ingest", lambda paths, src, dest: None)
    monkeypatch.setattr(
        reel.probe, "probe", lambda paths, p: {"has_audio": True, "width": 1080, "height": 1920}
    )
    seen.clear()
    reel.join_roll_a(PATHS, [tmp_path / "1.mp4", tmp_path / "2.mp4"], tmp_path / "ra")
    i = seen[0].index("-c:a")
    assert seen[0][i : i + len(audio.AAC_ARGS)] == audio.AAC_ARGS
