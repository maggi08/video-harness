"""AC-4.1–4.8: приёмщик `harness qa` на роликах-нарушителях, собранных ffmpeg-ом в tmp."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from harness import audio, cli, config, measure, qa, request, transcribe

PATHS = config.load_paths()
TOL = config.load_tolerances()  # те же допуски, что читает qa: файл один
GOOD_SECONDS = 6.0
HEARD = [
    "Мы",
    "делаем",
    "рилс",
    "в",
    "Remotion",
    "и",
    "Claude",
    "Code",
    "сегодня",
    "вместе",
]  # 10 слов, по 0,6 с


# кодирование тестовых видео: общий хвост команды ffmpeg (перед путём результата)
_ENCODE = ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-g", "30",
           "-c:a", "aac", "-b:a", "128k"]  # fmt: skip


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _tone_under_noise(dest: Path, tone: str, seconds: float, noise: float = 0.05) -> Path:
    """Видео с тоном `tone` (выражение `aevalsrc`) под ровным белым шумом (по умолчанию около −31 дБ RMS)."""
    _run([PATHS["ffmpeg"], "-nostdin", "-v", "error", "-y",
          "-f", "lavfi", "-i", f"color=c=0x203040:s=1080x1920:r=30:d={seconds}",
          "-f", "lavfi", "-i", f"aevalsrc='{tone}':d={seconds}:s=48000",
          "-f", "lavfi", "-i", f"anoisesrc=a={noise}:d={seconds}:r=48000:c=white",
          "-filter_complex", "[1:a][2:a]amix=inputs=2:normalize=0:duration=first[a]",
          "-map", "0:v", "-map", "[a]", *_ENCODE, str(dest)])  # fmt: skip
    return dest


def make_video(
    dest: Path,
    segments: list[tuple[float, float | None]],
    *,
    size: tuple[int, int] = (1080, 1920),
    gain_db: float | None = None,
) -> Path:
    """Видео с тоном: сегменты (секунд, громкость LUFS | None — тишина) один за другим.

    `gain_db` — вместо LUFS: усиление к тону по умолчанию (для true peak).
    """
    unit = dest.with_suffix(".unit.wav")
    _run([PATHS["ffmpeg"], "-v", "error", "-y", "-f", "lavfi", "-i",
          "sine=frequency=440:sample_rate=48000:duration=3", "-ac", "1", str(unit)])  # fmt: skip
    base = audio.loudness(PATHS, unit)["lufs"]
    inputs, chain = [], []
    for i, (seconds, lufs) in enumerate(segments):
        if lufs is None:
            src = f"anullsrc=r=48000:cl=mono:d={seconds}"
            volume = 0.0
        else:
            src = f"sine=frequency=440:sample_rate=48000:duration={seconds}"
            volume = gain_db if gain_db is not None else lufs - base
        inputs += ["-f", "lavfi", "-i", src]
        chain.append(f"[{i + 1}:a]volume={volume}dB[a{i}]")
    total = sum(s for s, _ in segments)
    concat = (
        "".join(f"[a{i}]" for i in range(len(segments))) + f"concat=n={len(segments)}:v=0:a=1[a]"
    )
    _run([PATHS["ffmpeg"], "-v", "error", "-y",
          "-f", "lavfi", "-i", f"color=c=0x203040:s={size[0]}x{size[1]}:r=30:d={total}",
          *inputs, "-filter_complex", ";".join([*chain, concat]),
          "-map", "0:v", "-map", "[a]", *_ENCODE, str(dest)])  # fmt: skip
    unit.unlink()
    return dest


def words_doc(words: list[str], start: float = 0.0, step: float = 0.6, language="ru") -> dict:
    return {
        "language": language,
        "words": [
            {"w": w, "start": round(start + i * step, 3), "end": round(start + (i + 1) * step, 3)}
            for i, w in enumerate(words)
        ],
    }


def frames_doc(t: float = 0.0, box=(0.1, 0.30, 0.9, 0.40)) -> dict:
    return {"ocr": True, "frames": [{"t": 0.0, "lines": []}] + [
        {"t": t, "lines": [{"text": "Заголовок", "box": list(box)}]}
    ]}  # fmt: skip


@pytest.fixture(scope="module")
def good(tmp_path_factory) -> Path:
    return make_video(tmp_path_factory.mktemp("media") / "good.mp4", [(GOOD_SECONDS, -14.0)])


def _sub(tmp_path: Path, name: str) -> Path:
    (tmp_path / name).mkdir()
    return tmp_path / name


class Case:
    """Ролик в своей папке; готовые .words.json/.frames.json засеяны в рабочую папку с меткой
    ролика (Whisper не нужен): `qa` берёт слова и кадры только оттуда."""

    def __init__(self, tmp_path: Path, source: Path, **kw):
        self.dir = tmp_path / "src"
        self.dir.mkdir()
        self.video = self.dir / "reel.mp4"
        shutil.copyfile(source, self.video)
        self.out = tmp_path / "out"
        self.work = tmp_path / "work"
        words = kw.get("words", words_doc(HEARD))
        frames = kw.get("frames", frames_doc())
        identity = transcribe.work_identity(PATHS, self.video)  # та же метка, что поставит qa
        transcribe.claim_work_dir(self.video, self.work, transcribe.Sidecars(), identity=identity)
        if words is not None:
            (self.work / "reel.words.json").write_text(json.dumps(words), encoding="utf-8")
        if frames is not None:
            (self.work / "reel.frames.json").write_text(json.dumps(frames), encoding="utf-8")
            # снято с теми же ключами, что просит qa: готовое берётся, frames.py не запускается
            transcribe.record_frames_args(self.work / "reel.frames-args.json", qa.FRAMES_ARGS)
        self.subs = None
        subs = kw.get("subs", words_doc(HEARD))
        if subs is not None:
            self.subs = tmp_path / "captions.json"
            self.subs.write_text(json.dumps(subs, ensure_ascii=False), encoding="utf-8")
        self.request = None
        if kw.get("request"):
            self.request = tmp_path / "request.md"
            self.request.write_text(kw["request"], encoding="utf-8")
        self.ref = kw.get("ref")

    def run(self) -> dict:
        report = qa.run_qa(
            PATHS,
            self.video,
            work_dir=self.work,
            ref=self.ref,
            request_path=self.request,
            subs_path=self.subs,
        )
        return report

    def rows(self, report: dict | None = None) -> dict[str, dict]:
        return {r["id"]: r for r in (report or self.run())["rows"]}


def reference_m_json(path: Path, **over) -> Path:
    doc = {
        "duration_s": GOOD_SECONDS,
        "shots": {"count": 1, "median_s": GOOD_SECONDS},
        "speech": {"wpm_speech": 100.0},
    }
    doc.update(over)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


# --- AC-4.1 --------------------------------------------------------------------------------


def test_ac_4_1_matching_reference_passes_with_exit_zero(good, tmp_path):
    case = Case(tmp_path, good, request="язык: ru\nимена и термины: Remotion, Claude Code\n")
    before = sorted(p.name for p in case.dir.iterdir())
    ref_video = tmp_path / "ref.mp4"
    shutil.copyfile(good, ref_video)
    (tmp_path / "ref.words.json").write_text(json.dumps(words_doc(HEARD)), encoding="utf-8")
    code = cli.main(
        ["qa", str(case.video), "--ref", str(ref_video), "--request", str(case.request),
         "--subs", str(case.subs), "--out", str(case.out), "--work-dir", str(case.work)]
    )  # fmt: skip
    assert code == 0
    report = json.loads((case.out / "qa.json").read_text(encoding="utf-8"))
    assert report["passed"] and report["failed"] == []
    assert {r["verdict"] for r in report["rows"]} <= {qa.PASS, qa.INFO}
    assert {"size", "fps", "lufs", "peak", "blocks", "hook", "wer", "safe_zone"} <= {
        r["id"] for r in report["rows"]
    }
    # рядом с исходным роликом ничего не записано; всё лежит в --out
    assert sorted(p.name for p in case.dir.iterdir()) == before
    assert (case.out / "qa.md").is_file() and (case.out / "sheet-01.jpg").stat().st_size > 1000
    assert "| параметр | наш | образец | допуск | вердикт |" in (case.out / "qa.md").read_text()


def test_ac_4_1_request_duration_is_blocking_and_reference_duration_is_not(good, tmp_path):
    # заявка 30 с, ролик 34,5 с → FAIL (граница ±10% из tolerances.yaml)
    m = {"duration_s": 34.5}
    (row,) = qa.request_duration_row(m, request.Request(duration_s=30.0), TOL)
    assert row["verdict"] == qa.FAIL and row["blocking"]
    assert "34,5" in row["details"][0] and "30,0" in row["details"][0]
    (row,) = qa.request_duration_row({"duration_s": 33.0}, request.Request(duration_s=30.0), TOL)
    assert row["verdict"] == qa.PASS  # ровно +10%
    assert qa.request_duration_row(m, request.Request(), TOL) == []
    # целиком: ролик 6 с при `длительность: 5` — FAIL, код выхода 1
    case = Case(tmp_path, good, request="длительность: 5\n")
    code = cli.main(
        ["qa", str(case.video), "--request", str(case.request), "--subs", str(case.subs),
         "--out", str(case.out), "--work-dir", str(case.work)]
    )  # fmt: skip
    assert code == 1
    assert json.loads((case.out / "qa.json").read_text())["failed"] == ["duration_request"]


def test_ac_4_1_fifteen_percent_longer_than_reference_is_informational(good, tmp_path):
    ref = reference_m_json(tmp_path / "ref.json", duration_s=round(GOOD_SECONDS / 1.15, 3))
    case = Case(tmp_path, good, ref=ref)
    report = case.run()
    row = case.rows(report)["duration"]
    assert row["verdict"] == qa.INFO and not row["blocking"]
    assert row["data"]["within"] is False  # +15% при допуске ±10%
    assert report["passed"]


# --- AC-4.2 --------------------------------------------------------------------------------


def test_ac_4_2_wrong_frame_size_fails_with_numbers(tmp_path):
    video = make_video(tmp_path / "wide.mp4", [(3.0, -14.0)], size=(1920, 1080))
    case = Case(tmp_path, video, words=words_doc(HEARD[:5]), subs=words_doc(HEARD[:5]))
    rows = case.rows()
    assert rows["size"]["verdict"] == qa.FAIL
    assert rows["size"]["ours"] == "1920×1080"
    assert "1920×1080" in rows["size"]["details"][0]
    assert rows["platform"]["verdict"] == qa.FAIL  # check.py --platform reels тоже недоволен


def test_ac_4_2_quiet_reel_fails_loudness(tmp_path):
    video = make_video(tmp_path / "quiet.mp4", [(3.0, -20.0)])
    case = Case(tmp_path, video, words=words_doc(HEARD[:5]), subs=words_doc(HEARD[:5]))
    row = case.rows()["lufs"]
    assert row["verdict"] == qa.FAIL
    assert float(row["ours"].replace(",", ".").replace("−", "-")) == pytest.approx(-20.0, abs=0.6)
    assert row["tolerance"] == f"±{int(TOL['loudness']['tolerance_lu'])} LU"


def test_ac_4_2_hot_peak_fails_true_peak(tmp_path):
    video = make_video(tmp_path / "hot.mp4", [(3.0, -14.0)], gain_db=17.5)  # пик около -0,5 dBFS
    case = Case(tmp_path, video, words=words_doc(HEARD[:5]), subs=words_doc(HEARD[:5]))
    row = case.rows()["peak"]
    assert row["verdict"] == qa.FAIL
    assert float(row["ours"].replace(",", ".").replace("−", "-")) > TOL["loudness"]["true_peak_max_dbtp"]


# --- AC-4.3 --------------------------------------------------------------------------------


def test_ac_4_3_quiet_speech_block_fails_with_its_time(tmp_path):
    video = make_video(tmp_path / "blocks.mp4", [(5.0, -14.0), (1.5, None), (1.5, -19.0)])
    words = {
        "language": "ru",
        "words": [{"w": f"слово{i}", "start": 0.5 * i, "end": 0.5 * (i + 1)} for i in range(10)]
        + [{"w": f"тихо{i}", "start": 6.5 + 0.5 * i, "end": 7.0 + 0.5 * i} for i in range(3)],
    }
    case = Case(tmp_path, video, words=words, subs=words)
    row = case.rows()["blocks"]
    assert row["verdict"] == qa.FAIL
    (bad,) = row["data"]["offenders"]
    assert bad["start"] == pytest.approx(6.5, abs=0.15) and bad["end"] == pytest.approx(
        8.0, abs=0.15
    )
    assert "6,5" in row["details"][0] and "8,0" in row["details"][0]


def test_ac_4_3_quiet_five_second_stretch_inside_continuous_speech_fails(tmp_path):
    # после `cut` речь без пауз — один блок: провал на 5 с виден только по окнам
    video = make_video(tmp_path / "flat.mp4", [(5.0, -14.0), (5.0, -19.0), (5.0, -14.0)])
    words = {
        "language": "ru",
        "words": [{"w": f"слово{i}", "start": 0.5 * i, "end": 0.5 * (i + 1)} for i in range(30)],
    }
    case = Case(tmp_path, video, words=words, subs=words)
    row = case.rows()["blocks"]
    assert row["verdict"] == qa.FAIL
    (bad,) = row["data"]["offenders"]
    assert bad["kind"] == "окно" and bad["start"] == pytest.approx(5.0) and bad["end"] == 10.0
    assert "окно 5,00–10,00 с" in row["ours"]  # строка называет, какой кусок отходит больше всех


def _noisy_phrases_video(dest: Path) -> Path:
    """15 с: тон с паузами 0,3 с каждую секунду под шумом; на 5–10 с тише на 5 дБ."""
    tone = "if(lt(mod(t,1),0.7),if(between(t,5,10),0.169,0.3),0)*sin(2*PI*440*t)"
    return _tone_under_noise(dest, tone, 15)


def test_ac_4_3_quiet_stretch_under_noise_with_micropauses_still_fails(tmp_path):
    # паузы 0,3 с огибающая находит (от 0,1 с), но это не паузы речи: окно с провалом остаётся окном
    video = _noisy_phrases_video(tmp_path / "phrases.mp4")
    words = {
        "language": "ru",
        "words": [{"w": f"слово{i}", "start": 0.5 * i, "end": 0.5 * (i + 1)} for i in range(30)],
    }
    case = Case(tmp_path, video, words=words, subs=words)
    row = case.rows()["blocks"]
    assert row["verdict"] == qa.FAIL
    assert any(o["kind"] == "окно" and o["start"] == 5.0 for o in row["data"]["offenders"])


def test_ac_4_3_deep_dip_hidden_by_envelope_pauses_still_fails(tmp_path):
    # провал на 5–10 с настолько глубокий, что огибающая видит в нём паузы (2,0 с, 40 % окна):
    # слова при этом идут сплошь, окно остаётся окном и провал не прячет сам себя
    words = tmp_path / "w.words.json"
    words.write_text(json.dumps({
        "language": "ru",
        "words": [{"w": f"слово{i}", "start": 0.5 * i, "end": 0.5 * (i + 1)} for i in range(30)],
    }), encoding="utf-8")  # fmt: skip
    quiet = [(5.2, 5.8), (6.6, 7.2), (8.0, 8.8)]
    speech, _ = measure.speech_section(transcribe.Sidecars(words=words), 15.0, quiet)
    wins = [(0.0, 5.0, -14.0), (5.0, 10.0, -24.0), (10.0, 15.0, -14.0)]
    loud = {
        "blocks": [{"start": b["start"], "end": b["end"], "lufs": -14.5} for b in speech["blocks"]],
        "windows": [
            {"start": a, "end": b, "lufs": v,
             "speech_share": round(measure.speech_share((a, b), speech["voiced"]), 2)}
            for a, b, v in wins
        ],
    }  # fmt: skip
    assert loud["windows"][1]["speech_share"] == 1.0
    row = qa._blocks_row(loud, -14.5, 3.0, "")
    assert row["verdict"] == qa.FAIL
    assert any(o["kind"] == "окно" and o["start"] == 5.0 for o in row["data"]["offenders"])


def test_ac_4_3_half_silent_window_is_not_counted():
    loud = {
        "blocks": [{"start": 0.0, "end": 5.0, "lufs": -14.0}],
        "windows": [
            {"start": 0.0, "end": 5.0, "lufs": -14.0, "speech_share": 1.0},
            {"start": 5.0, "end": 10.0, "lufs": -22.0, "speech_share": 0.5},
        ],
    }
    row = qa._blocks_row(loud, -14.0, 3.0, "")
    assert row["verdict"] == qa.PASS
    loud["windows"][1]["speech_share"] = 0.8  # ровно 80% — уже считается
    assert qa._blocks_row(loud, -14.0, 3.0, "")["verdict"] == qa.FAIL


# --- AC-4.4 --------------------------------------------------------------------------------


def test_ac_4_4_misspelled_name_fails_with_word_and_time(good, tmp_path):
    subs = words_doc([("Remoshn" if w == "Remotion" else w) for w in HEARD])
    case = Case(
        tmp_path, good, subs=subs, request="имена и термины: Remotion, Claude Code\nязык: ru\n"
    )
    rows = case.rows()
    assert rows["names"]["verdict"] == qa.FAIL
    (bad,) = rows["names"]["data"]["mismatches"]
    assert bad["written"] == "Remoshn" and bad["term"] == "Remotion"
    assert bad["start"] == pytest.approx(2.4) and "2,40–3,00 с" in rows["names"]["details"][0]
    assert rows["wer"]["verdict"] == qa.PASS  # одно слово из десяти — ровно 10%


def test_ac_4_4_term_case_is_checked_against_request():
    subs = qa.tokens_from_words(words_doc(["Мы", "делаем", "claude", "code", "и", "remotion"]))
    bad = qa.name_mismatches(["Claude Code", "Remotion"], subs, TOL["subtitles"]["name_similarity"])
    assert [b["written"] for b in bad] == ["claude code", "remotion"]
    good_subs = qa.tokens_from_words(words_doc(["Claude", "Code", "и", "Remotion"]))
    assert (
        qa.name_mismatches(
            ["Claude Code", "Remotion"], good_subs, TOL["subtitles"]["name_similarity"]
        )
        == []
    )
    assert (
        qa.name_mismatches(
            ["Claude Code"],
            qa.tokens_from_words(words_doc(["Мы"])),
            TOL["subtitles"]["name_similarity"],
        )
        == []
    )


def test_ac_4_4_subtitle_words_differing_from_audio_fail_with_list(good, tmp_path):
    changed = {"делаем": "делали", "рилс": "ролик", "сегодня": "завтра"}
    subs = words_doc([changed.get(w, w) for w in HEARD])
    case = Case(tmp_path, good, subs=subs, request="язык: ru\n")
    row = case.rows()["wer"]
    assert row["verdict"] == qa.FAIL
    assert row["data"]["wer"] == pytest.approx(0.3)
    assert len(row["details"]) == 3
    assert "в субтитрах «делали», в звуке «делаем»" in row["details"][0]
    assert row["details"][0].startswith("0,60–1,20 с")
    assert row["data"]["diffs"][0]["start"] == pytest.approx(0.6)


def test_align_reports_missing_and_extra_words():
    heard = qa.tokens_from_words(words_doc(["один", "два", "три", "четыре"]))
    subs = qa.tokens_from_words(words_doc(["один", "три", "четыре", "пять"]))
    kinds = sorted(d["kind"] for d in qa.align(heard, subs))
    assert kinds == ["лишнее", "пропущено"]


def test_subtitles_missing_fail_unless_request_says_none(good, tmp_path):
    case = Case(tmp_path, good, subs=None)
    row = case.rows()["subs"]
    assert row["verdict"] == qa.FAIL and "не переданы" in row["details"][0]
    case = Case(_sub(tmp_path, "b"), good, subs=None, request="субтитры: без\n")
    assert case.rows()["subs"]["verdict"] == qa.PASS


# --- AC-4.5 --------------------------------------------------------------------------------


def test_ac_4_5_no_text_in_first_three_seconds_fails_hook(good, tmp_path):
    case = Case(tmp_path, good, frames=frames_doc(t=4.0))
    row = case.rows()["hook"]
    assert row["verdict"] == qa.FAIL and "нет текста" in row["details"][0]


def test_ac_4_5_late_speech_fails_hook(good, tmp_path):
    late = words_doc(HEARD[:7], start=1.5)
    case = Case(tmp_path, good, words=late, subs=late)
    row = case.rows()["hook"]
    assert row["verdict"] == qa.FAIL and "1,5" in row["details"][0]


def _noisy_talk_video(dest: Path) -> Path:
    """6 с: тон в [1,5; 2,5) и [3,5; 4,5), между фразами и в начале — ровный шум."""
    tone = "if(between(t,1.5,2.5)+between(t,3.5,4.5),0.3,0)*sin(2*PI*440*t)"
    return _tone_under_noise(dest, tone, 6)


def test_ac_9_2_noisy_pauses_are_found_and_speech_start_follows_them(tmp_path):
    video = _noisy_talk_video(tmp_path / "noisy.mp4")
    # Whisper растягивает слова через паузы: первое слово «начинается» в 0,0, хотя звучит с 1,5 с
    stretched = {"language": "ru", "words": [
        {"w": "Мы", "start": 0.0, "end": 2.5},
        {"w": "делаем", "start": 2.5, "end": 4.5},
        {"w": "рилс", "start": 4.5, "end": 6.0},
    ]}  # fmt: skip
    case = Case(tmp_path, video, words=stretched, subs=None)
    m = measure.measure_video(
        PATHS,
        case.video,
        work_dir=case.work,
        use_ocr=False,
        sidecars=transcribe.Sidecars(words=case.work / "reel.words.json"),
    )
    assert not any("тихие места не определились" in n for n in m["notes"])
    assert m["speech"]["speech_s"] < m["duration_s"] - 2.5  # пауз 4 с из 6 найдено
    assert m["speech"]["start_s"] == pytest.approx(1.5, abs=0.15)  # по паузам, не по слову с 0,0
    row = case.rows()["hook"]
    assert row["verdict"] == qa.FAIL and "1,5" in row["details"][0]


# --- безопасная зона ----------------------------------------------------------------------


def test_safe_zone_fails_for_text_outside_and_passes_inside(good, tmp_path):
    low = Case(_sub(tmp_path, "x"), good, frames=frames_doc(box=(0.1, 0.80, 0.9, 0.90)), subs=None)
    row = low.rows()["safe_zone"]
    assert row["verdict"] == qa.FAIL and "80–90% высоты" in row["details"][0]
    top, bottom = TOL["safe_zone"]["top"], TOL["safe_zone"]["bottom"]
    ok = Case(_sub(tmp_path, "y"), good, frames=frames_doc(box=(0.1, top, 0.9, bottom)), subs=None)
    assert ok.rows()["safe_zone"]["verdict"] == qa.PASS  # обе границы зоны включены
    over = Case(
        _sub(tmp_path, "z"), good, frames=frames_doc(box=(0.1, top - 0.02, 0.9, bottom)), subs=None
    )
    assert over.rows()["safe_zone"]["verdict"] == qa.FAIL


def _frames(*items: tuple[float, str, float, float]) -> dict:
    """OCR-кадры: (секунда, текст, верх, низ рамки)."""
    frames: dict[float, list] = {}
    for t, text, y0, y1 in items:
        frames.setdefault(t, []).append({"text": text, "box": [0.1, y0, 0.9, y1]})
    return {"ocr": True, "frames": [{"t": t, "lines": ls} for t, ls in sorted(frames.items())]}


def _captions(tmp_path: Path, *, hook=True, groups=True, words=True, hook_key=True) -> Path:
    doc: dict = {"language": "ru", "verified": True, "segments": []}
    doc["words"] = (
        [{"w": w, "start": 0.4 * i, "end": 0.4 * (i + 1)}
         for i, w in enumerate(["Мы", "делаем", "рилс", "быстро"])]
        if words else []
    )  # fmt: skip
    if groups:
        doc["groups"] = [{"start": 0.0, "end": 1.6, "text": "Мы делаем рилс быстро"}]
    if hook:
        doc["hook"] = {"text": "Монтаж за минуту", "start": 0.0, "end": 3.0}
    elif hook_key:
        doc["hook"] = None  # как пишет assemble, когда титра нет
    path = tmp_path / "captions.json"
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


WATCH = (1.0, "12:45 Apple Watch", 0.89, 1.0)


def _zone(frames, why, tol, own=None):
    return qa.zone_rows(frames, why, tol, own)[0]


def test_safe_zone_foreign_text_outside_is_reference_while_our_captions_inside_pass(tmp_path):
    own = qa.read_own_text(_captions(tmp_path))
    frames = _frames((1.0, "Мы делаем рилс быстро", 0.40, 0.50), WATCH)
    row = _zone(frames, "", TOL, own)
    assert row["verdict"] == qa.PASS and row["ours"] == "0 из 1 строк вне зоны"
    (other,) = qa.zone_rows(frames, "", TOL, own)[1:]
    assert other["verdict"] == qa.INFO and not other["blocking"] and other["id"] == "safe_zone_other"
    assert other["ours"] == "1 из 1 строк вне зоны (не наш текст)"
    assert "Apple Watch" in other["details"][0] and "89–100% высоты" in other["details"][0]
    # без сведений о нашем тексте строка часов блокирует, как раньше
    assert _zone(frames, "", TOL)["verdict"] == qa.FAIL
    assert qa.zone_rows(frames, "", TOL, None)[1:] == []


def test_safe_zone_our_caption_outside_still_fails_next_to_foreign_text(tmp_path):
    own = qa.read_own_text(_captions(tmp_path))
    # группа из четырёх слов видна целиком, пока горит любое из них; OCR прочёл одну строку с ошибкой
    frames = _frames((1.0, "Мы делоем рилс", 0.80, 0.90), WATCH)
    row = _zone(frames, "", TOL, own)
    assert row["verdict"] == qa.FAIL and row["ours"] == "1 из 1 строк вне зоны"
    assert "80–90% высоты" in row["details"][0] and "`Мы делоем рилс`" in row["details"][0]


def test_safe_zone_our_hook_outside_fails_and_after_the_hook_window_it_is_foreign(tmp_path):
    own = qa.read_own_text(_captions(tmp_path, words=False))
    frames = _frames((1.0, "Монтаж за минуту", 0.02, 0.08))
    assert _zone(frames, "", TOL, own)["verdict"] == qa.FAIL
    late = _frames((5.0, "Монтаж за минуту", 0.02, 0.08))
    assert _zone(late, "", TOL, own)["verdict"] == qa.PASS


def test_safe_zone_line_is_ours_from_half_of_its_words_and_foreign_below(tmp_path):
    own = qa.read_own_text(_captions(tmp_path, hook=False))
    half = _frames((1.0, "Мы делаем лишнее слово", 0.80, 0.90))  # 2 из 4 слов — подпись
    assert _zone(half, "", TOL, own)["verdict"] == qa.FAIL
    less = _frames((1.0, "Мы очень далёкий чужой текст", 0.80, 0.90))  # 1 из 5
    assert _zone(less, "", TOL, own)["verdict"] == qa.PASS
    gone = _frames((9.0, "Мы делаем рилс быстро", 0.80, 0.90))  # подписи в этот момент нет
    assert _zone(gone, "", TOL, own)["verdict"] == qa.PASS


def test_safe_zone_without_groups_or_hook_keys_blocks_every_line(tmp_path):
    # captions.json/.words.json старого формата: что нарисовано, неизвестно
    for kw in ({"groups": False}, {"hook": False, "hook_key": False}):
        path = _captions(tmp_path, **kw)
        assert qa.read_own_text(path) is None
        mid_group = _frames((1.2, "делаем рилс быстро", 0.8, 0.9))  # кадр внутри группы, не на своём слове
        assert _zone(mid_group, "", TOL, None)["verdict"] == qa.FAIL
    bare = tmp_path / "bare.words.json"
    bare.write_text(json.dumps({"words": [{"w": "делаем", "start": 0.0, "end": 0.4}]}), encoding="utf-8")
    assert qa.read_own_text(bare) is None
    # титр вне зоны без ключа hook: блокирует
    no_hook = qa.read_own_text(_captions(tmp_path, hook=False, hook_key=False))
    assert _zone(_frames((1.0, "Монтаж за минуту", 0.02, 0.08)), "", TOL, no_hook)["verdict"] == qa.FAIL


def test_safe_zone_srt_gives_captions_and_missing_file_gives_none(tmp_path):
    srt = tmp_path / "s.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nМы делаем рилс\n", encoding="utf-8")
    own_srt = qa.read_own_text(srt, TOL["hook"]["window_s"])
    assert _zone(_frames((1.0, "Мы делаем рилс", 0.8, 0.9)), "", TOL, own_srt)["verdict"] == qa.FAIL
    assert qa.read_own_text(None) is None
    assert qa.read_own_text(tmp_path / "нет.json") is None
    empty = tmp_path / "e.srt"
    empty.write_text("", encoding="utf-8")
    assert qa.read_own_text(empty) is None


def test_safe_zone_srt_blocks_unknown_hook_in_window_and_keeps_later_text_foreign(tmp_path):
    srt = tmp_path / "s.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nМы делаем рилс\n", encoding="utf-8")
    window = TOL["hook"]["window_s"]
    own = qa.read_own_text(srt, window)
    caption = (1.0, "Мы делаем рилс", 0.60, 0.70)
    title_high = (1.0, "Монтаж за минуту", 0.05, 0.12)  # титр выше зоны: в .srt его нет
    row = _zone(_frames(caption, title_high), "", TOL, own)
    assert row["verdict"] == qa.FAIL and row["ours"] == "1 из 2 строк вне зоны"
    # титр внутри зоны в окне хука — PASS; такой же текст после окна — справочный
    assert _zone(_frames(caption, (1.0, "Монтаж за минуту", 0.20, 0.30)), "", TOL, own)["verdict"] == qa.PASS
    late = _frames((window + 2.0, "Монтаж за минуту", 0.05, 0.12))
    assert _zone(late, "", TOL, own)["verdict"] == qa.PASS
    assert qa.zone_rows(late, "", TOL, own)[1]["id"] == "safe_zone_other"


def test_run_qa_blocks_on_our_caption_and_lists_foreign_text_apart(good, tmp_path):
    frames = _frames((0.5, "Мы делаем рилс", 0.40, 0.50), WATCH)
    drawn = {**words_doc(HEARD), "groups": [{"start": 0.0, "end": 2.0, "text": "Мы делаем рилс"}], "hook": None}
    ok = Case(_sub(tmp_path, "a"), good, frames=frames, subs=drawn)
    rows = ok.rows()
    assert rows["safe_zone"]["verdict"] == qa.PASS
    assert rows["safe_zone_other"]["verdict"] == qa.INFO
    bad_frames = _frames((0.5, "Мы делаем рилс", 0.80, 0.90), WATCH)
    bad = Case(_sub(tmp_path, "b"), good, frames=bad_frames, subs=drawn)
    assert bad.rows()["safe_zone"]["verdict"] == qa.FAIL
    old = Case(_sub(tmp_path, "c"), good, frames=_frames(WATCH))  # captions.json без groups/hook: блокируют все
    assert old.rows()["safe_zone"]["verdict"] == qa.FAIL and "safe_zone_other" not in old.rows()


def test_wer_row_takes_verified_from_captions_json(good, tmp_path):
    wrong = words_doc(["лиса", "ёж", "дом", "сад", *HEARD[4:]])
    cut_only_pauses = Case(_sub(tmp_path, "p"), good, subs={**wrong, "verified": False}, request="язык: ru\n")
    row = cut_only_pauses.rows()["wer"]
    assert row["verdict"] == qa.UNCHECKED and "verified=false" in row["details"][0]
    full = Case(_sub(tmp_path, "f"), good, subs={**wrong, "verified": True}, request="язык: kk\n")
    assert full.rows()["wer"]["verdict"] == qa.FAIL  # `cut` резал полностью: сверка нужна
    assert qa.read_verified(tmp_path / "p" / "captions.json") is False
    assert qa.read_verified(tmp_path / "нет.json") is None


# --- AC-4.6 --------------------------------------------------------------------------------


def test_ac_4_6_tolerances_come_only_from_the_config_file():
    for module in (qa, cli, config, request):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "environ" not in source and "getenv" not in source, module.__name__
    assert "tolerances" not in qa.run_qa.__code__.co_varnames[: qa.run_qa.__code__.co_argcount]
    options = {
        o
        for action in cli.build_parser()._subparsers._group_actions[0].choices["qa"]._actions
        for o in action.option_strings
    }
    assert options == {
        "-h",
        "--help",
        "--ref",
        "--request",
        "--subs",
        "--out",
        "--work-dir",
        "--paths",
    }
    assert set(TOL) >= {"format", "loudness", "hook", "subtitles", "safe_zone", "reference"}


# --- AC-4.7 --------------------------------------------------------------------------------


def test_ac_4_7_profile_deviation_is_informational_with_numbers(good, tmp_path):
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            {
                "measured": 123,
                "params": {
                    "duration_s": {"median": 52.3},
                    "shot_count": {"median": 13.0},
                    "shot_median_s": {"median": 3.06},
                    "wpm_speech": {"median": 162.2},
                },
            }
        ),
        encoding="utf-8",
    )
    case = Case(tmp_path, good, ref=profile)
    report = case.run()
    rows = case.rows(report)
    for key in ("duration", "pace", "shots", "shot_median"):
        assert rows[key]["verdict"] == qa.INFO and not rows[key]["blocking"]
        assert rows[key]["data"]["within"] is False
        assert rows[key]["reference"] != "—" and "вне допуска" in rows[key]["details"][0]
    assert rows["shots"]["ours"] == "1" and rows["shots"]["reference"] == "13"
    assert report["passed"]


def test_reference_rows_without_reference_are_informational():
    m = {"duration_s": 6.0, "speech": {"wpm_speech": None}, "shots": {"count": 1, "median_s": 6.0}}
    rows = qa.reference_rows(m, None, TOL)
    assert {r["verdict"] for r in rows} == {qa.INFO}


# --- AC-4.8 --------------------------------------------------------------------------------


def test_ac_4_8_kazakh_mismatch_is_unchecked_russian_is_fail(good, tmp_path):
    wrong = words_doc(["лиса", "ёж", "дом", "сад", *HEARD[4:]])
    kk = Case(_sub(tmp_path, "kk"), good, subs=wrong, request="язык: kk\n")
    report = kk.run()
    row = kk.rows(report)["wer"]
    assert row["verdict"] == qa.UNCHECKED and row["ours"] == "не проверено — язык kk"
    assert not row["blocking"] and report["passed"]
    ru = Case(_sub(tmp_path, "ru"), good, subs=wrong, request="язык: ru\n")
    assert ru.rows()["wer"]["verdict"] == qa.FAIL


# --- заявка --------------------------------------------------------------------------------


def test_request_parsing():
    req = request.parse(
        "# Заявка\nТема: рилс\n- язык: Русский\nдлительность: 30 с\n"
        "Имена и термины: Remotion, Claude Code , ffmpeg\nсубтитры: без\n"
    )
    assert req.language == "ru" and req.duration_s == 30.0 and not req.subtitles
    assert req.names == ["Remotion", "Claude Code", "ffmpeg"]
    assert request.parse("длительность: 1:30\nязык: kk\n").duration_s == 90.0
    assert request.parse("").subtitles and request.parse("").language is None
    with pytest.raises(request.RequestError):
        request.parse("длительность: долго\n")


def test_unknown_language_is_a_request_error_and_exit_two(good, tmp_path, capsys):
    for bad in ("Russian", "ru-RU"):
        with pytest.raises(request.RequestError):
            request.parse(f"язык: {bad}\n")
    assert request.parse("язык: EN\n").language == "en"
    case = Case(tmp_path, good, request="язык: ru-RU\n")
    code = cli.main(
        ["qa", str(case.video), "--request", str(case.request), "--out", str(case.out),
         "--work-dir", str(case.work)]
    )  # fmt: skip
    assert code == 2 and "язык" in capsys.readouterr().err


# --- вход и устаревшие файлы -----------------------------------------------------------------


def test_stale_sidecars_beside_the_video_are_ignored(good, tmp_path):
    case = Case(tmp_path, good)
    stale = words_doc(["лиса", "ёж", "дом", "сад", *HEARD[4:]], start=2.0)
    (case.dir / "reel.words.json").write_text(json.dumps(stale), encoding="utf-8")
    low = frames_doc(box=(0.1, 0.80, 0.9, 0.90))
    (case.dir / "reel.frames.json").write_text(json.dumps(low), encoding="utf-8")
    rows = case.rows()
    assert rows["wer"]["verdict"] == qa.PASS and rows["hook"]["verdict"] == qa.PASS
    assert rows["safe_zone"]["verdict"] == qa.PASS


def test_work_dir_equal_to_video_dir_is_exit_two_and_stale_files_unused(good, tmp_path, capsys):
    case = Case(tmp_path, good)
    stale = words_doc(["лиса", "ёж", "дом", "сад", *HEARD[4:]], start=2.0)
    (case.dir / "reel.words.json").write_text(json.dumps(stale), encoding="utf-8")
    argv = ["qa", str(case.video), "--out", str(case.out), "--work-dir", str(case.dir)]
    assert cli.main(argv) == 2
    assert "не может быть папкой ролика" in capsys.readouterr().err


def test_malformed_input_is_exit_two_not_a_traceback(good, tmp_path, capsys):
    bad_box = frames_doc()
    bad_box["frames"][1]["lines"][0]["box"] = "не список"
    case = Case(_sub(tmp_path, "a"), good, frames=bad_box)
    argv = ["qa", str(case.video), "--out", str(case.out), "--work-dir", str(case.work)]
    assert cli.main(argv) == 2 and "кадров" in capsys.readouterr().err
    ref = tmp_path / "ref.json"
    ref.write_text("[1, 2]", encoding="utf-8")
    ok = Case(_sub(tmp_path, "b"), good)
    assert cli.main(["qa", str(ok.video), "--ref", str(ref), "--work-dir", str(ok.work),
                     "--out", str(ok.out)]) == 2  # fmt: skip
    assert "объект" in capsys.readouterr().err
    ref.write_text('{"params": {"duration_s": 5}}', encoding="utf-8")
    assert cli.main(["qa", str(ok.video), "--ref", str(ref), "--work-dir", str(ok.work),
                     "--out", str(ok.out)]) == 2  # fmt: skip


def test_old_sheets_are_removed_before_building(good, tmp_path):
    case = Case(tmp_path, good)
    case.out.mkdir()
    (case.out / "sheet-09.jpg").write_bytes(b"old")
    report = qa.write_report(PATHS, case.video, case.run(), case.out)
    assert not (case.out / "sheet-09.jpg").exists()
    assert [Path(p).name for p in report["sheets"]] == ["sheet-01.jpg"]


def test_safe_zone_srt_caption_after_the_hook_window_is_ours_and_fails_outside_the_zone(tmp_path):
    window = TOL["hook"]["window_s"]
    t = window + 2.0
    srt = tmp_path / "s.srt"
    srt.write_text(f"1\n00:00:00,000 --> 00:00:{int(t) + 3:02d},000\nМы делаем рилс\n", encoding="utf-8")
    own = qa.read_own_text(srt, window)
    low = _frames((t, "Мы делаем рилс", 0.80, 0.90))  # реплика ниже зоны, окно хука кончилось
    row = _zone(low, "", TOL, own)
    assert row["verdict"] == qa.FAIL and row["ours"] == "1 из 1 строк вне зоны"
    foreign = _frames((t, "Монтаж за минуту", 0.80, 0.90))  # не реплика: после окна чужой текст
    assert _zone(foreign, "", TOL, own)["verdict"] == qa.PASS


def test_safe_zone_captions_json_has_no_unknown_hook_window(tmp_path):
    own = qa.read_own_text(_captions(tmp_path), TOL["hook"]["window_s"])
    assert own is not None and own.unknown_hook_until is None
    frames = _frames((0.0, "Мы делаем рилс быстро", 0.40, 0.50), (0.0, *WATCH[1:]))
    assert _zone(frames, "", TOL, own)["verdict"] == qa.PASS
    (other,) = qa.zone_rows(frames, "", TOL, own)[1:]
    assert other["id"] == "safe_zone_other" and "Apple Watch" in other["details"][0]
