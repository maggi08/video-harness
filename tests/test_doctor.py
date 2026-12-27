"""AC-1.1: вторая часть (без ffmpeg-full — FAIL с подсказкой, код 1) и разбор фильтров."""

import json
from pathlib import Path

import yaml

from harness import cli, config, doctor, ffskill, vision


def _paths_file(tmp_path: Path, **override) -> Path:
    raw = yaml.safe_load((config.CONFIG_DIR / "paths.yaml").read_text(encoding="utf-8"))
    raw.update(override)
    path = tmp_path / "paths.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_missing_ffmpeg_fails_with_install_hint(tmp_path, capsys):
    path = _paths_file(
        tmp_path,
        ffmpeg=str(tmp_path / "no" / "ffmpeg"),
        ffprobe=str(tmp_path / "no" / "ffprobe"),
    )
    code = cli.main(["doctor", "--paths", str(path)])
    out = capsys.readouterr().out
    assert code == 1
    line = next(ln for ln in out.splitlines() if "фильтры ffmpeg" in ln)
    assert line.startswith("FAIL") and "brew install ffmpeg-full" in line


def test_json_output_marks_failure(tmp_path, capsys):
    path = _paths_file(tmp_path, ffmpeg=str(tmp_path / "no" / "ffmpeg"))
    code = cli.main(["doctor", "--json", "--paths", str(path)])
    data = json.loads(capsys.readouterr().out)
    assert code == 1 and data["ok"] is False
    failed = [c for c in data["checks"] if c["status"] == "FAIL"]
    assert any(c["hint"] == "brew install ffmpeg-full" for c in failed)


def test_old_skill_python_fails(tmp_path):
    path = _paths_file(tmp_path, python_skill="/usr/bin/python3")
    checks = doctor.run_checks(config.load_paths(path))
    row = next(c for c in checks if c.name == "python для ffmpeg-skill")
    assert row.status == "FAIL" and "3.10" in row.detail


def test_skill_version_matches_paths_yaml():
    paths = config.load_paths()
    assert ffskill.installed_version(paths) == str(paths["ffmpeg_skill"]["version"]) == "4.39.0"
    assert ffskill.python_version(paths["python_skill"]) >= (3, 10)


def test_test_only_filter_missing_is_info_and_does_not_fail_doctor(monkeypatch):
    real = doctor.list_filters
    monkeypatch.setattr(
        doctor, "list_filters", lambda binary: real(binary) - set(doctor.FFMPEG_TEST_FILTERS)
    )
    checks = doctor.run_checks(config.load_paths())
    row = next(c for c in checks if c.name == "фильтры ffmpeg (только для тестов)")
    assert row.status == "INFO" and "silencedetect" in row.detail
    assert doctor.exit_code([row]) == 0


def test_filter_name_parsing():
    assert doctor._filter_name(" .. ebur128           A->N       EBU R128 scanner.") == "ebur128"
    assert doctor._filter_name(" TSC zscale           V->V       x") == "zscale"
    assert doctor._filter_name("Filters:") is None
    assert doctor._filter_name("  T.. = Timeline support") is None


def test_missing_key_in_paths_fails_without_traceback(tmp_path, capsys):
    raw = yaml.safe_load((config.CONFIG_DIR / "paths.yaml").read_text(encoding="utf-8"))
    del raw["ffmpeg"]
    path = tmp_path / "paths.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    code = cli.main(["doctor", "--paths", str(path)])
    out = capsys.readouterr().out
    assert code == 1
    assert any(
        ln.startswith("FAIL") and "нет ключа ffmpeg в config/paths.yaml" in ln
        for ln in out.splitlines()
    )


def test_transcribe_dir_is_a_required_key(tmp_path, capsys):
    raw = yaml.safe_load((config.CONFIG_DIR / "paths.yaml").read_text(encoding="utf-8"))
    del raw["transcribe_dir"]
    path = tmp_path / "paths.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert cli.main(["doctor", "--paths", str(path)]) == 1
    assert "нет ключа transcribe_dir" in capsys.readouterr().out


def test_transcribe_dir_without_scripts_fails(tmp_path):
    path = _paths_file(tmp_path, transcribe_dir=str(tmp_path))
    checks = doctor.run_checks(config.load_paths(path))
    row = next(c for c in checks if c.name == "TranscribeTool")
    assert row.status == "FAIL" and "transcribe.py" in row.detail and "frames.py" in row.detail


def test_venv_without_modules_fails_with_hint(tmp_path):
    # интерпретатор запускается, но модулей TranscribeTool в нём нет
    path = _paths_file(tmp_path, transcribe_python="/usr/bin/python3")
    checks = doctor.run_checks(config.load_paths(path))
    row = next(c for c in checks if c.name == "venv TranscribeTool")
    assert row.status == "FAIL" and "импорт не прошёл" in row.detail and "requirements" in row.hint


def test_transcribe_tool_off_its_pinned_commit_fails_with_checkout_hint(tmp_path):
    path = _paths_file(tmp_path, transcribe_ref="0" * 40)
    checks = doctor.run_checks(config.load_paths(path))
    row = next(c for c in checks if c.name == "версия TranscribeTool")
    assert row.status == "FAIL" and "стоит на" in row.detail and "checkout --detach" in row.hint


def test_transcribe_ref_is_a_required_key(tmp_path, capsys):
    raw = yaml.safe_load((config.CONFIG_DIR / "paths.yaml").read_text(encoding="utf-8"))
    del raw["transcribe_ref"]
    path = tmp_path / "paths.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert cli.main(["doctor", "--paths", str(path)]) == 1
    assert "нет ключа transcribe_ref" in capsys.readouterr().out


def test_real_transcribe_venv_imports_pass():
    checks = doctor.run_checks(config.load_paths())
    row = next(c for c in checks if c.name == "venv TranscribeTool")
    assert row.status == "OK", row.detail


def test_ac_8_2_without_vision_fails_with_the_install_command(tmp_path, capsys):
    # интерпретатор запускается, но модуля Vision в нём нет
    path = _paths_file(tmp_path, transcribe_python="/usr/bin/python3")
    assert cli.main(["doctor", "--paths", str(path)]) == 1
    line = next(ln for ln in capsys.readouterr().out.splitlines() if "Vision (лицо" in ln)
    assert line.startswith("FAIL")
    assert "uv pip install --python /usr/bin/python3 pyobjc-framework-Vision" in line


def test_vision_answers_on_this_machine():
    row = doctor._check_vision(config.load_paths())
    assert row.status == "OK", row.detail


def test_low_disk_is_told_and_does_not_fail(monkeypatch, tmp_path):
    monkeypatch.setattr(vision, "free_disk_gb", lambda: vision.LOW_DISK_GB - 3.0)
    row = doctor._check_disk()
    assert row.status == "INFO" and "мало" in row.detail and doctor.exit_code([row]) == 0
    paths = {**config.load_paths(), "transcribe_python": str(tmp_path / "нет")}
    row = doctor._check_vision(paths)
    assert row.status == "FAIL" and "на диске свободно" in row.detail and "uv pip" in row.hint
    # интерпретатора нет: ставить пакет некуда, сначала venv
    assert row.hint.index("uv venv") < row.hint.index("uv pip") and "pyobjc-framework-Vision" in row.hint
    monkeypatch.setattr(vision, "free_disk_gb", lambda: vision.LOW_DISK_GB + 3.0)
    assert "мало" not in doctor._check_disk().detail
    assert "на диске" not in doctor._check_vision(paths).detail
