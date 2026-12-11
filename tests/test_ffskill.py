"""run_script: успешный JSON, ненулевой код без JSON, таймаут — всё как FfSkillError."""

import sys

import pytest

from harness import ffskill


def _skill(tmp_path, body):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "stub.py").write_text(body, encoding="utf-8")
    return {"python_skill": sys.executable, "ffmpeg_skill": {"path": str(tmp_path)}}


def test_run_script_returns_json(tmp_path):
    paths = _skill(tmp_path, 'import json,sys\nprint(json.dumps({"args": sys.argv[1:]}))\n')
    assert ffskill.run_script(paths, "stub", "a") == {"args": ["a", "--json"]}


def test_run_script_nonzero_without_json_raises(tmp_path):
    paths = _skill(tmp_path, 'import sys\nsys.stderr.write("boom")\nsys.exit(3)\n')
    with pytest.raises(ffskill.FfSkillError, match="выход 3"):
        ffskill.run_script(paths, "stub")


def test_run_script_timeout_raises(tmp_path):
    paths = _skill(tmp_path, "import time\ntime.sleep(10)\n")
    with pytest.raises(ffskill.FfSkillError, match="не уложился"):
        ffskill.run_script(paths, "stub", timeout=1)
