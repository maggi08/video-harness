"""Вызов ffmpeg-skill: поиск, версия, запуск скриптов через python_skill, разбор JSON."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from harness import audio


class FfSkillError(RuntimeError):
    pass


def skill_dir(paths: dict[str, Any]) -> Path:
    return Path(paths["ffmpeg_skill"]["path"])


def installed_version(paths: dict[str, Any]) -> str | None:
    """Версия из package.json установленного скилла; None, если скилла или файла нет."""
    pkg = skill_dir(paths) / "package.json"
    if not pkg.is_file():
        return None
    try:
        return json.loads(pkg.read_text(encoding="utf-8")).get("version")
    except (OSError, json.JSONDecodeError):
        return None


def python_version(python: str) -> tuple[int, int] | None:
    """(major, minor) интерпретатора; None, если не запускается."""
    try:
        out = subprocess.run(
            [python, "-c", "import sys;print(sys.version_info[0],sys.version_info[1])"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout.split()
        return int(out[0]), int(out[1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def run_script(paths: dict[str, Any], script: str, *args: str, timeout: int = 600) -> Any:
    """Запускает scripts/<script>.py скилла через python_skill с `--json`; возвращает JSON."""
    path = skill_dir(paths) / "scripts" / f"{script}.py"
    if not path.is_file():
        raise FfSkillError(f"нет скрипта ffmpeg-skill: {path}")
    env = audio.ffmpeg_env(paths)  # скрипты зовут ffmpeg по PATH: первым — ffmpeg-full (D12)
    try:
        proc = subprocess.run(
            [paths["python_skill"], str(path), *args, "--json"],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise FfSkillError(f"{script}: не уложился в {timeout} с") from exc
    except OSError as exc:
        raise FfSkillError(f"{script}: не запустился: {exc}") from exc
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise FfSkillError(
            f"{script}: выход {proc.returncode}, не JSON: {proc.stderr.strip()[:300]}"
        ) from exc
