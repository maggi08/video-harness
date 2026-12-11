"""Загрузка config/*.yaml: пути и версии внешних инструментов."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"
PATH_KEYS = (
    "ffmpeg",
    "ffprobe",
    "python_skill",
    "transcribe_dir",
    "transcribe_python",
)


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data or {}


def load_paths(path: Path | None = None) -> dict[str, Any]:
    """Читает paths.yaml (или `path`), раскрывает `~`, remotion_dir делает абсолютным."""
    raw = _load_yaml(path or CONFIG_DIR / "paths.yaml")
    for key in PATH_KEYS:
        if key in raw:
            raw[key] = str(Path(str(raw[key])).expanduser())
    skill = dict(raw.get("ffmpeg_skill") or {})
    if "path" in skill:
        skill["path"] = str(Path(str(skill["path"])).expanduser())
    raw["ffmpeg_skill"] = skill
    raw["remotion_dir"] = str((REPO_ROOT / raw.get("remotion_dir", "remotion")).resolve())
    return raw


def load_tolerances(path: Path | None = None) -> dict[str, Any]:
    return _load_yaml(path or CONFIG_DIR / "tolerances.yaml")


def load_cut(path: Path | None = None) -> dict[str, Any]:
    return _load_yaml(path or CONFIG_DIR / "cut.yaml")
