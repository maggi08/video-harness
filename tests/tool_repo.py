"""Заглушка TranscribeTool как git-папка: харнес запускает TranscribeTool только на закреплённом коммите."""

from __future__ import annotations

import subprocess
from pathlib import Path


def commit_tool(tool: Path) -> str:
    """Коммитит всё в `tool` (новый репозиторий) и возвращает коммит для `transcribe_ref`."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(tool), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    git("init", "-q")
    git("add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "commit", "-qm", "tool")
    return git("rev-parse", "HEAD")
