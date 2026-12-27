"""`harness doctor`: проверка окружения. Строки OK / FAIL / INFO, код выхода ≠ 0 при любом FAIL."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from harness import ffskill, styles, transcribe, vision

INSTALL_FULL = "brew install ffmpeg-full"
FFMPEG_FILTERS = (
    "ebur128",
    "loudnorm",
    "scdet",
    "zscale",
    "tonemap",
    "libplacebo",
    "ass",
    "subtitles",
    "drawtext",
    # цепочка `audio.rms_envelope`: на ней держатся cut, measure, qa и профиль
    "aresample",
    "aformat",
    "highpass",
    "lowpass",
    "asetnsamples",
    "astats",
    "ametadata",
)
FFMPEG_TEST_FILTERS = ("silencedetect",)  # харнес его не вызывает: независимый эталон пауз в тестах
REMOTION_FILTERS = (
    "zscale",
    "tonemap",
    "libplacebo",
    "ass",
    "subtitles",
    "drawtext",
    "loudnorm",
    "ebur128",
    "scdet",
)
MIN_SKILL_PYTHON = (3, 10)
MIN_NODE = (20, 19)
REQUIRED_KEYS = (
    "ffmpeg",
    "ffprobe",
    "python_skill",
    "ffmpeg_skill",
    "transcribe_python",
    "transcribe_dir",
    "transcribe_ref",
)
# Модули, без которых в venv TranscribeTool не работают расшифровка (mlx_whisper) и кадры с OCR
# (numpy, objc, Vision, Foundation: frames.py на macOS); список — из его requirements.txt и импортов.
TRANSCRIBE_MODULES = ("numpy", "mlx_whisper", "objc", "Vision", "Foundation")


@dataclass
class Check:
    name: str
    status: str  # OK | FAIL | INFO
    detail: str
    hint: str = ""


def _filter_name(line: str) -> str | None:
    """Имя фильтра из строки `-filters` (` TSC name  A->A  описание`), иначе None."""
    parts = line.split()
    if len(parts) >= 3 and set(parts[0]) <= set("TSC.") and "->" in parts[2]:
        return parts[1]
    return None


def list_filters(ffmpeg: str) -> set[str] | None:
    """Имена фильтров ffmpeg; None, если бинарник не запускается."""
    try:
        out = subprocess.run(
            [ffmpeg, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    names = set()
    for line in out.splitlines():
        name = _filter_name(line)
        if name:
            names.add(name)
    return names


def _check_filters(
    name: str, binary: str, wanted: tuple[str, ...], hint: str, missing_status: str = "FAIL"
) -> Check:
    if binary != "ffmpeg" and not Path(binary).is_file():
        return Check(name, "FAIL", f"нет файла {binary}", hint)
    if shutil.which(binary) is None and not Path(binary).is_file():
        return Check(name, "FAIL", f"{binary} не найден", hint)
    names = list_filters(binary)
    if names is None:
        return Check(name, "FAIL", f"{binary} не запускается", hint)
    missing = [f for f in wanted if f not in names]
    if missing:
        return Check(name, missing_status, f"нет фильтров: {', '.join(missing)}", hint)
    return Check(name, "OK", f"{binary}: есть {', '.join(wanted)}")


def _check_binary(name: str, binary: str) -> Check:
    found = shutil.which(binary) or (binary if Path(binary).is_file() else None)
    if not found:
        return Check(name, "FAIL", f"{binary} не найден в PATH")
    return Check(name, "OK", found)


def _system_ffmpeg_info() -> Check:
    """Системный ffmpeg нужен только TranscribeTool вне харнеса: не влияет на код выхода."""
    name = "системный ffmpeg (TranscribeTool вне харнеса)"
    found = shutil.which("ffmpeg")
    if found and list_filters(found) is not None:
        return Check(name, "INFO", f"работает: {found}")
    return Check(name, "INFO", "не запускается — brew upgrade ffmpeg")


def _node_version() -> tuple[int, int] | None:
    try:
        out = subprocess.run(
            ["node", "--version"], capture_output=True, text=True, timeout=20, check=True
        ).stdout.strip()
        major, minor = out.lstrip("v").split(".")[:2]
        return int(major), int(minor)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _remotion_info(remotion_dir: Path) -> Check:
    cli = remotion_dir / "node_modules" / ".bin" / "remotion"
    if not cli.is_file():
        return Check("ffmpeg Remotion", "INFO", "Remotion не установлен: нечего проверять")
    names = list_filters_via(cli)
    if names is None:
        return Check("ffmpeg Remotion", "INFO", "встроенный ffmpeg не ответил")
    have = [f for f in REMOTION_FILTERS if f in names]
    lack = [f for f in REMOTION_FILTERS if f not in names]
    return Check(
        "ffmpeg Remotion",
        "INFO",
        f"есть: {', '.join(have) or '—'}; нет: {', '.join(lack) or '—'}",
    )


def list_filters_via(remotion_cli: Path) -> set[str] | None:
    try:
        out = subprocess.run(
            [str(remotion_cli), "ffmpeg", "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            cwd=remotion_cli.parent.parent.parent,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = out.stdout + out.stderr
    names = {n for n in map(_filter_name, text.splitlines()) if n}
    return names or None


def _check_remotion_deps(remotion_dir: Path) -> Check:
    pkg = remotion_dir / "node_modules" / "remotion" / "package.json"
    if not pkg.is_file():
        return Check(
            "remotion/ зависимости",
            "FAIL",
            f"нет {pkg}",
            f"cd {remotion_dir} && npm ci",
        )
    version = json.loads(pkg.read_text(encoding="utf-8")).get("version")
    return Check("remotion/ зависимости", "OK", f"remotion {version}")


def _check_transcribe(paths: dict[str, Any]) -> list[Check]:
    tpy = Path(paths["transcribe_python"])
    tdir = Path(paths["transcribe_dir"])
    missing = [n for n in ("transcribe.py", "frames.py") if not (tdir / n).is_file()]
    checks = [
        Check("TranscribeTool", "OK", f"{tdir}: transcribe.py, frames.py")
        if not missing
        else Check(
            "TranscribeTool",
            "FAIL",
            f"в {tdir} нет {', '.join(missing)}",
            "поправить transcribe_dir в config/paths.yaml",
        )
    ]
    problem = transcribe.pin_problem(paths)
    checks.append(
        Check("версия TranscribeTool", "OK", f"коммит {str(paths['transcribe_ref'])[:12]}")
        if problem is None
        else Check(
            "версия TranscribeTool",
            "FAIL",
            problem,
            f"git -C {tdir} checkout --detach {paths['transcribe_ref']} (папка — отдельный worktree "
            "TranscribeTool, не рабочая копия разработки)",
        )
    )
    if not tpy.is_file():
        checks.append(
            Check("venv TranscribeTool", "FAIL", f"нет {tpy}", "создать venv в TranscribeTool")
        )
        return checks
    code = "import " + ", ".join(TRANSCRIBE_MODULES)
    try:
        proc = subprocess.run(
            [str(tpy), "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        checks.append(Check("venv TranscribeTool", "FAIL", f"{tpy} не запускается: {exc}"))
        return checks
    if proc.returncode != 0:
        tail = (proc.stderr.strip().splitlines() or [""])[-1][:200]
        checks.append(
            Check(
                "venv TranscribeTool",
                "FAIL",
                f"импорт не прошёл: {tail}",
                f"{tdir}/install.sh или pip install -r {tdir}/requirements.txt в этом venv",
            )
        )
    else:
        checks.append(Check("venv TranscribeTool", "OK", f"{tpy}: {', '.join(TRANSCRIBE_MODULES)}"))
    return checks


def _blank_png(side: int = 256) -> bytes:
    """Белый квадрат: картинка для пробного вызова Vision без ffmpeg и фикстур."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data).to_bytes(4, "big")
        return len(data).to_bytes(4, "big") + kind + data + crc

    size = side.to_bytes(4, "big")
    pixels = zlib.compress((b"\0" + b"\xff" * side) * side)  # серый, 8 бит
    head = size + size + bytes((8, 0, 0, 0, 0))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")


def _create_venv(paths: dict[str, Any]) -> str:
    """Команды, когда интерпретатора TranscribeTool нет: ставить пакет ещё некуда (worktree, если
    нет и его, — по `config/paths.yaml`, затем venv и зависимости вместе с Vision)."""
    tdir, python = paths["transcribe_dir"], Path(paths["transcribe_python"])
    steps = []
    if not Path(tdir).is_dir():
        steps.append(
            "git -C ~/programming/TranscribeTool worktree add --detach "
            f"{tdir} {paths['transcribe_ref']}"
        )
    steps += [
        f"uv venv --python 3.13 {python.parent.parent}",
        f"uv pip install --python {python} -r {tdir}/requirements.txt pyobjc-framework-Vision",
    ]
    return " && ".join(steps)


def _check_vision(paths: dict[str, Any]) -> Check:
    """Настоящий вызов Vision (лицо и текст): импорта мало, модель после чистки кэша собирается
    заново и может не успеть."""
    name = "Vision (лицо и текст на кадрах)"
    python = paths["transcribe_python"]
    install = f"uv pip install --python {python} pyobjc-framework-Vision"
    if not Path(python).is_file():
        install = _create_venv(paths)
    with tempfile.TemporaryDirectory(prefix="doctor-") as tmp:
        image = Path(tmp) / "blank.png"
        image.write_bytes(_blank_png())
        try:
            vision.analyze(paths, [image], text=True)
        except vision.VisionError as exc:
            missing = not Path(python).is_file() or "ModuleNotFoundError" in str(exc)
            hint = install if missing else (
                f"перезапустите `harness doctor`; если отказ повторяется — {install} и проверьте "
                "свободное место на диске"
            )
            return Check(name, "FAIL", str(exc), hint)
    return Check(name, "OK", "отвечает")


def _check_disk() -> Check:
    """Место на диске — справочно: само по себе оно ничего не ломает и код выхода не меняет."""
    free = vision.free_disk_gb()
    detail = f"свободно {free:.1f} ГБ"
    if free < vision.LOW_DISK_GB:
        detail += (
            f" — мало (меньше {vision.LOW_DISK_GB}): macOS чистит кэши, Vision может отказать"
        )
    return Check("место на диске", "INFO", detail)


def _check_fonts() -> list[Check]:
    """Шрифты стилей: без файла шрифта стиль не собирается; `спокойный` берёт любой из своего набора."""
    return [
        Check(f"шрифт стиля «{s.name}»", "OK", f"{s.font}: {s.font_file}")
        if (problem := styles.font_problem(s)) is None
        else Check(f"шрифт стиля «{s.name}»", "FAIL", problem, "вернуть системный шрифт macOS")
        for s in styles.STYLES
        if s.font_file
    ]


def run_checks(paths: dict[str, Any]) -> list[Check]:
    absent = [k for k in REQUIRED_KEYS if k not in paths]
    if absent:
        return [
            Check("config/paths.yaml", "FAIL", f"нет ключа {k} в config/paths.yaml") for k in absent
        ]
    checks = [
        _check_binary("ffmpeg", paths["ffmpeg"]),
        _check_binary("ffprobe", paths["ffprobe"]),
        _check_filters("фильтры ffmpeg", paths["ffmpeg"], FFMPEG_FILTERS, INSTALL_FULL),
        _check_filters(
            "фильтры ffmpeg (только для тестов)",
            paths["ffmpeg"],
            FFMPEG_TEST_FILTERS,
            INSTALL_FULL,
            missing_status="INFO",
        ),
        _system_ffmpeg_info(),
    ]

    py = ffskill.python_version(paths["python_skill"])
    if py is None:
        checks.append(
            Check("python для ffmpeg-skill", "FAIL", f"{paths['python_skill']} не запускается")
        )
    elif py < MIN_SKILL_PYTHON:
        checks.append(
            Check(
                "python для ffmpeg-skill",
                "FAIL",
                f"{paths['python_skill']} — {py[0]}.{py[1]}, нужен ≥ {MIN_SKILL_PYTHON[0]}.{MIN_SKILL_PYTHON[1]}",
                "укажи python ≥ 3.10 в config/paths.yaml: python_skill",
            )
        )
    else:
        checks.append(
            Check("python для ffmpeg-skill", "OK", f"{paths['python_skill']} {py[0]}.{py[1]}")
        )

    want = paths["ffmpeg_skill"].get("version")
    have = ffskill.installed_version(paths)
    if have is None:
        checks.append(
            Check(
                "ffmpeg-skill",
                "FAIL",
                f"не найден в {paths['ffmpeg_skill'].get('path')}",
                f"npx ffmpeg-skill@{want} --claude (PATH с python ≥ 3.10 впереди)",
            )
        )
    elif have != str(want):
        checks.append(
            Check(
                "ffmpeg-skill",
                "FAIL",
                f"установлен {have}, в paths.yaml {want}",
                "выровнять версии",
            )
        )
    else:
        checks.append(Check("ffmpeg-skill", "OK", f"версия {have}"))

    checks += _check_transcribe(paths)
    checks += [_check_vision(paths), _check_disk()]

    node = _node_version()
    if node is None:
        checks.append(Check("node", "FAIL", "node не найден"))
    elif node < MIN_NODE:
        checks.append(
            Check("node", "FAIL", f"{node[0]}.{node[1]}, нужен ≥ {MIN_NODE[0]}.{MIN_NODE[1]}")
        )
    else:
        checks.append(Check("node", "OK", f"{node[0]}.{node[1]}"))

    remotion_dir = Path(paths["remotion_dir"])
    checks.append(_check_remotion_deps(remotion_dir))
    checks.append(_remotion_info(remotion_dir))
    return checks + _check_fonts()


def format_table(checks: list[Check]) -> str:
    width = max(len(c.name) for c in checks)
    lines = []
    for c in checks:
        line = f"{c.status:<4}  {c.name:<{width}}  {c.detail}"
        if c.hint and c.status == "FAIL":
            line += f"  -> {c.hint}"
        lines.append(line)
    return "\n".join(lines)


def format_json(checks: list[Check]) -> str:
    return json.dumps(
        {"ok": exit_code(checks) == 0, "checks": [asdict(c) for c in checks]},
        ensure_ascii=False,
        indent=2,
    )


def exit_code(checks: list[Check]) -> int:
    return 1 if any(c.status == "FAIL" for c in checks) else 0
