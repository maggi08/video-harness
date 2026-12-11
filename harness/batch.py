"""`measure --batch`: папка или zip с рилсами → профиль. Архив — чужие данные.

Из zip ролики читаются потоком в свою временную папку под нейтральным именем: имена из архива
нигде не становятся путями (zip slip), рядом с архивом ничего не пишется.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from harness import config, errors, measure, profile, transcribe
from harness.text import display_name

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}
MAX_ENTRY_BYTES = 4 * 1024**3
DISK_MARGIN_BYTES = 1024**3


@dataclass
class Item:
    name: str  # для вывода; не путь
    stage: Callable[[Path], tuple[Path, Path | None]]  # в папку → (видео, .srt | None)


def _zip_items(zf: zipfile.ZipFile) -> Iterator[Item]:
    entries = {i.filename: i for i in zf.infolist() if not i.is_dir()}
    for fname, info in sorted(entries.items()):
        pure = PurePosixPath(fname)
        if pure.suffix.lower() not in VIDEO_SUFFIXES or pure.name.startswith("."):
            continue
        srt = entries.get(str(pure.with_suffix(".srt")))

        def stage(
            dest: Path,
            info: zipfile.ZipInfo = info,
            srt: zipfile.ZipInfo | None = srt,
            suffix: str = pure.suffix.lower(),
        ) -> tuple[Path, Path | None]:
            video = _extract(zf, info, dest / f"reel{suffix}")
            return video, _extract(zf, srt, dest / "reel.srt") if srt is not None else None

        yield Item(display_name(fname), stage)


def _extract(zf: zipfile.ZipFile, info: zipfile.ZipInfo, target: Path) -> Path:
    if info.file_size > MAX_ENTRY_BYTES:
        raise ValueError(f"запись слишком большая: {info.file_size // 1024**2} МБ")
    free = shutil.disk_usage(target.parent).free
    if free < info.file_size + DISK_MARGIN_BYTES:
        raise OSError("не хватает места на диске для распаковки")
    with zf.open(info) as src, open(target, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return target


def _dir_items(root: Path) -> Iterator[Item]:
    for path in sorted(root.rglob("*")):
        if (
            path.suffix.lower() not in VIDEO_SUFFIXES
            or path.name.startswith(".")
            or not path.is_file()
        ):
            continue

        def stage(dest: Path, path: Path = path) -> tuple[Path, Path | None]:
            video = dest / f"reel{path.suffix.lower()}"
            transcribe.link_or_copy(path, video)
            srt = path.with_suffix(".srt")
            if srt.is_file():
                shutil.copyfile(srt, dest / "reel.srt")
                return video, dest / "reel.srt"
            return video, None

        yield Item(display_name(str(path.relative_to(root))), stage)


def run_batch(
    paths: dict[str, Any],
    source: Path,
    out_dir: Path,
    *,
    language: str | None = None,
    use_speech: bool = True,
    use_ocr: bool = True,
    limit: int | None = None,
    sources_path: Path | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Замеряет все ролики источника по одному; пишет `profile.json` и `profile.md` в `out_dir`.

    В профиле ролики названы по порядку (`reel-001`…): имена файлов архива — чужие данные и в
    репозиторий не попадают. Соответствие «номер → имя файла» — `sources_path` (по умолчанию
    `runs/batch-sources/<имя папки out_dir>.json`, `runs/` в `.gitignore`).
    """
    if not source.exists():
        raise FileNotFoundError(f"нет такого источника: {source}")
    zf: zipfile.ZipFile | None = None
    if source.is_dir():
        items = list(_dir_items(source))
    elif zipfile.is_zipfile(source):
        zf = zipfile.ZipFile(source)
        items = list(_zip_items(zf))
    else:
        raise ValueError("--batch принимает папку или zip")
    if limit is not None:
        items = items[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    measures: list[dict[str, Any]] = []
    sources: dict[str, str] = {}
    failures: list[dict[str, str]] = []
    started = time.monotonic()
    try:
        for i, item in enumerate(items, 1):
            t0 = time.monotonic()
            reel_id = f"reel-{i:03d}"
            sources[reel_id] = item.name  # и у незамеренного: номер из профиля — в файле соответствия
            try:
                with tempfile.TemporaryDirectory(prefix="harness-reel-") as tmp:
                    video, _ = item.stage(Path(tmp))
                    result = measure.measure_video(
                        paths,
                        video,
                        work_dir=Path(tmp),
                        language=language,
                        use_speech=use_speech,
                        use_ocr=use_ocr,
                    )
                result["source"] = reel_id
                measures.append(result)
                log(f"[{i}/{len(items)}] {item.name}: готово за {time.monotonic() - t0:.1f} с")
            except (
                *errors.SAMPLE_ERRORS,
                zipfile.BadZipFile,
                subprocess.SubprocessError,
            ) as exc:  # один плохой ролик не должен останавливать остальные
                sources[reel_id] = f"{item.name} — {type(exc).__name__}: {exc}"  # полный текст только в файле
                reason = type(exc).__name__  # имя файла архива в профиль не попадает
                failures.append({"source": reel_id, "reason": reason})
                log(f"[{i}/{len(items)}] {item.name}: не замерен — {reason}: {exc}")  # на консоль — полная причина
    finally:
        if zf is not None:
            zf.close()
    prof = profile.build_profile(measures, failures, display_name(source.name), len(items))
    prof["elapsed_s"] = round(time.monotonic() - started, 1)
    sources_path = sources_path or (
        config.REPO_ROOT / "runs" / "batch-sources" / f"{out_dir.resolve().name}.json"
    )
    sources_path.parent.mkdir(parents=True, exist_ok=True)
    sources_path.write_text(json.dumps(sources, ensure_ascii=False, indent=1) + "\n", "utf-8")
    (out_dir / "profile.json").write_text(
        json.dumps(prof, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (out_dir / "profile.md").write_text(profile.render_md(prof), encoding="utf-8")
    return prof
