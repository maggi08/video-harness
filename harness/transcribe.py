"""TranscribeTool для замерщика: готовые `.words.json`/`.srt`/`.frames.json` или запуск в рабочей папке.

Рядом с исходным видео ничего не пишется: если готового нет, видео кладётся в рабочую папку
жёсткой ссылкой (или копией) и TranscribeTool запускается там.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness import audio

CHUNK_SECONDS = 600  # длина части у TranscribeTool (transcribe.py: CHUNK_SECONDS)
_PARTIAL_RE = re.compile(r"слова есть для (\d+) из (\d+) частей")
_TIME_RE = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)")


class TranscribeError(RuntimeError):
    pass


@dataclass
class Sidecars:
    """Найденные или полученные файлы: пути (или None) и пояснения для вывода."""

    words: Path | None = None
    srt: Path | None = None
    frames: Path | None = None
    coverage: float = 1.0  # доля файла, для которой есть слова (< 1 у неполного .words.json)
    notes: list[str] = field(default_factory=list)


def beside(video: Path, suffix: str) -> Path | None:
    cand = video.with_name(video.stem + suffix)
    return cand if cand.is_file() else None


MARKER = ".source.json"
ARGS_SUFFIX = ".frames-args.json"  # ключи frames.py, с которыми снят .frames.json (пишет харнес)
OWN_SUFFIXES = (".words.json", ".srt", ".txt", ".frames.json", ".frames.md", ARGS_SUFFIX)


def fingerprint(video: Path) -> dict[str, Any]:
    st = video.stat()
    return {"path": str(video.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def fingerprint_all(files: list[Path]) -> dict[str, Any]:
    """Отпечаток входа из нескольких файлов (Roll A из нескольких записей): один файл — как `fingerprint`."""
    prints = [fingerprint(f) for f in files]
    return prints[0] if len(prints) == 1 else {"files": prints}


def work_dir_name(video: Path) -> str:
    """Имя рабочей папки по умолчанию: имя файла и короткий хеш от (путь, размер, mtime)."""
    fp = fingerprint(video)
    digest = hashlib.sha1(f"{fp['path']}|{fp['size']}|{fp['mtime_ns']}".encode()).hexdigest()[:8]
    return f"{video.stem}-{digest}"


def _cache_dir_names(video: Path) -> list[str]:
    """Папки TranscribeTool рядом с видео: кадры с индексом, их черновик, куски для расшифровки."""
    return [f"{video.stem}_frames", f".{video.stem}_frames.partial", f".{video.stem}_chunks"]


def claim_work_dir(
    video: Path,
    work_dir: Path,
    sc: Sidecars,
    *,
    allow_video_dir: bool = True,
    identity: dict[str, Any] | None = None,
) -> None:
    """Рабочая папка принадлежит этому видео.

    `identity` — отпечаток, по которому ставится метка вместо отпечатка `video`: для файла,
    который пересоздаётся при каждом запуске (`source.mp4` после `ingest`), метка идёт по исходной
    записи, и слова, посчитанные раньше, переживают пересоздание.

    Прежнее видео с тем же именем и его файлы убираются только в папке харнеса (есть метка
    `.source.json` другого видео). Без метки чужие файлы не трогаются: ошибка.
    """
    if work_dir.resolve() == video.resolve().parent:
        if not allow_video_dir:
            raise TranscribeError(
                "рабочая папка qa не может быть папкой ролика: укажи другую --work-dir"
            )
        return  # видео уже лежит в рабочей папке (так работает batch): сверять не с чем
    fp = identity or fingerprint(video)
    marker = work_dir / MARKER
    try:
        known = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        known = None
    if known != fp:
        names = [video.name] + [video.stem + suffix for suffix in OWN_SUFFIXES]
        leftovers = [p for n in names if ((p := work_dir / n).is_file() or p.is_symlink())]
        # кэш кадров и кусков TranscribeTool: frames.py берёт готовый индекс и читает чужой экран
        cache_dirs = [work_dir / n for n in _cache_dir_names(video)]
        leftovers += [d for d in cache_dirs if d.is_dir()]
        if leftovers and known is None:
            raise TranscribeError(
                f"в рабочей папке {work_dir} уже есть {leftovers[0].name}, созданный не харнесом; "
                "укажи другую --work-dir"
            )
        if leftovers:
            for old in leftovers:
                if old.is_dir() and not old.is_symlink():
                    shutil.rmtree(old, ignore_errors=True)
                else:
                    old.unlink(missing_ok=True)
            sc.notes.append(
                f"в рабочей папке {work_dir} лежало другое видео с именем {video.name} "
                "(или распознавание на другом языке либо другой версией TranscribeTool): "
                "его слова и текст не использованы, посчитано заново"
            )
        work_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(fp), encoding="utf-8")


def read_frames_args(path: Path) -> list[str] | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, list) else None


def record_frames_args(path: Path, args: list[str]) -> None:
    path.write_text(json.dumps(args), encoding="utf-8")


def link_or_copy(src: Path, dest: Path) -> None:
    """Жёсткая ссылка, иначе копия (между томами ссылка невозможна)."""
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def stage_video(video: Path, work_dir: Path) -> Path:
    """Видео в рабочую папку: жёсткая ссылка, иначе копия. Имя сохраняется."""
    work_dir.mkdir(parents=True, exist_ok=True)
    target = work_dir / video.name
    if target.exists() or target.is_symlink():
        return target
    link_or_copy(video, target)
    return target


def tool_commit(paths: dict[str, Any]) -> str | None:
    """Коммит, на котором стоит папка TranscribeTool (`+dirty` при правках в отслеживаемых файлах); None — не git."""
    tdir = str(paths["transcribe_dir"])
    try:
        head = subprocess.run(
            ["git", "-C", tdir, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30, check=False
        )
        if head.returncode != 0:
            return None
        dirty = subprocess.run(
            ["git", "-C", tdir, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = head.stdout.strip()
    return commit + ("+dirty" if dirty.stdout.strip() else "")


def pin_problem(paths: dict[str, Any]) -> str | None:
    """Почему папка TranscribeTool не на закреплённом коммите `transcribe_ref`; None — всё на месте.

    Харнес берёт TranscribeTool из отдельной папки на одном коммите, а не из рабочей копии разработки:
    смена ветки там молча меняла бы расшифровку роликов.
    """
    ref = str(paths.get("transcribe_ref") or "")
    tdir = paths["transcribe_dir"]
    if len(ref) < 7:
        return "в config/paths.yaml нет transcribe_ref (коммит TranscribeTool, не короче 7 знаков)"
    commit = tool_commit(paths)
    if commit is None:
        return f"{tdir} — не git-папка TranscribeTool"
    if commit.endswith("+dirty"):
        return f"в {tdir} есть незакоммиченные правки"
    if not commit.startswith(ref):
        return f"{tdir} стоит на {commit[:12]}, а transcribe_ref — {ref[:12]}"
    return None


def work_identity(
    paths: dict[str, Any], video: Path, identity: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Метка рабочей папки: отпечаток записи (`identity` или `video`) и коммит TranscribeTool.

    Коммит — часть метки: после обновления TranscribeTool слова и кадры считаются заново.
    """
    return {**(identity or fingerprint(video)), "transcribe": tool_commit(paths)}


def _run(paths: dict[str, Any], script: str, args: list[str], cwd: Path, timeout: int) -> str:
    if problem := pin_problem(paths):
        raise TranscribeError(f"TranscribeTool не на закреплённом коммите: {problem}")
    cmd = [paths["transcribe_python"], "-I", str(Path(paths["transcribe_dir"]) / script), *args]
    # TranscribeTool и mlx_whisper зовут ffmpeg по PATH: подсовываем ffmpeg из paths.yaml (D12).
    env = audio.ffmpeg_env(paths)
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise TranscribeError(f"{script}: не уложился в {timeout} с") from exc
    except OSError as exc:
        raise TranscribeError(f"{script}: не запустился: {exc}") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [""]
        raise TranscribeError(f"{script}: код {proc.returncode}: {tail[0][:200]}")
    return proc.stdout


def prepare(
    paths: dict[str, Any],
    video: Path,
    work_dir: Path,
    *,
    language: str | None = None,
    want_words: bool = True,
    want_frames: bool = True,
    use_beside: bool = True,
    transcribe_timeout: int = 3600,
    frames_timeout: int = 900,
    frames_args: list[str] | None = None,
    identity: dict[str, Any] | None = None,
) -> Sidecars:
    """Находит или считает `.words.json` (иначе `.srt`) и `.frames.json`.

    Порядок: готовое рядом с видео → готовое в рабочей папке → запуск в рабочей папке.
    `use_beside=False` — файлы рядом с видео не берутся: слова и кадры только из рабочей папки
    с меткой этого видео (смена ролика с тем же именем даёт пересчёт; так работает `qa`).
    `frames_args` — ключи frames.py (например, плотная выборка `--interval 1`); готовый
    `.frames.json` в рабочей папке берётся, только если он снят с теми же ключами.
    `identity` — отпечаток исходной записи для метки папки (см. `claim_work_dir`); к нему
    добавляется коммит TranscribeTool.
    Ошибка TranscribeTool не роняет замер: поле остаётся None, причина — в `notes`.
    """
    work_dir = work_dir.expanduser().resolve()  # TranscribeTool идёт с cwd=work_dir
    sc = Sidecars()
    need_words = want_words and (
        not use_beside or (beside(video, ".words.json") is None and beside(video, ".srt") is None)
    )
    need_frames = want_frames and (not use_beside or beside(video, ".frames.json") is None)
    if need_words or need_frames:
        ident = work_identity(paths, video, identity)
        claim_work_dir(video, work_dir, sc, allow_video_dir=use_beside, identity=ident)
    if want_words:
        if use_beside:
            sc.words, sc.srt = beside(video, ".words.json"), beside(video, ".srt")
        if sc.words is None and sc.srt is None:
            _words_in_work_dir(paths, video, work_dir, language, transcribe_timeout, sc)
    if want_frames:
        sc.frames = beside(video, ".frames.json") if use_beside else None
        if sc.frames is None:
            _frames_in_work_dir(paths, video, work_dir, language, frames_timeout, sc, frames_args)
    return sc


def _words_in_work_dir(
    paths: dict[str, Any],
    video: Path,
    work_dir: Path,
    language: str | None,
    timeout: int,
    sc: Sidecars,
) -> None:
    staged = stage_video(video, work_dir)
    words = staged.with_name(staged.stem + ".words.json")
    if not words.is_file():
        # TranscribeTool пропускает файл с готовым .txt, а слов у него нет: убираем свой старый .txt
        # (только в рабочей папке) и считаем заново.
        for stale in (".txt", ".srt"):
            staged.with_name(staged.stem + stale).unlink(missing_ok=True)
        args = [str(staged), "--srt"] + (["--language", language] if language else [])
        try:
            out = _run(paths, "transcribe.py", args, work_dir, timeout)
        except TranscribeError as exc:
            sc.notes.append(f"расшифровка не получилась: {exc}")
            return
        if m := _PARTIAL_RE.search(out):
            have, total = int(m.group(1)), int(m.group(2))
            sc.coverage = min(1.0, have / max(total, 1))
            sc.notes.append(f"слова есть только для {have} из {total} частей: темп — по покрытому")
    if words.is_file():
        sc.words = words
    elif (srt := staged.with_name(staged.stem + ".srt")).is_file():
        sc.srt = srt
        sc.notes.append("TranscribeTool не оставил .words.json: темп из .srt")
    else:
        sc.notes.append("TranscribeTool не оставил ни .words.json, ни .srt")


def _frames_in_work_dir(
    paths: dict[str, Any],
    video: Path,
    work_dir: Path,
    language: str | None,
    timeout: int,
    sc: Sidecars,
    frames_args: list[str] | None = None,
) -> None:
    staged = stage_video(video, work_dir)
    frames = staged.with_name(staged.stem + ".frames.json")
    wanted = frames_args or []
    args_file = staged.with_name(staged.stem + ARGS_SUFFIX)
    if frames_args is not None and read_frames_args(args_file) != wanted:
        # .frames.json прежнего запуска снят с другими ключами (реже кадры): считаем заново
        frames.unlink(missing_ok=True)
    if not frames.is_file():
        args = [str(staged), *wanted] + (["--language", language] if language else [])
        try:
            _run(paths, "frames.py", args, work_dir, timeout)
        except TranscribeError as exc:
            sc.notes.append(f"текст с экрана не получился: {exc}")
            return
        if frames_args is not None:
            record_frames_args(args_file, wanted)
    if frames.is_file():
        sc.frames = frames
    else:
        sc.notes.append("frames.py не оставил .frames.json")


# --- чтение ---------------------------------------------------------------------------------


def read_words(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("words"), list):
        raise TypeError(f"{path.name}: нет списка words")
    return doc


def _seconds(match: re.Match[str]) -> float:
    h, m, s, frac = match.groups()
    return int(h) * 3600 + int(m) * 60 + int(s) + int(frac.ljust(3, "0")[:3]) / 1000


def read_srt(path: Path) -> list[dict[str, Any]]:
    """Реплики `.srt`: [{"start", "end", "text"}]. Битые блоки пропускаются."""
    cues: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            if "-->" in line:
                left, _, right = line.partition("-->")
                a, b = _TIME_RE.search(left), _TIME_RE.search(right)
                if a and b:
                    cues.append(
                        {"start": _seconds(a), "end": _seconds(b), "text": " ".join(lines[i + 1 :])}
                    )
                break
    return cues


def read_frames(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("frames"), list):
        raise TypeError(f"{path.name}: нет списка frames")
    return doc
