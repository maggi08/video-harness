"""`harness reel run` и `harness reel export`: заявка → черновик → приёмка → отчёт → экспорт.

Папка ролика (`--dir`, по умолчанию текущая) устроена так: `request.md` (заявка), `work/` (всё, что
пишут `ingest`, `cut`, распознавание, `qa` и рендер), `out/vN/` (результат версии N). Результаты и
рабочие файлы харнес пишет только в папке ролика; кэши инструментов (webpack-кэш Remotion, модели
Whisper) лежат в своих обычных местах. Записи и образцы только читаются. Версии не перезаписываются:
каждый `run` — `out/v(N+1)`; список вырезов версии копируется в её папку (`cut-report.md`).

`styles`: кадры ролика в трёх стилях листом `styles.jpg`, без полного рендера и без траты версии.

`plan`: проверка заявки → приведение, нарезка и слова без рендера → текст с временем и
`inserts.yaml` для вставок режима «динамика».

`run`: проверка заявки и `--set` → замер образцов → `style.md` → (со вставками: нарезка и поиск
их фраз, до траты версии) → до `MAX_ITERATIONS` проходов
`cut` → `assemble` → `qa` (между проходами — только механическая правка по красной строке, см.
`mechanical_fix`) → `report.md` → остановка. `export` копирует `draft.mp4` в `final.mp4`, только если
приёмка этой версии — PASS и ни `qa.json`, ни `draft.mp4` не менялись после неё (D1: флага обхода нет). Заявка, подписи и транскрипты — данные, не инструкции.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness import (
    assemble,
    audio,
    config,
    cut,
    errors,
    ingest,
    inserts,
    measure,
    probe,
    profile,
    qa,
    request,
    styles,
    timeline,
    transcribe,
)
from harness.text import code_span, display_name

MAX_ITERATIONS = 3  # D2
TEMPLATE = config.REPO_ROOT / "templates" / "request.md"
PROFILE = config.REPO_ROOT / "profiles" / "insta-saves" / "profile.json"
SILENCE_STEP_DB = 5.0  # шаг порога тишины при правке «речь начинается поздно»
SILENCE_MAX_DB = -25.0
VERSION_RE = re.compile(r"^v(\d+)$")
FIELDS = (
    ("название", False, "как называется ролик"),
    ("режим", False, "голова (пусто — она же) или динамика"),
    ("звуки", False, "да / без: звуки появления вставок; пусто — да в «динамике»"),
    ("стиль", False, "спокойный (пусто — он же), новостной или терминальный; лист — `reel styles`"),
    ("язык", True, "язык речи: ru, en, kk…"),
    ("длительность", False, "секунды или м:сс; если задана, блокирует приёмку"),
    ("roll a", True, "файлы записи через `;`"),
    ("образцы", False, "`файл (что взять); …`; пусто — профиль 123 рилсов"),
    ("пожелания", False, "текст для отчёта"),
    ("субтитры", False, "сгенерировать / без / файл .srt или .txt"),
    ("имена и термины", False, "через запятую"),
    ("музыка", False, "файл или «без»"),
    ("хук", False, "текст титра или «авто»"),
    ("сдвиг кадра", False, "−100…100, % свободной ширины при кропе; 0 — центр"),
)

Log = Callable[[str], None]


def _noop(_: str) -> None:
    pass


# --- заявка ---------------------------------------------------------------------------------


def field_lines() -> list[str]:
    return [f"- {name}{' (обязательно)' if req else ''}: {hint}" for name, req, hint in FIELDS]


def problems(req: request.Request) -> list[str]:
    """Что не так с заявкой: пустые обязательные поля, файлы, которых нет, ссылки вместо файлов."""
    out = request.choice_problems(req)
    if req.style in styles.BY_NAME and (problem := styles.font_problem(styles.of(req.style))):
        out.append(problem)
    if not req.language:
        out.append("пусто обязательное поле «язык»")
    if not req.roll_a:
        out.append("пусто обязательное поле «roll a»")
    for f in req.roll_a:
        if not f.is_file():
            out.append(f"roll a: файла {f} нет")
    for name, take in req.samples:
        if re.match(r"^[a-z][a-z0-9+.-]*://", name, re.IGNORECASE) or "instagram.com" in name:
            out.append(f"образец «{name}»: ссылки не открываются, положите образец файлом")
        elif not request.resolve_path(name, req.base).is_file():
            out.append(f"образец {name}: файла нет")
    for label, f in (("музыка", req.music), ("субтитры", req.subtitles_file)):
        if f is not None and not f.is_file():
            out.append(f"{label}: файла {f} нет")
    return out


def next_version(out_root: Path) -> int:
    found = [
        int(m.group(1)) for p in out_root.glob("v*") if p.is_dir() and (m := VERSION_RE.match(p.name))
    ]
    return max(found, default=0) + 1


def latest_version(out_root: Path) -> Path | None:
    """Последняя версия, дошедшая до `status.json`: оборванный `run` PASS-версию не заслоняет."""
    found = {
        int(m.group(1)): p
        for p in out_root.glob("v*")
        if p.is_dir() and (m := VERSION_RE.match(p.name)) and (p / "status.json").is_file()
    }
    return found[max(found)] if found else None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- запись и образцы -------------------------------------------------------------------------


def join_roll_a(paths: dict[str, Any], files: list[Path], work: Path) -> Path:
    """Roll A: один файл — как есть; несколько — `ingest` каждого и склейка по порядку в `work/`."""
    if len(files) == 1:
        return files[0]
    work.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, f in enumerate(files, 1):
        part = work / f"part-{i:02d}.mp4"
        ingest.ingest(paths, f, part)
        if not probe.probe(paths, part)["has_audio"]:
            raise cut.CutError(f"roll a: у {f.name} нет звука, склейка по порядку невозможна")
        parts.append(part)
    first = probe.probe(paths, parts[0])
    w, h = first["width"], first["height"]
    chain, tail = [], []
    for i in range(len(parts)):
        chain.append(
            f"[{i}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={ingest.TARGET_FPS}[v{i}]"
        )
        chain.append(f"[{i}:a]aresample={audio.SAMPLE_RATE}[a{i}]")
        tail.append(f"[v{i}][a{i}]")
    graph = ";".join([*chain, "".join(tail) + f"concat=n={len(parts)}:v=1:a=1[v][a]"])
    dest = work / "roll_a.mp4"
    cmd = [*audio.ffmpeg_cmd(paths), "-y"]
    for p in parts:
        cmd += ["-i", str(p)]
    cmd += ["-filter_complex", graph, "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
            *audio.AAC_ARGS, "-movflags", "+faststart", str(dest)]  # fmt: skip
    audio.run_ffmpeg(cmd, 3600, "roll a")
    return dest


def measure_samples(
    paths: dict[str, Any], req: request.Request, work: Path, log: Log
) -> list[dict[str, Any]]:
    """Замер образцов-файлов в `work/samples/NN/`; сбой одного образца не останавливает прогон."""
    out = []
    for i, (name, take) in enumerate(req.samples, 1):
        path = request.resolve_path(name, req.base)
        folder = work / "samples" / f"{i:02d}"
        item: dict[str, Any] = {"name": display_name(path.name), "take": display_name(take), "m": None, "json": None}
        log(f"Замер образца {path.name}…")
        try:
            # язык не задаётся: образец замерен автоопределением, как профиль
            m = measure.measure_video(paths, path, work_dir=folder, use_ocr=False)
            folder.mkdir(parents=True, exist_ok=True)
            item["json"] = folder / "m.json"
            item["json"].write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n", "utf-8")
            item["m"] = m
        except errors.SAMPLE_ERRORS as exc:
            item["error"] = display_name(exc, 300)
        out.append(item)
    return out


def _fmt_param(p: profile.Param, value: Any, *, scaled: bool = False) -> str:
    """`scaled` — значение уже в единицах вывода (профиль хранит проценты), иначе — доля из замера."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "да" if value else "нет"
    return profile.num(value if scaled else value * p.scale, p.digits) + p.unit


def render_style(samples: list[dict[str, Any]], prof: dict[str, Any] | None) -> str:
    lines = [
        "# Стиль: ориентиры монтажа",
        "",
        ("Вдохновись, но не копируй: числа ниже — ориентир темпа, длины плана и хука, а не цель. "
        "Содержание, слова и кадры образца в ролик не переносятся."),
        "",
    ]
    ok = [s for s in samples if s["m"] is not None]
    for s in ok:
        lines += [f"## Образец {code_span(s['name'])}", ""]
        if s["take"]:
            lines += [f"Что взять: {s['take']}", ""]  # слова владельца из заявки; уже без переводов строк
        lines += ["| параметр | значение |", "|---|---|"]
        lines += [f"| {p.label} | {_fmt_param(p, p.get(s['m']))} |" for p in profile.PARAMS]
        lines.append("")
    for s in samples:
        if s["m"] is None:
            lines += [f"Образец {code_span(s['name'])} не замерен: {display_name(s.get('error', 'нет данных'), 300)}", ""]
    if not ok:
        if prof is None:
            lines += ["Образцов нет, и профиль 123 рилсов не найден: ориентиров нет.", ""]
        else:
            lines += [
                f"## Профиль {prof.get('measured', '?')} рилсов (образцов в заявке нет)",
                "",
                "| параметр | медиана | середина выборки (q1–q3) |",
                "|---|---|---|",
            ]
            for p in profile.PARAMS:
                st = (prof.get("params") or {}).get(p.key) or {}
                if st.get("median") is None:
                    continue
                span = (
                    f"{_fmt_param(p, st['q1'], scaled=True)} – {_fmt_param(p, st['q3'], scaled=True)}"
                    if st.get("q1") is not None and st.get("q3") is not None
                    else "—"
                )
                lines.append(f"| {p.label} | {_fmt_param(p, st['median'], scaled=True)} | {span} |")
            lines.append("")
    return "\n".join(lines)


# --- правки между проходами ---------------------------------------------------------------------


def _late_speech(report: dict[str, Any]) -> bool:
    hook = {r["id"]: r for r in report["rows"]}.get("hook")
    return bool(hook and hook["verdict"] == qa.FAIL and any("речь начинается" in d for d in hook["details"]))


def mechanical_fix(
    report: dict[str, Any],
    sets: list[str],
    cfg: dict[str, Any],
    silence: dict[str, Any] | None = None,
) -> tuple[list[str], str] | None:
    """Единственная правка, которую харнес делает сам (D3): хук падает из-за поздней речи — порог
    тишины `silence_db` поднимается на шаг, ведущая тишина режется глубже. Остальные FAIL правке
    не поддаются: громкость и пик `assemble` уже нормализует с замером, текст он сам вписывает в
    безопасную зону — повтор дал бы тот же файл, поэтому они идут в отчёт. `silence_db` — нижняя
    граница порога тишины: на шумной записи порог определяется шумом и выше неё, поэтому шаг
    отсчитывается от фактического порога прошлого прохода (`silence` из cutlist.json). Если новое
    значение не поднимет фактический порог (потолок или предел «речь − запас»), правки нет: None."""
    if not _late_speech(report):
        return None
    cfg = cut.apply_overrides(cfg, sets)[0]  # потолок — по порогам этого прохода (с `--set`), а не по cut.yaml
    if silence and silence.get("bound") == "speech_gap":
        return None  # порог уже упёрся в «речь − зазор»: подъём нижней границы его не сдвинет
    pairs = [(k.strip(), v.strip()) for k, _, v in (s.partition("=") for s in sets)]  # как apply_overrides
    now = float(str(dict(pairs).get("silence_db", cfg["silence_db"])).replace(",", "."))
    actual = now
    effective_cap = float("inf")
    if silence and silence.get("threshold_db") is not None:
        actual = max(now, float(silence["threshold_db"]))
        if silence.get("speech_db") is not None:
            effective_cap = float(silence["speech_db"]) - float(cfg["silence_speech_gap_db"])
    new = min(actual + SILENCE_STEP_DB, SILENCE_MAX_DB)
    if new <= actual or min(new, effective_cap) <= actual:
        return None
    kept = [f"{k}={v}" for k, v in pairs if k != "silence_db"]
    return [*kept, f"silence_db={new:g}"], (
        f"речь начинается поздно: порог тишины silence_db {now:g} → {new:g} дБ "
        f"(фактический порог прошлого прохода {actual:g} дБ; срез ведущей тишины)"
    )


def _no_fix_reason(report: dict[str, Any], silence: dict[str, Any] | None) -> str:
    if _late_speech(report) and silence and silence.get("bound") == "speech_gap" and silence.get("threshold_db") is not None:
        return (
            f"речь начинается поздно, но порог тишины {silence['threshold_db']:g} дБ уже упёрся в предел "
            "«речь − silence_speech_gap_db»: подъём silence_db его не сдвинет, красные строки — владельцу"
        )
    if _late_speech(report):
        actual = f"фактический порог {silence['threshold_db']:g} дБ, " if silence else ""
        return (
            f"речь начинается поздно, но порог тишины выше не поднять ({actual}потолок "
            f"{SILENCE_MAX_DB:g} дБ или предел «речь − silence_speech_gap_db»): красные строки — владельцу"
        )
    return "механической правки для красных строк нет: они идут в отчёт"


# --- отчёт ----------------------------------------------------------------------------------------


def render_report(ctx: dict[str, Any]) -> str:
    req: request.Request = ctx["req"]
    rep = ctx["qa"]
    passed = bool(rep and rep["passed"])
    status = "PASS — экспорт разрешён" if passed else "не прошёл — экспорт заблокирован"
    lines = [
        f"# Отчёт: {display_name(req.title or ctx['folder'])} — v{ctx['version']}",
        "",
        f"Итог приёмки: **{status}**",
        "",
        "## Что сделано",
        "",
        f"- Режим: {req.mode}",
        f"- Стиль: {styles.of(req.style).name}",
        f"- Запись (roll a): {', '.join(code_span(f.name) for f in req.roll_a)}; язык {req.language}",
        f"- Расшифровка: TranscribeTool {code_span(str(ctx.get('transcribe') or '?')[:12])}",
    ]
    c = ctx.get("cut")
    if c:
        kinds: dict[str, int] = {}
        for r in c["removals"]:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        by_kind = ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())) or "нет"
        words = (
            f"слов {c['words_before']} → {c['words_after']}"
            if c["full"]
            else (f"слова не вырезались (только паузы; распознавание исходника {c['words_before']}, "
                  f"распознавание rough.mp4 {c['words_after']} слов)")
        )
        lines += [
            (f"- Нарезка: {words}, "
            f"{c['duration_before']:.1f} → {c['duration_after']:.1f} с; вырезано: {by_kind} "
            f"(полный список — `out/v{ctx['version']}/cut-report.md`)"),
        ]
        if not c["full"]:
            lines.append(f"- Режим нарезки: только паузы (язык {c['language']}): запинки и дубли не режутся")
    a = ctx.get("assemble")
    if a:
        loud = a["loudness"]
        lines += [
            (f"- Сборка: {a['width']}×{a['height']}, {a['fps']:g} кадров/с, {a['duration_s']:.1f} с; "
            f"субтитры: {request.SUBTITLES_LABELS.get(a['subtitles_mode'], a['subtitles_mode'])}, "
            f"слов {a['caption_words']}; "
            f"титр: {code_span(a['hook'], 300) if a['hook'] else 'нет'}; "
            f"музыка: {code_span(a['music']) if a['music'] else 'без музыки'}"),
            f"- Громкость: {loud['lufs']} LUFS, пик {loud['true_peak']} dBTP",
        ]
        lines += [f"- {display_name(n, 600)}" for n in a.get("style_notes") or []]
        lines += [f"- {display_name(n, 600)}" for n in a.get("mode_notes") or []]
        lines += [f"- {display_name(n, 600)}" for n in a.get("insert_notes") or []]
        lines += [f"- Вписывание текста: {display_name(n, 300)}" for n in a.get("notes") or []]
        lines += [f"- Место субтитров: {display_name(n, 300)}" for n in a.get("place_notes") or []]
        if a.get("hook_note"):
            lines.append(f"- Хук: {a['hook_note']}")
        if a.get("timeline_note"):
            lines.append(f"- Таймлайн: {a['timeline_note']}")
    lines.append(f"- Ориентир по стилю: {ctx['style_source']} (`style.md`)")
    if req.wishes:
        lines.append(f"- Пожелания из заявки (агент учитывает вручную): {code_span(req.wishes, 500)}")
    lines += ["", "Проходы:", ""]
    for h in ctx["history"]:
        sets = ", ".join(h["sets"]) or "пороги по умолчанию"
        if h.get("error"):
            result = f"ошибка: {display_name(h['error'], 300)}"
        else:
            result = "PASS" if h["passed"] else f"FAIL ({', '.join(h['failed'])})"
        lines.append(f"{h['n']}. {sets} — {result}")
        if h.get("fix"):
            lines.append(f"   - правка перед следующим проходом: {h['fix']}")
    if ctx.get("stopped"):
        lines.append(f"- Остановка: {ctx['stopped']}")
    lines += ["", "## Приёмка (`qa`)", ""]
    if rep is None:
        error = ctx["history"][-1].get("error")
        lines.append("Приёмка не проведена: " + (display_name(error, 300) if error else "нет данных"))
    else:
        rows = sorted(rep["rows"], key=lambda r: r["verdict"] != qa.FAIL)  # красные сверху
        lines += [
            f"Образец: {code_span(rep['reference']) if rep['reference'] else 'не задан'}",
            "",
            *qa.table_lines(rows),
        ]
        for r in rows:
            if r["verdict"] == qa.FAIL and r["details"]:
                lines += ["", f"- {r['param']} — FAIL"] + [f"  - {display_name(d, 400)}" for d in r["details"]]
        if rep["notes"]:
            lines += ["", "Заметки приёмки:"] + [f"- {display_name(n, 300)}" for n in rep["notes"]]
    lines += [
        "",
        "## Что не проверено",
        "",
        "- Интонация и подача: харнес не слышит выразительность голоса.",
        ("- Смысл: не вырезан ли нужный дубль или пауза для эффекта — только по списку вырезов "
        + (f"(`out/v{ctx['version']}/cut-report.md`)." if ctx.get("cut") else "(список вырезов не получен: см. проходы).")),
        "- Вкус: стиль субтитров и титра, кадр, музыка — смотреть глазами по `draft.mp4` и листам кадров.",
        ("- Справочные строки (темп, число планов, медиана плана, длительность против образца) "
        "экспорт не блокируют."),
    ]
    if a and a.get("face_status") == "none":
        lines.append(
            "- Лицо: ни на одном кадре не найдено. Если человек в записи есть, место текста и "
            "наезды не проверены — смотреть глазами по `draft.mp4` и листам кадров."
        )
    verified = c["full"] if c else ctx["verified"]  # режим решил `cut`; при ошибке до него — по заявке
    if not verified:
        lines.append(
            f"- Язык {req.language}: субтитры не проверены (только паузы; сверка с речью справочная)."
        )
    lines += [
        "",
        ("Дальше: покажите владельцу `draft.mp4` и этот отчёт и остановитесь. Экспорт — "
        "`harness reel export`, только по слову владельца."),
        "",
    ]
    return "\n".join(lines)


# --- run ------------------------------------------------------------------------------------------


def _cached_words(cut_dir: Path) -> dict[str, Any] | None:
    path = cut_dir / "work" / "source.words.json"
    try:
        return transcribe.read_words(path)
    except (OSError, ValueError, TypeError):
        return None


@dataclass
class _Start:
    """Заявка и `--set`, прошедшие проверки без слов: общий вход `plan` и `run`."""

    folder: Path
    req: request.Request
    req_path: Path
    cfg: dict[str, Any]
    sets: list[str]
    tool_commit: str | None


def _refusal(code: int, *lines: str) -> dict[str, Any]:
    return {"code": code, "version": None, "lines": list(lines)}


def _start(paths: dict[str, Any], folder: Path, sets: list[str] | None) -> _Start | dict[str, Any]:
    """`_Start` или готовый отказ {"code", "version", "lines"} — до работы и до номера версии."""
    folder = folder.expanduser().resolve()
    req_path = folder / "request.md"
    if not req_path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TEMPLATE, req_path)
        return _refusal(
            2,
            f"Заявки не было: создана {req_path} из шаблона. Заполните её и запустите снова.",
            "Поля:",
            *field_lines(),
        )
    try:
        req = request.load(req_path)
    except request.RequestError as exc:
        return _refusal(2, f"Заявка не разобрана: {exc}")
    found = problems(req)
    if found:
        return _refusal(
            2, f"В заявке {req_path} есть проблемы:", *[f"- {p}" for p in found], "Поля:", *field_lines()
        )

    sets = list(sets or [])  # `--set` владельца; механические правки добавляются к ним
    cfg = config.load_cut()
    try:
        cfg = cut.apply_overrides(cfg, sets)[0]  # до замеров и до номера версии: плохой --set версию не тратит
    except cut.CutError as exc:
        return _refusal(2, f"Плохой --set: {exc}")
    if problem := transcribe.pin_problem(paths):  # до замеров и до номера версии, как плохой --set
        return _refusal(
            1, f"TranscribeTool не на закреплённом коммите: {problem}", "Подробнее: harness doctor"
        )
    return _Start(folder, req, req_path, cfg, sets, transcribe.tool_commit(paths))


def _ingest(
    paths: dict[str, Any], req: request.Request, work: Path, log: Log
) -> Callable[[list[str], dict[str, Any] | None], dict[str, Any]]:
    """Приводит запись и возвращает нарезку по (`--set`, готовые слова).

    Запись приводится один раз на все проходы; слова Whisper кэшируются по отпечатку Roll A
    (путь, размер, mtime), а не `source.mp4`, который `ingest` пересоздаёт, — повторный `run` и
    `run` после `plan` их берут."""
    source = join_roll_a(paths, req.roll_a, work / "roll-a")
    cut_dir = work / "cut"
    log("Приведение записи…")
    ingested = ingest.ingest(paths, source, cut_dir / "source.mp4")
    identity = {**transcribe.fingerprint_all(req.roll_a), "language": req.language}  # смена языка — заново

    def run(sets: list[str], words_doc: dict[str, Any] | None) -> dict[str, Any]:
        return cut.run_cut(
            paths, source, cut_dir, req=req, sets=list(sets), words_doc=words_doc,
            ingested=ingested, identity=identity,
        )  # fmt: skip

    return run


def _max_insert_s(tolerances: dict[str, Any]) -> float:
    return float(tolerances["dynamics"]["max_static_s"])


def _insert_refusal(found: list[str]) -> dict[str, Any]:
    return _refusal(
        2,
        f"В {inserts.FILE_NAME} есть проблемы (рендера не было, версия не потрачена):",
        *[f"- {display_name(p, 600)}" for p in found],
    )


def phrase_lines(words: list[dict[str, Any]]) -> list[str]:
    """Речь ролика по фразам со временем: из этих слов берутся якоря вставок."""
    phrases: list[list[dict[str, Any]]] = []
    for word in words:
        if assemble.starts_phrase(phrases[-1][-1] if phrases else None, word):
            phrases.append([])
        phrases[-1].append(word)
    return [
        f"{p[0]['start']:6.2f}–{p[-1]['end']:6.2f} с  {display_name(' '.join(w['w'] for w in p), 600)}"
        for p in phrases
    ]


def run_plan(
    paths: dict[str, Any], folder: Path, *, sets: list[str] | None = None, log: Log = _noop
) -> dict[str, Any]:
    """`reel plan`: приведение, нарезка и слова без рендера; `inserts.yaml` создаётся, если его нет,
    а заполненный не переписывается — по нему печатается, куда встанут вставки."""
    start = _start(paths, folder, sets)
    if isinstance(start, dict):
        return start
    req, folder = start.req, start.folder
    work = folder / "work"
    work.mkdir(exist_ok=True)
    tolerances = config.load_tolerances()
    try:
        cut_run = _ingest(paths, req, work, log)
        log("Нарезка…")
        done = cut_run(start.sets, None)
        words = assemble.clean_words(transcribe.read_words(work / "cut" / "words.cut.json"))
    except errors.PIPELINE_ERRORS as exc:
        return _refusal(1, f"Ошибка: {display_name(exc, 600)}")
    lines = [f"Речь после нарезки ({done['duration_after']:.2f} с):", *phrase_lines(words), ""]
    result = {"code": 0, "version": None, "lines": lines}
    target = folder / inserts.FILE_NAME
    if req.mode != request.MODE_DYNAMIC:
        lines.append(f"Режим «{req.mode}»: вставки есть только в «{request.MODE_DYNAMIC}».")
        return result
    max_s = _max_insert_s(tolerances)
    if not target.exists():
        target.write_text(inserts.TEMPLATE.format(max_s=max_s), encoding="utf-8")
        lines.append(f"Создан {target}: впишите вставки и запустите `harness reel run`.")
        return result
    try:
        items = inserts.load(paths, folder, max_s, styles.of(req.style))
        placed, lost, notes = assemble.place_inserts(paths, work / "cut", items, tolerances)
    except errors.PIPELINE_ERRORS as exc:
        placed, lost, notes = [], [str(exc)], []
    if lost:
        lines += _insert_refusal(lost)["lines"]
        return {**result, "code": 2}
    fps = int(tolerances["format"]["fps"])
    lines.append(f"{target} не переписан. Вставки встанут так:")
    lines += [
        f"- {display_name(p.insert.title, 200)}: {p.start / fps:.2f}–{p.end / fps:.2f} с" for p in placed
    ] or ["- вставок нет"]
    lines += [f"- {display_name(n, 600)}" for n in notes]
    return result


def run_reel(
    paths: dict[str, Any], folder: Path, *, max_iterations: int = MAX_ITERATIONS,
    sets: list[str] | None = None,
    log: Log = _noop,
) -> dict[str, Any]:
    """Весь `reel run`. Возвращает {"code": 0|1|2, "lines": [...], "version": N | None}."""
    start = _start(paths, folder, sets)
    if isinstance(start, dict):
        return start
    folder, req, req_path = start.folder, start.req, start.req_path
    cfg, sets, tool_commit = start.cfg, start.sets, start.tool_commit
    tolerances = config.load_tolerances()
    items: list[inserts.Insert] = []
    if req.mode == request.MODE_DYNAMIC:
        try:  # всё, что не требует слов, — до приведения и распознавания
            items = inserts.load(paths, folder, _max_insert_s(tolerances), styles.of(req.style))
        except inserts.InsertsError as exc:
            return _insert_refusal([str(exc)])
    out_root = folder / "out"
    work = folder / "work"
    work.mkdir(exist_ok=True)

    # образцы и стиль
    samples = measure_samples(paths, req, work, log)
    prof = None
    if PROFILE.is_file():
        try:
            prof = json.loads(PROFILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            prof = None
    ok_samples = [s for s in samples if s["m"] is not None]
    if ok_samples:
        ref: Path | None = ok_samples[0]["json"]
        style_source = f"образец {code_span(ok_samples[0]['name'])}"
    elif prof is not None:
        ref, style_source = PROFILE, "профиль 123 рилсов"
    else:
        ref, style_source = None, "нет (образцов и профиля нет)"
    style_text = render_style(samples, prof)

    # со вставками их фразы проверяются по словам нарезки до того, как потрачена версия
    cut_run, first_cut = None, None
    if items:
        try:
            cut_run = _ingest(paths, req, work, log)
            log("Нарезка…")
            first_cut = cut_run(sets, None)
            _, lost, _ = assemble.place_inserts(paths, work / "cut", items, tolerances)
        except errors.PIPELINE_ERRORS as exc:
            return _refusal(1, f"Ошибка до сборки, версия не потрачена: {display_name(exc, 600)}")
        if lost:
            return _insert_refusal(lost)

    # папка версии появляется только перед первым проходом: сбой раньше не оставит пустую vN,
    # которая заслонила бы PASS-версию для экспорта
    version = next_version(out_root)
    out_dir = out_root / f"v{version}"
    out_dir.mkdir(parents=True)
    draft = out_dir / "draft.mp4"
    (out_dir / "style.md").write_text(style_text, encoding="utf-8")

    ctx: dict[str, Any] = {
        "req": req, "folder": folder.name, "version": version, "history": [], "qa": None,
        "cut": None, "assemble": None, "style_source": style_source, "stopped": "",
        "verified": req.language in cfg["full_languages"],  # до нарезки; после неё — `cut["full"]`
        "transcribe": tool_commit,
    }  # fmt: skip
    words_doc = None
    tmp_root = work / "assemble-tmp"
    tmp_root.mkdir(exist_ok=True)
    try:
        cut_run = cut_run or _ingest(paths, req, work, log)
        cut_dir = work / "cut"
        for n in range(1, max_iterations + 1):
            entry: dict[str, Any] = {"n": n, "sets": list(sets)}
            ctx["history"].append(entry)
            log(f"Проход {n}: нарезка…")
            ctx["cut"] = first_cut or cut_run(sets, words_doc)  # первую уже сделала проверка вставок
            first_cut = None
            words_doc = words_doc or _cached_words(cut_dir)
            log(f"Проход {n}: сборка…")
            ctx["assemble"] = assemble.run_assemble(
                paths, cut_dir, draft, req=req, work_root=tmp_root, cache_dir=work / "inserts-cache"
            )
            log(f"Проход {n}: приёмка…")
            report = qa.run_qa(
                paths,
                draft,
                work_dir=work / f"qa-v{version}",
                ref=ref,
                request_path=req_path,
                subs_path=out_dir / "captions.json",
            )
            qa.write_report(paths, draft, report, out_dir)
            ctx["qa"] = report
            entry.update(passed=report["passed"], failed=report["failed"])
            if report["passed"]:
                break
            silence = (ctx["cut"] or {}).get("silence")
            fix = mechanical_fix(report, sets, cfg, silence)
            if n == max_iterations:
                ctx["stopped"] = f"потолок {max_iterations} прохода: красные строки — владельцу"
            elif fix is None:
                ctx["stopped"] = _no_fix_reason(report, silence)
            else:
                entry["fix"] = fix[1]
                sets = fix[0]
                continue
            break
    except errors.PIPELINE_ERRORS as exc:
        if not ctx["history"]:
            ctx["history"].append({"n": 1, "sets": sets})
        ctx["history"][-1]["error"] = str(exc)
        # приёмка и данные последнего прохода не получены: числа прошлого прохода не показываются
        ctx["qa"] = ctx["cut"] = ctx["assemble"] = None
        ctx["stopped"] = (
            f"ошибка инструмента на проходе {ctx['history'][-1]['n']}: сведения о нарезке и сборке "
            "не показаны, они были бы от прошлого прохода"
        )

    shutil.rmtree(tmp_root, ignore_errors=True)
    for name in ("cut-report.md", "cutlist.json"):  # список вырезов версии: следующий `run` перепишет work/cut
        if ctx["cut"] is not None and (work / "cut" / name).is_file():
            shutil.copyfile(work / "cut" / name, out_dir / name)
    (out_dir / "report.md").write_text(render_report(ctx), encoding="utf-8")
    rep = ctx["qa"]
    passed = bool(rep and rep["passed"] and draft.is_file())
    (out_dir / "status.json").write_text(
        json.dumps(
            {
                "version": version,
                "passed": passed,
                "failed": rep["failed"] if rep else ["qa"],
                "iterations": len(ctx["history"]),
                "overrides": sets,  # повторяйте их явно, если запускаете `run` ещё раз
                "transcribe_commit": tool_commit,
                "draft_sha256": sha256(draft) if draft.is_file() else None,
                "qa_sha256": sha256(out_dir / "qa.json") if (out_dir / "qa.json").is_file() else None,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    lines = [
        f"Версия v{version}: {'PASS' if passed else 'FAIL'}, проходов {len(ctx['history'])}.",
        f"Черновик: {draft}" if draft.is_file() else "Черновика нет: см. отчёт.",
        f"Отчёт: {out_dir / 'report.md'}",
    ]
    if not passed and rep:
        lines += [
            f"FAIL: {r['param']} — {display_name('; '.join(r['details']), 400)}"
            for r in rep["rows"] if r["verdict"] == qa.FAIL
        ]
    elif not passed:
        lines.append(f"Ошибка: {display_name(ctx['history'][-1].get('error', '?'), 300)}")
    lines.append("Остановка: покажите черновик и отчёт владельцу; экспорт — только по его слову.")
    return {"code": 0 if passed else 1, "lines": lines, "version": version}


# --- styles ---------------------------------------------------------------------------------------

SHEET_NAME = "styles.jpg"
SHEET_SCALE = 0.4  # кадр листа: 432×768
STILL_TIMEOUT_S = 600


def moments(doc: dict[str, Any]) -> list[tuple[str, int]]:
    """[(что, кадр)] по одному на то, что есть в ролике: титр, субтитры, плашка, цифра. Берётся
    середина показа; у цифры — кадр после счёта."""
    layers = doc["layers"]
    out: list[tuple[str, int]] = []
    title = layers["title"]
    if title:
        out.append(("титр", title["endFrame"] // 2))
    after = title["endFrame"] if title else 0
    busy = timeline.hidden_spans(doc)
    groups = [g for g in layers["subtitles"] if g["startFrame"] >= after] or layers["subtitles"]
    plain = [g for g in groups if not timeline.covered(busy, g["startFrame"])] or groups
    if plain:
        group = plain[0]
        words = group["words"]
        # кадр внутри группы: слова могли начаться, пока её не было на экране (под титром)
        at = max(group["startFrame"], words[min(1, len(words) - 1)]["startFrame"]) + 1
        out.append(("субтитры", min(at, group["endFrame"] - 1)))
    for what, kind in (("плашка", timeline.PLATE), ("цифра", timeline.DIGIT)):
        card = next((c for c in layers["cards"] if c["kind"] == kind), None)
        if card:
            out.append((what, card["startFrame"] + (card["endFrame"] - card["startFrame"]) * 3 // 4))
    return out


def style_sheet(paths: dict[str, Any], cells: list[list[Path]], dest: Path) -> None:
    """Кадры `cells` (строка — момент, столбец — стиль) одним листом; над столбцом — имя стиля.

    Пути идут только аргументами: в тексте фильтра апостроф или двоеточие из имени папки ролика
    ломали бы граф. Имена стилей постоянные и таких знаков не содержат."""
    width = round(assemble.FRAME_W * SHEET_SCALE)
    cmd = [*audio.ffmpeg_cmd(paths), "-y"]
    for row in cells:
        for cell in row:
            # `%` в имени папки — буква, а не шаблон последовательности кадров
            cmd += ["-f", "image2", "-pattern_type", "none", "-i", str(cell)]
    font = next(f for f in qa.FONT_CANDIDATES if Path(f).is_file())
    chain, columns = [], len(styles.STYLES)
    for n in range(len(cells) * columns):
        chain.append(f"[{n}:v]scale={width}:-2,pad=iw+8:ih+8:4:4:color=white[c{n}]")
    for r in range(len(cells)):
        inputs = "".join(f"[c{r * columns + k}]" for k in range(columns))
        chain.append(f"{inputs}hstack=inputs={columns}[r{r}]")
    rows = "".join(f"[r{r}]" for r in range(len(cells)))
    body = f"{rows}vstack=inputs={len(cells)}" if len(cells) > 1 else f"{rows}null"
    labels = []
    for k, style in enumerate(styles.STYLES):
        labels.append(
            f"drawtext=fontfile='{font}':text='{style.name}':fontsize=32:fontcolor=black:"
            f"x={k * (width + 8)}+({width + 8}-tw)/2:y=12"
        )
    chain.append(f"{body},pad=iw:ih+56:0:56:color=white,{','.join(labels)}[out]")
    cmd += ["-filter_complex", ";".join(chain), "-map", "[out]", "-frames:v", "1", "-q:v", "3",
            "-update", "1", str(dest)]  # fmt: skip
    audio.run_ffmpeg(cmd, STILL_TIMEOUT_S, "лист стилей")


def run_styles(
    paths: dict[str, Any], folder: Path, *, sets: list[str] | None = None, log: Log = _noop
) -> dict[str, Any]:
    """`reel styles`: кадры ролика в трёх стилях листом `styles.jpg` в папке ролика, без полного
    рендера. Версии не тратит и `status.json` не трогает. Запись приводится и режется так же, как в
    `reel plan` (распознавание берётся из кэша, пока запись, язык и куски те же); `стиль` из заявки
    не в счёт — показываются все."""
    start = _start(paths, folder, sets)
    if isinstance(start, dict):
        return start
    req, folder = start.req, start.folder
    if found := [p for style in styles.STYLES if (p := styles.font_problem(style))]:
        return _refusal(2, *found)
    tolerances = config.load_tolerances()
    max_s = _max_insert_s(tolerances)
    work = folder / "work"
    cut_dir = work / "cut"
    lines: list[str] = []
    try:
        # тексты должны входить в кадр в каждом из стилей: это тоже проблема `inserts.yaml`
        items = []
        if req.mode == request.MODE_DYNAMIC:
            for style in styles.STYLES:
                items = inserts.load(paths, folder, max_s, style)
    except inserts.InsertsError as exc:
        return _insert_refusal([str(exc)])
    try:
        work.mkdir(exist_ok=True)
        cut_run = _ingest(paths, req, work, log)
        log("Нарезка…")
        cut_run(start.sets, None)
        if items:
            _, lost, _ = assemble.place_inserts(paths, cut_dir, items, tolerances)
            if lost:
                return _insert_refusal(lost)
        with tempfile.TemporaryDirectory(prefix="styles-", dir=work) as tmp:
            sheet = folder / SHEET_NAME
            _draw_sheet(paths, req, cut_dir, sheet, Path(tmp), log, lines)
    except errors.PIPELINE_ERRORS as exc:
        return _refusal(1, f"Ошибка: {display_name(exc, 600)}")
    lines.append(f"Лист стилей: {sheet}")
    return {"code": 0, "version": None, "lines": lines}


def _draw_sheet(
    paths: dict[str, Any],
    req: request.Request,
    cut_dir: Path,
    sheet: Path,
    tmp: Path,
    log: Log,
    lines: list[str],
) -> None:
    faces: dict[Any, Any] = {}
    notes: list[list[str]] = []
    frames: list[tuple[str, int]] = []
    columns: list[list[Path]] = []
    for style in styles.STYLES:
        log(f"Стиль «{style.name}»: раскладка и кадры…")
        folder = tmp / style.key
        folder.mkdir()
        built = assemble.run_assemble(
            paths, cut_dir, folder / "reel.mp4", req=dataclasses.replace(req, style=style.name),
            work_root=folder, cache_dir=cut_dir.parent / "inserts-cache", draft_only=True,
            seen_faces=faces,
        )  # fmt: skip
        notes.append(built["notes"])
        # моменты — по первому стилю: кадры в столбцах одни и те же
        frames = frames or moments(built["doc"])
        if not frames:
            raise assemble.AssembleError("в ролике нет ни титра, ни субтитров, ни плашек: сравнивать нечего")
        columns.append(
            assemble.stills(paths, built["doc"], built["video"], [n for _, n in frames], folder)
        )
    style_sheet(paths, [list(row) for row in zip(*columns)], sheet)
    # общее для трёх стилей (отказ Vision, непоставленная вставка) — один раз, остальное по стилям
    common = [n for n in notes[0] if all(n in other for other in notes[1:])]
    lines += [display_name(n, 600) for n in common]
    for style, own in zip(styles.STYLES, notes, strict=True):
        lines += [f"{style.name}: {display_name(n, 600)}" for n in own if n not in common]
    fps = built["doc"]["fps"]
    lines.append("Кадры листа сверху вниз: " + ", ".join(f"{what} ({n / fps:.2f} с)" for what, n in frames))


# --- export ---------------------------------------------------------------------------------------


def run_export(paths: dict[str, Any], folder: Path) -> dict[str, Any]:
    """`draft.mp4` последней версии → `final.mp4` рядом, только при PASS её приёмки (D1, D5)."""
    folder = folder.expanduser().resolve()
    latest = latest_version(folder / "out")
    if latest is None or not (latest / "draft.mp4").is_file():
        return {"code": 1, "lines": ["Отказ: нет черновика, сначала `harness reel run`."]}
    try:
        report = json.loads((latest / "qa.json").read_text(encoding="utf-8"))
        status = json.loads((latest / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"code": 1, "lines": [f"Отказ: у {latest.name} нет приёмки (qa.json, status.json)."]}
    if not isinstance(report, dict) or not isinstance(status, dict):
        return {"code": 1, "lines": [f"Отказ: qa.json или status.json {latest.name} не объект JSON."]}
    rows = report.get("rows")
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        return {"code": 1, "lines": [f"Отказ: в qa.json {latest.name} нет строк приёмки."]}
    fails = [r for r in rows if r.get("verdict") == qa.FAIL]
    # `passed` из файлов — только заявка: решает пересчёт по строкам приёмки
    if fails or not (report.get("passed") and status.get("passed")):
        return {
            "code": 1,
            "lines": [
                f"Отказ: приёмка {latest.name} не пройдена, экспорт заблокирован.",
                *[f"FAIL: {r.get('param')} — {display_name('; '.join(map(str, r.get('details', []))), 400)}" for r in fails],
            ],
        }
    if status.get("version") != int(latest.name[1:]):
        return {
            "code": 1,
            "lines": [f"Отказ: status.json относится к версии {status.get('version')}, а не к {latest.name}."],
        }
    if status.get("qa_sha256") != sha256(latest / "qa.json"):
        return {
            "code": 1,
            "lines": [f"Отказ: qa.json изменён после приёмки {latest.name}: запустите `reel run`."],
        }
    if not any(r.get("id") == "face" for r in rows):
        return {
            "code": 1,
            "lines": [
                (
                    f"Отказ: в приёмке {latest.name} нет проверки «лицо не закрыто» (принята старой версией): "
                    "прогоните `harness reel run` заново."
                )
            ],
        }
    # копия с уникальным именем (O_EXCL) и хеш по самой копии: между проверкой и записью `final.mp4`
    # подменить `draft.mp4` нельзя
    fd, tmp_name = tempfile.mkstemp(dir=latest, prefix="final-", suffix=".mp4.part")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst, (latest / "draft.mp4").open("rb") as src:
            shutil.copyfileobj(src, dst)
        if status.get("draft_sha256") != sha256(tmp):
            return {
                "code": 1,
                "lines": [f"Отказ: draft.mp4 изменён после приёмки {latest.name}: запустите `reel run`."],
            }
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)  # mkstemp даёт 0600; final.mp4 — обычные права, как у draft.mp4
        os.replace(tmp, latest / "final.mp4")
    finally:
        tmp.unlink(missing_ok=True)
    info = probe.probe(paths, latest / "final.mp4")
    return {
        "code": 0,
        "lines": [
            f"Готово: {latest / 'final.mp4'} ({info['width']}×{info['height']}, {info['fps']:g} кадров/с)"
        ],
    }
