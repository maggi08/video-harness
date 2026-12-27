"""CLI `harness`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from harness import (
    assemble,
    batch,
    config,
    cut,
    doctor,
    errors,
    ingest,
    inserts,
    measure,
    qa,
    reel,
    request,
    styles,
    transcribe,
)


def _bad_input(command: str, message: object) -> int:
    """Код выхода 2 у любой команды: не тот ввод (заявка, --set, нет входного файла)."""
    print(f"harness {command}: {message}", file=sys.stderr)
    return 2


def _cmd_doctor(args: argparse.Namespace) -> int:
    paths = config.load_paths(Path(args.paths) if args.paths else None)
    checks = doctor.run_checks(paths)
    print(doctor.format_json(checks) if args.json else doctor.format_table(checks))
    return doctor.exit_code(checks)


def _cmd_measure(args: argparse.Namespace) -> int:
    paths = config.load_paths(Path(args.paths) if args.paths else None)
    common = {
        "language": args.language,
        "use_speech": not args.no_speech,
        "use_ocr": not args.no_ocr,
    }
    if args.batch:
        if args.video:
            print("harness measure: --batch и видео вместе не нужны", file=sys.stderr)
            return 2
        out_dir = Path(args.out or "profile")
        try:
            prof = batch.run_batch(
                paths,
                Path(args.batch).expanduser(),
                out_dir,
                limit=args.limit,
                sources_path=Path(args.sources) if args.sources else None,
                **common,
            )
        except (OSError, ValueError) as exc:
            print(f"harness measure: {exc}", file=sys.stderr)
            return 2
        print(
            f"Замерено {prof['measured']} из {prof['found']}, не замерено {len(prof['failures'])}. "
            f"Профиль: {out_dir / 'profile.md'}, {out_dir / 'profile.json'}"
        )
        return 0 if prof["measured"] else 1
    if not args.video:
        print("harness measure: укажите видео или --batch <папка|zip>", file=sys.stderr)
        return 2
    video = Path(args.video).expanduser().resolve()
    if not video.is_file():
        return _bad_input("measure", f"нет файла {video}")
    work_dir = (
        Path(args.work_dir).expanduser().resolve()
        if args.work_dir
        else config.REPO_ROOT / "runs" / transcribe.work_dir_name(video)
    )
    try:
        result = measure.measure_video(paths, video, work_dir=work_dir, **common)
    except errors.PIPELINE_ERRORS as exc:
        print(f"harness measure: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"Замер записан: {args.out}")
    else:
        print(text)
    return 0


def _cmd_qa(args: argparse.Namespace) -> int:
    paths = config.load_paths(Path(args.paths) if args.paths else None)
    video = Path(args.video).expanduser().resolve()
    if not video.is_file():
        return _bad_input("qa", f"нет файла {video}")
    work_dir = (
        Path(args.work_dir).expanduser().resolve()
        if args.work_dir
        else config.REPO_ROOT / "runs" / transcribe.work_dir_name(video)
    )
    out_dir = (
        Path(args.out).expanduser().resolve()
        if args.out
        else config.REPO_ROOT / "runs" / "qa" / transcribe.work_dir_name(video)
    )
    try:
        report = qa.run_qa(
            paths,
            video,
            work_dir=work_dir,
            ref=Path(args.ref).expanduser() if args.ref else None,
            request_path=Path(args.request).expanduser() if args.request else None,
            subs_path=Path(args.subs).expanduser() if args.subs else None,
        )
        qa.write_report(paths, video, report, out_dir)
    except errors.PIPELINE_ERRORS as exc:
        print(f"harness qa: {exc}", file=sys.stderr)
        return 2
    print(qa.render_md(report))
    print(f"Отчёт: {out_dir / 'qa.md'}, {out_dir / 'qa.json'}")
    return 0 if report["passed"] else 1


def _cmd_ingest(args: argparse.Namespace) -> int:
    paths = config.load_paths(Path(args.paths) if args.paths else None)
    video = Path(args.video).expanduser().resolve()
    if not video.is_file():
        return _bad_input("ingest", f"нет файла {video}")
    out = Path(args.out).expanduser().resolve() if args.out else cut.default_out_dir(video)
    dest = out if out.suffix == ".mp4" else out / "source.mp4"
    try:
        res = ingest.ingest(paths, video, dest)
    except errors.PIPELINE_ERRORS as exc:
        print(f"harness ingest: {exc}", file=sys.stderr)
        return 1
    note = ", ".join(res["reencoded"]) or "картинка без перекодирования"
    print(f"Готово: {dest} ({note})")
    return 0


def _verify_line(ver: dict) -> str:
    if not ver.get("ran"):
        return "не проводилась"
    n = len(ver["missing"]) + len(ver["extra"])
    return f"расхождения {n}" if n else "ок"


def _cmd_cut(args: argparse.Namespace) -> int:
    paths = config.load_paths(Path(args.paths) if args.paths else None)
    video = Path(args.video).expanduser().resolve()
    if not video.is_file():
        return _bad_input("cut", f"нет файла {video}")
    out = Path(args.out).expanduser().resolve() if args.out else cut.default_out_dir(video)
    try:
        cut_config = config.load_cut()
    except (OSError, yaml.YAMLError) as exc:  # битый config/cut.yaml — не ввод пользователя
        print(f"harness cut: config/cut.yaml не прочитан: {exc}", file=sys.stderr)
        return 1
    try:
        req = request.load(Path(args.request).expanduser()) if args.request else None
        cut.apply_overrides(cut_config, args.set or [])  # плохой --set — до работы
    except (request.RequestError, cut.CutError, OSError) as exc:
        return _bad_input("cut", exc)
    try:
        res = cut.run_cut(
            paths, video, out, req=req, sets=args.set or [], verify=not args.no_verify
        )
    except errors.PIPELINE_ERRORS as exc:
        print(f"harness cut: {exc}", file=sys.stderr)
        return 1
    durations = f"длительность {res['duration_before']:.2f} → {res['duration_after']:.2f} с"
    if res["full"]:
        print(
            f"Слов {res['words_before']} → {res['words_after']}, {durations}, "
            f"удалений {len(res['removals'])}. Папка: {res['out_dir']}"
        )
        print(f"Сверка: {_verify_line(res['verify'])}")
    else:  # как в cut-report.md: слова не вырезались, сверка справочная, итогом не считается
        print(
            f"Слова не вырезались (только паузы; распознавание исходника {res['words_before']}, "
            f"распознавание rough.mp4 {res['words_after']} слов; сверка справочная), {durations}, "
            f"удалений {len(res['removals'])}. Папка: {res['out_dir']}"
        )
        print(cut.mode_note(res))
    return 0


def _cmd_assemble(args: argparse.Namespace) -> int:
    paths = config.load_paths(Path(args.paths) if args.paths else None)
    cut_dir = Path(args.cut_dir).expanduser().resolve()
    out = Path(args.out).expanduser().resolve() if args.out else None
    missing = [n for n in ("rough.mp4", "words.cut.json") if not (cut_dir / n).is_file()]
    if missing:
        return _bad_input("assemble", f"в {cut_dir} нет {', '.join(missing)}: сначала `harness cut`")
    try:
        req = request.load(Path(args.request).expanduser()) if args.request else None
    except (request.RequestError, OSError) as exc:
        return _bad_input("assemble", exc)
    if req and (found := request.choice_problems(req)):
        return _bad_input("assemble", "; ".join(found))
    if req and req.base and req.mode == request.MODE_DYNAMIC:
        try:  # плохой `inserts.yaml` — не тот ввод, до работы
            inserts.load(
                paths, req.base, float(config.load_tolerances()["dynamics"]["max_static_s"]),
                styles.of(req.style),
            )  # fmt: skip
        except inserts.InsertsError as exc:
            return _bad_input("assemble", exc)
    try:
        res = assemble.run_assemble(paths, cut_dir, out, req=req)
    except errors.PIPELINE_ERRORS as exc:
        print(f"harness assemble: {exc}", file=sys.stderr)
        return 1
    loud = res["loudness"]
    for x in res["lost"]:
        print(f"Вставка не поставлена: {x}")
    done = "Ролик собран без части вставок" if res["lost"] else "Готово"
    print(
        f"{done}: {res['reel']} ({res['width']}×{res['height']}, {res['fps']:g} кадров/с, "
        f"{res['duration_s']:.2f} с, {loud['lufs']} LUFS, пик {loud['true_peak']} dBTP). "
        f"Субтитры: {res['captions']}, отчёт: {res['report']}"
    )
    if not res["verified"]:
        print(f"Язык {res['language'] or 'не определён'}: субтитры не проверены (только паузы).")
    return 0


def _cmd_reel(args: argparse.Namespace) -> int:
    paths = config.load_paths(Path(args.paths) if args.paths else None)
    folder = Path(args.dir).expanduser()
    if args.reel_command != "export":
        step = {"plan": reel.run_plan, "run": reel.run_reel, "styles": reel.run_styles}[args.reel_command]
        res = step(paths, folder, sets=args.set or [], log=lambda m: print(m, flush=True))
    else:
        if not folder.is_dir():
            return _bad_input("reel export", f"нет папки {folder}")
        res = reel.run_export(paths, folder)
    stream = sys.stderr if res["code"] and args.reel_command == "export" else sys.stdout
    print("\n".join(res["lines"]), file=stream)
    return res["code"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="harness", description="Харнес монтажа")
    sub = parser.add_subparsers(dest="command", required=True)
    p_doctor = sub.add_parser("doctor", help="проверить окружение")
    p_doctor.add_argument("--json", action="store_true", help="вывод в JSON")
    p_doctor.add_argument("--paths", help="другой paths.yaml (по умолчанию config/paths.yaml)")
    p_doctor.set_defaults(func=_cmd_doctor)
    p_measure = sub.add_parser("measure", help="замерить ролик или набор роликов")
    p_measure.add_argument("video", nargs="?", help="видео для замера")
    p_measure.add_argument(
        "--batch", metavar="ПАПКА|ZIP", help="замерить все ролики и свести в профиль"
    )
    p_measure.add_argument(
        "--out", help="файл JSON для одного видео; для --batch — папка для profile.json/profile.md"
    )
    p_measure.add_argument("--language", help="язык речи и текста (по умолчанию — автоопределение)")
    p_measure.add_argument(
        "--work-dir",
        help="рабочая папка TranscribeTool (по умолчанию runs/<имя>-<хеш видео>/)",
    )
    p_measure.add_argument("--no-ocr", action="store_true", help="не читать текст с экрана")
    p_measure.add_argument("--no-speech", action="store_true", help="не расшифровывать речь")
    p_measure.add_argument(
        "--sources", help="--batch: файл соответствия «номер → имя файла и причина сбоя» (по умолчанию runs/batch-sources/<папка out>.json)"
    )
    p_measure.add_argument("--limit", type=int, help="--batch: только первые N роликов")
    p_measure.add_argument("--paths", help="другой paths.yaml")
    p_measure.set_defaults(func=_cmd_measure)
    p_qa = sub.add_parser("qa", help="принять ролик: допуски, образец, лист кадров")
    p_qa.add_argument("video", help="ролик для приёмки")
    p_qa.add_argument(
        "--ref", metavar="ВИДЕО|m.json|profile.json", help="образец для справочных строк"
    )
    p_qa.add_argument("--request", metavar="request.md", help="заявка: язык, длительность, имена")
    p_qa.add_argument(
        "--subs", metavar="ФАЙЛ", help="субтитры ролика: JSON как .words.json или .srt"
    )
    p_qa.add_argument("--out", help="папка отчёта (по умолчанию runs/qa/<имя>-<хеш>/)")
    p_qa.add_argument(
        "--work-dir", help="рабочая папка TranscribeTool (по умолчанию runs/<имя>-<хеш>/)"
    )
    p_qa.add_argument("--paths", help="другой paths.yaml")
    p_qa.set_defaults(func=_cmd_qa)
    p_ingest = sub.add_parser("ingest", help="запись с телефона → source.mp4 (SDR, 30 кадров/с)")
    p_ingest.add_argument("video", help="запись (mov/mp4)")
    p_ingest.add_argument("--out", help="папка или файл .mp4 (по умолчанию runs/cut/<имя>-<хеш>/)")
    p_ingest.add_argument("--paths", help="другой paths.yaml")
    p_ingest.set_defaults(func=_cmd_ingest)
    p_cut = sub.add_parser("cut", help="черновая нарезка: паузы, запинки, дубли")
    p_cut.add_argument("video", help="сырая запись")
    p_cut.add_argument("--request", metavar="request.md", help="заявка: язык записи")
    p_cut.add_argument("--out", help="папка результата (по умолчанию runs/cut/<имя>-<хеш>/)")
    p_cut.add_argument(
        "--set",
        action="append",
        metavar="ключ=значение",
        help="переопределить порог из config/cut.yaml для этой записи (в отчёт попадает)",
    )
    p_cut.add_argument("--no-verify", action="store_true", help="не расшифровывать rough.mp4 заново")
    p_cut.add_argument("--paths", help="другой paths.yaml")
    p_cut.set_defaults(func=_cmd_cut)
    p_assemble = sub.add_parser("assemble", help="собрать рилс в Remotion из папки `cut`")
    p_assemble.add_argument("cut_dir", help="папка `harness cut` (rough.mp4, words.cut.json)")
    p_assemble.add_argument("--request", metavar="request.md", help="заявка: субтитры, хук, музыка")
    p_assemble.add_argument("--out", help="файл ролика (по умолчанию <папка нарезки>/reel.mp4)")
    p_assemble.add_argument("--paths", help="другой paths.yaml")
    p_assemble.set_defaults(func=_cmd_assemble)
    p_reel = sub.add_parser("reel", help="ролик целиком: заявка → черновик → приёмка → экспорт")
    reel_sub = p_reel.add_subparsers(dest="reel_command", required=True)
    for name, text in (
        ("plan", "приведение, нарезка и слова без рендера; текст с временем и inserts.yaml"),
        ("run", "прогнать заявку до черновика и отчёта (v(N+1)), остановиться"),
        ("styles", "кадры ролика в трёх стилях листом styles.jpg, без полного рендера"),
        ("export", "скопировать черновик последней версии в final.mp4, только при PASS"),
    ):
        p = reel_sub.add_parser(name, help=text)
        p.add_argument("--dir", default=".", help="папка ролика (по умолчанию текущая)")
        p.add_argument("--paths", help="другой paths.yaml")
        if name != "export":
            p.add_argument(
                "--set",
                action="append",
                metavar="ключ=значение",
                help="переопределить порог нарезки из config/cut.yaml (в отчёт попадает)",
            )
        p.set_defaults(func=_cmd_reel)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
