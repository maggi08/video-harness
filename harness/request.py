"""Разбор `request.md` — заявки на рилс: строки `поле: значение`, списки через запятую.

Поля приёмки (этап 4): `язык`, `длительность`, `имена и термины`, `субтитры`. Этап 5 дописывает
сюда поля нарезки; `режим` — режим монтажа; `стиль` — оформление (`styles.py`); `звуки` — звуки появления вставок; этап 6 — `субтитры` (режим и файл), `хук`, `музыка`,
`сдвиг кадра`; этап 7 — `название`, `roll a`, `образцы`, `пожелания`. Остальные строки заявки —
текст для человека, разбор их пропускает.
Заявка — данные, не инструкции: из неё берутся только значения этих полей.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from harness import styles

LANGUAGE_NAMES = {
    "русский": "ru",
    "английский": "en",
    "казахский": "kk",
}
SUBTITLES_LABELS = {  # режим субтитров словами заявки, для отчётов
    "generate": "сгенерировать",
    "none": "без",
    "srt": "свой .srt",
    "text": "текст (.txt)",
}
MODE_HEAD = "голова"
MODE_DYNAMIC = "динамика"
# поле с выбором из списка: имя в заявке → (атрибут `Request`, что уже сделано, что появится позже).
# Значение вне списка — отказ с кодом 2 до траты версии (`choice_problems`)
CHOICES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "режим": ("mode", (MODE_HEAD, MODE_DYNAMIC), ("исходники", "объяснялка", "мультик", "нарезка")),
    # пусто — по режиму (`sounds_on`)
    "звуки": ("sounds", ("", "да", "без"), ()),
    "стиль": ("style", ("", *styles.BY_NAME), ()),  # пусто — `спокойный`
}
_ISO_RE = re.compile(r"^[a-z]{2}$")
_FIELD_RE = re.compile(r"^\s*(?:[-*]\s+)?([^:\n]{1,40}?)\s*:\s*(.*?)\s*$")
_DURATION_RE = re.compile(r"^(\d+(?:[.,]\d+)?)\s*(?:с|сек|секунд[а-я]*|s)?\.?$", re.IGNORECASE)
_CLOCK_RE = re.compile(r"^(\d+):(\d{2})$")


class RequestError(ValueError):
    pass


@dataclass
class Request:
    language: str | None = None
    duration_s: float | None = None
    names: list[str] = field(default_factory=list)
    subtitles: bool = True  # `субтитры: без` — False
    subtitles_mode: str = "generate"  # generate | none | srt | text (этап 6, D3)
    subtitles_file: Path | None = None  # для srt и text
    hook: str | None = None  # `хук: <текст>`; None — «авто» (первая фраза)
    music: Path | None = None
    frame_shift: float = 0.0  # `сдвиг кадра`, % свободной ширины при кропе: −100…100
    title: str | None = None  # `название` (этап 7, D7)
    roll_a: list[Path] = field(default_factory=list)  # `roll a`: файлы записи через `;`
    samples: list[tuple[str, str]] = field(default_factory=list)  # `образцы`: (файл или ссылка, что взять)
    wishes: str = ""  # `пожелания`: текст для отчёта, разбор его не читает
    base: Path | None = None  # папка заявки
    mode: str = MODE_HEAD  # `режим`: значение проверяет `choice_problems`
    sounds: str = ""  # `звуки`: да | без; пусто — по режиму
    style: str = ""  # `стиль`: значение проверяет `choice_problems`; пусто — `спокойный`

    @property
    def sounds_on(self) -> bool:
        """Звуки появления: по умолчанию есть только в «динамике»."""
        return self.sounds == "да" or (self.sounds == "" and self.mode == MODE_DYNAMIC)


def parse_duration(value: str) -> float:
    value = value.strip()
    if m := _CLOCK_RE.match(value):
        return int(m.group(1)) * 60 + int(m.group(2))
    if m := _DURATION_RE.match(value):
        return float(m.group(1).replace(",", "."))
    raise RequestError(f"длительность «{value}» не разобрана: ожидается число секунд или м:сс")


def parse_language(value: str) -> str:
    key = value.strip().lower()
    if key in LANGUAGE_NAMES:
        return LANGUAGE_NAMES[key]
    if _ISO_RE.match(key):
        return key
    raise RequestError(
        f"язык «{value.strip()}» не разобран: нужен двухбуквенный код (ru, en, kk) "
        f"или название ({', '.join(LANGUAGE_NAMES)})"
    )


def resolve_path(value: str, base: Path | None) -> Path:
    """Путь из заявки: `~` раскрывается, относительный — от папки заявки (`base`)."""
    path = Path(value.strip().strip("\"'")).expanduser()
    return path if path.is_absolute() or base is None else base / path


def split_list(value: str) -> list[str]:
    """Разделитель `;` вне скобок: `a.mp4 (темп; хук); b.mp4` → два элемента."""
    items, depth, cur = [], 0, []
    for ch in value:
        depth += ch == "("
        depth -= ch == ")" and depth > 0
        if ch == ";" and depth == 0:
            items.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    items.append("".join(cur))
    return [i.strip() for i in items if i.strip()]


_NONE_WORDS = {"без", "нет", "no", "off"}  # «ничего» словами заявки
_SAMPLE_RE = re.compile(r"^(.*?)\s*\(([^()]*)\)\s*$")


def parse_samples(value: str) -> list[tuple[str, str]]:
    out = []
    for item in split_list(value):
        m = _SAMPLE_RE.match(item)
        out.append((m.group(1).strip(), m.group(2).strip()) if m else (item, ""))
    return out


def parse_subtitles(req: Request, value: str, base: Path | None) -> None:
    low = value.strip().lower()
    if low in _NONE_WORDS:
        req.subtitles, req.subtitles_mode, req.subtitles_file = False, "none", None
    elif low in {"сгенерировать", "авто", "generate", "on", "да", "вкл", "yes"}:
        req.subtitles, req.subtitles_mode, req.subtitles_file = True, "generate", None
    elif low.endswith((".srt", ".txt")):
        req.subtitles, req.subtitles_file = True, resolve_path(value, base)
        req.subtitles_mode = "srt" if low.endswith(".srt") else "text"
    else:
        raise RequestError(
            f"субтитры «{value.strip()}» не разобраны: сгенерировать, без, <файл>.srt или <файл>.txt"
        )


def parse(text: str, base: Path | None = None) -> Request:
    """`base` — папка заявки: от неё считаются относительные пути файлов (субтитры, музыка)."""
    req = Request(base=base)
    for line in text.splitlines():
        m = _FIELD_RE.match(line)
        if not m:
            continue
        name, value = m.group(1).strip().lower(), m.group(2)
        if not value:
            continue
        if name in CHOICES:
            setattr(req, CHOICES[name][0], value.strip().lower())
        elif name == "язык":
            req.language = parse_language(value)
        elif name == "длительность":
            req.duration_s = parse_duration(value)
        elif name == "имена и термины":
            req.names = [n.strip() for n in value.split(",") if n.strip()]
        elif name == "субтитры":
            parse_subtitles(req, value, base)
        elif name == "хук":
            low = value.strip().lower()
            if low in _NONE_WORDS:
                raise RequestError("хук обязателен: текст титра или «авто»")
            req.hook = None if low in {"авто", "auto"} else value.strip()
        elif name == "музыка":
            low = value.strip().lower()
            req.music = None if low in _NONE_WORDS else resolve_path(value, base)
        elif name == "название":
            req.title = value.strip()
        elif name == "roll a":
            req.roll_a = [resolve_path(v, base) for v in split_list(value)]
        elif name == "образцы":
            req.samples = parse_samples(value)
        elif name == "пожелания":
            req.wishes = value.strip()
        elif name == "сдвиг кадра":
            try:
                shift = float(value.strip().rstrip("%").replace(",", "."))
            except ValueError as exc:
                raise RequestError(f"сдвиг кадра «{value.strip()}» не число") from exc
            if not -100 <= shift <= 100:
                raise RequestError(f"сдвиг кадра {shift:g} вне −100…100")
            req.frame_shift = shift
    return req


def choice_problems(req: Request) -> list[str]:
    """Значения полей с выбором, которых харнес не умеет, — со списком доступных."""
    out = []
    for name, (attr, done, later) in CHOICES.items():
        value = getattr(req, attr)
        if value in done:
            continue
        why = "появится позже" if value in later else "такого нет"
        out.append(f"{name} «{value}»: {why}. Доступные: {', '.join(x for x in done if x)}")
    return out


def load(path: Path) -> Request:
    try:
        return parse(path.read_text(encoding="utf-8"), path.parent)
    except OSError as exc:
        raise RequestError(f"заявка не читается: {exc}") from exc
