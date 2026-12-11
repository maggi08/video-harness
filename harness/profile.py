"""Профиль набора роликов: медиана и межквартильный размах по каждому параметру."""

from __future__ import annotations

import statistics
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from harness import audio, config

PROFILE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Param:
    key: str
    label: str  # «длина плана»
    unit: str  # « с», «%»
    digits: int
    get: Callable[[dict[str, Any]], float | bool | None]
    scale: float = 1.0  # доли → проценты


def _g(*path: str) -> Callable[[dict[str, Any]], Any]:
    def get(m: dict[str, Any]) -> Any:
        cur: Any = m
        for key in path:
            cur = cur.get(key) if isinstance(cur, dict) else None
        return cur

    return get


PARAMS: tuple[Param, ...] = (
    Param("duration_s", "длительность ролика", " с", 0, _g("duration_s")),
    Param("shot_count", "число планов", "", 0, _g("shots", "count")),
    Param("shot_median_s", "длина плана", " с", 1, _g("shots", "median_s")),
    Param("shots_per_min", "смен плана в минуту", "", 0, _g("shots", "per_minute")),
    Param(
        "wpm_speech", "темп речи, пока человек говорит", " слов/мин", 0, _g("speech", "wpm_speech")
    ),
    Param("wpm_total", "темп речи на весь ролик", " слов/мин", 0, _g("speech", "wpm_total")),
    Param(
        "speech_share",
        "доля ролика, где звучит речь",
        "%",
        0,
        lambda m: (
            m["speech"]["speech_s"] / m["duration_s"]
            if m["speech"].get("speech_s") is not None and m["duration_s"] > 0
            else None
        ),
        100,
    ),
    Param("speech_start_s", "речь начинается на", " с", 1, _g("speech", "start_s")),
    Param("integrated_lufs", "громкость ролика", " LUFS", 1, _g("loudness", "integrated_lufs")),
    Param("true_peak_dbtp", "самый громкий пик", " dBTP", 1, _g("loudness", "true_peak_dbtp")),
    Param(
        "block_spread_lu",
        "разница громкости между кусками речи",
        " LU",
        1,
        _g("loudness", "block_spread_lu"),
    ),
    Param(
        "window_spread_lu",
        "разница громкости между 5-секундными окнами",
        " LU",
        1,
        _g("loudness", "window_spread_lu"),
    ),
    Param("text_share", "доля времени с текстом на экране", "%", 0, _g("text", "share"), 100),
    Param(
        "text_center_y",
        "высота текста на экране (от верха кадра)",
        "%",
        0,
        _g("text", "center_y"),
        100,
    ),
    Param("hook_shot_changes", "смен плана в первые 3 с", "", 0, _g("hook", "shot_changes")),
    Param("hook_has_text", "текст на экране в первые 3 с", "", 0, _g("hook", "has_text")),
    Param("hook_speech", "речь в первые 3 с", "", 0, _g("hook", "speech_in_window")),
)


def _quartiles(values: list[float]) -> tuple[float, float, float]:
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, med, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, med, q3


def _stat(param: Param, measures: list[dict[str, Any]]) -> dict[str, Any]:
    raw = [v for m in measures if (v := param.get(m)) is not None]
    out: dict[str, Any] = {"label": param.label, "n": len(raw), "of": len(measures)}
    if not raw:
        return {**out, "median": None, "q1": None, "q3": None, "min": None, "max": None}
    if all(isinstance(v, bool) for v in raw):
        return {**out, "share_true": round(sum(raw) / len(raw), 3)}
    values = [float(v) * param.scale for v in raw]
    q1, med, q3 = _quartiles(values)
    return {
        **out,
        "median": round(med, 3),
        "q1": round(q1, 3),
        "q3": round(q3, 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def build_profile(
    measures: list[dict[str, Any]],
    failures: list[dict[str, str]],
    source: str,
    found: int,
) -> dict[str, Any]:
    cut = config.load_cut()
    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "source": source,
        "found": found,
        "measured": len(measures),
        "params": {
            **{p.key: _stat(p, measures) for p in PARAMS},
            # пороги пауз, которыми снят профиль: правка `silence_*` в cut.yaml сдвигает замер
            "pause_detection": {k: cut[k] for k in audio.PAUSE_KEYS},
        },
        "failures": failures,
        "reels": measures,
    }


def num(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def _range(stat: dict[str, Any], param: Param) -> str:
    lo, hi = num(stat["q1"], param.digits), num(stat["q3"], param.digits)
    if lo == hi:
        return f"{lo}{param.unit}"
    return f"от {lo} до {hi}{param.unit}" if "−" in lo + hi else f"{lo}–{hi}{param.unit}"


def _line(param: Param, stat: dict[str, Any]) -> str:
    n, of = stat["n"], stat["of"]
    coverage = "" if n == of else f" (замерено у {n} из {of})"
    if n == 0:
        return f"- {param.label}: замерить не удалось ни у одного ролика."
    if "share_true" in stat:
        return f"- {param.label}: у {round(stat['share_true'] * 100)}% роликов{coverage}."
    med = num(stat["median"], param.digits)
    return (
        f"- {param.label}: обычно {med}{param.unit}, у половины роликов {_range(stat, param)}"
        f"{coverage}."
    )


GROUPS = (
    ("Планы", ("duration_s", "shot_count", "shot_median_s", "shots_per_min")),
    ("Речь", ("wpm_speech", "wpm_total", "speech_share", "speech_start_s")),
    (
        "Громкость",
        ("integrated_lufs", "true_peak_dbtp", "block_spread_lu", "window_spread_lu"),
    ),
    ("Текст на экране", ("text_share", "text_center_y")),
    ("Первые 3 секунды", ("hook_shot_changes", "hook_has_text", "hook_speech")),
)


def render_md(profile: dict[str, Any]) -> str:
    by_key = {p.key: p for p in PARAMS}
    lines = [
        "# Профиль роликов",
        "",
        (
            f"Источник: {profile['source']}. Роликов найдено: {profile['found']}, "
            f"замерено: {profile['measured']}."
        ),
        "",
        (
            "«Обычно» — это медиана: половина роликов выше, половина ниже. «У половины роликов» — "
            "диапазон, в который попали средние 50% роликов (от 25-го до 75-го процента)."
        ),
    ]
    if profile["measured"] == 0:
        lines += ["", "Ни один ролик не замерен."]
    for title, keys in GROUPS:
        lines += ["", f"## {title}", ""]
        lines += [_line(by_key[k], profile["params"][k]) for k in keys]
    lines += ["", "## Что не замерено", ""]
    if profile["failures"]:
        lines += [f"- {f['source']}: {f['reason']}" for f in profile["failures"]]
        lines.append("Полная причина каждого сбоя — в файле соответствия «номер → имя файла» (`runs/batch-sources/` или `--sources`).")
    else:
        lines.append("Все найденные ролики замерены.")
    notes = [f"- {r['source']}: {n}" for r in profile["reels"] for n in r.get("notes", [])]
    if notes:
        lines += ["", "## Замечания по роликам", "", *notes]
    return "\n".join(lines) + "\n"
