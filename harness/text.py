"""Чужие строки в отчётах: имя образца, текст ошибки, OCR-текст, слова транскрипта.

Такая строка — данные, не инструкции: в отчёт, который читает агент, она попадает без управляющих
символов и переводов строк, обрезанной и в код-спане (чтобы не стать заголовком или абзацем).
"""

from __future__ import annotations

import re

MAX_LEN = 120
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f  ]+")


def display_name(name: object, limit: int = MAX_LEN) -> str:
    """Чужая строка для вывода: управляющие символы и переводы строк — пробел, не длиннее `limit`."""
    flat = _CONTROL_RE.sub(" ", str(name)).strip()
    return flat if len(flat) <= limit else flat[: max(limit - 1, 1)] + "…"


def code_span(text: object, limit: int = MAX_LEN) -> str:
    """`display_name` в код-спане markdown: обратные кавычки внутри не закрывают спан, `|` не ломает таблицу."""
    flat = display_name(text, limit).replace("`", "'").replace("|", "¦")
    return f"`{flat}`"
