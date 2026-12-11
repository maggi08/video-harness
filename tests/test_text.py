"""Чужие строки в отчётах: `display_name` и `code_span` (общие для batch, qa, cut, reel)."""

from harness import batch, text


def test_display_name_flattens_control_characters_and_truncates():
    assert text.display_name("a\n\n## Заголовок\r\nb\x1b[31m\x00") == "a ## Заголовок b [31m"
    assert text.display_name("x" * 500) == "x" * 119 + "…"
    assert text.display_name("кратко", 3) == "кр…"
    assert text.display_name(ValueError("упал\nздесь")) == "упал здесь"
    assert text.display_name("a b") == "a b"


def test_code_span_keeps_foreign_text_inline_and_unbreakable():
    assert text.code_span("x\n\n## взлом") == "`x ## взлом`"
    assert text.code_span("a`b|c") == "`a'b¦c`"
    assert "\n" not in text.code_span("\n".join("w" * 50 for _ in range(10)), 60)


def test_batch_takes_the_shared_display_name():
    assert batch.display_name is text.display_name
