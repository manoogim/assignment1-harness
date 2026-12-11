import random
import re

import pytest

from cs329z_hw1.pipelines.pipeline2.terminal import clip
from cs329z_hw1.tokens import count_tokens

MARKER = re.compile(r"\[\.\.\. (\d+) lines omitted \.\.\.\]\n")


def lines_of(text: str) -> list[str]:
    """Lines the way wc -l and sed number them: split on \\n only, line ends kept."""
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def split_shown(shown: str) -> tuple[str, int, str]:
    m = MARKER.search(shown)
    assert m, f"no omission marker in {shown[:150]!r}"
    return shown[: m.start()], int(m.group(1)), shown[m.end():]


def numbered(n: int, width: int = 30) -> str:
    return "".join(f"line {i:07d} {'x' * width}\n" for i in range(n))


def assert_nothing_lost(text: str, shown: str, omitted: int) -> None:
    """The shown text is whole head lines + marker + whole tail lines, and every line is accounted for."""
    head, marker_count, tail = split_shown(shown)
    original = lines_of(text)
    h, t = len(lines_of(head)), len(lines_of(tail))
    assert marker_count == omitted
    assert h + t + omitted == len(original), "kept + omitted lines must add up to the original"
    assert lines_of(head) == original[:h], "head must be the first lines, whole"
    assert lines_of(tail) == original[len(original) - t:], "tail must be the last lines, whole"


# ---- text that fits is returned as is ----

def test_short_text_is_unchanged():
    assert clip("a\nb\n", 1000) == ("a\nb\n", 0)


def test_empty_text():
    assert clip("", 1000) == ("", 0)


def test_text_exactly_at_the_limit_is_unchanged_and_one_token_less_is_cut():
    text = "word " * 2000
    limit = count_tokens(text)
    assert clip(text, limit) == (text, 0)
    shown, _ = clip(text, limit - 1)
    assert shown != text and count_tokens(shown) <= limit - 1


# ---- large output ----

@pytest.mark.parametrize("limit", [100, 400, 1000, 1500])
def test_long_listing_fits_and_keeps_both_ends(limit):
    text = numbered(9000)
    shown, omitted = clip(text, limit)
    assert count_tokens(shown) <= limit
    assert omitted > 0
    assert shown.startswith("line 0000000") and "line 0008999" in shown.splitlines()[-1]


@pytest.mark.parametrize("limit", [100, 400, 1500])
def test_nothing_is_lost_and_only_whole_lines_are_kept(limit):
    text = numbered(9000)
    shown, omitted = clip(text, limit)
    assert_nothing_lost(text, shown, omitted)


def test_barely_over_the_limit_head_and_tail_do_not_overlap():
    limit, n = 1000, 10
    while count_tokens(numbered(n)) < 1.2 * limit:
        n += 10
    text = numbered(n)
    shown, omitted = clip(text, limit)
    assert count_tokens(shown) <= limit
    assert_nothing_lost(text, shown, omitted)


def test_last_line_without_a_trailing_newline_is_kept_exactly():
    text = numbered(5000).rstrip("\n")
    shown, omitted = clip(text, 500)
    assert shown.endswith(text.splitlines()[-1]) and not shown.endswith("\n")
    assert_nothing_lost(text, shown, omitted)


def test_crlf_lines_stay_whole():
    text = "".join(f"row {i:06d} {'y' * 20}\r\n" for i in range(6000))
    shown, omitted = clip(text, 500)
    assert_nothing_lost(text, shown, omitted)
    head, _, tail = split_shown(shown)
    assert all(l.endswith("\r\n") for l in lines_of(head) + lines_of(tail))


def test_form_feeds_and_unicode_separators_are_not_line_breaks():
    # str.splitlines() would split at these, so its counts would disagree with wc -l and sed -n,
    # which is how the model addresses lines in the saved file
    text = "".join(f"row {i:05d}\x0cmore\u2028text\x85end {'z' * 15}\n" for i in range(5000))
    shown, omitted = clip(text, 500)
    assert_nothing_lost(text, shown, omitted)


def test_non_ascii_text_fits_and_is_never_cut_inside_a_line():
    text = "".join(f"zeile {i:05d} héllo ✓ 日本語 😀 {'ü' * 15}\n" for i in range(6000))
    shown, omitted = clip(text, 600)
    assert count_tokens(shown) <= 600
    assert_nothing_lost(text, shown, omitted)


# ---- no whole line fits ----

def test_one_enormous_line():
    text = "x" * 600_000
    shown, _ = clip(text, 1000)
    assert count_tokens(shown) <= 1000 and len(shown) < 20_000
    assert shown.startswith("xxxx") and shown.endswith("xxxx") and "characters omitted" in shown


def test_a_few_giant_lines_keep_the_start_and_the_end():
    text = "".join(f"{i:03d}" + "g" * 5000 + "\n" for i in range(50))
    shown, _ = clip(text, 500)
    assert count_tokens(shown) <= 500
    assert shown.startswith(text[:20]) and shown.endswith(text[-20:])


# ---- limits that make no sense must terminate and stay small ----

@pytest.mark.parametrize("limit", [-5, 0, 1, 5])
def test_tiny_or_nonsensical_limits_terminate_with_a_small_result(limit):
    shown, _ = clip(numbered(9000), limit)
    assert isinstance(shown, str) and len(shown) < 2_000, "a zero limit must not return the whole text"


# ---- properties ----

def test_same_input_gives_the_same_output():
    text = numbered(9000)
    assert clip(text, 1000) == clip(text, 1000)


def test_random_texts():
    rng = random.Random(329)
    for _ in range(300):
        n = rng.randint(1, 3000)
        text = "\n".join("".join(rng.choices("abc def 0123", k=rng.randint(0, 120))) for _ in range(n))
        if rng.random() < 0.5:
            text += "\n"
        limit = rng.randint(200, 2000)
        shown, omitted = clip(text, limit)
        if count_tokens(text) <= limit:
            assert (shown, omitted) == (text, 0)
            continue
        assert count_tokens(shown) <= limit
        if "characters omitted" in shown:
            assert shown.startswith(text[:10]) and shown.endswith(text[-10:])
        else:
            assert_nothing_lost(text, shown, omitted)