"""英語の正解の印 (``benchmarks/common/reference_tags.py``、#488) の test。

書かれていない話し声の印は採点しない区間に、話し声でない印は消す。採点する文は、採点しない区間でだけ区切る。
"""

from __future__ import annotations

import re

import pytest

from benchmarks.common.error_breakdown import ErrorCounts, count_errors_in_parts
from benchmarks.common.reference_tags import UNSCORED_WORD, tagged_parts
from benchmarks.common.text_normalization import normalize_text

pytest.importorskip("jiwer")

TAG = re.compile(r"\[[^\]]*\]")


def _parts(text: str) -> list[tuple[str, bool]]:
    return tagged_parts(text, tag=TAG, unscored={"[unintelligible]"}, dropped={"[noise]", "[laugh]"})


def test_unscored_tags_become_a_placeholder_and_dropped_tags_disappear() -> None:
    assert _parts("[laugh] so twenty [noise] five percent [unintelligible] okay [noise]") == [
        ("so twenty five percent", True),
        (UNSCORED_WORD, False),
        ("okay", True),
    ]
    assert _parts("[unintelligible]") == [(UNSCORED_WORD, False)]
    assert _parts("[noise]") == []


def test_an_unknown_tag_stops_instead_of_changing_the_scoring() -> None:
    with pytest.raises(ValueError, match=r"\[cough\]"):
        _parts("yes [cough] no")


def test_the_placeholder_stays_one_word_after_the_english_normalization() -> None:
    """印のままだと Whisper の英語の正規化が括弧ごと消すので、正規化のあとも残る 1 語を置く。"""
    assert normalize_text(UNSCORED_WORD, lang="en").split() == [UNSCORED_WORD]
    assert normalize_text("[unintelligible]", lang="en").split() == []


def test_a_correct_transcription_has_no_errors_across_dropped_tags() -> None:
    """消す印をまたいでも正解を区切らない。区切ると、境目をまたぐ正規化 (five percent → 5%) が正解の側だけ効かない。"""
    parts = _parts("it grew twenty [noise] five percent")
    assert count_errors_in_parts(parts, "It grew 25%.", lang="en") == ErrorCounts(reference_length=3)


def test_errors_on_an_unscored_span_are_not_counted_but_errors_elsewhere_are() -> None:
    parts = _parts("we sold [unintelligible] units last year")
    # 採点しない区間に当たった置換・接する挿入は数えない。外の 1 語の置換は数える
    assert count_errors_in_parts(parts, "we sold many many units last week", lang="en") == ErrorCounts(
        substitutions=1, reference_length=5
    )
    # ASR がその区間に何も出さなくても、誤りにしない
    assert count_errors_in_parts(parts, "we sold units last year", lang="en") == ErrorCounts(reference_length=5)
    # strict_insertions では、印 (1 語) に当たった 1 語だけを数えず、余分に出た語は挿入として数える (PR #523 F1)
    assert count_errors_in_parts(parts, "we sold many many units last week", lang="en", strict_insertions=True) == ErrorCounts(
        substitutions=1, insertions=1, reference_length=5
    )
    assert count_errors_in_parts(parts, "we sold units last year", lang="en", strict_insertions=True) == ErrorCounts(
        reference_length=5
    )
