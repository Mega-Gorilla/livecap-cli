"""書き起こしの中の印 (``[unintelligible]``、``<inaudible>`` など) を、採点の区切りに直す (#488)。

印は 2 種類に分ける。どちらでもない印があれば止まる (採点の決まりが黙って変わらないように)。

- **書かれていない話し声** (聞き取れない、重なって書けなかった): 採点しない区間にする。ASR の語がそこに当たれば、
  誤りに数えない (:func:`~benchmarks.common.error_breakdown.count_errors_in_parts`)。当たったかは文の上の並びで
  決まり、時刻では決まらない。接する挿入を数えるかは採点の条件で選ぶ (英語の主の値は数える)
- **話し声でないもの** (咳・笑い・無音、前の語に付けた注記): 消す

採点しない区間は、正解の中に :data:`UNSCORED_WORD` を 1 語置いて表す。印をそのまま置くと、採点の正規化
(Whisper の英語の正規化) が括弧ごと消して、区間の位置が分からなくなるため。

採点する文は、採点しない区間でだけ区切る (消す印や発話の境目では区切らない)。採点の正規化は区切りごとにかかり、
ASR の出力は全体をつないで正規化するので、区切りが多いと、境目をまたぐ正規化 (``five`` ``percent`` → ``5%`` など)
が正解の側でだけ効かず、正しい書き起こしでも誤りが出るため。
"""

from __future__ import annotations

import re
from typing import AbstractSet

__all__ = ["UNSCORED_WORD", "tagged_parts"]

#: 書かれていない話し声の代わりに正解に置く語 (採点しない)。英語の採点の正規化のあとも 1 語のまま残る
UNSCORED_WORD = "unscoredspeech"


def tagged_parts(
    text: str,
    *,
    tag: re.Pattern[str],
    unscored: AbstractSet[str],
    dropped: AbstractSet[str],
) -> list[tuple[str, bool]]:
    """``text`` を ``(文, 採点するか)`` の並びにする。採点する文は、採点しない区間でだけ区切る。

    Args:
        text: 書き起こしの文 (印を含む)
        tag: 印に当たる正規表現
        unscored: 採点しない区間にする印 (書かれていない話し声)
        dropped: 消す印 (話し声でないもの)

    Raises:
        ValueError: ``unscored`` にも ``dropped`` にも無い印がある
    """
    parts: list[tuple[str, bool]] = []
    words: list[str] = []  # まだ区切っていない、採点する文

    def flush() -> None:
        if words:
            parts.append((" ".join(words), True))
            words.clear()

    pos = 0
    for m in tag.finditer(text):
        words.extend(text[pos:m.start()].split())
        name = m.group(0)
        if name in unscored:
            flush()
            parts.append((UNSCORED_WORD, False))
        elif name not in dropped:
            raise ValueError(f"unknown tag {name!r} in {text!r}")
        pos = m.end()
    words.extend(text[pos:].split())
    flush()
    return parts
