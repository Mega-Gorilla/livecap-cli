"""長尺の評価が扱う 1 本の音声と、その正解 (#488)。

データごとの読み込みは :mod:`benchmarks.common.yodas2` (日本語)、:mod:`benchmarks.common.dipco`・
:mod:`benchmarks.common.earnings22` (英語)。どれも次の形をそろえ、書き起こし・採点・集計はこの形だけを使う。
"""

from __future__ import annotations

from typing import Protocol

__all__ = ["LongformRecording"]


class LongformRecording(Protocol):
    """1 本の音声。

    - ``audio_id``: 音声の ID。音声のファイル名 (``<audio_id>.wav``) と、書き起こしの記録の名前に使う
    - ``split``: 調整用 (``dev``) か最終評価用 (``test``) か
    - ``speaker``: 平均をとるまとまり (YODAS2 は話者、DiPCo は参加者の組、Earnings-22 は国)
    - ``duration_sec``: 長さ (RTF と時間の合計に使う)
    """

    @property
    def audio_id(self) -> str: ...

    @property
    def split(self) -> str: ...

    @property
    def speaker(self) -> str: ...

    @property
    def duration_sec(self) -> float: ...

    def reference_parts(self, *, include_notation: bool = True) -> list[tuple[str, bool]]:
        """正解の区切りごとの ``(文, 採点するか)`` (:func:`~benchmarks.common.error_breakdown.count_errors_in_parts`)。"""
        ...
