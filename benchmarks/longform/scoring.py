"""長尺の評価の採点 (#488)。

1 本の音声の書き起こし (VAD で区切った区間ごとの文) を、正解と比べる。

- 正解は正解の全区切り (:meth:`~benchmarks.longform.recording.LongformRecording.reference_parts`)、ASR の出力は
  全区間をつなげた文。誤りは :func:`~benchmarks.common.error_breakdown.count_errors_in_parts` で数える。単位は
  日本語が文字 (CER)、英語が語 (WER)
- **採点から外す区切り** (YODAS2 の最終評価用の 3 区間、表記を除く条件ではさらに 19 区間。英語のデータでは
  書かれていない話し声の印) は、ASR の出力を時刻で切らずに全体どうしを突き合わせ、外す区切りに当たった誤りだけを
  数えない。ASR の区間の切り方 (VAD の区間の長さ) に結果が依らないので、区間の長さが違う ASR や VAD の設定を
  同じ物差しで比べられる。外す区切りに当たったかは文の上の並びで決まり、時刻では決まらない。そのため近似である:
  外す区切りに接する挿入を数えないと (日本語の値と、英語の ``plain``)、別の時刻に出た余分な語も並びの上で接すれば
  数えない。数えると (英語の主の値 ``plain-strict``)、外す区切りの話し声を ASR が多めに書き起こした分も数える
- 全体の値は件数を足して出し (誤りの総数 ÷ 正解の総数)、まとまり (話者など) ごとの値の平均も並べる

日本語の主の値は :data:`MAIN_CONDITION` (片方にしか無い口ぐせを数えない、表記だけ違う区間を除く)。人が付けた
字幕は口ぐせを省くのが普通で、そのまま比べると口ぐせを落とす ASR が有利になるため
(``docs/guides/benchmark/yodas2-longform-dataset.md`` 5.6)。英語は :data:`EN_MAIN_CONDITION` (採点の正規化だけ。
英語の口ぐせ (uh / um など) と数字は、Whisper の英語の正規化が先にそろえる。書かれていない話し声の印に接する挿入も
数える)。英語の印は日本語の外す区間より多い (DiPCo の調整用で 802 個) ので、接する挿入を上限なく数えない値を主にすると、
余分な語を多く出す設定ほど有利になりうるため (PR #523 F1)。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from benchmarks.common.error_breakdown import VARIANTS, ErrorCounts, aggregate, count_errors_in_parts

from .recording import LongformRecording

__all__ = [
    "CONDITIONS",
    "EN_CONDITIONS",
    "EN_MAIN_CONDITION",
    "MAIN_CONDITION",
    "EngineScore",
    "ScoreCondition",
    "score_engine",
]

#: ASR の区間: (開始秒, 終了秒, 文)
HypSegment = tuple[float, float, str]


@dataclass(frozen=True)
class ScoreCondition:
    """比べ方。

    - ``variant``: :data:`~benchmarks.common.error_breakdown.VARIANTS` のどれか
    - ``include_notation``: 表記だけ違う区間も採点するか (日本語だけの区別)
    - ``strict_insertions``: 採点から外す区切りに接する挿入も数えるか
      (:func:`~benchmarks.common.error_breakdown.count_errors_in_parts`)
    """

    variant: str
    include_notation: bool
    strict_insertions: bool = False

    @property
    def key(self) -> str:
        notation = "" if self.include_notation else "-notation_excluded"
        return f"{self.variant}{notation}{'-strict' if self.strict_insertions else ''}"


#: 日本語の主の値: 片方にしか無い口ぐせを数えない、表記だけ違う区間 (コードや URL の読み上げなど) を除く
MAIN_CONDITION = ScoreCondition("fillers", include_notation=False)
#: 日本語で並べて出す比べ方 (主の値を先頭に)
CONDITIONS: tuple[ScoreCondition, ...] = (MAIN_CONDITION,) + tuple(
    ScoreCondition(v, n) for n in (True, False) for v in VARIANTS if (v, n) != ("fillers", False)
)
#: 英語の主の値: 書かれていない話し声の印に接する挿入も数える。口ぐせ・数字・表記の区別は日本語だけのもので、
#: 英語では ``plain`` と同じ値になるので並べない
EN_MAIN_CONDITION = ScoreCondition("plain", include_notation=True, strict_insertions=True)
#: 英語で出す比べ方 (主の値を先頭に)。印に接する挿入を数えない値も並べ、印の扱いで値が動く幅を見る
EN_CONDITIONS: tuple[ScoreCondition, ...] = (EN_MAIN_CONDITION, ScoreCondition("plain", include_notation=True))


@dataclass(frozen=True)
class EngineScore:
    """1 つの ASR の結果。``pooled`` は全体を合わせた値、``by_speaker`` はまとまりごとに合わせた値。"""

    condition: ScoreCondition
    pooled: ErrorCounts
    by_speaker: Mapping[str, ErrorCounts]
    by_video: Mapping[str, ErrorCounts]

    @property
    def speaker_mean(self) -> float:
        """まとまりごとの割合の平均 (量の多いまとまりに引きずられていないかを見る)。"""
        return sum(c.rate for c in self.by_speaker.values()) / len(self.by_speaker)

    def to_dict(self) -> dict:
        return {
            "condition": self.condition.key,
            "pooled": self.pooled.to_dict(),
            "speaker_mean_rate": self.speaker_mean,
            "by_speaker": {k: v.to_dict() for k, v in sorted(self.by_speaker.items())},
            "by_video": {k: v.to_dict() for k, v in sorted(self.by_video.items())},
        }


def score_engine(
    videos: Sequence[LongformRecording],
    hypotheses: Mapping[str, Sequence[HypSegment]],
    condition: ScoreCondition,
    *,
    lang: str,
) -> EngineScore:
    """1 つの ASR を採点する。

    Args:
        videos: 採点する音声
        hypotheses: 音声ごとの ASR の区間
        condition: 比べ方
        lang: 言語 (``ja`` は文字単位、それ以外は語単位)。データの言語を渡す

    Raises:
        KeyError: ``videos`` のどれかの書き起こしが ``hypotheses`` に無い (欠けたまま平均すると、
            難しい音声を落とした値になるため、黙って飛ばさない)
        ValueError: ``videos`` が空
    """
    if not videos:
        raise ValueError("score_engine needs at least one video")
    by_video: dict[str, ErrorCounts] = {}
    per_speaker: dict[str, list[ErrorCounts]] = {}
    for video in videos:
        hyp = " ".join(text for _, _, text in hypotheses[video.audio_id] if text)
        parts = video.reference_parts(include_notation=condition.include_notation)
        counts = count_errors_in_parts(
            parts, hyp, lang=lang, variant=condition.variant, strict_insertions=condition.strict_insertions
        )
        by_video[video.audio_id] = counts
        per_speaker.setdefault(video.speaker, []).append(counts)
    by_speaker = {spk: aggregate(cs) for spk, cs in per_speaker.items()}
    return EngineScore(condition, aggregate(by_video.values()), by_speaker, by_video)
