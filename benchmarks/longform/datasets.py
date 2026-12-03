"""長尺の評価のデータ (#488)。CLI の ``--dataset`` で選ぶ。

==============  ======  =========================================================================
名前            言語    中身
==============  ======  =========================================================================
``yodas2-ja``   ja      YODAS2 の日本語の動画 (配信・雑談など)。既定
``dipco``       en      DiPCo: 4 人の食事会の会話 (近くのマイクを足した音声)
``earnings22``  en      Earnings-22 subset10: 5 か国の決算説明会 (長い説明と質疑応答)
==============  ======  =========================================================================

英語の 2 つは測るものが違う (複数の話者の会話と、長い説明) ので、別々に採点する (合わせると長い決算の値に
引っ張られる)。データごとの決まりは ``docs/guides/benchmark/english-longform-dataset.md``。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from benchmarks.common import dipco, earnings22, yodas2

from .recording import LongformRecording
from .scoring import CONDITIONS, EN_CONDITIONS, ScoreCondition

__all__ = ["DATASETS", "DEFAULT_DATASET", "LongformDataset", "get_dataset"]


@dataclass(frozen=True)
class LongformDataset:
    """1 つの評価データ。

    - ``language``: 書き起こし (CLI の ``--language``) と採点 (文字か語か) の言語
    - ``splits``: 選べる split (先頭が既定)
    - ``out_subdir``: 既定の出力先 ``benchmark_results/longform/`` の下のフォルダ。YODAS2 日本語は、このデータを
      入れる前と同じ場所 (``<split>/``) に書く
    - ``speaker_label``: まとまり (``LongformRecording.speaker``) の呼び方 (集計の表の見出し)。``speaker_unit`` は
      その数え方、``speaker_note`` は集計の説明に書く中身
    - ``conditions``: 採点の比べ方 (先頭が主の値)。``condition_note`` は主の値の説明
    - ``extra_columns``: 集計の表で主の値と並べて出す値 (見出し、比べ方の key)。``extra_note`` はその説明
    - ``duration_tolerance_sec``: 用意した音声の長さと一覧の長さの許す差 (秒)。書き起こしの前に、音声が
      16 kHz・モノラル・16 bit の WAV で、長さがこの差の内かを確かめる
      (:func:`~benchmarks.common.audio_files.prepared_wav_problem`)。``None`` なら確かめない (YODAS2 は、一覧の
      長さが用意した WAV の長さと一致するとは限らない。取り出しの script も、1 秒以上の差を表示するだけ)
    """

    name: str
    title: str
    language: str
    splits: tuple[str, ...]
    audio_dir: Path
    prepare_command: str
    out_subdir: str
    speaker_label: str
    speaker_unit: str
    speaker_note: str
    conditions: tuple[ScoreCondition, ...]
    condition_note: str
    extra_columns: tuple[tuple[str, str], ...]
    extra_note: str
    duration_tolerance_sec: float | None
    loader: Callable[[str], Sequence[LongformRecording]]

    @property
    def main_condition(self) -> ScoreCondition:
        return self.conditions[0]

    @property
    def metric(self) -> str:
        """主の値の名前 (日本語は文字の誤り率、それ以外は語の誤り率)。"""
        return "CER" if self.language == "ja" else "WER"

    @property
    def unit(self) -> str:
        """数える単位 (:func:`~benchmarks.common.error_breakdown.count_errors` と同じ: 日本語は文字、それ以外は語)。"""
        return "文字" if self.language == "ja" else "語"

    def load(self, split: str) -> list[LongformRecording]:
        """``split`` の音声と正解を読む。

        Raises:
            ValueError: ``split`` がこのデータに無い
        """
        if split not in self.splits:
            raise ValueError(f"{self.name} has no split {split!r}; expected one of {self.splits}")
        return list(self.loader(split))


#: 英語の主の値の、書かれていない話し声の印の扱い (:data:`~benchmarks.longform.scoring.EN_MAIN_CONDITION`)
_EN_UNSCORED_NOTE = "印は 1 語として扱い、ASR の 1 語が印に当たれば数えない。印のところで余分に出た語は挿入として数える"
#: 英語で主の値と並べる値: 印に接する挿入を数えない値 (日本語の外す区間と同じ扱い)
_EN_EXTRA_COLUMNS = (("印の隣の挿入を数えない", "plain"),)
_EN_EXTRA_NOTE = (
    "「印の隣の挿入を数えない」は、書かれていない話し声の印に文の上で接する挿入を、数に上限なく数えない値。"
    "印とは別の時刻に出た余分な語も数えないので、少なめに出る。主の値は、印の話し声を ASR が多めに書き起こした分も"
    "数えるので、多めに出る。2 つの差が、印の扱いで値が動きうる幅。"
)

DATASETS: dict[str, LongformDataset] = {
    d.name: d
    for d in (
        LongformDataset(
            name="yodas2-ja",
            title="YODAS2 日本語",
            language="ja",
            splits=yodas2.SPLITS,
            audio_dir=yodas2.AUDIO_DIR,
            prepare_command="python scripts/prepare_yodas2_audio.py",
            out_subdir="",
            speaker_label="話者",
            speaker_unit="人",
            speaker_note="話者",
            conditions=CONDITIONS,
            condition_note="片方にしか無い口ぐせを数えない、表記だけ違う区間を除く",
            extra_columns=(("そのまま", "plain"), ("数字をそろえる", "digits"), ("読みで比べる", "kana")),
            extra_note="「そのまま」「数字をそろえる」「読みで比べる」は、表記だけ違う区間も含めた値。",
            duration_tolerance_sec=None,
            loader=lambda split: yodas2.load_videos(split),
        ),
        LongformDataset(
            name="dipco",
            title="DiPCo 英語 (近くのマイクを足した音声)",
            language="en",
            splits=dipco.SPLITS,
            audio_dir=dipco.AUDIO_DIR,
            prepare_command="python scripts/prepare_dipco_audio.py",
            out_subdir="dipco",
            speaker_label="組",
            speaker_unit="組",
            speaker_note="参加者の組 (4 人。S06 と S07、S09 と S10 は同じ組)",
            conditions=EN_CONDITIONS,
            condition_note=(
                "Whisper の英語の正規化をかけて比べる。書かれていない話し声の印 (`[unintelligible]`) は採点しない。"
                f"{_EN_UNSCORED_NOTE}"
            ),
            extra_columns=_EN_EXTRA_COLUMNS,
            extra_note=_EN_EXTRA_NOTE,
            duration_tolerance_sec=dipco.DURATION_TOLERANCE_SEC,
            loader=lambda split: dipco.load_sessions(split),
        ),
        LongformDataset(
            name="earnings22",
            title="Earnings-22 subset10 英語",
            language="en",
            splits=earnings22.SPLITS,
            audio_dir=earnings22.AUDIO_DIR,
            prepare_command="python scripts/prepare_earnings22_audio.py",
            out_subdir="earnings22",
            speaker_label="国",
            speaker_unit="か国",
            speaker_note="国 (1 か国 1 本)",
            conditions=EN_CONDITIONS,
            condition_note=(
                "Whisper の英語の正規化をかけて比べる。書かれていない話し声の印 (`<inaudible>` `<unk>` `<crosstalk>`) は採点しない。"
                f"{_EN_UNSCORED_NOTE}"
            ),
            extra_columns=_EN_EXTRA_COLUMNS,
            extra_note=_EN_EXTRA_NOTE,
            duration_tolerance_sec=earnings22.DURATION_TOLERANCE_SEC,
            loader=lambda split: earnings22.load_calls(split),
        ),
    )
}
DEFAULT_DATASET = "yodas2-ja"


def get_dataset(name: str) -> LongformDataset:
    """名前からデータを引く。

    Raises:
        ValueError: 知らない名前
    """
    try:
        return DATASETS[name]
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}; expected one of {tuple(DATASETS)}") from None
