"""DiPCo (Dinner Party Corpus) の英語の長尺評価データを読む (#488)。

リポジトリにあるのは一覧 (``manifest.tsv``) と、取り出す元のファイルの SHA-256 (``sources.tsv``) だけで、音声と
書き起こしは無い。``scripts/prepare_dipco_audio.py`` が、Amazon の DiPCo (Zenodo 8122551、CDLA-Permissive 1.0) の
``DipCo.tgz`` から取り出し、``tests/assets/prepared/dipco/`` に置く。データの決まりと限界は
``docs/guides/benchmark/english-longform-dataset.md``。

結果を見る前に決めて固定した決まり:

- **音声**: 1 回 (session) ごとに、参加者 4 人の近くのマイク (close-talk、ヘッドセット) の音を足して 1 本にする。
  音量は変えない (足して ±1 を超えた分は切る)。離れたマイク (far-field) は使わない
- **正解**: その回の全部の発話 (4 人とも)。近くのマイクでの開始時刻の順 (同じなら終了時刻、話者 ID の順) に並べる。
  重なった発話も切らずに 1 つずつ並べる。1 本の音声から 1 つの文を出す ASR は、重なりを並べ替えて出しうるので、
  その分も誤りに数える (話者ごとに分けた WER は出さない)
- **印**: ``[unintelligible]`` は採点しない区間 (書かれていない話し声)。``[noise]`` ``[laugh]`` は消す (話し声でない)。
  ほかの印があれば止まる
- **split**: ``dev`` は公式の dev (S02 S04 S05 S09 S10、調整用)、``test`` は公式の eval (S01 S03 S06 S07 S08、最終評価用)
- **まとまり** (``speaker``): 参加者の組 (``P05-P08``)。S06 と S07、S09 と S10 は同じ組
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .reference_tags import tagged_parts

__all__ = [
    "AUDIO_DIR",
    "DATA_DIR",
    "DROPPED_TAGS",
    "DURATION_TOLERANCE_SEC",
    "SPLITS",
    "UNSCORED_TAGS",
    "DipcoSession",
    "DipcoUtterance",
    "close_talk_member",
    "load_sessions",
    "load_sources",
    "transcription_member",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
#: 一覧と、元のファイルの SHA-256 (リポジトリに入っている)
DATA_DIR = PROJECT_ROOT / "benchmarks" / "data" / "dipco"
#: 足した音声 (``<session>.wav``) と書き起こし (``transcriptions/<session>.json``) の置き場所。リポジトリには入れない
AUDIO_DIR = PROJECT_ROOT / "tests" / "assets" / "prepared" / "dipco"
SPLITS = ("test", "dev")
#: 採点しない区間にする印 (書かれていない話し声)
UNSCORED_TAGS = frozenset({"[unintelligible]"})
#: 消す印 (話し声でない: 話し手の出した雑音、笑い)
DROPPED_TAGS = frozenset({"[noise]", "[laugh]"})
#: 用意した音声の長さと一覧の長さの許す差 (秒)。足した音声は、SHA-256 を照らした元のファイルから決まるので、
#: サンプル数まで一致する
DURATION_TOLERANCE_SEC = 0.0

_TAG = re.compile(r"\[[^\]]*\]")
_TIME = re.compile(r"^(\d+):(\d{2}):(\d{2}(?:\.\d+)?)$")


@dataclass(frozen=True)
class DipcoUtterance:
    """1 つの発話。時刻は近くのマイク (close-talk) のもの。"""

    start: float
    end: float
    speaker_id: str
    words: str

    def reference_parts(self) -> list[tuple[str, bool]]:
        """この発話の ``(文, 採点するか)``。印の扱いは session の正解 (:meth:`DipcoSession.reference_parts`) と同じ。

        実時間で流して、発話の終わりの語を字幕と照らし合わせるのに使う (#488 段階 3、``benchmarks.longform.replay``)。
        """
        return tagged_parts(self.words, tag=_TAG, unscored=UNSCORED_TAGS, dropped=DROPPED_TAGS)


@dataclass(frozen=True)
class DipcoSession:
    """1 回の食事会 (4 人の会話)。``audio_id`` は session の ID (``S02``)。"""

    audio_id: str
    split: str
    dipco_split: str
    participants: tuple[str, ...]
    duration_sec: float
    utterances: tuple[DipcoUtterance, ...]

    @property
    def speaker(self) -> str:
        """平均をとるまとまり: 参加者の組 (``P05-P08``)。"""
        return f"{self.participants[0]}-{self.participants[-1]}"

    def reference_parts(self, *, include_notation: bool = True) -> list[tuple[str, bool]]:
        """発話を順につないだ正解の ``(文, 採点するか)``。``include_notation`` は使わない (表記の印は無い)。

        発話の境目では区切らない (ASR の出力と同じく、全体をつないで正規化する。:mod:`~benchmarks.common.reference_tags`)。
        """
        text = " ".join(u.words for u in self.utterances)
        return tagged_parts(text, tag=_TAG, unscored=UNSCORED_TAGS, dropped=DROPPED_TAGS)


def _seconds(text: str) -> float:
    m = _TIME.match(text)
    if m is None:
        raise ValueError(f"unexpected DiPCo time {text!r}")
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def load_sources(data_dir: Path = DATA_DIR) -> dict[str, dict[str, str]]:
    """``sources.tsv`` (``DipCo.tgz`` の中のファイルごとの SHA-256 と大きさ) を、中の名前ごとに読む。"""
    with open(data_dir / "sources.tsv", encoding="utf-8", newline="") as fh:
        return {r["member"]: r for r in csv.DictReader(fh, delimiter="\t")}


def transcription_member(dipco_split: str, session: str) -> str:
    """``DipCo.tgz`` の中の書き起こしの名前。"""
    return f"Dipco/transcriptions/{dipco_split}/{session}.json"


def close_talk_member(dipco_split: str, session: str, participant: str) -> str:
    """``DipCo.tgz`` の中の近くのマイクの WAV の名前。"""
    return f"Dipco/audio/{dipco_split}/{session}_{participant}.wav"


def _utterances(raw: bytes, session: str, participants: tuple[str, ...]) -> tuple[DipcoUtterance, ...]:
    items = []
    for u in json.loads(raw.decode("utf-8")):
        if u["session_id"] != session or u["speaker_id"] not in participants:
            raise ValueError(f"{session}: utterance of {u['session_id']}/{u['speaker_id']} is not in the manifest")
        items.append(
            DipcoUtterance(_seconds(u["start_time"]["close-talk"]), _seconds(u["end_time"]["close-talk"]), u["speaker_id"], u["words"])
        )
    return tuple(sorted(items, key=lambda u: (u.start, u.end, u.speaker_id)))


def load_sessions(
    split: str | None = None, *, data_dir: Path = DATA_DIR, audio_dir: Path = AUDIO_DIR
) -> list[DipcoSession]:
    """一覧と、取り出した書き起こしを読む。書き起こしは SHA-256 を ``sources.tsv`` と照らす。

    Args:
        split: :data:`SPLITS` のどれか。``None`` なら全部
        data_dir: 一覧の場所
        audio_dir: 取り出した書き起こし (``transcriptions/<session>.json``) の場所

    Raises:
        ValueError: ``split`` が :data:`SPLITS` に無い。書き起こしの中身が一覧と合わない、または知らない印がある
        FileNotFoundError: 一覧か書き起こしが無い (``scripts/prepare_dipco_audio.py`` で取る)
    """
    if split is not None and split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    sources = load_sources(data_dir)
    sessions = []
    with open(data_dir / "manifest.tsv", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if split is not None and row["split"] != split:
                continue
            session = row["session"]
            participants = tuple(row["participants"].split(","))
            path = audio_dir / "transcriptions" / f"{session}.json"
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing. Run: python scripts/prepare_dipco_audio.py")
            raw = path.read_bytes()
            expected = sources[transcription_member(row["dipco_split"], session)]["sha256"]
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"{path} differs from the DiPCo release (SHA-256). Run: python scripts/prepare_dipco_audio.py --force")
            session_obj = DipcoSession(
                audio_id=session,
                split=row["split"],
                dipco_split=row["dipco_split"],
                participants=participants,
                duration_sec=float(row["duration_sec"]),
                utterances=_utterances(raw, session, participants),
            )
            session_obj.reference_parts()  # 知らない印があれば、読み込むときに止める
            sessions.append(session_obj)
    return sessions
