"""Earnings-22 subset10 の英語の長尺評価データを読む (#488)。

リポジトリにあるのは一覧 (``manifest.tsv``: ID・split・国・長さ・元のファイルの SHA-256 と大きさ) だけで、音声と
正解は無い。``scripts/prepare_earnings22_audio.py`` が、Rev の GitHub (``revdotcom/speech-datasets``、commit を
:data:`SOURCE_COMMIT` に固定) から取り、``tests/assets/prepared/earnings22/`` に置く。正解の書き起こしは
CC BY-SA 4.0 なので、リポジトリには入れない。音声の条件は元のリポジトリに書かれていない
(``docs/guides/benchmark/english-longform-dataset.md``)。

結果を見る前に決めて固定した決まり:

- **正解**: 元の Earnings-22 の書き起こし (``earnings22/transcripts/nlp_references/<id>.nlp``。subset10 の
  ``verbatim_transcripts`` は同じファイルへの link)。token を順に空白でつなぐ。読みやすく整えた版
  (``nonverbatim_transcripts``) は使わない
- **印**: ``<inaudible>`` ``<unk>`` ``<crosstalk>`` は採点しない区間 (書かれていない話し声)。``<laugh>``
  ``<silence>`` と、前の語 (``mm-hmm`` など) に付けた注記 ``<affirmative>`` は消す。ほかの印があれば止まる
- **split**: 10 本は 5 か国から 2 本ずつ。国ごとに ID の小さい方を ``dev`` (調整用)、大きい方を ``test``
  (最終評価用) にする (前に試した ``4474506`` は ``dev`` に入る)
- **まとまり** (``speaker``): 国。dev と test のどちらも、1 か国 1 本
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .reference_tags import tagged_parts

__all__ = [
    "AUDIO_DIR",
    "DATA_DIR",
    "DROPPED_TAGS",
    "DURATION_TOLERANCE_SEC",
    "SOURCE_COMMIT",
    "SOURCE_REPO",
    "SPLITS",
    "UNSCORED_TAGS",
    "Earnings22Call",
    "load_calls",
    "media_path",
    "read_manifest",
    "reference_path",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
#: 一覧 (リポジトリに入っている)
DATA_DIR = PROJECT_ROOT / "benchmarks" / "data" / "earnings22"
#: 音声 (``<id>.wav``) と正解 (``references/<id>.nlp``) の置き場所。リポジトリには入れない
AUDIO_DIR = PROJECT_ROOT / "tests" / "assets" / "prepared" / "earnings22"
SPLITS = ("test", "dev")
#: 取り出す元 (GitHub のリポジトリと、このデータを作ったときの commit)
SOURCE_REPO = "revdotcom/speech-datasets"
SOURCE_COMMIT = "c05ab6fd8b4b627d123c922a22a39e993dd37635"
#: 採点しない区間にする印 (書かれていない話し声)
UNSCORED_TAGS = frozenset({"<inaudible>", "<unk>", "<crosstalk>"})
#: 消す印 (話し声でないもの、前の語に付けた注記)
DROPPED_TAGS = frozenset({"<laugh>", "<silence>", "<affirmative>"})
#: 用意した音声の長さと一覧の長さの許す差 (秒)。mp3 の復号 (libsndfile の mpg123) の版によって、先頭と末尾の
#: 詰め物の扱いが変わり、長さが数十ミリ秒ずれうる (1 フレームは 16 kHz の mp3 で 36 ミリ秒)。別の音声や途中で
#: 切れた音声は、これより大きくずれる
DURATION_TOLERANCE_SEC = 0.5

_TAG = re.compile(r"<[^<>\s]*>")


def media_path(file_id: str) -> str:
    """元のリポジトリの中の音声 (mp3、Git LFS) のパス。"""
    return f"earnings22/media/{file_id}.mp3"


def reference_path(file_id: str) -> str:
    """元のリポジトリの中の正解 (.nlp) のパス。"""
    return f"earnings22/transcripts/nlp_references/{file_id}.nlp"


@dataclass(frozen=True)
class Earnings22Call:
    """1 本の決算説明会。``audio_id`` は Earnings-22 の File ID。"""

    audio_id: str
    split: str
    country: str
    duration_sec: float
    tokens: tuple[str, ...]

    @property
    def speaker(self) -> str:
        """平均をとるまとまり: 国。"""
        return self.country

    def reference_parts(self, *, include_notation: bool = True) -> list[tuple[str, bool]]:
        """token をつないだ正解の ``(文, 採点するか)``。``include_notation`` は使わない (表記の印は無い)。"""
        return tagged_parts(" ".join(self.tokens), tag=_TAG, unscored=UNSCORED_TAGS, dropped=DROPPED_TAGS)


def _tokens(raw: bytes) -> tuple[str, ...]:
    """.nlp (``|`` 区切り、1 行目は見出し) の 1 列目 (token) を順に読む。"""
    lines = raw.decode("utf-8").splitlines()
    if not lines or not lines[0].startswith("token|"):
        raise ValueError("not an Earnings-22 .nlp file (the header must start with 'token|')")
    return tuple(line.split("|", 1)[0] for line in lines[1:] if line.strip())


def load_calls(
    split: str | None = None, *, data_dir: Path = DATA_DIR, audio_dir: Path = AUDIO_DIR
) -> list[Earnings22Call]:
    """一覧と、取ってきた正解を読む。正解は SHA-256 を一覧と照らす。

    Args:
        split: :data:`SPLITS` のどれか。``None`` なら全部
        data_dir: 一覧の場所
        audio_dir: 取ってきた正解 (``references/<id>.nlp``) の場所

    Raises:
        ValueError: ``split`` が :data:`SPLITS` に無い。正解の中身が一覧と合わない、または知らない印がある
        FileNotFoundError: 一覧か正解が無い (``scripts/prepare_earnings22_audio.py`` で取る)
    """
    if split is not None and split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    calls = []
    for row in read_manifest(data_dir):
        if split is not None and row["split"] != split:
            continue
        file_id = row["file_id"]
        path = audio_dir / "references" / f"{file_id}.nlp"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run: python scripts/prepare_earnings22_audio.py")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["reference_sha256"]:
            raise ValueError(
                f"{path} differs from Earnings-22 at {SOURCE_COMMIT[:7]} (SHA-256). "
                "Run: python scripts/prepare_earnings22_audio.py --force"
            )
        call = Earnings22Call(file_id, row["split"], row["country"], float(row["duration_sec"]), _tokens(raw))
        call.reference_parts()  # 知らない印があれば、読み込むときに止める
        calls.append(call)
    return calls


def read_manifest(data_dir: Path = DATA_DIR) -> list[dict[str, str]]:
    """``manifest.tsv`` の行 (取り出しの script も使う)。"""
    with open(data_dir / "manifest.tsv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))
