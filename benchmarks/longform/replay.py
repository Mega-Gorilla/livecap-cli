"""音声を実時間で流して、参照発話区間の終わりから確定字幕が出るまでを測る (#488 段階 3)。

**CLI の ``livecap-cli transcribe --realtime --mic <id>`` と同じ部品で流す。** マイクの代わりに、音声ファイルを
時計に合わせて 100 ms ずつ渡す (:class:`ClockedFileSource`)。処理が音声より遅れたときは、マイクの待ち行列と
同じく、溜まった分をすぐ渡す。部品 (``StreamTranscriber``、preset の VAD、EnergyGate、confidence filter、短い結果の
結合) と引数の既定値は CLI と同じ (:func:`.runner.build_transcribe_args`)。既定では途中結果を作らない: CLI の realtime
は途中結果を受け取らない (``on_interim`` を登録しない) ので、#360 から途中結果の ASR は動かず、ASR は確定の区間の分
だけになる。#360 より前のコード (#525) で流した記録は途中結果の ASR を含むので、記録の ``code`` が違うものとは
比べない。測れるのは、確定した字幕を呼び出し側が受け取るまで。マイクの取り込みと、画面 (GUI・OBS) に出すまでの遅れは
入らない。

**途中結果あり** (``interim=True``、CLI の ``--interim``、#528): GUI と同じく ``on_interim`` を登録して流し、途中結果を
受け取る使い方の負荷を測る。記録は ``<out_dir>/<label>/replay-interim/`` に分ける (途中結果なしの ``replay/`` と並べて
比べる)。engine に渡された音声を、VAD が返した区間と照らし (:class:`_RecordingVAD`)、ASR の回数と時間を確定と途中結果
に分けて残す。受け取った途中結果は、受け取った時刻と区間の時刻だけを残す (文は残さない)。途中結果の遅れは、途中結果の
区間の終わり (VAD が途中結果の区間を渡した時刻) から受け取るまで。途中結果は確定の区切りに影響しないはずなので、同じ
条件で途中結果なしで流した記録と、確定した区間の時刻を照らす (:func:`_finals_check`)。

**主の値: 参照発話区間の終わり → 確定字幕の出力** (正解に発話ごとの時刻があるデータだけ。今は DiPCo)。
正解の発話ごとに、最後の語 (正規化して最大 3 語) の並びを、時刻の窓の中の確定字幕から探し (:func:`match_utterances`)、
並びがちょうど 1 回だけ見つかれば、その字幕を受け取った時刻から、発話の終わりの時刻を引く。字幕の区間が時刻の上で
重なっただけでは数えない (重なった発話では、ほかの人の言葉だけの字幕も、区間が発話の終わりにかかるため)。字幕は
受け取った時刻と文をメモリに置くだけにし、正規化と照合は流し終えてから行う (評価の処理の時間を字幕の遅れに足さない)。
字幕の文は記録に残さない。この値には、発話の終わりから VAD が区間を閉じるまでの無音の待ち (``min_silence_ms``) が入る。

- 対象から外す発話 (正解だけで決まり、設定によらない): 最後が聞き取れない印 (``ends_unscored``)、最後の語が 2 語に
  満たない (``too_short``)、最後の語の並びが同じ発話の中に 2 回以上ある、または前後 10 秒のほかの発話にある
  (``ambiguous_reference``。発話の前半の字幕を、終わりの字幕と取り違えないため)
- 対象の結果: 照合できた (``matched``)、発話の終わりより前に受け取った字幕でだけ見つかった (``early``。終わりの確定とは
  数えない)、音声が尽きてから強制的に出た字幕でだけ見つかった (``matched_at_end``)、窓の中に並びが 2 回以上ある
  (``ambiguous_caption``。同じ字幕の中でも、別の字幕にまたがっても)、見つからない (``missed``)。遅れの P50・P95・最長は
  照合できたものだけで出し、対象の数・照合できた数・見つからない数と、**対象のうち 1・2・3・5 秒以内に出た割合**を並べる
  (字幕を出せなかった発話の多い設定ほど、照合できたものだけの P95 が速く見えるため)
- 終わりの前後 1 秒にほかの発話がかかる発話 (重なる発話) は、分けて数える
- 発話の終わりの時刻は、人が付けた区切り (近くのマイクの時刻)。文などで区切った発話もあり、すべてが話し声の止まった
  時刻ではない

音声のあとに 10 秒の無音を実時間で流す (:data:`TAIL_SILENCE_SEC`)。VAD が最後の区間を閉じ、短い結果の保留 (音声
5 秒) が明けるため。それでも音声が尽きてから強制的に出た字幕 (``finalize``) は、ふつうの字幕と分けて数える。

診断の値 (全部のデータ): VAD の区間の終わり (VAD が区間を閉じた時刻) から、ASR の結果が出るまでと、字幕を受け取る
まで (実時間)。起点が区間を閉じた時刻なので、閉じるまでの無音の待ちは入らない (主の値には入る)。ファイルで
書き起こした記録 (``<out_dir>/<label>/<audio_id>.json``) が、同じ設定 (``settings_id``)・同じ音声 (SHA-256)・同じ環境
(``timing_env``) の成功した記録で、区間ごとの処理の時間があるときだけ、その記録からの推定 (区間を閉じてから、
:func:`.report._asr_waits`) を並べる。照らせなければ出さず、理由を出す。処理が音声に追いつかず、録り終えた音声を渡すのが
遅れた最大の秒数。

出力: ``<out_dir>/<label>/replay/<audio_id>.json`` (時刻と照合の結果。途中結果ありは ``replay-interim/``) と
``summary.json`` / ``summary.md``。測ったコード (git の commit)、音声の SHA-256、engine、結果に効く設定 (ファイルの
書き起こしと同じ ``settings_id``。使った VAD の設定を含む)、測った環境 (``timing_env``。ASR を動かした装置を含む)、
途中結果の有無 (``interim``) を残す。音声ごとに環境・コード・設定・途中結果の有無のどれかが違えば、全体の値は出さず、
音声ごとの行だけを出す。
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

import numpy as np

from benchmarks.common.audio_files import prepared_wav_problem
from benchmarks.common.text_normalization import normalize_text
from livecap_cli.audio_sources.base import AudioSource
from livecap_cli.transcription.result_coalescer import ResultCoalescer

from .recording import LongformRecording
from .report import _asr_waits, _point_quantile
from .runner import (
    EngineSpec,
    _audio_sha256,
    _changed_vad,
    _engine_device,
    _read_record,
    _run_settings,
    _settings_id,
    _vad_changes,
    _versions,
    build_transcribe_args,
)

if TYPE_CHECKING:
    import argparse

    from livecap_cli.engines.base_engine import BaseEngine
    from livecap_cli.engines.base_engine import TranscriptionResult as EngineOutput
    from livecap_cli.transcription.result import TranscriptionResult
    from livecap_cli.vad import VADSegment

    from .datasets import LongformDataset

__all__ = [
    "Caption",
    "ClockedFileSource",
    "Reference",
    "match_utterances",
    "reference_utterances",
    "replay_dir",
    "replay_videos",
    "summarize_replay",
]

logger = logging.getLogger(__name__)

#: 音声のあとに実時間で流す無音 (秒)。VAD が最後の区間を閉じ (無音の待ちは長くて 1 秒)、短い結果の保留 (音声 5 秒)
#: が明けるより長い。音声が尽きて強制的に出る字幕を減らす (出たものは分けて数える)
TAIL_SILENCE_SEC = 10.0
#: 照合に使う、発話の最後の語の数 (正規化したあと)。最後の区切りの語がこれより少なければある分だけ使い、
#: :data:`MIN_TAIL_WORDS` に満たなければ対象から外す (1 語では、ほかの発話の字幕と取り違えやすい)
TAIL_WORDS = 3
MIN_TAIL_WORDS = 2
#: 字幕の区間が [終わり − 2 秒, 終わり + 1 秒] にかかれば、その発話の字幕の候補にする
MATCH_BEFORE_SEC = 2.0
MATCH_AFTER_SEC = 1.0
#: 終わりの前後 1 秒にほかの発話がかかれば、重なる発話として分けて数える
OVERLAP_SEC = 1.0
#: 終わりの前後 10 秒に、最後の語の並びを含むほかの発話があれば、どちらの字幕か決められないので対象から外す
#: (同じ発話の中に並びが 2 回以上あるときも外す)
AMBIGUITY_SEC = 10.0
#: 対象のうち、この秒数以内に字幕が出た割合を並べる
WITHIN_SEC = (1.0, 2.0, 3.0, 5.0)

#: 対象から外す理由 (正解だけで決まる)
EXCLUDED = ("ends_unscored", "too_short", "ambiguous_reference")
#: 対象の結果と、``summary.md`` の列の名前
OUTCOME_TITLES = {
    "matched": "照合できた",
    "early": "終わりより前",
    "matched_at_end": "終わりに出た",
    "ambiguous_caption": "曖昧な字幕",
    "missed": "見つからない",
}
OUTCOMES = tuple(OUTCOME_TITLES)


class ClockedFileSource(AudioSource):
    """音声を時計に合わせて渡す (マイクの代わり)。

    n 個目 (0 から) のチャンクは、流し始めてから (n + 1) × ``chunk_ms`` 後に渡せるようになる (マイクがその分を
    録り終えた時刻)。それより早く読まれたら待ち、遅れて読まれたら (処理が追いつかず、マイクなら待ち行列に溜まって
    いる分) すぐ渡す。だから、流し始めてからの時間 (:meth:`elapsed`) は、音声の上の時刻と同じものさしになる。
    最後の短いチャンクは、マイクと同じ長さになるよう無音で埋める。全部渡したあとの読み出しで止まる (``is_active``
    が偽になる)。
    """

    def __init__(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        chunk_ms: int = 100,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(sample_rate=sample_rate, chunk_ms=chunk_ms)
        self._audio = np.asarray(audio, dtype=np.float32)
        self._clock = clock
        self._sleep = sleep
        self._next = 0
        self._started_at: float | None = None
        #: チャンクを渡したのが、録り終えた時刻より最も遅れた秒数 (処理が音声に追いつかなかった長さ)
        self.max_lag_sec = 0.0

    def start(self) -> None:
        if self._is_active:
            return
        self._started_at = self._clock()
        self._next = 0
        self.max_lag_sec = 0.0
        self._is_active = True

    def stop(self) -> None:
        self._is_active = False

    def elapsed(self) -> float:
        """流し始めてからの秒数 (= 音声の上の、いま録り終えている時刻)。"""
        if self._started_at is None:
            raise RuntimeError("the source has not started")
        return self._clock() - self._started_at

    def read(self, timeout: float | None = None) -> np.ndarray | None:
        begin = self._next * self.chunk_size
        if begin >= len(self._audio):
            self._is_active = False
            return None
        ready = (self._next + 1) * self.chunk_ms / 1000
        now = self.elapsed()
        if now < ready:
            self._sleep(ready - now)
        else:
            self.max_lag_sec = max(self.max_lag_sec, now - ready)
        chunk = self._audio[begin : begin + self.chunk_size]
        self._next += 1
        if len(chunk) < self.chunk_size:
            chunk = np.pad(chunk, (0, self.chunk_size - len(chunk)))
        return chunk.copy()

    @classmethod
    def list_devices(cls) -> list:
        return []


class _RecordingCoalescer(ResultCoalescer):
    """結合に渡された結果 (ASR と filter が終わった区間) の時刻を残す。結合の仕方は製品の既定のまま。"""

    def __init__(self, clock: Callable[[], float], at_end: Callable[[], bool]) -> None:
        super().__init__()
        self._clock = clock
        self._at_end = at_end
        #: (時刻, 区間の始め, 区間の終わり, 音声が尽きたあとか)
        self.pushed: list[tuple[float, float, float, bool]] = []

    def push(self, result: TranscriptionResult, now: float) -> list[TranscriptionResult]:
        self.pushed.append((self._clock(), float(result.start_time), float(result.end_time), self._at_end()))
        return super().push(result, now)


class _RecordingVAD:
    """VAD が返した区間を、次に区間を返すまで覚える。engine に渡された音声が、どの区間 (確定か途中結果か) のものかを引く。

    ``StreamTranscriber`` は、VAD が返した区間の音声 (``segment.audio``) をそのまま engine に渡す。同じ配列かで照らす
    (長さで照らすと、同じ長さの確定と途中結果を取り違えうる)。区間の作り方は変えず、ほかは VAD そのものに渡す。
    """

    def __init__(self, vad: Any) -> None:
        self._vad = vad
        self._segments: dict[int, VADSegment] = {}

    def process_chunk(self, audio: np.ndarray, sample_rate: int = 16000) -> list[VADSegment]:
        segments = self._vad.process_chunk(audio, sample_rate)
        self._segments = {id(s.audio): s for s in segments}
        return segments

    def finalize(self) -> VADSegment | None:
        segment = self._vad.finalize()
        self._segments = {} if segment is None else {id(segment.audio): segment}
        return segment

    def segment_of(self, audio: np.ndarray) -> VADSegment | None:
        """``audio`` を音声に持つ、いちばん新しく返した区間。無ければ ``None``。"""
        segment = self._segments.get(id(audio))
        return segment if segment is not None and segment.audio is audio else None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._vad, name)


class _TimedEngine:
    """engine の ``transcribe`` の始めと終わりの時刻と、渡された音声の長さを、確定と途中結果に分けて残す。

    途中結果なし (CLI と同じく ``on_interim`` を登録しない) なら、呼ばれるのは確定の区間の ASR だけ (#360)。
    """

    def __init__(
        self, engine: BaseEngine, clock: Callable[[], float], segment_of: Callable[[np.ndarray], VADSegment | None]
    ) -> None:
        self._engine = engine
        self._clock = clock
        self._segment_of = segment_of
        #: 確定の区間の ASR: (始めの時刻, 終わりの時刻, 渡した音声の秒)
        self.calls: list[tuple[float, float, float]] = []
        #: 途中結果の区間の ASR (同じ形)
        self.interim_calls: list[tuple[float, float, float]] = []
        #: いちばん新しい ASR の区間 (始め, 終わり)。途中結果を受け取ったとき、その区間を引く
        self.last_span: tuple[float, float] = (0.0, 0.0)
        #: VAD が返した区間と照らせなかった ASR の回数 (流し終えてから止める。engine の例外は製品が握りつぶすため)
        self.unmatched = 0

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> EngineOutput:
        segment = self._segment_of(audio)
        if segment is None:
            self.unmatched += 1
            return self._engine.transcribe(audio, sample_rate)
        self.last_span = (float(segment.start_time), float(segment.end_time))
        calls = self.calls if segment.is_final else self.interim_calls
        started = self._clock()
        try:
            return self._engine.transcribe(audio, sample_rate)
        finally:
            calls.append((started, self._clock(), len(audio) / sample_rate))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._engine, name)


@dataclass(frozen=True)
class Reference:
    """照合する正解の発話。``tokens`` は採点する語の全部、``tail`` は最後の語 (どちらも正規化したもの)。"""

    start: float
    end: float
    tokens: tuple[str, ...]
    tail: tuple[str, ...]
    #: 対象から外す理由 (:data:`EXCLUDED`)。対象なら ``None``
    excluded: str | None = None
    #: 終わりの前後 1 秒に、ほかの発話がかかる
    overlapped: bool = False


@dataclass(frozen=True)
class Caption:
    """受け取った確定字幕。``shown_at`` は受け取った時刻 (流し始めてからの秒)、``tokens`` は正規化した語。"""

    shown_at: float
    start: float
    end: float
    tokens: tuple[str, ...]
    #: 音声が尽きてから強制的に出た字幕 (``finalize``)
    at_end: bool = False


def _ngrams(tokens: Sequence[str]) -> dict[int, Counter]:
    """照合に使う長さ (2〜3 語) の、続けて並ぶ語の組の数。"""
    return {n: Counter(zip(*(tokens[i:] for i in range(n)))) for n in range(MIN_TAIL_WORDS, TAIL_WORDS + 1)}


def reference_utterances(video: LongformRecording, language: str) -> list[Reference] | None:
    """正解の発話ごとの時刻と語。正解に発話ごとの時刻が無いデータ (Earnings-22・YODAS2) では ``None``。

    語は採点と同じ正規化 (:func:`~benchmarks.common.text_normalization.normalize_text`) をかけ、聞き取れない印の
    区間は語に入れない。
    """
    utterances = getattr(video, "utterances", None)
    if utterances is None:
        return None
    raw: list[tuple[float, float, tuple[str, ...], tuple[str, ...], str | None]] = []
    for u in utterances:
        parts = u.reference_parts()
        scored = [normalize_text(text, lang=language).split() for text, keep in parts if keep]
        tokens = tuple(w for words in scored for w in words)
        if parts and not parts[-1][1]:  # 最後が聞き取れない話し声: 発話の終わりの語が分からない
            tail, excluded = (), "ends_unscored"
        else:
            tail = tuple(scored[-1][-TAIL_WORDS:]) if scored else ()
            excluded = None if len(tail) >= MIN_TAIL_WORDS else "too_short"
        raw.append((float(u.start), float(u.end), tokens, tail, excluded))

    order = sorted(range(len(raw)), key=lambda k: raw[k][0])
    starts = [raw[k][0] for k in order]
    longest = max((e - s for s, e, *_ in raw), default=0.0)
    grams = [_ngrams(tokens) for _, _, tokens, _, _ in raw]

    def around(t: float, width: float) -> list[int]:
        """区間が [t − width, t + width] にかかる発話の番号。"""
        lo = bisect_left(starts, t - width - longest)
        hi = bisect_left(starts, t + width)
        return [order[k] for k in range(lo, hi) if raw[order[k]][1] > t - width]

    out = []
    for i, (start, end, tokens, tail, excluded) in enumerate(raw):
        overlapped = any(j != i for j in around(end, OVERLAP_SEC))
        # 同じ発話の前半にも並びがあれば、前半だけの字幕を終わりの字幕と取り違える (PR #525 F1)
        if excluded is None and (
            grams[i][len(tail)][tail] > 1
            or any(j != i and grams[j][len(tail)][tail] for j in around(end, AMBIGUITY_SEC))
        ):
            excluded = "ambiguous_reference"
        out.append(Reference(start, end, tokens, tail, excluded, overlapped))
    return out


def match_utterances(references: Sequence[Reference], captions: Sequence[Caption]) -> list[dict[str, Any]]:
    """発話ごとに、最後の語を含む確定字幕を探し、結果と遅れ (字幕を受け取った時刻 − 発話の終わり、秒) を返す。

    字幕の候補は、区間が [終わり − 2 秒, 終わり + 1 秒] にかかるもの。候補の全部で最後の語の並びがちょうど 1 回だけ
    見つかったときに、その字幕で照らす。短い字幕が後ろとまとめられたときは、まとめた字幕を受け取った時刻になる。

    - 並びが 2 回以上 (同じ字幕の中でも、別の字幕にまたがっても): ``ambiguous_caption``
    - 音声が尽きてから強制的に出た字幕: ``matched_at_end``
    - 発話の終わりより前に受け取った字幕: ``early`` (VAD は無音を待ってから区間を閉じるので、終わりの語を含む確定
      字幕は終わりより後に出る。前に出たなら、発話の前半の語との取り違えか、人の付けた終わりが遅い。どちらも
      終わりから確定までの遅れではないので、照合できたとしない)

    ``matched`` のほかは、照合できたとしない (遅れは ``None``)。
    """
    grams = [_ngrams(c.tokens) for c in captions]
    rows = []
    for ref in references:
        row: dict[str, Any] = {
            "start": ref.start, "end": ref.end, "overlapped": ref.overlapped, "status": ref.excluded, "latency_sec": None,
        }
        if ref.excluded is None:
            hits = [
                (c, n)
                for k, c in enumerate(captions)
                if c.start < ref.end + MATCH_AFTER_SEC and c.end > ref.end - MATCH_BEFORE_SEC
                and (n := grams[k][len(ref.tail)][ref.tail])
            ]
            if not hits:
                row["status"] = "missed"
            elif len(hits) > 1 or hits[0][1] > 1:
                row["status"] = "ambiguous_caption"
            elif hits[0][0].at_end:
                row["status"] = "matched_at_end"
            elif hits[0][0].shown_at < ref.end:
                row["status"] = "early"
            else:
                row["status"], row["latency_sec"] = "matched", hits[0][0].shown_at - ref.end
        rows.append(row)
    return rows


def _code_version() -> dict[str, Any]:
    """測ったコード: git の commit と、追跡しているファイルに commit していない変更があるか。分からなければ ``None``。"""
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()
        changed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root, capture_output=True, text=True, check=True, timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(changed)}


def _check_supported(args: argparse.Namespace) -> None:
    """CLI の realtime で、ここが組まない部品 (既定で切れているもの) が入っていないこと。"""
    if args.noise_gate or args.transient_filter != "off":
        raise ValueError("replay builds the CLI realtime defaults only (no --noise-gate, --transient-filter off)")
    if args.vad == "off":
        raise ValueError("the CLI realtime requires a VAD")


def _rounded(row: Iterable[Any]) -> list[Any]:
    return [round(v, 4) if isinstance(v, float) else v for v in row]


def replay_dir(run_dir: Path, interim: bool = False) -> Path:
    """実時間で流した記録の置き場。途中結果ありは ``replay-interim/`` に分ける (途中結果なしの ``replay/`` と比べる)。"""
    return run_dir / ("replay-interim" if interim else "replay")


def replay_videos(
    spec: EngineSpec,
    videos: Sequence[LongformRecording],
    *,
    dataset: LongformDataset,
    audio_dir: Path,
    out_dir: Path,
    device: str = "auto",
    chunk_ms: int = 100,
    interim: bool = False,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """音声を 1 本ずつ実時間で流し、``<out_dir>/<label>/replay/<audio_id>.json`` に時刻と照合の結果を残す。保存先を返す。

    ``interim`` を真にすると、GUI と同じく途中結果を受け取って流し、``replay-interim/`` に書く (:func:`replay_dir`)。
    ``clock`` / ``sleep`` はテストで時計を差し替えるためのもの。

    Raises:
        FileNotFoundError: 音声が無い (``dataset.prepare_command`` で取る)
        ValueError: 音声が書き起こしに渡す形でないか長さが一覧と合わない。または、CLI の realtime の既定に無い部品を使う設定
        RuntimeError: engine に、VAD が返した区間ではない音声が渡された (確定と途中結果を分けられない)
    """
    import soundfile as sf

    from livecap_cli import StreamTranscriber, cli
    from livecap_cli.runtime import configure_pytorch_runtime

    paths = {v.audio_id: audio_dir / f"{v.audio_id}.wav" for v in videos}
    missing = [audio_id for audio_id, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} audio files are missing in {audio_dir} (first: {missing[0]}). Run: {dataset.prepare_command}"
        )
    tolerance = dataset.duration_tolerance_sec
    if tolerance is not None:
        for video in videos:
            problem = prepared_wav_problem(paths[video.audio_id], video.duration_sec, tolerance)
            if problem:
                raise ValueError(f"{paths[video.audio_id]}: {problem}. Run: {dataset.prepare_command}")
    configure_pytorch_runtime()
    args = build_transcribe_args(spec, device=device, language=dataset.language)
    _check_supported(args)
    vad_changes = _vad_changes(spec)
    dest = replay_dir(out_dir / spec.label, interim)
    dest.mkdir(parents=True, exist_ok=True)
    code = _code_version()
    engine = cli._load_engine(args)
    try:
        # 測った環境 (#524 の timing_env と同じ形。読み込んだ engine が選んだ装置を含む)
        env = {**_versions(), "device": _engine_device(engine)}
        for n, video in enumerate(videos, 1):
            path = paths[video.audio_id]
            audio, rate = sf.read(path, dtype="float32")
            references = reference_utterances(video, dataset.language)
            # CLI の realtime と同じ preset の VAD を、動画ごとに作る (前の動画の状態を持ち越さない)。上限や無音の長さは
            # ファイルの書き起こしと同じ作り方で変える
            vad = cli._get_vad_processor(args.language, args.vad, engine=args.engine)
            if vad_changes:
                vad = _changed_vad(vad, **vad_changes)
            # 結果に効く設定。ファイルの書き起こしと同じ識別子で、同じ設定の記録を照らす (PR #525 F2)
            settings = _run_settings(args, vad, spec.engine_id)
            recording_vad = _RecordingVAD(vad)
            padded = np.concatenate([audio, np.zeros(int(TAIL_SILENCE_SEC * rate), dtype=np.float32)])
            source = ClockedFileSource(padded, rate, chunk_ms, clock=clock, sleep=sleep)
            coalescer = _RecordingCoalescer(source.elapsed, lambda: not source.is_active)
            timed = _TimedEngine(engine, source.elapsed, recording_vad.segment_of)
            # (受け取った時刻, 区間の始め, 区間の終わり, 文, 音声が尽きたあとか)。文はメモリに置くだけで残さない
            received: list[tuple[float, float, float, str, bool]] = []
            # 途中結果: (受け取った時刻, 区間の始め, 区間の終わり)。文は残さない
            interims: list[tuple[float, float, float]] = []
            logger.info(
                "[%d/%d] %s: replaying %.0f s (+%.0f s of silence) in real time%s",
                n, len(videos), video.audio_id, len(audio) / rate, TAIL_SILENCE_SEC, " with interims" if interim else "",
            )
            with StreamTranscriber(
                engine=timed,
                vad_processor=recording_vad,
                result_coalescer=coalescer,
                engine_min_rms_dbfs=args.engine_min_rms,
                engine_energy_metric=args.engine_energy_metric,
                engine_energy_frame_ms=args.engine_energy_frame_ms,
                filter_config=cli._create_filter_config(args),
            ) as transcriber:
                if interim:
                    # GUI と同じく途中結果を受け取る。途中結果の ASR のすぐあとに同じ thread で呼ばれるので、受け取った
                    # 時刻を最初に取り、区間はその ASR のものを引く
                    def on_interim(_result: Any) -> None:
                        interims.append((source.elapsed(), *timed.last_span))

                    transcriber.set_callbacks(on_interim=on_interim)
                for result in transcriber.transcribe_sync(source):
                    # 受け取った時刻を最初に取り、ここでは何も処理しない。評価の処理 (正規化と照合) の時間を字幕の
                    # 遅れに足さず、次のチャンクも遅らせない (PR #525 F3)。音声が尽きると source が止まり、そのあとの
                    # 字幕は finalize が強制的に出したもの
                    received.append((
                        source.elapsed(), float(result.start_time), float(result.end_time), result.text,
                        not source.is_active,
                    ))
            elapsed = source.elapsed()
            if timed.unmatched:
                raise RuntimeError(
                    f"{video.audio_id}: {timed.unmatched} ASR calls got audio that is not a segment the VAD returned,"
                    " so the final and interim ASR cannot be told apart"
                )
            captions = [
                Caption(
                    shown_at, start, end,
                    () if references is None else tuple(normalize_text(text, lang=dataset.language).split()), at_end,
                )
                for shown_at, start, end, text, at_end in received
            ]
            del received  # 字幕の文はここまで
            record = {
                "label": spec.label,
                "dataset": dataset.name,
                "audio_id": video.audio_id,
                "audio_sha256": _audio_sha256(path),
                "duration_sec": round(len(audio) / rate, 3),
                "tail_silence_sec": TAIL_SILENCE_SEC,
                "chunk_ms": chunk_ms,
                # 途中結果を受け取って流したか (GUI の使い方)。有無の違う記録は、まとめて集計しない
                "interim": interim,
                "engine_name": engine.get_engine_name(),
                **settings,
                "settings_id": _settings_id(settings),
                "code": code,
                "timing_env": env,
                "elapsed_sec": round(elapsed, 3),
                "max_lag_sec": round(source.max_lag_sec, 3),
                # (時刻, 区間の始め, 区間の終わり, 音声が尽きたあとか)。時刻は流し始めてからの秒 (= 音声の上の時刻)
                "asr_done": [_rounded(row) for row in coalescer.pushed],
                "shown": [_rounded((c.shown_at, c.start, c.end, c.at_end)) for c in captions],
                # (始めの時刻, 終わりの時刻, 渡した音声の秒)。確定の区間の ASR だけ (途中結果なしなら、途中結果の ASR は
                # 動かない、#360。途中結果ありなら、途中結果の ASR は interim_engine_calls)
                "engine_calls": [_rounded(row) for row in timed.calls],
                **(
                    {
                        # 途中結果の ASR (engine_calls と同じ形)
                        "interim_engine_calls": [_rounded(row) for row in timed.interim_calls],
                        # 受け取った途中結果 (受け取った時刻, 区間の始め, 区間の終わり)。文は残さない
                        "interims": [_rounded(row) for row in interims],
                    }
                    if interim else {}
                ),
                # 発話ごとの照合の結果 (文は残さない)。正解に発話ごとの時刻が無いデータでは None
                "utterances": None if references is None else [
                    dict(zip(row, _rounded(row.values()))) for row in match_utterances(references, captions)
                ],
            }
            (dest / f"{video.audio_id}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8"
            )
    finally:
        engine.cleanup()
    return dest


def _end_stats(values: Sequence[float]) -> dict[str, float] | None:
    """区間ごとの値の P50・P95・最長 (補間しない、:func:`.report._point_quantile`)。"""
    if not values:
        return None
    return {
        "p50": round(_point_quantile(values, 0.50), 2),
        "p95": round(_point_quantile(values, 0.95), 2),
        "max": round(max(values), 2),
    }


def _utterance_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """発話の照合の結果を、重ならない発話 (``clear``) と重なる発話 (``overlapped``) に分けて数える。"""
    summary: dict[str, Any] = {"excluded": {reason: sum(r["status"] == reason for r in rows) for reason in EXCLUDED}}
    for group, overlapped in (("clear", False), ("overlapped", True)):
        targets = [r for r in rows if r["status"] not in EXCLUDED and r["overlapped"] == overlapped]
        latencies = [r["latency_sec"] for r in targets if r["status"] == "matched"]
        summary[group] = {
            "targets": len(targets),
            **{outcome: sum(r["status"] == outcome for r in targets) for outcome in OUTCOMES},
            "latency_sec": _end_stats(latencies),
            # 対象 (照合できなかったものを含む) のうち、t 秒以内に字幕が出た割合
            "within": {
                f"{t:g}": (round(sum(v <= t for v in latencies) / len(targets), 4) if targets else None) for t in WITHIN_SEC
            },
        }
    return summary


#: ファイルでの記録からの推定を出さない理由 (``estimate_unavailable``)
_ESTIMATE_UNAVAILABLE = {
    "no_file_record": "ファイルで書き起こした記録が無い",
    "unreadable": "ファイルでの記録が読めない、または項目が足りない",
    "failed": "ファイルでの書き起こしが失敗している",
    "other_settings": "設定が違う (または設定の記録が無い)",
    "other_audio": "音声が違う (または音声の記録が無い)",
    "other_env": "測った環境が違う (または環境の記録が無い)",
    "untimed": "区間ごとの処理の時間が無い",
}
#: 音声ごとにそろっていなければ全体の値を出さない、測った条件
_CONDITIONS = ("timing_env", "code", "settings_id", "interim")
#: 途中結果なしの記録と、確定した区間を照らさない理由 (``finals_check_unavailable``)
_FINALS_UNAVAILABLE = {
    "no_record": "途中結果なしで流した記録が無い",
    "unreadable": "途中結果なしの記録が読めない",
    "not_without_interim": "途中結果なしの記録ではない",
    "other_settings": "設定が違う (または設定の記録が無い)",
    "other_audio": "音声が違う (または音声の記録が無い)",
    "other_code": "測ったコードが違う (またはコードの記録が無い)",
    "other_env": "測った環境が違う (または環境の記録が無い)",
}


def _condition(record: dict[str, Any], key: str) -> Any:
    """測った条件の値。途中結果の有無を残す前の記録は、途中結果なし (#360 から、途中結果を受け取らずに流していた)。"""
    return bool(record.get("interim", False)) if key == "interim" else record.get(key)


def _durations(calls: Sequence[Sequence[float]]) -> list[float]:
    """ASR の記録 (始めの時刻, 終わりの時刻, 渡した音声の秒) の、1 回ごとの時間。"""
    return [end - start for start, end, _ in calls]


def _asr_load(durations: Sequence[float]) -> dict[str, Any]:
    """ASR の回数、時間の合計、1 回の時間の P50・P95・最長。"""
    return {"calls": len(durations), "total_sec": round(sum(durations), 3), "per_call_sec": _end_stats(durations)}


def _interim_load(
    final: Sequence[float], interim: Sequence[float], lags: Sequence[float], received: int
) -> dict[str, Any]:
    """途中結果の負荷: 途中結果の ASR、ASR の時間のうち途中結果の割合、受け取った途中結果の数と遅れ。"""
    total = sum(final) + sum(interim)
    return {
        "interim_asr": _asr_load(interim),
        "interim_asr_share": round(sum(interim) / total, 4) if total else None,
        "received": received,
        "lag_sec": _end_stats(lags),
    }


def _final_spans(record: dict[str, Any]) -> tuple[list[list[float]], list[list[float]]]:
    """確定した区間 (ASR と filter が終わった区間と、受け取った字幕) の (始め, 終わり)。"""
    return [row[1:3] for row in record["asr_done"]], [row[1:3] for row in record["shown"]]


def _finals_check(baseline: Path, record: dict[str, Any]) -> tuple[bool | None, str | None]:
    """同じ音声を途中結果なしで流した記録 (``replay/<audio_id>.json``) と、確定した区間の時刻が一致するかと、照らさない理由。

    途中結果は確定の区切りに影響しないはず (#528)。受け取った時刻は処理の速さで変わるので照らさない。同じ設定・同じ
    音声・同じコード・同じ環境の記録とだけ照らす。
    """
    if not baseline.exists():
        return None, "no_record"
    try:
        base = json.loads(baseline.read_text(encoding="utf-8"))
        spans = _final_spans(base)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None, "unreadable"
    if _condition(base, "interim"):
        return None, "not_without_interim"
    for key, reason in (
        ("settings_id", "other_settings"), ("audio_sha256", "other_audio"), ("code", "other_code"), ("timing_env", "other_env"),
    ):
        if base.get(key) is None or base.get(key) != record.get(key):
            return None, reason
    return spans == _final_spans(record), None


def _file_estimate(file_record: Path, replay_record: dict[str, Any]) -> tuple[list[float] | None, str | None]:
    """同じ音声をファイルで書き起こした記録からの推定 (区間を閉じてから、秒) と、出さないときの理由。

    同じ設定 (``settings_id``)・同じ音声 (SHA-256)・同じ環境 (``timing_env``) で成功した記録だけを使う。どれかの
    記録が無い古い記録も、同じ条件とみなさない (PR #525 F2)。
    """
    if not file_record.exists():
        return None, "no_file_record"
    try:
        base = _read_record(file_record)  # 採点と同じ検査
    except (OSError, ValueError):
        return None, "unreadable"
    if base["success"] is not True:
        return None, "failed"
    for key, reason in (("settings_id", "other_settings"), ("audio_sha256", "other_audio"), ("timing_env", "other_env")):
        if base.get(key) is None or base.get(key) != replay_record.get(key):
            return None, reason
    details = base.get("segment_details")
    if base.get("vad_segments") is None or details is None or not all("process_sec" in d for d in details):
        return None, "untimed"
    return _asr_waits(base)[1], None


def summarize_replay(run_dir: Path, videos: Sequence[LongformRecording], *, interim: bool = False) -> dict[str, Any]:
    """``<run_dir>/replay/`` (``interim`` なら ``replay-interim/``) の記録を集計し、``summary.json`` / ``summary.md`` を書く。

    ``run_dir`` は、同じ設定でファイルで書き起こした結果の出力先 (``<out_dir>/<label>``)。同じ条件のファイルでの記録が
    あれば、その記録からの推定を並べる (:func:`_file_estimate`)。途中結果ありの記録には、途中結果の負荷と、途中結果なしの
    記録と確定した区間を照らした結果を並べる (:func:`_finals_check`)。音声ごとに測った環境・コード・設定・途中結果の
    有無のどれかが違えば、``mixed`` に名前を出し、全体の値は出さない (音声ごとの値だけ。別の条件の値を混ぜて比べない、
    PR #525 F2)。
    """
    records_dir = replay_dir(run_dir, interim)
    per_video: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    totals: dict[str, list[float] | None] = {"asr": [], "shown": [], "estimate": []}
    loads: dict[str, list[float]] = {"final": [], "interim": [], "lag": []}
    received = 0
    finals_same: list[bool | None] = []
    seen: dict[str, set[str]] = {key: set() for key in _CONDITIONS}
    without_times: list[str] = []
    for video in videos:
        record = json.loads((records_dir / f"{video.audio_id}.json").read_text(encoding="utf-8"))
        # 音声が尽きたあとに出たものは、ふつうの値に入れない (数だけ出す)
        asr = [t - end for t, _, end, at_end in record["asr_done"] if not at_end]
        shown = [t - end for t, _, end, at_end in record["shown"] if not at_end]
        estimate, unavailable = _file_estimate(run_dir / f"{video.audio_id}.json", record)
        for key, values in (("asr", asr), ("shown", shown), ("estimate", estimate)):
            if values is None:
                totals[key] = None
            elif totals[key] is not None:
                totals[key].extend(values)
        if record["utterances"] is None:
            without_times.append(video.audio_id)
        else:
            rows.extend(record["utterances"])
        for key in _CONDITIONS:
            seen[key].add(json.dumps(_condition(record, key), sort_keys=True))
        final_durations = _durations(record["engine_calls"])
        loads["final"].extend(final_durations)
        interim_row = None
        if _condition(record, "interim"):
            interim_durations = _durations(record["interim_engine_calls"])
            lags = [t - end for t, _, end in record["interims"]]
            same, finals_unavailable = _finals_check(replay_dir(run_dir) / f"{video.audio_id}.json", record)
            interim_row = {
                **_interim_load(final_durations, interim_durations, lags, len(record["interims"])),
                "finals_same_as_without_interim": same,
                "finals_check_unavailable": finals_unavailable,
            }
            loads["interim"].extend(interim_durations)
            loads["lag"].extend(lags)
            received += len(record["interims"])
            finals_same.append(same)
        per_video[video.audio_id] = {
            "duration_sec": record["duration_sec"],
            "utterances": None if record["utterances"] is None else _utterance_summary(record["utterances"]),
            "asr_since_segment_end_sec": _end_stats(asr),
            "shown_since_segment_end_sec": _end_stats(shown),
            "estimate_since_segment_end_sec": None if estimate is None else _end_stats(estimate),
            "estimate_unavailable": unavailable,
            "max_lag_sec": record["max_lag_sec"],
            "engine_calls": len(record["engine_calls"]),
            "finals": len(record["asr_done"]),
            "shown_at_end": sum(1 for *_, at_end in record["shown"] if at_end),
            # 確定の区間の ASR の回数・時間
            "final_asr": _asr_load(final_durations),
            # 途中結果の負荷 (途中結果なしの記録では None)
            "interim": interim_row,
        }
    mixed = [key for key in _CONDITIONS if len(seen[key]) > 1]
    if mixed:
        total = dict.fromkeys((
            "utterances", "asr_since_segment_end_sec", "shown_since_segment_end_sec", "estimate_since_segment_end_sec",
            "final_asr", "interim",
        ))
    else:
        total = {
            "utterances": _utterance_summary(rows) if rows else None,
            "asr_since_segment_end_sec": _end_stats(totals["asr"] or []),
            "shown_since_segment_end_sec": _end_stats(totals["shown"] or []),
            "estimate_since_segment_end_sec": None if totals["estimate"] is None else _end_stats(totals["estimate"]),
            "final_asr": _asr_load(loads["final"]),
            "interim": None if not finals_same else {
                **_interim_load(loads["final"], loads["interim"], loads["lag"], received),
                # 全部の音声で一致すれば真、どれかが違えば偽、照らせない音声があれば None
                "finals_same_as_without_interim": (
                    False if False in finals_same else None if None in finals_same else True
                ),
            },
        }
    summary = {
        "videos": per_video,
        "total": total,
        "without_reference_times": without_times,
        **{key: None if key in mixed else json.loads(next(iter(seen[key]))) for key in _CONDITIONS},
        "mixed": mixed,
    }
    (records_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (records_dir / "summary.md").write_text(_markdown(run_dir.name, summary), encoding="utf-8")
    return summary


def _cell(stats: dict[str, float] | None) -> str:
    return "—" if stats is None else f"{stats['p50']} / {stats['p95']} / {stats['max']}"


def _share(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


#: 発話の照合の表の、音声と発話の種類のあとの列 (:func:`_utterance_rows` が同じ順に値を並べる)
_UTTERANCE_COLUMNS = ("対象", *OUTCOME_TITLES.values(), "P50", "P95", "最長", *(f"{t:g} 秒以内" for t in WITHIN_SEC))


def _utterance_rows(name: str, summary: dict[str, Any] | None) -> list[str]:
    if summary is None:
        return [f"| {name} | — |" + " — |" * len(_UTTERANCE_COLUMNS)]
    lines = []
    for group, title in (("clear", "重ならない"), ("overlapped", "重なる")):
        g = summary[group]
        latency = g["latency_sec"] or {}
        cells = [
            str(g["targets"]), *(str(g[outcome]) for outcome in OUTCOMES),
            *(str(latency.get(k, "—")) for k in ("p50", "p95", "max")),
            *(_share(g["within"][f"{t:g}"]) for t in WITHIN_SEC),
        ]
        lines.append(f"| {name} | {title} | " + " | ".join(cells) + " |")
    return lines


#: 診断の節の、途中結果の有無の説明 (``summary["interim"]``。音声ごとに違えば ``None``)
_INTERIM_NOTES = {
    False: "CLI の realtime と同じく途中結果を受け取らないので、途中結果の ASR は動かさない(#360)。ASR を呼んだ回数は"
    "確定の区間の分だけで、途中結果を出す使い方 (GUI など) の負荷は入らない。",
    True: "GUI と同じく途中結果を受け取って流した (`on_interim` を登録)。ASR を呼んだ回数は確定の区間の分で、途中結果の"
    " ASR は「途中結果」の節に分けて出す。",
    None: "途中結果を受け取ったかどうかが、音声ごとに違う。ASR を呼んだ回数は確定の区間の分。",
}
#: 途中結果の節の、音声のあとの列
_INTERIM_COLUMNS = (
    "確定の ASR (回)", "確定の ASR (合計秒)", "確定の ASR 1 回 (秒)", "途中結果の ASR (回)", "途中結果の ASR (合計秒)",
    "途中結果の ASR 1 回 (秒)", "途中結果の割合", "受け取った途中結果", "途中結果の遅れ (秒)", "確定の区間 (途中結果なしと)",
)


def _finals_cell(same: bool | None, unavailable: str | None) -> str:
    if same is None:
        return _FINALS_UNAVAILABLE[unavailable] if unavailable else "—"
    return "一致" if same else "**違う**"


def _interim_row(name: str, final: dict[str, Any], interim: dict[str, Any], finals: str) -> str:
    cells = [
        str(final["calls"]), f"{final['total_sec']:.1f}", _cell(final["per_call_sec"]),
        str(interim["interim_asr"]["calls"]), f"{interim['interim_asr']['total_sec']:.1f}",
        _cell(interim["interim_asr"]["per_call_sec"]), _share(interim["interim_asr_share"]), str(interim["received"]),
        _cell(interim["lag_sec"]), finals,
    ]
    return f"| {name} | " + " | ".join(cells) + " |"


def _interim_section(summary: dict[str, Any]) -> list[str]:
    """途中結果ありの記録の、途中結果の負荷の節 (途中結果ありの記録が無ければ出さない)。"""
    videos = {audio_id: row for audio_id, row in summary["videos"].items() if row["interim"] is not None}
    if not videos:
        return []
    lines = [
        "## 途中結果 (GUI など `on_interim` を登録する使い方)",
        "",
        "| 音声 | " + " | ".join(_INTERIM_COLUMNS) + " |",
        "|---|" + "---:|" * len(_INTERIM_COLUMNS),
    ]
    for audio_id, row in videos.items():
        interim = row["interim"]
        lines.append(_interim_row(
            audio_id, row["final_asr"], interim,
            _finals_cell(interim["finals_same_as_without_interim"], interim["finals_check_unavailable"]),
        ))
    total = summary["total"]
    if not summary["mixed"] and total["interim"] is not None:
        lines.append(_interim_row(
            "**全体**", total["final_asr"], total["interim"], _finals_cell(total["interim"]["finals_same_as_without_interim"], None),
        ))
    lines += [
        "",
        "1 回の時間と遅れは P50 / P95 / 最長。途中結果の割合は、ASR の時間 (確定と途中結果の合計) のうち途中結果の分。"
        "受け取った途中結果は、ASR の文が空のもの・filter で落としたもの・EnergyGate で ASR を飛ばしたものを含まない。"
        "途中結果の遅れは、途中結果の区間の終わり (VAD が途中結果の区間を渡した時刻) から受け取るまでで、前の処理を待つ"
        "時間と ASR の時間が入る。確定の区間は、同じ設定・同じ音声・同じコード・同じ環境で途中結果なしで流した記録"
        " (`replay/`) と、ASR と filter が終わった区間・受け取った字幕の区間の時刻を照らした結果 (途中結果は確定の区切りに"
        "影響しないはず。受け取った時刻は処理の速さで変わるので照らさない)。",
        "",
    ]
    return lines


def _markdown(label: str, summary: dict[str, Any]) -> str:
    total = summary["total"]
    mixed = summary["mixed"]
    lines = [f"# 実時間で流した結果: `{label}`{' (途中結果あり)' if summary['interim'] else ''}", ""]
    if mixed:
        lines += [
            f"**音声ごとに測った条件が違う ({', '.join(mixed)})。全体の値は出さない。同じ環境・同じコード・同じ設定・"
            "同じ途中結果の有無で測り直して比べる。**",
            "",
        ]
    lines += [
        "## 参照発話区間の終わり → 確定字幕の出力 (秒)",
        "",
        "| 音声 | 発話 | " + " | ".join(_UTTERANCE_COLUMNS) + " |",
        "|---|---|" + "---:|" * len(_UTTERANCE_COLUMNS),
    ]
    for audio_id, row in summary["videos"].items():
        lines += _utterance_rows(audio_id, row["utterances"])
    if not mixed:
        lines += _utterance_rows("**全体**", total["utterances"])
    lines.append("")
    utterance_rows = [row["utterances"] for row in summary["videos"].values() if row["utterances"] is not None]
    if utterance_rows:
        excluded = {reason: sum(u["excluded"][reason] for u in utterance_rows) for reason in EXCLUDED}
        lines += [
            f"対象から外した発話: 最後が聞き取れない印 {excluded['ends_unscored']}、最後の語が {MIN_TAIL_WORDS} 語に満たない "
            f"{excluded['too_short']}、最後の語の並びが同じ発話の中に 2 回以上あるか、前後 {AMBIGUITY_SEC:g} 秒のほかの"
            f"発話にある {excluded['ambiguous_reference']}。",
            "",
        ]
    if summary["without_reference_times"]:
        lines += [f"正解に発話ごとの時刻が無いので照合しない音声: {', '.join(summary['without_reference_times'])}。", ""]
    lines += [
        f"正解の発話ごとに、最後の語 (正規化して最大 {TAIL_WORDS} 語) の並びを、区間が発話の終わりの "
        f"{MATCH_BEFORE_SEC:g} 秒前から {MATCH_AFTER_SEC:g} 秒後にかかる確定字幕から探し、ちょうど 1 回だけ見つかった"
        "ときに、その字幕を受け取った時刻から発話の終わりの時刻を引いた。P50・P95・最長は照合できた発話だけの値で、"
        "「秒以内」は対象 (照合できなかった発話を含む) に対する割合。「重なる」は、終わりの前後 "
        f"{OVERLAP_SEC:g} 秒にほかの発話がかかる発話。照合できたとしないもの: 「終わりより前」は発話の終わりより前に"
        f"受け取った字幕でだけ見つかった発話、「終わりに出た」は音声 ({TAIL_SILENCE_SEC:g} 秒の無音を足したもの) が"
        "尽きてから強制的に出た字幕でだけ見つかった発話、「曖昧な字幕」は並びが 2 回以上見つかった発話。発話の終わりは"
        "人が付けた区切りで、すべてが話し声の止まった時刻ではない。マイクの取り込みと画面に出すまでの遅れは入らない。",
        "",
        "## 診断: VAD の区間の終わりから (秒、P50 / P95 / 最長)",
        "",
        "| 音声 | 長さ (秒) | ASR の結果 (実時間) | 字幕を受け取る (実時間) | 区間を閉じてから (ファイルでの推定) | "
        "最大の遅れ (秒) | ASR を呼んだ回数 | 確定した区間 | 終わりに出た字幕 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for audio_id, row in summary["videos"].items():
        lines.append(
            f"| {audio_id} | {row['duration_sec']:.0f} | {_cell(row['asr_since_segment_end_sec'])} | "
            f"{_cell(row['shown_since_segment_end_sec'])} | {_cell(row['estimate_since_segment_end_sec'])} | "
            f"{row['max_lag_sec']} | {row['engine_calls']} | {row['finals']} | {row['shown_at_end']} |"
        )
    if not mixed:
        lines.append(
            f"| **全体** | | {_cell(total['asr_since_segment_end_sec'])} | {_cell(total['shown_since_segment_end_sec'])} | "
            f"{_cell(total['estimate_since_segment_end_sec'])} | | | | |"
        )
    lines.append("")
    no_estimate = [
        f"{audio_id} ({_ESTIMATE_UNAVAILABLE[row['estimate_unavailable']]})"
        for audio_id, row in summary["videos"].items()
        if row["estimate_unavailable"]
    ]
    if no_estimate:
        lines += [f"ファイルでの推定を出さない音声: {'、'.join(no_estimate)}。", ""]
    lines += [
        "実時間の値は、VAD の区間の終わり (VAD が区間を閉じた時刻。区間は後ろの余白を含む) から、区間の ASR と filter が"
        "終わった時刻・字幕を受け取った時刻まで。推定は、同じ設定・同じ音声・同じ環境でファイルで書き起こした記録の"
        "区間ごとの処理の時間から出した値。発話の終わりから VAD が区間を閉じるまでの無音の待ち (`min_silence_ms`) は、"
        "起点より前なので実時間の値にも推定にも入らない (参照発話区間の終わりから測る上の値には入る)。無音の待ちを"
        "変える設定は、この節ではなく上の値で比べる。最大の遅れは、処理が音声に追いつかず、録り終えた"
        "音声を渡すのが遅れた最大の秒数。" + _INTERIM_NOTES[summary["interim"]],
        "",
    ]
    lines += _interim_section(summary)
    env, code = summary["timing_env"], summary["code"]
    if env is not None and code is not None and summary["settings_id"] is not None:
        device = env.get("device", "unknown")
        lines.append(
            f"測った環境: {env.get('platform', '?')}、装置 {device}"
            + (f" ({env['gpu']})" if device == "cuda" and env.get("gpu") else "")
            + f"。コード: {code['commit'] or '不明'}{' (commit していない変更あり)' if code['dirty'] else ''}"
            + f"。設定: `{summary['settings_id']}`"
        )
        lines.append("")
    return "\n".join(lines)
