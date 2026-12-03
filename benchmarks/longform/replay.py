"""音声を実時間で流して、リアルタイムで字幕が確定するまでの待ちを測る (#488 段階 3)。

**CLI の ``livecap-cli transcribe --realtime --mic <id>`` と同じ部品で流す。** マイクの代わりに、音声ファイルを
時計に合わせて 100 ms ずつ渡す (:class:`ClockedFileSource`)。処理が音声より遅れたときは、マイクの待ち行列と
同じく、溜まった分をすぐ渡す。部品 (``StreamTranscriber``、preset の VAD、EnergyGate、confidence filter、短い結果の
結合) と引数の既定値は CLI と同じ (:func:`.runner.build_transcribe_args`)。途中結果 (2 秒を超えた区間を書き起こし
直す) も CLI と同じく作る (CLI の realtime は表示しないが、GPU の時間は使う)。

測るもの。区間 [始め, 終わり] の各時点 t の待ちは「時刻 − t」なので、[時刻 − 終わり, 時刻 − 始め] に一様に
広がる。話した時間で重み付けして、P50・P95・最長を出す (:func:`.report._wait_quantile`)。

- **ASR の確定**: 区間の ASR と filter が終わり、短い結果の結合に渡した時刻。ファイルで書き起こした記録からの
  推定 (:func:`.report._asr_waits`) と同じものを、実時間で測る
- **表示**: 結果を受け取った時刻。短い結果 (1 語など) は、次の結果か 5 秒分の音声を待って、後ろとまとめて出る。
  まとめた結果は、間の無音も重みに入る

出力: ``<out_dir>/<label>/replay/<audio_id>.json`` (時刻の記録) と ``summary.json`` / ``summary.md``。同じ音声を
同じ設定でファイルで書き起こした記録 (``<out_dir>/<label>/<audio_id>.json``) に区間ごとの処理の時間があれば、
推定と並べる。文は残さない (時刻と長さだけ)。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np

from benchmarks.common.audio_files import prepared_wav_problem
from livecap_cli.audio_sources.base import AudioSource
from livecap_cli.transcription.result_coalescer import ResultCoalescer

from .recording import LongformRecording
from .report import _asr_waits, _wait_quantile
from .runner import EngineSpec, _json_value, _read_record, _versions, build_transcribe_args

if TYPE_CHECKING:
    from .datasets import LongformDataset

__all__ = ["ClockedFileSource", "replay_videos", "summarize_replay"]

logger = logging.getLogger(__name__)

Waits = list[tuple[float, float]]


class ClockedFileSource(AudioSource):
    """音声を時計に合わせて渡す (マイクの代わり)。

    n 個目 (0 から) のチャンクは、流し始めてから (n + 1) × ``chunk_ms`` 後に渡せるようになる (マイクがその分を
    録り終えた時刻)。それより早く読まれたら待ち、遅れて読まれたら (処理が追いつかず、マイクなら待ち行列に溜まって
    いる分) すぐ渡す。だから、流し始めてからの時間 (:meth:`elapsed`) は、音声の上の時刻と同じものさしになる。
    最後の短いチャンクは、マイクと同じ長さになるよう無音で埋める。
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

    def __init__(self, clock: Callable[[], float]) -> None:
        super().__init__()
        self._clock = clock
        self.pushed: list[tuple[float, float, float]] = []

    def push(self, result, now):
        self.pushed.append((self._clock(), float(result.start_time), float(result.end_time)))
        return super().push(result, now)


class _TimedEngine:
    """engine の ``transcribe`` の始めと終わりの時刻と、渡された音声の長さを残す (確定と途中結果の両方)。"""

    def __init__(self, engine, clock: Callable[[], float]) -> None:
        self._engine = engine
        self._clock = clock
        self.calls: list[tuple[float, float, float]] = []

    def transcribe(self, audio, sample_rate):
        started = self._clock()
        try:
            return self._engine.transcribe(audio, sample_rate)
        finally:
            self.calls.append((started, self._clock(), len(audio) / sample_rate))

    def __getattr__(self, name: str):
        return getattr(self._engine, name)


def _rounded(rows: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[round(v, 4) for v in row] for row in rows]


def _waits(rows: Sequence[Sequence[float]]) -> Waits:
    """(時刻, 始め, 終わり) の並びから、各区間の待ちの範囲 [時刻 − 終わり, 時刻 − 始め]。"""
    return [(t - end, t - start) for t, start, end, *_ in rows if end > start]


def _stats(waits: Waits) -> dict[str, float] | None:
    if not waits:
        return None
    return {
        "p50": round(_wait_quantile(waits, 0.50), 2),
        "p95": round(_wait_quantile(waits, 0.95), 2),
        "max": round(max(hi for _, hi in waits), 2),
    }


def _check_supported(args) -> None:
    """CLI の realtime で、ここが組まない部品 (既定で切れているもの) が入っていないこと。"""
    if args.noise_gate or args.transient_filter != "off":
        raise ValueError("replay builds the CLI realtime defaults only (no --noise-gate, --transient-filter off)")
    if args.vad == "off":
        raise ValueError("the CLI realtime requires a VAD")


def replay_videos(
    spec: EngineSpec,
    videos: Sequence[LongformRecording],
    *,
    dataset: LongformDataset,
    audio_dir: Path,
    out_dir: Path,
    device: str = "auto",
    chunk_ms: int = 100,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """音声を 1 本ずつ実時間で流し、``<out_dir>/<label>/replay/<audio_id>.json`` に時刻を残す。保存先を返す。

    ``clock`` / ``sleep`` はテストで時計を差し替えるためのもの。

    Raises:
        FileNotFoundError: 音声が無い (``dataset.prepare_command`` で取る)
        ValueError: 音声が書き起こしに渡す形でないか長さが一覧と合わない。または、CLI の realtime の既定に無い部品を使う設定
    """
    import soundfile as sf

    from livecap_cli import StreamTranscriber, cli
    from livecap_cli.runtime import configure_pytorch_runtime
    from livecap_cli.vad import VADProcessor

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
    vad_changes = {
        key: value
        for key, value in (("max_speech_ms", spec.max_speech_ms), ("min_silence_ms", spec.min_silence_ms))
        if value is not None
    }
    dest = out_dir / spec.label / "replay"
    dest.mkdir(parents=True, exist_ok=True)
    engine = cli._load_engine(args)
    try:
        for n, video in enumerate(videos, 1):
            audio, rate = sf.read(paths[video.audio_id], dtype="float32")
            # CLI の realtime と同じ preset の VAD を、動画ごとに作る (前の動画の状態を持ち越さない)
            vad = cli._get_vad_processor(args.language, args.vad, engine=args.engine)
            if vad_changes:
                vad = VADProcessor(config=replace(vad.config, **vad_changes), backend=vad._backend)
            source = ClockedFileSource(audio, rate, chunk_ms, clock=clock, sleep=sleep)
            coalescer = _RecordingCoalescer(source.elapsed)
            timed = _TimedEngine(engine, source.elapsed)
            shown: list[tuple[float, float, float]] = []
            logger.info("[%d/%d] %s: replaying %.0f s in real time", n, len(videos), video.audio_id, len(audio) / rate)
            with StreamTranscriber(
                engine=timed,
                vad_processor=vad,
                result_coalescer=coalescer,
                engine_min_rms_dbfs=args.engine_min_rms,
                engine_energy_metric=args.engine_energy_metric,
                engine_energy_frame_ms=args.engine_energy_frame_ms,
                filter_config=cli._create_filter_config(args),
            ) as transcriber:
                for result in transcriber.transcribe_sync(source):
                    shown.append((source.elapsed(), float(result.start_time), float(result.end_time)))
            record = {
                "label": spec.label,
                "dataset": dataset.name,
                "audio_id": video.audio_id,
                "duration_sec": round(len(audio) / rate, 3),
                "chunk_ms": chunk_ms,
                "args": {k: _json_value(getattr(args, k)) for k in ("engine", "model_size", "language", "device", "vad")},
                "vad_config": {k: getattr(vad.config, k) for k in vad.config.__slots__},
                "vad_backend": vad._backend.name,
                "elapsed_sec": round(source.elapsed(), 3),
                "max_lag_sec": round(source.max_lag_sec, 3),
                # (時刻, 区間の始め, 区間の終わり)。時刻は流し始めてからの秒 (= 音声の上の時刻)
                "asr_done": _rounded(coalescer.pushed),
                "shown": _rounded(shown),
                # (始めの時刻, 終わりの時刻, 渡した音声の秒)。確定と途中結果の両方
                "engine_calls": _rounded(timed.calls),
                "versions": _versions(),
            }
            (dest / f"{video.audio_id}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8"
            )
    finally:
        engine.cleanup()
    return dest


def summarize_replay(run_dir: Path, videos: Sequence[LongformRecording]) -> dict[str, Any]:
    """``<run_dir>/replay/`` の記録を集計し、``summary.json`` / ``summary.md`` を書く。

    ``run_dir`` は、同じ設定でファイルで書き起こした結果の出力先 (``<out_dir>/<label>``)。そこに同じ音声の記録が
    あり、全部の区間に処理の時間 (``process_sec``) があれば、その記録からの推定を並べる。
    """
    replay_dir = run_dir / "replay"
    rows: dict[str, dict[str, Any]] = {}
    totals: dict[str, Waits | None] = {"estimate": [], "asr_done": [], "shown": []}
    for video in videos:
        record = json.loads((replay_dir / f"{video.audio_id}.json").read_text(encoding="utf-8"))
        asr_done, shown = _waits(record["asr_done"]), _waits(record["shown"])
        estimate: Waits | None = None
        file_record = run_dir / f"{video.audio_id}.json"
        if file_record.exists():
            base = _read_record(file_record)  # 採点と同じ検査
            details = base.get("segment_details")
            if base.get("vad_segments") is not None and details is not None and all("process_sec" in d for d in details):
                estimate = _asr_waits(base)[0]
        for key, waits in (("estimate", estimate), ("asr_done", asr_done), ("shown", shown)):
            if waits is None:
                totals[key] = None
            elif totals[key] is not None:
                totals[key].extend(waits)
        rows[video.audio_id] = {
            "duration_sec": record["duration_sec"],
            "estimate": None if estimate is None else _stats(estimate),
            "asr_done": _stats(asr_done),
            "shown": _stats(shown),
            "max_lag_sec": record["max_lag_sec"],
            "engine_calls": len(record["engine_calls"]),
            "finals": len(record["asr_done"]),
        }
    summary = {
        "videos": rows,
        "total": {key: None if waits is None else _stats(waits) for key, waits in totals.items()},
    }
    (replay_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (replay_dir / "summary.md").write_text(_markdown(run_dir.name, summary), encoding="utf-8")
    return summary


def _cell(stats: dict[str, float] | None) -> str:
    return "—" if stats is None else f"{stats['p50']} / {stats['p95']} / {stats['max']}"


def _markdown(label: str, summary: dict[str, Any]) -> str:
    lines = [
        f"# 実時間で流した、字幕が確定するまでの待ち: `{label}` (秒、P50 / P95 / 最長)",
        "",
        "| 音声 | 長さ (秒) | 推定 (ファイル) | ASR の確定 (実時間) | 表示 (実時間) | 最大の遅れ (秒) | ASR を呼んだ回数 | 確定した区間 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for audio_id, row in summary["videos"].items():
        lines.append(
            f"| {audio_id} | {row['duration_sec']:.0f} | {_cell(row['estimate'])} | {_cell(row['asr_done'])} | "
            f"{_cell(row['shown'])} | {row['max_lag_sec']} | {row['engine_calls']} | {row['finals']} |"
        )
    total = summary["total"]
    lines += [
        f"| **全体** | | {_cell(total['estimate'])} | {_cell(total['asr_done'])} | {_cell(total['shown'])} | | | |",
        "",
        "推定は、同じ設定でファイルで書き起こした記録の区間ごとの処理の時間から出した値 (途中結果の分は入らない)。"
        "ASR の確定は、実時間で流して区間の ASR と filter が終わった時刻。表示は、短い結果をまとめたあとに結果を"
        "受け取った時刻。最大の遅れは、処理が音声に追いつかず、録り終えた音声を渡すのが遅れた最大の秒数。"
        "ASR を呼んだ回数は、確定と途中結果の両方。",
        "",
    ]
    return "\n".join(lines)
