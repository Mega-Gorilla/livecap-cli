"""実時間で流して字幕が確定するまでの待ちを測る (benchmarks/longform/replay.py、#488 段階 3)。

モデルは読み込まず、時計も差し替える (待たずに、時刻を進めるだけ)。CLI の realtime と同じ部品
(StreamTranscriber、EnergyGate、confidence filter、短い結果の結合) を通ることと、時刻の記録と集計を確かめる。
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")

from benchmarks.common.yodas2 import Yodas2Video  # noqa: E402
from benchmarks.longform.datasets import DATASETS  # noqa: E402
from benchmarks.longform.replay import (  # noqa: E402
    ClockedFileSource,
    _check_supported,
    replay_videos,
    summarize_replay,
)
from benchmarks.longform.runner import EngineSpec  # noqa: E402
from livecap_cli import cli  # noqa: E402
from livecap_cli.engines.base_engine import TranscriptionResult  # noqa: E402

RATE = 16000
YODAS2 = DATASETS["yodas2-ja"]


class FakeClock:
    """``sleep`` で進むだけの時計。"""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, sec: float) -> None:
        self.now += sec


def test_clocked_source_hands_chunks_on_the_audio_clock() -> None:
    """チャンクは録り終えた時刻に渡す。処理が遅れたら待たずに渡し、遅れの最大を残す。最後は無音で埋める。"""
    clock = FakeClock()
    audio = np.ones(int(RATE * 0.25), dtype=np.float32)
    source = ClockedFileSource(audio, RATE, 100, clock=clock, sleep=clock.sleep)
    source.start()

    first = source.read()
    assert len(first) == 1600 and source.elapsed() == pytest.approx(0.1)  # 1 つ目を録り終えるまで待った
    clock.now += 0.35  # 処理に 0.35 秒かかった
    second, third = source.read(), source.read()
    assert source.elapsed() == pytest.approx(0.45)  # 溜まった分は待たずに渡す
    assert source.max_lag_sec == pytest.approx(0.25)  # 2 つ目は 0.2 秒に録り終えていた
    assert len(second) == len(third) == 1600
    assert third[:800].min() == 1.0 and not third[800:].any()
    assert source.read() is None and not source.is_active


class SlowEngine:
    """呼ばれるたびに、時計を ``process_sec`` 進める。"""

    def __init__(self, clock: FakeClock, process_sec: float) -> None:
        self.clock = clock
        self.process_sec = process_sec
        self.calls = 0
        self.cleaned = False

    def transcribe(self, audio, sample_rate):
        self.calls += 1
        self.clock.sleep(self.process_sec)
        return TranscriptionResult(text=f"this is segment {self.calls}", confidence=1.0)

    def get_engine_name(self) -> str:
        return "slow"

    def get_required_sample_rate(self) -> int:
        return RATE

    def cleanup(self) -> None:
        self.cleaned = True


class LoudBackend:
    """音の大きいフレームを発話とする VAD の backend。"""

    name = "fake"
    frame_size = 512

    def process(self, frame):
        return 1.0 if np.abs(frame).max() > 0.1 else 0.0

    def reset(self):
        pass


def _speech_and_silence(path: Path) -> None:
    """1 秒話して 1 秒黙る、を 2 回 (4 秒)。"""
    t = np.arange(RATE) / RATE
    tone = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    silence = np.zeros(RATE, dtype=np.float32)
    sf.write(path, np.concatenate([tone, silence, tone, silence]), RATE, subtype="PCM_16")


def _record(spans: list[list], process_secs: list[float]) -> dict:
    """ファイルで書き起こした記録 (区間ごとの処理の時間つき)。"""
    confidence = {"no_speech_prob": None, "avg_logprob": -0.1, "compression_ratio": None, "token_confidence_mean": None, "raw": {}}
    details = [
        {"energy_dbfs": -20.0, "text": "はい", "confidence": confidence, "process_sec": sec} for sec in process_secs
    ]
    return {
        "success": True, "error": None, "elapsed_sec": 1.0, "duration_sec": 4.0, "drop_counts": {},
        "segments": [[s, e, "はい"] for s, e, _ in spans], "vad_segments": spans, "segment_details": details,
    }


def test_replay_records_when_each_caption_is_settled(tmp_path: Path, monkeypatch) -> None:
    """CLI の realtime と同じ部品に実時間で流し、区間ごとに ASR が終わった時刻と、結果を受け取った時刻を残す。"""
    from livecap_cli.vad import VADConfig, VADProcessor

    clock = FakeClock()
    engine = SlowEngine(clock, process_sec=0.5)
    monkeypatch.setattr("livecap_cli.runtime.configure_pytorch_runtime", lambda: None)
    monkeypatch.setattr(cli, "_load_engine", lambda args: engine)
    built = []

    def vad_processor(language, backend, engine=None):
        processor = VADProcessor(config=VADConfig(threshold=0.5, min_silence_ms=300, speech_pad_ms=64), backend=LoudBackend())
        built.append(processor)
        return processor

    monkeypatch.setattr(cli, "_get_vad_processor", vad_processor)
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    _speech_and_silence(audio_dir / "REPLAYREPLA.wav")
    video = Yodas2Video("REPLAYREPLA", "test", "1", 4.0, "other", (), -20.0, "ja000", "00000001", ())
    spec = EngineSpec.parse("qwen3asr", min_silence_ms=600)

    dest = replay_videos(
        spec, [video], dataset=YODAS2, audio_dir=audio_dir, out_dir=tmp_path / "out", device="cpu",
        clock=clock, sleep=clock.sleep,
    )

    assert dest == tmp_path / "out" / "qwen3asr-sil600ms" / "replay"
    record = json.loads((dest / "REPLAYREPLA.json").read_text(encoding="utf-8"))
    # 無音の長さを変えた VAD で流した (ほかの値は preset のまま)
    assert record["vad_config"]["min_silence_ms"] == 600 and record["vad_config"]["speech_pad_ms"] == 64
    assert built[0].config.min_silence_ms == 300  # CLI の部品が作った VAD そのものは変えない
    assert len(record["asr_done"]) == len(record["shown"]) == 2 and engine.calls == 2
    assert len(record["engine_calls"]) == 2 and engine.cleaned
    for (done, start, end), shown in zip(record["asr_done"], record["shown"]):
        # 区間を閉じた時刻 (区間の終わり) から、チャンクの境目までと ASR の 0.5 秒のあとに確定する
        assert 0.5 <= done - end <= 0.7 and start < end
        assert shown[1:] == [start, end] and shown[0] == pytest.approx(done)  # 長い文なので、まとめずにすぐ出る
    assert record["max_lag_sec"] == pytest.approx(0.5, abs=0.11)  # ASR の間に録り終えた分は、遅れて渡す
    assert "text" not in json.dumps(record)  # 文は残さない

    # 集計: ファイルでの記録が無ければ推定は「—」、あれば並べる
    summary = summarize_replay(tmp_path / "out" / spec.label, [video])
    assert summary["videos"]["REPLAYREPLA"]["estimate"] is None and summary["total"]["estimate"] is None
    assert summary["total"]["asr_done"]["max"] >= summary["total"]["asr_done"]["p95"] >= 0.5
    assert "| REPLAYREPLA | 4 | — |" in (dest / "summary.md").read_text(encoding="utf-8")

    (tmp_path / "out" / spec.label / "REPLAYREPLA.json").write_text(
        json.dumps(_record([[0.0, 1.0, "asr"]], [0.5])), encoding="utf-8"
    )
    summary = summarize_replay(tmp_path / "out" / spec.label, [video])
    # 待ちは [0.5, 1.5] に一様
    assert summary["total"]["estimate"] == {"p50": 1.0, "p95": 1.45, "max": 1.5}
    assert "| 1.0 / 1.45 / 1.5 |" in (dest / "summary.md").read_text(encoding="utf-8")


def test_replay_refuses_parts_the_cli_realtime_does_not_build_by_default() -> None:
    """ここが組まない部品 (既定で切れている noise gate・transient filter) や VAD を切った設定は止める。"""
    _check_supported(SimpleNamespace(noise_gate=False, transient_filter="off", vad="auto"))
    for bad in ({"noise_gate": True}, {"transient_filter": "on"}, {"vad": "off"}):
        args = {"noise_gate": False, "transient_filter": "off", "vad": "auto", **bad}
        with pytest.raises(ValueError):
            _check_supported(SimpleNamespace(**args))
