"""実時間で流して、参照発話区間の終わりから確定字幕が出るまでを測る (benchmarks/longform/replay.py、#488 段階 3)。

モデルは読み込まず、時計も差し替える (待たずに、時刻を進めるだけ)。CLI の realtime と同じ部品
(StreamTranscriber、EnergyGate、confidence filter、短い結果の結合) を通ることと、発話と字幕の照合、時刻の記録と
集計を確かめる。
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")

from benchmarks.common.dipco import DipcoSession, DipcoUtterance  # noqa: E402
from benchmarks.common.yodas2 import Yodas2Video  # noqa: E402
from benchmarks.longform import replay  # noqa: E402
from benchmarks.longform.datasets import DATASETS  # noqa: E402
from benchmarks.longform.replay import (  # noqa: E402
    Caption,
    ClockedFileSource,
    _check_supported,
    _utterance_summary,
    match_utterances,
    reference_utterances,
    replay_videos,
    summarize_replay,
)
from benchmarks.longform.runner import EngineSpec  # noqa: E402
from livecap_cli import cli  # noqa: E402
from livecap_cli.engines.base_engine import TranscriptionResult  # noqa: E402

RATE = 16000
YODAS2 = DATASETS["yodas2-ja"]
DIPCO = DATASETS["dipco"]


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


def _session(utterances: list[tuple[float, float, str, str]], duration_sec: float = 100.0) -> DipcoSession:
    """(始め, 終わり, 話者, 文) の発話を持つ DiPCo の 1 回分。"""
    return DipcoSession(
        "S99", "dev", "dev", ("P01", "P02"), duration_sec,
        tuple(DipcoUtterance(start, end, speaker, words) for start, end, speaker, words in utterances),
    )


def test_reference_utterances_exclude_what_cannot_be_matched_by_the_last_words() -> None:
    """正解だけで、対象から外す発話と、重なる発話が決まる (設定によらない)。"""
    session = _session([
        (0.0, 2.0, "P01", "we went to the market [laugh]"),
        (1.5, 2.8, "P02", "oh yeah right"),  # 1 つ目の終わりにかかる
        (10.0, 11.0, "P01", "yes"),
        (20.0, 22.0, "P02", "i think [unintelligible]"),
        (30.0, 32.0, "P01", "see you later"),
        (35.0, 37.0, "P02", "okay see you later"),  # 前後 10 秒に同じ並び
        (50.0, 53.0, "P01", "the budget is final"),
    ])

    refs = reference_utterances(session, "en")

    # 話し声でない印は消し、最後の 3 語を照合に使う
    assert refs[0].tail == ("to", "the", "market") and refs[0].excluded is None
    assert refs[0].overlapped and refs[1].overlapped and not refs[6].overlapped
    assert [r.excluded for r in refs[2:6]] == ["too_short", "ends_unscored", "ambiguous_reference", "ambiguous_reference"]
    assert refs[6].tail == ("budget", "is", "final") and refs[6].excluded is None
    # 正解に発話ごとの時刻が無いデータ (Earnings-22・YODAS2) では照合しない
    assert reference_utterances(Yodas2Video("A", "test", "1", 1.0, "other", (), -20.0, "ja000", "0", ()), "ja") is None


def test_captions_are_matched_by_the_last_words_not_by_the_time_alone() -> None:
    """字幕の区間が発話の終わりにかかっても、その発話の最後の語が無ければ照合しない (PR レビュー: 重なる発話)。

    短い字幕が後ろとまとめられたときは、まとめた字幕が出た時刻、音声が尽きてから強制的に出た字幕や、並びを 2 回
    含む字幕でしか見つからない発話は、照合できたとしない。
    """
    session = _session([
        (0.0, 2.0, "P01", "we went to the market"),
        (1.5, 2.8, "P02", "oh yeah right"),
        (50.0, 53.0, "P01", "the budget is final"),
        (70.0, 72.0, "P02", "thank you all"),
        (90.0, 92.0, "P01", "put it on the table"),
    ])
    refs = reference_utterances(session, "en")

    def caption(shown_at: float, start: float, end: float, text: str, at_end: bool = False) -> Caption:
        return Caption(shown_at, start, end, tuple(text.split()), at_end)

    captions = [
        # A と B が重なった区間。字幕は A の言葉だけ (区間は B の終わりにもかかる)
        caption(3.8, 0.0, 3.2, "we went to the market"),
        # 1 語の字幕 "yes" が保留され、次の字幕とまとめて出た
        caption(59.5, 48.0, 53.2, "yes the budget is final"),
        caption(82.0, 69.8, 72.1, "thank you all", at_end=True),
        caption(93.0, 88.0, 92.1, "on the table put it on the table"),
    ]
    rows = match_utterances(refs, captions)

    assert [r["status"] for r in rows] == ["matched", "missed", "matched", "matched_at_end", "ambiguous_caption"]
    assert rows[0]["latency_sec"] == pytest.approx(1.8) and rows[2]["latency_sec"] == pytest.approx(6.5)
    assert rows[1]["latency_sec"] is None and rows[3]["latency_sec"] is None

    summary = _utterance_summary(rows)
    # 照合できたものだけで遅れを出し、割合は対象 (照合できなかったものを含む) に対して出す
    assert summary["clear"]["targets"] == 3 and summary["clear"]["matched"] == 1
    assert summary["clear"]["latency_sec"] == {"p50": 6.5, "p95": 6.5, "max": 6.5}
    assert summary["clear"]["within"] == {"1": 0.0, "2": 0.0, "3": 0.0, "5": 0.0}
    assert summary["overlapped"]["targets"] == 2 and summary["overlapped"]["missed"] == 1
    assert summary["overlapped"]["within"]["2"] == 0.5


class ScriptedEngine:
    """呼ばれるたびに時計を ``process_sec`` 進め、決めた文を順に返す。"""

    device = "cpu"  # 選んだ装置を device に持つ engine (ReazonSpeech・WhisperS2T と同じ)

    def __init__(self, clock: FakeClock, process_sec: float, texts: list[str]) -> None:
        self.clock = clock
        self.process_sec = process_sec
        self.texts = texts
        self.calls = 0
        self.cleaned = False

    def transcribe(self, audio, sample_rate):
        self.clock.sleep(self.process_sec)
        text = self.texts[self.calls % len(self.texts)]
        self.calls += 1
        return TranscriptionResult(text=text, confidence=1.0)

    def get_engine_name(self) -> str:
        return "scripted"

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


def _tone_and_silence(path: Path, pattern: list[tuple[str, float]]) -> float:
    """("tone" か "silence", 秒) の並びの音声を書き、長さを返す。"""
    parts = []
    for kind, sec in pattern:
        n = int(RATE * sec)
        t = np.arange(n) / RATE
        parts.append((0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32) if kind == "tone" else np.zeros(n, np.float32))
    audio = np.concatenate(parts)
    sf.write(path, audio, RATE, subtype="PCM_16")
    return len(audio) / RATE


@pytest.fixture
def realtime_parts(monkeypatch):
    """CLI の realtime の部品のうち、engine と VAD の backend だけを差し替える。"""
    from livecap_cli.vad import VADConfig, VADProcessor

    clock = FakeClock()
    engine = ScriptedEngine(clock, 0.5, ["yes", "the budget is final", "thank you all"])
    monkeypatch.setattr("livecap_cli.runtime.configure_pytorch_runtime", lambda: None)
    monkeypatch.setattr(cli, "_load_engine", lambda args: engine)
    built = []

    def vad_processor(language, backend, engine=None):
        config = VADConfig(threshold=0.5, min_silence_ms=300, speech_pad_ms=64)
        processor = VADProcessor(config=config, backend=LoudBackend())
        built.append(processor)
        return processor

    monkeypatch.setattr(cli, "_get_vad_processor", vad_processor)
    return SimpleNamespace(clock=clock, engine=engine, built=built)


def test_replay_measures_from_the_end_of_each_reference_utterance(tmp_path: Path, realtime_parts, monkeypatch) -> None:
    """CLI の realtime と同じ部品に実時間で流し、発話の終わりから、その最後の語を含む字幕が出るまでを測る。

    音声のあとに無音を流すので、最後の区間も保留中の短い字幕も、音声が尽きる前に出る。無音を流さなければ、
    最後の区間は音声が尽きてから強制的に出て、ふつうの値に入らない。
    """
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    duration = _tone_and_silence(
        audio_dir / "S99.wav", [("tone", 1.0), ("silence", 2.0), ("tone", 1.0), ("silence", 2.0), ("tone", 1.0)]
    )
    session = _session(
        [(0.0, 1.0, "P01", "yes"), (3.0, 4.0, "P02", "the budget is final"), (6.0, 7.0, "P01", "thank you all")],
        duration,
    )
    spec = EngineSpec.parse("qwen3asr", min_silence_ms=600)
    clock = realtime_parts.clock

    dest = replay_videos(
        spec, [session], dataset=DIPCO, audio_dir=audio_dir, out_dir=tmp_path / "out", device="cpu",
        clock=clock, sleep=clock.sleep,
    )

    assert dest == tmp_path / "out" / "qwen3asr-sil600ms" / "replay"
    record = json.loads((dest / "S99.json").read_text(encoding="utf-8"))
    # 無音の長さを変えた VAD で流した (ほかの値は preset のまま)。CLI の部品が作った VAD そのものは変えない
    assert record["vad_config"]["min_silence_ms"] == 600 and record["vad_config"]["speech_pad_ms"] == 64
    assert realtime_parts.built[0].config.min_silence_ms == 300
    # 測ったコード・音声・engine・環境 (ASR を動かした装置を含む) を残す
    assert record["code"]["commit"] and len(record["audio_sha256"]) == 64 and record["engine_name"] == "scripted"
    assert record["timing_env"]["device"] == "cpu" and "platform" in record["timing_env"]
    assert record["tail_silence_sec"] == replay.TAIL_SILENCE_SEC and realtime_parts.engine.cleaned
    # 1 語の "yes" は保留され、次の字幕とまとめて出る (字幕は 2 つ)。どれも音声が尽きる前に出た
    assert len(record["asr_done"]) == 3 and len(record["shown"]) == 2
    assert not any(row[3] for row in record["asr_done"] + record["shown"])
    statuses = [(u["status"], u["latency_sec"]) for u in record["utterances"]]
    assert statuses[0] == ("too_short", None)
    for status, latency in statuses[1:]:
        # 発話の終わりから、余白と無音の待ち (0.064 + 0.6 秒)、チャンクの境目、ASR の 0.5 秒のあと
        assert status == "matched" and 1.1 <= latency <= 1.4
    assert "budget" not in json.dumps(record)  # 字幕の文は残さない

    summary = summarize_replay(tmp_path / "out" / spec.label, [session])
    total = summary["total"]["utterances"]["clear"]
    assert (total["targets"], total["matched"], total["within"]["2"]) == (2, 2, 1.0)
    assert summary["mixed"] == [] and summary["timing_env"]["device"] == "cpu"
    md = (dest / "summary.md").read_text(encoding="utf-8")
    assert "## 参照発話区間の終わり → 確定字幕の出力 (秒)" in md and "| S99 | 重ならない | 2 | 2 | 0 | 0 | 0 |" in md

    # 無音を足さなければ、最後の区間は音声が尽きてから強制的に出て、ふつうの値に入らない
    monkeypatch.setattr(replay, "TAIL_SILENCE_SEC", 0.0)
    realtime_parts.engine.calls = 0
    spec = EngineSpec.parse("qwen3asr", min_silence_ms=700)
    dest = replay_videos(
        spec, [session], dataset=DIPCO, audio_dir=audio_dir, out_dir=tmp_path / "out", device="cpu",
        clock=clock, sleep=clock.sleep,
    )
    record = json.loads((dest / "S99.json").read_text(encoding="utf-8"))
    assert record["shown"][-1][3] and [u["status"] for u in record["utterances"]][2] == "matched_at_end"
    summary = summarize_replay(tmp_path / "out" / spec.label, [session])
    assert summary["videos"]["S99"]["shown_at_end"] == 1
    assert summary["total"]["utterances"]["clear"]["matched_at_end"] == 1


def _file_record(spans: list[list], process_secs: list[float]) -> dict:
    """ファイルで書き起こした記録 (区間ごとの処理の時間つき)。"""
    confidence = {
        "no_speech_prob": None, "avg_logprob": -0.1, "compression_ratio": None, "token_confidence_mean": None, "raw": {},
    }
    details = [
        {"energy_dbfs": -20.0, "text": "はい", "confidence": confidence, "process_sec": sec} for sec in process_secs
    ]
    return {
        "success": True, "error": None, "elapsed_sec": 1.0, "duration_sec": 4.0, "drop_counts": {},
        "segments": [[s, e, "はい"] for s, e, _ in spans], "vad_segments": spans, "segment_details": details,
    }


def test_data_without_reference_times_gets_the_diagnostics_only(tmp_path: Path, realtime_parts) -> None:
    """正解に発話ごとの時刻が無いデータは照合せず、VAD の区間の終わりからの値 (診断) とファイルでの推定だけを出す。"""
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    _tone_and_silence(audio_dir / "REPLAYREPLA.wav", [("tone", 1.0), ("silence", 1.0), ("tone", 1.0), ("silence", 1.0)])
    video = Yodas2Video("REPLAYREPLA", "test", "1", 4.0, "other", (), -20.0, "ja000", "00000001", ())
    spec = EngineSpec("qwen3asr")
    clock = realtime_parts.clock
    realtime_parts.engine.texts = ["this is a long caption"]

    dest = replay_videos(
        spec, [video], dataset=YODAS2, audio_dir=audio_dir, out_dir=tmp_path / "out", device="cpu",
        clock=clock, sleep=clock.sleep,
    )
    record = json.loads((dest / "REPLAYREPLA.json").read_text(encoding="utf-8"))
    assert record["utterances"] is None and len(record["shown"]) == 2

    summary = summarize_replay(tmp_path / "out" / spec.label, [video])
    assert summary["total"]["utterances"] is None and summary["without_reference_times"] == ["REPLAYREPLA"]
    assert summary["total"]["estimate_since_segment_end_sec"] is None  # ファイルでの記録が無い
    assert summary["total"]["asr_since_segment_end_sec"]["p50"] >= 0.5
    md = (dest / "summary.md").read_text(encoding="utf-8")
    assert "正解に発話ごとの時刻が無いので照合しない音声: REPLAYREPLA。" in md

    # 同じ設定でファイルで書き起こした記録があれば、区間を閉じてからの推定を並べる
    (tmp_path / "out" / spec.label / "REPLAYREPLA.json").write_text(
        json.dumps(_file_record([[0.0, 1.0, "asr"]], [0.5])), encoding="utf-8"
    )
    summary = summarize_replay(tmp_path / "out" / spec.label, [video])
    assert summary["total"]["estimate_since_segment_end_sec"] == {"p50": 0.5, "p95": 0.5, "max": 0.5}


def test_replay_refuses_parts_the_cli_realtime_does_not_build_by_default() -> None:
    """ここが組まない部品 (既定で切れている noise gate・transient filter) や VAD を切った設定は止める。"""
    _check_supported(SimpleNamespace(noise_gate=False, transient_filter="off", vad="auto"))
    for bad in ({"noise_gate": True}, {"transient_filter": "on"}, {"vad": "off"}):
        args = {"noise_gate": False, "transient_filter": "off", "vad": "auto", **bad}
        with pytest.raises(ValueError):
            _check_supported(SimpleNamespace(**args))
