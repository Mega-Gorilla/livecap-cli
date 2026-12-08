"""実時間で流して、参照発話区間の終わりから確定字幕が出るまでを測る (benchmarks/longform/replay.py、#488 段階 3)。

モデルは読み込まず、時計も差し替える (待たずに、時刻を進めるだけ)。CLI の realtime と同じ部品
(StreamTranscriber、EnergyGate、confidence filter、短い結果の結合) を通ることと、発話と字幕の照合、時刻の記録と
集計を確かめる。途中結果ありで流したとき (#528) は、ASR を確定と途中結果に分けて記録し、確定の区間が途中結果なしと
変わらないことを確かめる。
"""

from __future__ import annotations

import json
from dataclasses import replace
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
    _RecordingVAD,
    _TimedEngine,
    _utterance_summary,
    match_utterances,
    reference_utterances,
    replay_videos,
    summarize_replay,
)
from benchmarks.longform.runner import EngineSpec, _settings_id  # noqa: E402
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


def _caption(shown_at: float, start: float, end: float, text: str, at_end: bool = False) -> Caption:
    """受け取った確定字幕 (語は空白で区切っただけ。正規化した字幕として渡す)。"""
    return Caption(shown_at, start, end, tuple(text.split()), at_end)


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
        (70.0, 74.0, "P02", "put it on the table then put it on the table"),  # 同じ発話の中に同じ並び
    ])

    refs = reference_utterances(session, "en")

    # 話し声でない印は消し、最後の 3 語を照合に使う
    assert refs[0].tail == ("to", "the", "market") and refs[0].excluded is None
    assert refs[0].overlapped and refs[1].overlapped and not refs[6].overlapped
    assert [r.excluded for r in refs[2:6]] == ["too_short", "ends_unscored", "ambiguous_reference", "ambiguous_reference"]
    assert refs[6].tail == ("budget", "is", "final") and refs[6].excluded is None
    assert refs[7].tail == ("on", "the", "table") and refs[7].excluded == "ambiguous_reference"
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
    captions = [
        # A と B が重なった区間。字幕は A の言葉だけ (区間は B の終わりにもかかる)
        _caption(3.8, 0.0, 3.2, "we went to the market"),
        # 1 語の字幕 "yes" が保留され、次の字幕とまとめて出た
        _caption(59.5, 48.0, 53.2, "yes the budget is final"),
        _caption(82.0, 69.8, 72.1, "thank you all", at_end=True),
        _caption(93.0, 88.0, 92.1, "on the table put it on the table"),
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


def test_a_caption_of_the_first_half_is_not_taken_as_the_end() -> None:
    """発話の前半だけの字幕や、終わりより前に受け取った字幕を、終わりの確定と数えない (PR #525 F1)。

    区間を細かく切って発話の後ろを落とす設定が、速く見えないように。
    """
    # 後ろの字幕が無くても、前半の字幕 (3 秒に受け取った) で「−1 秒で照合できた」としない
    (repeated,) = reference_utterances(_session([(0.0, 4.0, "P01", "put it on the table then put it on the table")]), "en")
    (row,) = match_utterances([repeated], [_caption(3.0, 0.0, 2.5, "put it on the table")])
    assert (row["status"], row["latency_sec"]) == ("ambiguous_reference", None)
    assert _utterance_summary([row])["clear"]["targets"] == 0

    # 発話の終わり (4 秒) より前に受け取った字幕でしか見つからない: 終わりの確定とは数えない
    (once,) = reference_utterances(_session([(0.0, 4.0, "P01", "we should go home now")]), "en")
    (row,) = match_utterances([once], [_caption(3.5, 0.0, 3.0, "we should go home now")])
    assert (row["status"], row["latency_sec"]) == ("early", None)
    summary = _utterance_summary([row])["clear"]
    assert (summary["targets"], summary["matched"], summary["early"], summary["within"]["1"]) == (1, 0, 1, 0.0)

    # 並びが 2 つの字幕にまたがって見つかる: どちらの字幕か決めない
    (row,) = match_utterances(
        [once], [_caption(4.5, 0.0, 2.5, "go home now"), _caption(5.5, 2.5, 4.1, "we should go home now")]
    )
    assert row["status"] == "ambiguous_caption"
    # 1 つだけなら、受け取った時刻 − 発話の終わり
    (row,) = match_utterances([once], [_caption(5.0, 0.0, 4.1, "we should go home now")])
    assert (row["status"], row["latency_sec"]) == ("matched", 1.0)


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
    # 評価の正規化に時間がかかっても、字幕を受け取った時刻と、次のチャンクを渡す時刻は変わらない (PR #525 F3)
    normalize = replay.normalize_text

    def slow_normalize(text, lang):
        clock.sleep(0.8)
        return normalize(text, lang=lang)

    monkeypatch.setattr(replay, "normalize_text", slow_normalize)

    dest = replay_videos(
        spec, [session], dataset=DIPCO, audio_dir=audio_dir, out_dir=tmp_path / "out", device="cpu",
        clock=clock, sleep=clock.sleep,
    )

    assert dest == tmp_path / "out" / "qwen3asr-sil600ms" / "replay"
    record = json.loads((dest / "S99.json").read_text(encoding="utf-8"))
    # 無音の長さを変えた VAD で流した (ほかの値は preset のまま)。CLI の部品が作った VAD そのものは変えない
    assert record["vad_config"]["min_silence_ms"] == 600 and record["vad_config"]["speech_pad_ms"] == 64
    assert realtime_parts.built[0].config.min_silence_ms == 300
    # 結果に効く設定は、ファイルの書き起こしと同じ形・同じ識別子で残す (同じ設定の記録を照らす、PR #525 F2)
    assert record["args"]["engine"] == "qwen3asr" and record["args"]["confidence_filter"] is not None
    settings = {k: record[k] for k in ("args", "vad_config", "vad_backend", "engine_revision")}
    assert record["settings_id"] == _settings_id(settings)
    # 測ったコード・音声・engine・環境 (ASR を動かした装置を含む) を残す
    # (commit は、git の動かない環境では None。テストは環境によらず、測ったときと同じ値が残ることを見る)
    assert record["code"] == replay._code_version() and set(record["code"]) == {"commit", "dirty"}
    assert len(record["audio_sha256"]) == 64 and record["engine_name"] == "scripted"
    assert record["timing_env"]["device"] == "cpu" and "platform" in record["timing_env"]
    assert record["tail_silence_sec"] == replay.TAIL_SILENCE_SEC and realtime_parts.engine.cleaned
    # 既定は CLI の realtime と同じく途中結果を受け取らない。途中結果の項目は足さない (#528)
    assert record["interim"] is False and "interim_engine_calls" not in record and "interims" not in record
    assert len(record["engine_calls"]) == realtime_parts.engine.calls == 3
    # 1 語の "yes" は保留され、次の字幕とまとめて出る (字幕は 2 つ)。どれも音声が尽きる前に出た
    assert len(record["asr_done"]) == 3 and len(record["shown"]) == 2
    assert not any(row[3] for row in record["asr_done"] + record["shown"])
    # 字幕は、結合に渡されたのと同じ時刻に受け取った (正規化の 0.8 秒は入らない)
    assert [row[0] for row in record["shown"]] == [record["asr_done"][1][0], record["asr_done"][2][0]]
    assert record["elapsed_sec"] == pytest.approx(duration + replay.TAIL_SILENCE_SEC, abs=0.15)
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
    assert summary["settings_id"] == record["settings_id"] and summary["interim"] is False
    assert summary["videos"]["S99"]["interim"] is None and summary["total"]["interim"] is None
    assert summary["total"]["final_asr"]["calls"] == 3 and summary["total"]["final_asr"]["per_call_sec"]["p50"] == 0.5
    md = (dest / "summary.md").read_text(encoding="utf-8")
    assert "## 参照発話区間の終わり → 確定字幕の出力 (秒)" in md and "| S99 | 重ならない | 2 | 2 | 0 | 0 | 0 | 0 |" in md
    assert "## 途中結果" not in md and "(途中結果あり)" not in md

    # 別の装置で流した音声が混ざれば、全体の値は出さず、音声ごとの行だけを出す (PR #525 F2)
    other = dict(record, audio_id="S98", timing_env={**record["timing_env"], "device": "cuda"})
    (dest / "S98.json").write_text(json.dumps(other), encoding="utf-8")
    both = [session, replace(session, audio_id="S98")]
    summary = summarize_replay(tmp_path / "out" / spec.label, both)
    assert summary["mixed"] == ["timing_env"] and summary["timing_env"] is None
    assert all(value is None for value in summary["total"].values())
    assert summary["videos"]["S98"]["utterances"]["clear"]["matched"] == 2
    md = (dest / "summary.md").read_text(encoding="utf-8")
    assert "音声ごとに測った条件が違う (timing_env)。全体の値は出さない。" in md and "**全体**" not in md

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


def test_silence_wait_is_in_the_main_value_but_not_in_the_diagnostic(tmp_path: Path, realtime_parts) -> None:
    """VAD が区間を閉じるまでの無音の待ち (``min_silence_ms``) は、発話の終わりから測る主の値には入り、VAD の区間の
    終わり (区間を閉じた時刻) から測る診断の値には入らない (PR #526 F3)。summary.md の説明はこれに合わせてある。"""
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    duration = _tone_and_silence(
        audio_dir / "S99.wav", [("tone", 1.0), ("silence", 2.0), ("tone", 1.0), ("silence", 2.0), ("tone", 1.0)]
    )
    session = _session(
        [(0.0, 1.0, "P01", "yes"), (3.0, 4.0, "P02", "the budget is final"), (6.0, 7.0, "P01", "thank you all")],
        duration,
    )
    clock = realtime_parts.clock
    main, diagnostic = {}, {}
    for silence_ms in (300, 1000):
        realtime_parts.engine.calls = 0
        spec = EngineSpec.parse("qwen3asr", min_silence_ms=silence_ms)
        replay_videos(
            spec, [session], dataset=DIPCO, audio_dir=audio_dir, out_dir=tmp_path / "out", device="cpu",
            clock=clock, sleep=clock.sleep,
        )
        summary = summarize_replay(tmp_path / "out" / spec.label, [session])
        main[silence_ms] = summary["total"]["utterances"]["clear"]["latency_sec"]["p50"]
        diagnostic[silence_ms] = summary["total"]["asr_since_segment_end_sec"]["p50"]

    assert main[1000] - main[300] == pytest.approx(0.7, abs=0.15), "無音の待ちが延びた分だけ、主の値は遅れる"
    assert diagnostic[1000] == pytest.approx(diagnostic[300], abs=0.15), "診断の値は区間を閉じた時刻から測る"
    md = (tmp_path / "out" / spec.label / "replay" / "summary.md").read_text(encoding="utf-8")
    assert "起点より前なので実時間の値にも推定にも入らない" in md


def _file_record(spans: list[list], process_secs: list[float], **fields) -> dict:
    """ファイルで書き起こした記録 (区間ごとの処理の時間つき)。``fields`` で設定・音声・環境などを足す。"""
    confidence = {
        "no_speech_prob": None, "avg_logprob": -0.1, "compression_ratio": None, "token_confidence_mean": None, "raw": {},
    }
    details = [
        {"energy_dbfs": -20.0, "text": "はい", "confidence": confidence, "process_sec": sec} for sec in process_secs
    ]
    return {
        "success": True, "error": None, "elapsed_sec": 1.0, "duration_sec": 4.0, "drop_counts": {},
        "segments": [[s, e, "はい"] for s, e, _ in spans], "vad_segments": spans, "segment_details": details, **fields,
    }


def test_data_without_reference_times_gets_the_diagnostics_only(tmp_path: Path, realtime_parts) -> None:
    """正解に発話ごとの時刻が無いデータは照合せず、VAD の区間の終わりからの値 (診断) とファイルでの推定だけを出す。

    ファイルでの推定は、同じ設定・同じ音声・同じ環境で成功した記録からだけ出し、照らせなければ理由を出す (PR #525 F2)。
    """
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

    run_dir = tmp_path / "out" / spec.label
    summary = summarize_replay(run_dir, [video])
    assert summary["total"]["utterances"] is None and summary["without_reference_times"] == ["REPLAYREPLA"]
    assert summary["total"]["estimate_since_segment_end_sec"] is None
    assert summary["videos"]["REPLAYREPLA"]["estimate_unavailable"] == "no_file_record"
    assert summary["total"]["asr_since_segment_end_sec"]["p50"] >= 0.5
    md = (dest / "summary.md").read_text(encoding="utf-8")
    assert "正解に発話ごとの時刻が無いので照合しない音声: REPLAYREPLA。" in md
    assert "ファイルでの推定を出さない音声: REPLAYREPLA (ファイルで書き起こした記録が無い)。" in md

    # 同じ設定・同じ音声・同じ環境で書き起こした記録があれば、区間を閉じてからの推定を並べる
    same = {key: record[key] for key in ("settings_id", "audio_sha256", "timing_env")}
    file_record = run_dir / "REPLAYREPLA.json"
    file_record.write_text(json.dumps(_file_record([[0.0, 1.0, "asr"]], [0.5], **same)), encoding="utf-8")
    summary = summarize_replay(run_dir, [video])
    assert summary["total"]["estimate_since_segment_end_sec"] == {"p50": 0.5, "p95": 0.5, "max": 0.5}
    assert summary["videos"]["REPLAYREPLA"]["estimate_unavailable"] is None

    # 照らせない記録からは出さない (別の音声・別の環境・別の設定、それらの記録が無い古い記録、失敗した記録)
    other_env = {**record["timing_env"], "platform": "Linux-x86_64", "device": "cuda"}
    for fields, reason in (
        ({**same, "audio_sha256": "0" * 64}, "other_audio"),
        ({**same, "timing_env": other_env}, "other_env"),
        ({**same, "settings_id": "0" * 16}, "other_settings"),
        ({}, "other_settings"),
        ({**same, "success": False, "error": "1 of 1 segments failed in the ASR"}, "failed"),
    ):
        file_record.write_text(json.dumps(_file_record([[0.0, 1.0, "asr"]], [9.0], **fields)), encoding="utf-8")
        summary = summarize_replay(run_dir, [video])
        assert summary["total"]["estimate_since_segment_end_sec"] is None, reason
        assert summary["videos"]["REPLAYREPLA"]["estimate_unavailable"] == reason
    file_record.write_text("{", encoding="utf-8")
    assert summarize_replay(run_dir, [video])["videos"]["REPLAYREPLA"]["estimate_unavailable"] == "unreadable"


def _interim_vad(monkeypatch):
    """途中結果を出す VAD (発話が 0.5 秒続くたびに、発話の始めからの区間を渡す)。"""
    from livecap_cli.vad import VADConfig, VADProcessor

    def vad_processor(language, backend, engine=None):
        config = VADConfig(
            threshold=0.5, min_silence_ms=300, speech_pad_ms=64, interim_min_duration_ms=500, interim_interval_ms=0,
        )
        return VADProcessor(config=config, backend=LoudBackend())

    monkeypatch.setattr(cli, "_get_vad_processor", vad_processor)


def test_interim_replay_splits_the_asr_into_final_and_interim(tmp_path: Path, realtime_parts, monkeypatch) -> None:
    """途中結果ありで流すと (GUI と同じく on_interim を登録)、ASR を確定と途中結果に分けて残し、受け取った途中結果の
    時刻と区間を残す (文は残さない)。確定の区間は途中結果なしと同じで、summary はそれを照らす (#528)。"""
    _interim_vad(monkeypatch)
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    duration = _tone_and_silence(audio_dir / "REPLAYREPLA.wav", [("tone", 2.0), ("silence", 2.0), ("tone", 2.0)])
    video = Yodas2Video("REPLAYREPLA", "test", "1", duration, "other", (), -20.0, "ja000", "00000001", ())
    spec = EngineSpec("qwen3asr")
    clock = realtime_parts.clock
    engine = realtime_parts.engine
    engine.texts = ["this is a long caption"]  # 文は音声によらないので、途中結果の ASR の回数で確定の文が変わらない
    run_dir = tmp_path / "out" / spec.label

    records = {}
    for interim in (False, True):
        engine.calls = 0
        dest = replay_videos(
            spec, [video], dataset=YODAS2, audio_dir=audio_dir, out_dir=tmp_path / "out", device="cpu",
            interim=interim, clock=clock, sleep=clock.sleep,
        )
        assert dest == replay.replay_dir(run_dir, interim) == run_dir / ("replay-interim" if interim else "replay")
        records[interim] = json.loads((dest / "REPLAYREPLA.json").read_text(encoding="utf-8"))
        records[interim]["engine_total"] = engine.calls
    off, on = records[False], records[True]

    assert off["interim"] is False and "interims" not in off and off["engine_total"] == len(off["engine_calls"]) == 2
    assert on["interim"] is True
    # 途中結果の ASR は確定と分けて残す。確定の ASR の回数と、渡した音声の長さは途中結果なしと同じ
    interim_calls = on["interim_engine_calls"]
    assert len(interim_calls) >= 4 and on["engine_total"] == len(on["engine_calls"]) + len(interim_calls)
    assert [row[2] for row in on["engine_calls"]] == [row[2] for row in off["engine_calls"]]
    assert all(row[1] - row[0] == pytest.approx(0.5) for row in interim_calls)
    # 途中結果の音声は発話の始めからで、確定の区間より短い
    assert max(row[2] for row in interim_calls) < min(row[2] for row in on["engine_calls"])
    # 受け取った途中結果 (受け取った時刻, 区間の始め, 区間の終わり): ASR のすぐあとに受け取る。文は残さない
    assert len(on["interims"]) == len(interim_calls)
    for (received, start, end), (_, asr_end, _) in zip(on["interims"], interim_calls):
        assert received == asr_end and start < end and received - end >= 0.5
    assert "caption" not in json.dumps(on)
    # 確定の区間 (ASR と filter が終わった区間・受け取った字幕) の時刻は、途中結果なしと同じ。受け取った時刻は遅れる
    assert [row[1:3] for row in on["asr_done"]] == [row[1:3] for row in off["asr_done"]]
    assert [row[1:3] for row in on["shown"]] == [row[1:3] for row in off["shown"]]
    assert on["max_lag_sec"] > off["max_lag_sec"]

    summary = summarize_replay(run_dir, [video], interim=True)
    assert summary["interim"] is True and summary["mixed"] == []
    row = summary["videos"]["REPLAYREPLA"]["interim"]
    n = len(interim_calls)
    assert row["interim_asr"]["calls"] == row["received"] == n
    assert row["interim_asr_share"] == pytest.approx(n / (n + 2), abs=1e-4)
    assert row["interim_asr"]["per_call_sec"] == {"p50": 0.5, "p95": 0.5, "max": 0.5}
    assert row["lag_sec"]["p50"] >= 0.5
    assert row["finals_same_as_without_interim"] is True and row["finals_check_unavailable"] is None
    assert summary["total"]["interim"]["finals_same_as_without_interim"] is True
    assert summary["total"]["interim"]["received"] == n and summary["total"]["final_asr"]["calls"] == 2
    interim_dir = replay.replay_dir(run_dir, True)
    md = (interim_dir / "summary.md").read_text(encoding="utf-8")
    assert md.startswith("# 実時間で流した結果: `qwen3asr` (途中結果あり)")
    assert "## 途中結果 (GUI など `on_interim` を登録する使い方)" in md and f"| REPLAYREPLA | 2 | 1.0 |" in md
    assert "| 一致 |" in md and "途中結果の ASR は「途中結果」の節に分けて出す" in md
    # 途中結果なしの summary は、途中結果ありの記録を読まない
    assert summarize_replay(run_dir, [video])["interim"] is False

    # 途中結果なしの記録と確定の区間が違えば「違う」。照らせない記録とは照らさず、理由を出す
    baseline = replay.replay_dir(run_dir) / "REPLAYREPLA.json"
    changed = dict(off, asr_done=[[*row[:2], row[2] + 0.1, row[3]] for row in off["asr_done"]])
    for record, same, reason in (
        (changed, False, None),
        ({**off, "code": {"commit": "0" * 40, "dirty": False}}, None, "other_code"),
        ({**off, "settings_id": "0" * 16}, None, "other_settings"),
        ({**off, "interim": True}, None, "not_without_interim"),
    ):
        baseline.write_text(json.dumps(record), encoding="utf-8")
        row = summarize_replay(run_dir, [video], interim=True)["videos"]["REPLAYREPLA"]["interim"]
        assert (row["finals_same_as_without_interim"], row["finals_check_unavailable"]) == (same, reason)
    assert "| **違う** |" not in (interim_dir / "summary.md").read_text(encoding="utf-8")
    baseline.write_text(json.dumps(changed), encoding="utf-8")
    summary = summarize_replay(run_dir, [video], interim=True)
    assert summary["total"]["interim"]["finals_same_as_without_interim"] is False
    assert "| **違う** |" in (interim_dir / "summary.md").read_text(encoding="utf-8")
    baseline.unlink()
    row = summarize_replay(run_dir, [video], interim=True)["videos"]["REPLAYREPLA"]["interim"]
    assert row["finals_check_unavailable"] == "no_record"
    assert "途中結果なしで流した記録が無い" in (interim_dir / "summary.md").read_text(encoding="utf-8")

    # 途中結果の有無が違う記録は、まとめて集計しない
    (interim_dir / "REPLAYREPLB.json").write_text(json.dumps(dict(off, audio_id="REPLAYREPLB")), encoding="utf-8")
    both = [video, replace(video, audio_id="REPLAYREPLB")]
    summary = summarize_replay(run_dir, both, interim=True)
    assert summary["mixed"] == ["interim"] and summary["interim"] is None
    assert all(value is None for value in summary["total"].values())
    md = (interim_dir / "summary.md").read_text(encoding="utf-8")
    assert "音声ごとに測った条件が違う (interim)" in md and "途中結果を受け取ったかどうかが、音声ごとに違う" in md
    assert "| REPLAYREPLA |" in md and "**全体**" not in md


def test_the_asr_is_told_final_or_interim_by_the_segment_the_vad_returned() -> None:
    """engine に渡された音声は、VAD が返した区間の配列そのものかで照らす (長さでは照らさない)。照らせなければ数える。"""
    from livecap_cli.vad import VADSegment

    final = VADSegment(audio=np.zeros(1600, np.float32), start_time=0.0, end_time=0.1, is_final=True)
    interim = VADSegment(audio=np.zeros(1600, np.float32), start_time=1.0, end_time=1.1, is_final=False)
    returned = [[final, interim], []]
    vad = _RecordingVAD(SimpleNamespace(
        process_chunk=lambda audio, rate: returned.pop(0), finalize=lambda: None, current_time=1.1,
    ))
    assert vad.process_chunk(np.zeros(1600, np.float32), RATE) == [final, interim]
    assert vad.current_time == 1.1  # ほかは VAD そのものに渡す
    assert vad.segment_of(final.audio) is final and vad.segment_of(interim.audio) is interim
    assert vad.segment_of(final.audio.copy()) is None  # 同じ長さ・同じ中身でも、別の配列は照らさない

    clock = FakeClock()
    timed = _TimedEngine(ScriptedEngine(clock, 0.5, ["x"]), clock, vad.segment_of)
    timed.transcribe(interim.audio, RATE)
    timed.transcribe(final.audio, RATE)
    assert timed.interim_calls == [(100.0, 100.5, 0.1)] and timed.calls == [(100.5, 101.0, 0.1)]
    assert timed.last_span == (0.0, 0.1) and timed.unmatched == 0
    timed.transcribe(final.audio.copy(), RATE)
    assert timed.unmatched == 1 and len(timed.calls) == 1
    # 次に区間を返せば、前の区間は照らさない
    assert vad.process_chunk(np.zeros(1600, np.float32), RATE) == [] and vad.segment_of(final.audio) is None


def test_replay_stops_when_the_asr_cannot_be_told_final_or_interim(tmp_path: Path, realtime_parts, monkeypatch) -> None:
    """engine に、VAD が返した区間ではない音声が渡されたら (製品の作りが変わった)、記録を書かずに止める。"""
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    _tone_and_silence(audio_dir / "REPLAYREPLA.wav", [("tone", 1.0), ("silence", 1.0)])
    video = Yodas2Video("REPLAYREPLA", "test", "1", 2.0, "other", (), -20.0, "ja000", "00000001", ())
    monkeypatch.setattr(_RecordingVAD, "segment_of", lambda self, audio: None)
    with pytest.raises(RuntimeError, match="cannot be told apart"):
        replay_videos(
            EngineSpec("qwen3asr"), [video], dataset=YODAS2, audio_dir=audio_dir, out_dir=tmp_path / "out",
            device="cpu", clock=realtime_parts.clock, sleep=realtime_parts.clock.sleep,
        )
    assert not (tmp_path / "out" / "qwen3asr" / "replay" / "REPLAYREPLA.json").exists()
    assert realtime_parts.engine.cleaned


def test_replay_refuses_parts_the_cli_realtime_does_not_build_by_default() -> None:
    """ここが組まない部品 (既定で切れている noise gate・transient filter) や VAD を切った設定は止める。"""
    _check_supported(SimpleNamespace(noise_gate=False, transient_filter="off", vad="auto"))
    for bad in ({"noise_gate": True}, {"transient_filter": "on"}, {"vad": "off"}):
        args = {"noise_gate": False, "transient_filter": "off", "vad": "auto", **bad}
        with pytest.raises(ValueError):
            _check_supported(SimpleNamespace(**args))
