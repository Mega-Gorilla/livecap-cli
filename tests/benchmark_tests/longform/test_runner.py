"""長尺の評価の書き起こし (benchmarks/longform/runner.py、#488)。

モデルは読み込まない。CLI の部品 (segmenter / engine の読み込み) を差し替えて、CLI と同じ既定値・
同じ後段 (EnergyGate、confidence filter) を通ること、出力と再開の動きを確かめる。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("jiwer")

from benchmarks.common.yodas2 import Yodas2Video  # noqa: E402
from benchmarks.longform.datasets import DATASETS  # noqa: E402
from benchmarks.longform.report import summarize  # noqa: E402
from benchmarks.longform.runner import (  # noqa: E402
    EngineSpec,
    build_transcribe_args,
    load_hypotheses,
    transcribe_videos,
)
from livecap_cli import cli  # noqa: E402
from livecap_cli.engines.base_engine import TranscriptionResult  # noqa: E402

RATE = 16000

YODAS2 = DATASETS["yodas2-ja"]


class FakeEngine:
    def __init__(self) -> None:
        self.calls = 0
        self.cleaned = False

    def transcribe(self, audio, sample_rate):
        self.calls += 1
        return TranscriptionResult(text=f"区間{self.calls}", confidence=1.0)

    def get_engine_name(self) -> str:
        return "fake"

    def get_required_sample_rate(self) -> int:
        return RATE

    def cleanup(self) -> None:
        self.cleaned = True


def _video(audio_id: str, seconds: float = 3.0) -> Yodas2Video:
    return Yodas2Video(audio_id, "test", "1", seconds, "other", (), -20.0, "ja000", "00000001", ())


def _write_audio(path: Path, seconds: float) -> None:
    """前半は音、後半は無音 (EnergyGate で落ちる)。"""
    n = int(seconds * RATE)
    audio = np.zeros(n, dtype=np.float32)
    audio[: n // 2] = 0.3 * np.sin(2 * np.pi * 300 * np.arange(n // 2) / RATE)
    sf.write(path, audio, RATE, subtype="PCM_16")


@pytest.fixture
def fake_cli(monkeypatch):
    engine = FakeEngine()
    # PyTorch の実行環境の初期化は、環境変数の決定を process 全体で持つ。モデルを読まないので差し替える
    monkeypatch.setattr("livecap_cli.runtime.configure_pytorch_runtime", lambda: None)
    monkeypatch.setattr(cli, "_load_engine", lambda args: engine)
    # 前半 (音) と後半 (無音) の 2 区間を返す segmenter
    monkeypatch.setattr(cli, "_build_file_segmenter", lambda args: (lambda audio, sr: [(0.0, 1.4), (1.6, 2.9)]))
    return engine


def test_engine_spec_parse() -> None:
    assert EngineSpec.parse("qwen3asr_large") == EngineSpec("qwen3asr_large")
    assert EngineSpec.parse("whispers2t:large-v3").label == "whispers2t-large-v3"
    with pytest.raises(ValueError):
        EngineSpec.parse(":base")


def test_experiment_settings_are_in_the_label() -> None:
    """実験で変えた設定 (VAD の backend、EnergyGate) は label に付き、既定の結果と分けて保存する (#488 段階 2)。"""
    off = float("-inf")
    assert EngineSpec.parse("qwen3asr", vad="silero", engine_min_rms=off).label == "qwen3asr-vadsilero-gateoff"
    assert EngineSpec.parse("qwen3asr", engine_min_rms=-50.0).label == "qwen3asr-gate-50db"
    assert EngineSpec.parse("qwen3asr", engine_min_rms=-47.5).label == "qwen3asr-gate-47.5db"
    assert EngineSpec.parse("qwen3asr", max_speech_ms=20000, vad="tenvad").label == "qwen3asr-max20000ms-vadtenvad"
    for bad in ({"vad": "auto"}, {"engine_min_rms": float("nan")}, {"engine_min_rms": float("inf")}):
        with pytest.raises(ValueError):
            EngineSpec.parse("qwen3asr", **bad)


def test_experiment_settings_go_through_the_cli_parser() -> None:
    """VAD の backend と EnergyGate の閾値は CLI の引数として渡す (CLI と同じ検査と解釈)。変えないものは既定のまま。"""
    args = build_transcribe_args(EngineSpec.parse("qwen3asr", vad="silero", engine_min_rms=float("-inf")))
    assert args.vad == "silero" and args.engine_min_rms == float("-inf")
    assert build_transcribe_args(EngineSpec.parse("qwen3asr", engine_min_rms=-50.0)).engine_min_rms == -50.0
    default = build_transcribe_args(EngineSpec("qwen3asr"))
    cli_args = cli.build_parser().parse_args(["transcribe", "-", "--engine", "qwen3asr", "--language", "ja"])
    assert (default.vad, default.engine_min_rms) == (cli_args.vad, cli_args.engine_min_rms) == ("auto", -45.0)


def test_args_have_the_cli_defaults(monkeypatch) -> None:
    monkeypatch.delenv("LIVECAP_CONFIDENCE_FILTER", raising=False)  # 既定の値を比べる (環境変数は別のテスト)
    args = build_transcribe_args(EngineSpec("qwen3asr_large"))
    cli_args = cli.build_parser().parse_args(["transcribe", "-", "--engine", "qwen3asr_large", "--language", "ja"])
    for key in ("vad", "engine_min_rms", "engine_energy_metric", "engine_energy_frame_ms", "confidence_filter", "noise_gate"):
        assert getattr(args, key) == getattr(cli_args, key), key
    assert args.language == "ja" and args.vad == "auto" and args.confidence_filter == "on"
    assert build_transcribe_args(EngineSpec("whispers2t", "large-v3")).model_size == "large-v3"


def test_whisper_without_a_size_records_the_hardware_choice(monkeypatch) -> None:
    """大きさを指定しない whispers2t は CLI と同じくハードウェアで決め、決めた値を args に残す (#488 B)。"""
    import livecap_cli.utils

    monkeypatch.setattr(livecap_cli.utils, "detect_device", lambda requested, name: "cpu")
    assert build_transcribe_args(EngineSpec("whispers2t")).model_size == "base"
    assert build_transcribe_args(EngineSpec("whispers2t", "large-v3")).model_size == "large-v3"


def test_evaluation_disables_the_whisper_cpu_fallback(monkeypatch) -> None:
    """長尺の評価は WhisperS2T の CPU への切り替えを禁じる (別のモデル・装置の結果が混ざらないため、PR #512 F4)。"""
    import livecap_cli.utils

    monkeypatch.setattr(livecap_cli.utils, "detect_device", lambda requested, name: "cuda")
    monkeypatch.setattr(cli, "_cuda_vram_gb", lambda: 24.0)
    for spec in (EngineSpec("whispers2t"), EngineSpec("whispers2t", "large-v3")):
        kwargs = cli._build_engine_kwargs(build_transcribe_args(spec, device="gpu"))
        assert kwargs["allow_cpu_fallback"] is False
    assert "allow_cpu_fallback" not in cli._build_engine_kwargs(build_transcribe_args(EngineSpec("qwen3asr")))


def test_video_with_a_failed_segment_is_retried(tmp_path: Path, fake_cli, monkeypatch) -> None:
    """区間の一部で ASR が落ちた動画は成功として残さず、次の呼び出しでやり直す (PR #512 F4)。

    pipeline は一部の区間の失敗なら成功にする (#362) ので、記録の側で失敗にする。
    """
    monkeypatch.setattr(cli, "_build_file_segmenter", lambda args: (lambda audio, sr: [(0.0, 0.7), (0.7, 1.4), (1.6, 2.9)]))
    audio_dir, out_dir, videos = _two_videos(tmp_path)
    original = fake_cli.transcribe
    calls = {"n": 0}

    def fails_once(audio, sample_rate):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("cuDNN failed to initialize")
        return original(audio, sample_rate)

    monkeypatch.setattr(fake_cli, "transcribe", fails_once)
    with pytest.raises(RuntimeError, match="1 of 2 videos were not transcribed"):
        transcribe_videos(EngineSpec("qwen3asr"), videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    dest = out_dir / "qwen3asr"
    record = json.loads((dest / "AAAAAAAAAAA.json").read_text(encoding="utf-8"))
    assert record["success"] is False and record["error"] == "1 of 3 segments failed in the ASR"
    assert json.loads((dest / "BBBBBBBBBBB.json").read_text(encoding="utf-8"))["success"] is True

    monkeypatch.setattr(fake_cli, "transcribe", original)
    fake_cli.calls = 0
    transcribe_videos(EngineSpec("qwen3asr"), videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert fake_cli.calls == 2  # やり直したのは 1 本目だけ (音声の区間が 2 つ)
    assert json.loads((dest / "AAAAAAAAAAA.json").read_text(encoding="utf-8"))["success"] is True


def test_engine_without_japanese_is_rejected_before_loading() -> None:
    with pytest.raises(ValueError):
        build_transcribe_args(EngineSpec("parakeet"))


def test_transcribes_through_the_cli_postprocess_and_resumes(tmp_path: Path, fake_cli) -> None:
    audio_dir, out_dir = tmp_path / "audio", tmp_path / "out"
    audio_dir.mkdir()
    for aid in ("AAAAAAAAAAA", "BBBBBBBBBBB"):
        _write_audio(audio_dir / f"{aid}.wav", 3.0)
    videos = [_video("AAAAAAAAAAA"), _video("BBBBBBBBBBB")]

    dest = transcribe_videos(EngineSpec("qwen3asr_large"), videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")

    assert dest == out_dir / "qwen3asr_large"
    record = json.loads((dest / "AAAAAAAAAAA.json").read_text(encoding="utf-8"))
    # 無音の区間は EnergyGate で落ち、ASR は呼ばれない (CLI と同じ後段)
    assert [s[2] for s in record["segments"]] == ["区間1"]
    assert record["drop_counts"] == {"energy_gate:low_rms": 1}
    # VAD の区間ごとに、時刻と結果 (認識した / どこで落ちたか) が残る
    assert record["vad_segments"] == [[0.0, 1.4, "asr"], [1.6, 2.9, "energy_gate:low_rms"]]
    assert record["success"] is True and record["rtf"] >= 0
    run = json.loads((dest / "run.json").read_text(encoding="utf-8"))
    assert run["engine_name"] == "fake" and run["args"]["vad"] == "auto" and run["args"]["confidence_filter"] == "on"
    assert fake_cli.calls == 2 and fake_cli.cleaned

    # 2 回目は書き起こし済みなので、engine を読み込まない
    fake_cli.calls = 0
    transcribe_videos(EngineSpec("qwen3asr_large"), videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert fake_cli.calls == 0
    assert load_hypotheses(dest, videos)["BBBBBBBBBBB"] == [(0.0, 1.4, "区間2")]


def test_records_the_energy_and_the_raw_asr_output_of_each_vad_segment(tmp_path: Path, fake_cli, monkeypatch) -> None:
    """VAD の区間ごとに、EnergyGate が見る音量と、filter にかける前の ASR の文と confidence を残す (#488 段階 2)。

    filter が捨てた区間の文と値も残るので、閾値を変えたときの結果を書き起こし直さずに計算できる。
    """
    from livecap_cli.engines.base_engine import EngineConfidence

    monkeypatch.setattr(cli, "_build_file_segmenter", lambda args: (lambda audio, sr: [(0.0, 0.7), (0.7, 1.4), (1.6, 2.9)]))

    def transcribe(audio, sample_rate):
        fake_cli.calls += 1
        # 2 つ目の区間は自信の無い出力 (この engine には filter の既定の閾値 avg_logprob < -1.0 が効く)
        confidence = EngineConfidence(avg_logprob=-2.0 if fake_cli.calls == 2 else -0.1)
        return TranscriptionResult(text=f"区間{fake_cli.calls}", confidence=1.0, engine_confidence=confidence)

    monkeypatch.setattr(fake_cli, "transcribe", transcribe)
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    _write_audio(audio_dir / "AAAAAAAAAAA.wav", 3.0)
    videos = [_video("AAAAAAAAAAA")]
    dest = transcribe_videos(EngineSpec("qwen3asr_large"), videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=tmp_path / "out", device="cpu")

    record = json.loads((dest / "AAAAAAAAAAA.json").read_text(encoding="utf-8"))
    # CLI と同じ後段: 2 つ目は filter で、3 つ目 (無音) は EnergyGate で落ちる
    assert [o for *_, o in record["vad_segments"]] == ["asr", "confidence_filter:reject", "energy_gate:low_rms"]
    assert [s[2] for s in record["segments"]] == ["区間1"]
    details = record["segment_details"]
    # filter が捨てた区間の文と値も残る。EnergyGate で落ちた区間は ASR を呼んでいない
    assert [d["text"] for d in details] == ["区間1", "区間2", None]
    assert details[1]["confidence"] == {
        "no_speech_prob": None, "avg_logprob": -2.0, "compression_ratio": None, "token_confidence_mean": None, "raw": {},
    }
    assert details[2]["confidence"] is None
    assert details[0]["energy_dbfs"] > -45.0 > details[2]["energy_dbfs"]
    # どの区間にも、CLI の後段にかけた時間が残る (EnergyGate で落ちた区間も。#488 段階 3)
    assert all(isinstance(d["process_sec"], float) and d["process_sec"] >= 0 for d in details)
    # その時間を測った環境も、動画ごとに残る (PR #524 F2)
    assert record["timing_env"] == json.loads((dest / "run.json").read_text(encoding="utf-8"))["versions"]
    assert {"platform", "python", "livecap-cli", "device"} <= set(record["timing_env"])
    assert record["timing_env"]["device"] == "unknown"  # この engine は装置を持たない
    assert load_hypotheses(dest, videos)["AAAAAAAAAAA"] == [(0.0, 0.7, "区間1")]


def test_a_record_with_a_broken_process_time_is_not_scored(tmp_path: Path, fake_cli) -> None:
    """区間の処理の時間が負や数でない記録は、ほかの項目と同じく読まない (#488 段階 3)。"""
    audio_dir, out_dir, videos = _two_videos(tmp_path)
    dest = transcribe_videos(EngineSpec("qwen3asr"), videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    path = dest / "AAAAAAAAAAA.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    for bad in (-1.0, "0.1"):
        record["segment_details"][0]["process_sec"] = bad
        path.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ValueError, match="segment_details"):
            load_hypotheses(dest, videos)
    record["segment_details"][0]["process_sec"] = 0.1
    for bad in ({}, {"gpu": 1}, "GPU A"):  # 測った環境も同じ (PR #524 F2)
        record["timing_env"] = bad
        path.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ValueError, match="timing_env"):
            load_hypotheses(dest, videos)


def test_non_finite_confidence_is_strict_json_and_reads_back_to_the_same_decision(
    tmp_path: Path, fake_cli, monkeypatch
) -> None:
    """有限でない confidence (-inf、NaN) も厳密な JSON で書き、読み戻すと filter の判定が同じになる (PR #514 F2)。

    ``null`` にすると「閾値より低い」値が「値なし」(filter を素通り) に変わるので、文字列で書いて戻す。
    """
    from livecap_cli.engines.base_engine import EngineConfidence
    from livecap_cli.transcription.confidence_filter import FilterConfig, should_reject

    from benchmarks.longform.runner import load_segment_details

    def transcribe(audio, sample_rate):
        fake_cli.calls += 1
        confidence = EngineConfidence(avg_logprob=float("-inf"), raw={"n": float("nan")})
        return TranscriptionResult(text="区間", confidence=1.0, engine_confidence=confidence)

    monkeypatch.setattr(fake_cli, "transcribe", transcribe)
    audio_dir, out_dir, videos = _two_videos(tmp_path)
    dest = transcribe_videos(EngineSpec("qwen3asr"), videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")

    def strict(constant):
        raise AssertionError(f"not strict JSON: {constant}")

    for name in ("AAAAAAAAAAA.json", "run.json"):
        json.loads((dest / name).read_text(encoding="utf-8"), parse_constant=strict)
    record = json.loads((dest / "AAAAAAAAAAA.json").read_text(encoding="utf-8"))
    assert record["vad_segments"][0][2] == "confidence_filter:reject"
    assert record["segment_details"][0]["confidence"]["avg_logprob"] == "-inf"

    detail = load_segment_details(dest, videos)["AAAAAAAAAAA"][0]
    assert detail.confidence.avg_logprob == float("-inf") and np.isnan(detail.confidence.raw["n"])
    result = TranscriptionResult(text=detail.text, confidence=1.0, engine_confidence=detail.confidence)
    assert should_reject(result, FilterConfig(), engine_name="fake")[0] is True  # 書き起こしたときと同じ (reject)


def test_parts_are_recorded_and_the_filter_judges_each_part(tmp_path: Path, fake_cli, monkeypatch) -> None:
    """engine が区間を部分に分けて書き起こしたら、部分ごとの文・時刻・confidence も残す (#518)。

    CLI の filter は部分ごとに判定し、捨てる部分の文だけを除く。読み戻した部分で、同じ判定を計算できる。
    """
    from livecap_cli.engines.base_engine import EngineConfidence, TranscriptionPart, combine_part_confidences
    from livecap_cli.transcription.confidence_filter import FilterConfig, filter_result

    from benchmarks.longform.runner import load_segment_details

    monkeypatch.setattr(cli, "_build_file_segmenter", lambda args: (lambda audio, sr: [(0.0, 0.7), (0.7, 1.4)]))

    def transcribe(audio, sample_rate):
        fake_cli.calls += 1
        if fake_cli.calls == 2:
            return TranscriptionResult(text="区間2", confidence=1.0, engine_confidence=EngineConfidence(avg_logprob=-0.1))
        parts = (
            TranscriptionPart("ご視聴ありがとうございました", EngineConfidence(no_speech_prob=0.98), start=0.0, end=0.5),
            TranscriptionPart("こんにちは", EngineConfidence(no_speech_prob=0.05), start=0.5, end=0.7),
        )
        return TranscriptionResult(
            text="".join(p.text for p in parts), confidence=1.0, engine_confidence=combine_part_confidences(parts),
            parts=parts, part_separator="",
        )

    monkeypatch.setattr(fake_cli, "transcribe", transcribe)
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    _write_audio(audio_dir / "AAAAAAAAAAA.wav", 3.0)
    videos = [_video("AAAAAAAAAAA")]
    dest = transcribe_videos(EngineSpec("qwen3asr_large"), videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=tmp_path / "out", device="cpu")

    record = json.loads((dest / "AAAAAAAAAAA.json").read_text(encoding="utf-8"))
    # filter は 1 つ目の部分だけを捨てる (区間全体の値 0.714 なら区間ごと捨てていた)
    assert [s[2] for s in record["segments"]] == ["こんにちは", "区間2"]
    first, second = record["segment_details"]
    assert first["text"] == "ご視聴ありがとうございましたこんにちは"
    assert first["part_separator"] == ""
    assert [(p["text"], p["start"], p["end"], p["confidence"]["no_speech_prob"]) for p in first["parts"]] == [
        ("ご視聴ありがとうございました", 0.0, 0.5, 0.98),
        ("こんにちは", 0.5, 0.7, 0.05),
    ]
    assert "parts" not in second and "part_separator" not in second

    detail = load_segment_details(dest, videos)["AAAAAAAAAAA"][0]
    assert [p.text for p in detail.parts] == ["ご視聴ありがとうございました", "こんにちは"]
    result = TranscriptionResult(
        text=detail.text, confidence=1.0, engine_confidence=detail.confidence, parts=detail.parts,
        part_separator=detail.part_separator,
    )
    assert filter_result(result, FilterConfig(), engine_name="fake").text == "こんにちは"  # 書き起こしたときと同じ

    # 部分が 1 つしか無い記録は壊れている (部分は 2 つ以上のときだけ書く)
    first["parts"] = first["parts"][:1]
    (dest / "AAAAAAAAAAA.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="segment_details"):
        load_hypotheses(dest, videos)


def test_revision_1_keeps_the_settings_id_of_records_made_before_revisions_were_recorded() -> None:
    """世代 1 は識別子に入れない。世代を記録する前の記録 (書き起こし方が変わっていない engine) をそのまま再開に使える。"""
    import hashlib

    from benchmarks.longform.runner import _settings_id

    old = {"args": {"engine": "qwen3asr"}, "vad_config": {"threshold": 0.5}, "vad_backend": "silero"}
    old_formula = hashlib.sha256(json.dumps(old, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    assert _settings_id(old) == _settings_id(old | {"engine_revision": 1}) == old_formula
    assert _settings_id(old | {"engine_revision": 2}) != old_formula


def test_records_of_another_engine_revision_are_not_resumed(tmp_path: Path, fake_cli, monkeypatch) -> None:
    """引数が同じでも、engine の書き起こし方の世代が違う記録は再開に使わない (#518 の前後の WhisperS2T など)。

    同じ出力先に書き足そうとすると止まり、``force`` なら全部の動画を書き起こし直す。
    """
    from benchmarks.longform import runner

    audio_dir, out_dir, videos = _two_videos(tmp_path)
    spec = EngineSpec("qwen3asr_large")
    dest = transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert json.loads((dest / "run.json").read_text(encoding="utf-8"))["engine_revision"] == 1
    old_id = json.loads((dest / "AAAAAAAAAAA.json").read_text(encoding="utf-8"))["settings_id"]

    monkeypatch.setattr(runner, "engine_revision", lambda engine_id: 2)
    fake_cli.calls = 0
    with pytest.raises(RuntimeError, match="engine_revision"):
        transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert fake_cli.calls == 0

    transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu", force=True)
    assert fake_cli.calls == 2
    run = json.loads((dest / "run.json").read_text(encoding="utf-8"))
    assert run["engine_revision"] == 2
    assert json.loads((dest / "AAAAAAAAAAA.json").read_text(encoding="utf-8"))["settings_id"] == run["settings_id"] != old_id
    load_hypotheses(dest, videos)


def test_run_json_written_before_revisions_were_recorded_is_revision_1(tmp_path: Path, fake_cli) -> None:
    """世代を記録する前の run.json (engine_revision が無い) は世代 1 とみなし、そのまま再開する。"""
    audio_dir, out_dir, videos = _two_videos(tmp_path)
    spec = EngineSpec("qwen3asr_large")
    dest = transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    run = json.loads((dest / "run.json").read_text(encoding="utf-8"))
    del run["engine_revision"]
    (dest / "run.json").write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")
    fake_cli.calls = 0
    transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert fake_cli.calls == 0


def test_records_without_segment_details_are_redone_and_not_used_for_the_calculation(tmp_path: Path, fake_cli) -> None:
    """区間ごとの記録を足す前の記録は、同じ設定・同じ音声でも再開でやり直す (PR #514 F1)。

    閾値を変えた計算 (load_segment_details) は、記録の無い動画を名指しして止まる。採点は今までどおり読む。
    """
    from benchmarks.longform.runner import load_segment_details

    audio_dir, out_dir, videos = _two_videos(tmp_path)
    spec = EngineSpec("qwen3asr")
    dest = transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    path = dest / "AAAAAAAAAAA.json"
    old = json.loads(path.read_text(encoding="utf-8"))
    del old["segment_details"]  # 記録を足す前の形
    path.write_text(json.dumps(old), encoding="utf-8")

    assert load_hypotheses(dest, videos)["AAAAAAAAAAA"] == [(0.0, 1.4, "区間1")]  # 採点は読める
    with pytest.raises(RuntimeError, match=r"1 of 2 records .* no per-segment records \(first: AAAAAAAAAAA\)"):
        load_segment_details(dest, videos)

    fake_cli.calls = 0
    transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert fake_cli.calls == 1  # A だけをやり直した (音のある区間が 1 つ、無音は EnergyGate で落ちる)
    assert [d.outcome for d in load_segment_details(dest, videos)["AAAAAAAAAAA"]] == ["asr", "energy_gate:low_rms"]


def test_video_whose_vad_spans_do_not_match_the_results_fails(tmp_path: Path, fake_cli, monkeypatch) -> None:
    """VAD の区間と区間ごとの結果の対応が取れない動画は、成功として残さず、やり直しに回す (PR #514 F1)。"""
    # 音声 (3 秒) の外の区間は pipeline が飛ばすので、区間と結果の数が合わなくなる
    monkeypatch.setattr(cli, "_build_file_segmenter", lambda args: (lambda audio, sr: [(0.0, 1.4), (5.0, 6.0)]))
    audio_dir, out_dir, videos = _two_videos(tmp_path)
    with pytest.raises(RuntimeError, match="2 of 2 videos were not transcribed"):
        transcribe_videos(EngineSpec("qwen3asr"), videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    record = json.loads((out_dir / "qwen3asr" / "AAAAAAAAAAA.json").read_text(encoding="utf-8"))
    assert record["success"] is False and "do not match" in record["error"]
    assert record["vad_segments_mismatch"] == {"spans": 2, "outcomes": 1} and "segment_details" not in record


def test_confidence_filter_mode_from_the_environment_is_recorded(tmp_path: Path, fake_cli, monkeypatch) -> None:
    """環境変数 LIVECAP_CONFIDENCE_FILTER で変わる filter の実際の mode を記録し、違う mode の結果を混ぜない (PR #514 F3)。"""
    audio_dir, out_dir, videos = _two_videos(tmp_path)
    spec = EngineSpec.parse("qwen3asr", engine_min_rms=float("-inf"))
    monkeypatch.setenv("LIVECAP_CONFIDENCE_FILTER", "off")
    assert build_transcribe_args(spec).confidence_filter == "off"
    dest = transcribe_videos(spec, videos[:1], dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert json.loads((dest / "run.json").read_text(encoding="utf-8"))["args"]["confidence_filter"] == "off"

    monkeypatch.delenv("LIVECAP_CONFIDENCE_FILTER")
    fake_cli.calls = 0
    with pytest.raises(RuntimeError, match="different or unknown settings"):
        transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert fake_cli.calls == 0  # engine を読む前に止まる (off の記録に on の結果を足さない)


def test_gate_off_sends_every_segment_to_the_asr_and_is_saved_apart(tmp_path: Path, fake_cli) -> None:
    """EnergyGate を外すと、無音の区間も ASR に渡す。結果は既定と別の出力先に置く (#488 段階 2)。"""
    audio_dir, out_dir, videos = _two_videos(tmp_path)
    spec = EngineSpec.parse("qwen3asr", engine_min_rms=float("-inf"))
    dest = transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")

    assert dest == out_dir / "qwen3asr-gateoff"
    record = json.loads((dest / "AAAAAAAAAAA.json").read_text(encoding="utf-8"))
    assert [o for *_, o in record["vad_segments"]] == ["asr", "asr"] and record["drop_counts"] == {}
    # 音量は EnergyGate を外しても測る (閾値を変えた結果を、あとから計算するため)
    assert record["segment_details"][1]["energy_dbfs"] < -45.0
    # run.json に JSON の規格に無い値 (-Infinity) を書かない
    run_text = (dest / "run.json").read_text(encoding="utf-8")
    assert json.loads(run_text)["args"]["engine_min_rms"] == "-inf" and "Infinity" not in run_text

    fake_cli.calls = 0
    transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")  # 同じ設定なら続きから
    assert fake_cli.calls == 0
    transcribe_videos(EngineSpec("qwen3asr"), videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")  # 既定は別の出力先
    assert json.loads((out_dir / "qwen3asr" / "run.json").read_text(encoding="utf-8"))["args"]["engine_min_rms"] == -45.0


def _two_videos(tmp_path: Path) -> tuple[Path, Path, list[Yodas2Video]]:
    audio_dir, out_dir = tmp_path / "audio", tmp_path / "out"
    audio_dir.mkdir()
    for aid in ("AAAAAAAAAAA", "BBBBBBBBBBB"):
        _write_audio(audio_dir / f"{aid}.wav", 3.0)
    return audio_dir, out_dir, [_video("AAAAAAAAAAA"), _video("BBBBBBBBBBB")]


def test_resume_with_different_settings_stops_before_loading(tmp_path: Path, fake_cli) -> None:
    """CPU で途中まで書き起こした結果に、GPU の結果を混ぜない (#502 F1)。"""
    audio_dir, out_dir, videos = _two_videos(tmp_path)
    spec = EngineSpec("qwen3asr_large")
    transcribe_videos(spec, videos[:1], dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    fake_cli.calls = 0
    for todo in (videos, videos[:1]):  # 残りがあるときも、全部済んでいるときも止まる
        with pytest.raises(RuntimeError, match="different or unknown settings"):
            transcribe_videos(spec, todo, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="gpu")
    assert fake_cli.calls == 0
    # 同じ設定なら残りだけを書き起こす。--force なら設定が違っても全部やり直す
    transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert fake_cli.calls == 1
    transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="gpu", force=True)
    run = json.loads((out_dir / spec.label / "run.json").read_text(encoding="utf-8"))
    assert run["args"]["device"] == "gpu"


def test_failed_and_broken_records_are_retried(tmp_path: Path, fake_cli) -> None:
    """失敗した記録・読めない記録は、再開のときにやり直す (#502 F3)。"""
    audio_dir, out_dir, videos = _two_videos(tmp_path)
    spec = EngineSpec("qwen3asr_large")
    dest = transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    failed = json.loads((dest / "AAAAAAAAAAA.json").read_text(encoding="utf-8")) | {"success": False, "error": "boom"}
    (dest / "AAAAAAAAAAA.json").write_text(json.dumps(failed), encoding="utf-8")
    (dest / "BBBBBBBBBBB.json").write_text("{", encoding="utf-8")
    fake_cli.calls = 0
    transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert fake_cli.calls == 2
    assert all(json.loads((dest / f"{v.audio_id}.json").read_text(encoding="utf-8"))["success"] for v in videos)


def _stop_at_the_second_video(fake_cli, monkeypatch):
    """2 本目の動画の認識で止める (Ctrl+C で止めたのと同じ)。元に戻す関数を返す。"""
    original = fake_cli.transcribe
    calls = {"n": 0}

    def stop(audio, sample_rate):
        calls["n"] += 1  # 動画ごとに ASR は 1 回 (後半の無音は EnergyGate で落ちる)
        if calls["n"] > 1:
            raise KeyboardInterrupt
        return original(audio, sample_rate)

    monkeypatch.setattr(fake_cli, "transcribe", stop)
    return lambda: monkeypatch.setattr(fake_cli, "transcribe", original)


def test_interrupted_force_run_does_not_reuse_or_score_the_old_settings(tmp_path: Path, fake_cli, monkeypatch) -> None:
    """設定を変えた --force を途中で止めても、前の設定の記録を新しい設定の結果として使わない (#502 F1)。"""
    audio_dir, out_dir, videos = _two_videos(tmp_path)
    spec = EngineSpec("qwen3asr_large")
    dest = transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    restore = _stop_at_the_second_video(fake_cli, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="gpu", force=True)
    # B は CPU の記録のまま。run.json は GPU なので、混ざったまま採点しない
    with pytest.raises(RuntimeError, match="settings other than run.json"):
        load_hypotheses(dest, videos)
    # 同じ GPU の設定で続けると、CPU の記録だけをやり直す
    restore()
    fake_cli.calls = 0
    transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="gpu")
    assert fake_cli.calls == 1
    assert set(load_hypotheses(dest, videos)) == {v.audio_id for v in videos}


def test_interrupted_run_with_replaced_audio_is_not_scored(tmp_path: Path, fake_cli, monkeypatch) -> None:
    """同じ設定で音声を差し替えた --force を途中で止めても、新旧の音声の記録を混ぜて採点しない (#502 F1 の 2 回目)。"""
    audio_dir, out_dir, videos = _two_videos(tmp_path)
    spec = EngineSpec("qwen3asr_large")
    dest = transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    for v in videos:  # 2 本とも中身の違う音声にする (同じ ID、同じ設定)
        _write_audio(audio_dir / f"{v.audio_id}.wav", 2.0)
    restore = _stop_at_the_second_video(fake_cli, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu", force=True)
    # A は新しい音声、B は古い音声の記録。設定は同じでも採点しない
    with pytest.raises(RuntimeError, match="audio other than run.json"):
        load_hypotheses(dest, videos)
    # 同じコマンドで続けると B だけやり直し、採点できる
    restore()
    fake_cli.calls = 0
    transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert fake_cli.calls == 1
    assert set(load_hypotheses(dest, videos)) == {v.audio_id for v in videos}


def test_scoring_keeps_records_of_videos_outside_the_last_run(tmp_path: Path, fake_cli) -> None:
    """一部の動画だけを書き起こした実行のあとも、前の実行の記録 (同じ設定・同じ音声) は採点できる。"""
    audio_dir, out_dir, videos = _two_videos(tmp_path)
    spec = EngineSpec("qwen3asr_large")
    dest = transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    _write_audio(audio_dir / "AAAAAAAAAAA.wav", 2.0)
    transcribe_videos(spec, videos[:1], dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert set(load_hypotheses(dest, videos)) == {v.audio_id for v in videos}


def test_replaced_audio_is_transcribed_again(tmp_path: Path, fake_cli) -> None:
    """同じ ID でも音声の中身が違えば、前の記録を使わない (#502 F1)。"""
    audio_dir, out_dir, videos = _two_videos(tmp_path)
    spec = EngineSpec("qwen3asr_large")
    transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    _write_audio(audio_dir / "AAAAAAAAAAA.wav", 2.0)
    fake_cli.calls = 0
    transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert fake_cli.calls == 1


@pytest.mark.parametrize(
    ("broken", "problem"),
    [
        ({"success": True}, "duration_sec"),
        ({"segments": [[0.0, 1.0, 5]]}, "segments"),
        ({"drop_counts": None}, "drop_counts"),
        ({"vad_segments": [[0.0, "1.0", "asr"]]}, "vad_segments"),
        # 型は正しくても採点できない値 (#502 F3 の 2 回目)
        ({"duration_sec": 0}, "duration_sec"),
        ({"elapsed_sec": -1.0}, "elapsed_sec"),
        ({"segments": [[2.0, 1.0, "逆"]]}, "segments"),
        ({"drop_counts": {"energy_gate:low_rms": -1}}, "drop_counts"),
        # 区間ごとの音量と ASR の出力が、vad_segments と数・中身で対応しない (#488 段階 2)
        ({"segment_details": []}, "segment_details"),
        ({"segment_details": [{"energy_dbfs": -20.0, "text": None, "confidence": None}] * 2}, "segment_details"),
    ],
)
def test_incomplete_records_are_retried_and_not_scored(tmp_path: Path, fake_cli, broken, problem) -> None:
    """JSON として読めても、採点に要る項目・型がそろわない記録はやり直し、採点しない (#502 F3)。"""
    audio_dir, out_dir, videos = _two_videos(tmp_path)
    spec = EngineSpec("qwen3asr_large")
    dest = transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    path = dest / "AAAAAAAAAAA.json"
    record = broken if broken == {"success": True} else json.loads(path.read_text(encoding="utf-8")) | broken
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=problem):
        load_hypotheses(dest, videos)
    fake_cli.calls = 0
    transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert fake_cli.calls == 1
    load_hypotheses(dest, videos)


def test_failures_left_after_the_run_are_reported(tmp_path: Path, fake_cli, monkeypatch) -> None:
    """失敗が残ったら、成功として終えない。記録は残り、次の呼び出しでやり直す (#502 F3)。"""
    audio_dir, out_dir, videos = _two_videos(tmp_path)

    def broken(audio, sample_rate):
        raise RuntimeError("model crashed")

    monkeypatch.setattr(fake_cli, "transcribe", broken)
    with pytest.raises(RuntimeError, match="2 of 2 videos were not transcribed"):
        transcribe_videos(EngineSpec("qwen3asr"), videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    record = json.loads((out_dir / "qwen3asr" / "AAAAAAAAAAA.json").read_text(encoding="utf-8"))
    assert record["success"] is False and "model crashed" in record["error"]


def test_missing_audio_is_reported_before_loading(tmp_path: Path, fake_cli) -> None:
    with pytest.raises(FileNotFoundError, match="prepare_yodas2_audio"):
        transcribe_videos(EngineSpec("qwen3asr"), [_video("CCCCCCCCCCC")], dataset=YODAS2, audio_dir=tmp_path, out_dir=tmp_path / "o")
    assert fake_cli.calls == 0


def test_english_data_is_transcribed_in_english_and_recorded(tmp_path: Path, fake_cli, monkeypatch) -> None:
    """英語のデータは CLI の --language en で書き起こす (VAD の preset も英語のもの)。run.json にデータの名前を残す。"""
    seen: list[str] = []
    for name in ("_build_file_segmenter", "_load_engine"):
        original = getattr(cli, name)
        monkeypatch.setattr(cli, name, lambda args, original=original: (seen.append(args.language), original(args))[1])
    audio_dir, out_dir, videos = _two_videos(tmp_path)
    dipco = DATASETS["dipco"]

    dest = transcribe_videos(EngineSpec("qwen3asr"), videos, dataset=dipco, audio_dir=audio_dir, out_dir=out_dir, device="cpu")

    assert seen == ["en", "en"]
    run = json.loads((dest / "run.json").read_text(encoding="utf-8"))
    assert (run["dataset"], run["args"]["language"]) == ("dipco", "en")
    # 日本語で書き起こした結果とは設定が違うので、同じ出力先に混ぜない
    with pytest.raises(RuntimeError, match="different or unknown settings"):
        transcribe_videos(EngineSpec("qwen3asr"), videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    with pytest.raises(FileNotFoundError, match="prepare_dipco_audio"):
        transcribe_videos(EngineSpec("qwen3asr"), [_video("CCCCCCCCCCC")], dataset=dipco, audio_dir=tmp_path, out_dir=tmp_path / "o")


@pytest.mark.parametrize(
    ("dataset", "listed_sec", "rate", "expected"),
    [
        ("dipco", 60.0, RATE, "3.000 s long, but the manifest says 60.000 s"),
        ("dipco", 3.0, 44100, "not a 16000 Hz mono PCM_16 WAV"),
        ("earnings22", 60.0, RATE, "3.000 s long, but the manifest says 60.000 s"),
    ],
)
def test_english_audio_that_does_not_match_the_manifest_is_not_transcribed(
    tmp_path: Path, fake_cli, dataset: str, listed_sec: float, rate: int, expected: str
) -> None:
    """一覧で 60 秒の音声に 3 秒の WAV を置いても、書き起こして 60 秒の RTF を出さない (PR #523 F2)。"""
    sf.write(tmp_path / "CCCCCCCCCCC.wav", np.zeros(int(3.0 * rate), dtype=np.float32), rate, subtype="PCM_16")
    with pytest.raises(ValueError, match=f"do not match the manifest \\(first: CCCCCCCCCCC: {expected}.*prepare_{dataset}"):
        transcribe_videos(
            EngineSpec("qwen3asr"), [_video("CCCCCCCCCCC", listed_sec)], dataset=DATASETS[dataset],
            audio_dir=tmp_path, out_dir=tmp_path / "o",
        )
    assert fake_cli.calls == 0 and not (tmp_path / "o").exists()


def test_failed_transcription_is_not_scored_as_empty(tmp_path: Path) -> None:
    run_dir = tmp_path / "x"
    run_dir.mkdir()
    run = {"settings_id": "s1", "audio_sha256": {"DDDDDDDDDDD": "h1"}}
    (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    record = {
        "settings_id": "s1", "audio_sha256": "h1", "success": False, "error": "boom", "elapsed_sec": 1.0,
        "duration_sec": 3.0,
        "drop_counts": {}, "segments": [],
    }
    (run_dir / "DDDDDDDDDDD.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(RuntimeError, match="boom"):
        load_hypotheses(run_dir, [_video("DDDDDDDDDDD")])


def test_summary_files(tmp_path: Path, fake_cli) -> None:
    from benchmarks.common.yodas2 import Yodas2Segment

    audio_dir, out_dir = tmp_path / "audio", tmp_path / "out"
    audio_dir.mkdir()
    _write_audio(audio_dir / "EEEEEEEEEEE.wav", 3.0)
    video = Yodas2Video(
        "EEEEEEEEEEE", "test", "7", 3.0, "other", (), -20.0, "ja000", "00000001",
        (Yodas2Segment(0.0, 1.4, "区間1"),),
    )
    transcribe_videos(EngineSpec("qwen3asr"), [video], dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    summary = summarize(out_dir, ["qwen3asr"], [video], split="test", dataset=YODAS2)
    assert summary["results"]["qwen3asr"]["scores"]["fillers-notation_excluded"]["pooled"]["rate"] == 0.0
    md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "`qwen3asr`" in md and "| 7 |" in md
    assert summary["results"]["qwen3asr"]["speed"]["segment_basis"] == "vad"


def test_device_takes_the_cli_choices_only() -> None:
    """CLI の --device は auto / gpu / cpu。'cuda' は CLI が受け付けないので、入口で弾く。"""
    from benchmarks.longform.__main__ import main

    with pytest.raises(SystemExit):
        main(["transcribe", "--engine", "qwen3asr", "--device", "cuda"])
    # VAD の backend は変えるときだけ渡す (auto は既定なので選択肢に無い)
    with pytest.raises(SystemExit):
        main(["transcribe", "--engine", "qwen3asr", "--vad", "auto"])


def test_max_speech_option_changes_only_the_cap_and_the_label() -> None:
    from benchmarks.longform.runner import _with_vad_config
    from livecap_cli.vad import VADConfig, VADFileSegmenter

    spec = EngineSpec.parse("qwen3asr", max_speech_ms=20000)
    assert spec.label == "qwen3asr-max20000ms"
    assert EngineSpec.parse("whispers2t:base", max_speech_ms=10000).label == "whispers2t-base-max10000ms"
    with pytest.raises(ValueError):
        EngineSpec.parse("qwen3asr", max_speech_ms=0)

    class Backend:
        name = "fake"
        frame_size = 512

        def process(self, frame):
            return 1.0  # always speech

        def reset(self):
            pass

    from livecap_cli.vad import VADProcessor

    original = VADFileSegmenter(VADProcessor(config=VADConfig(threshold=0.3, min_silence_ms=250), backend=Backend()))
    capped = _with_vad_config(original, max_speech_ms=2000)
    assert capped._vad.config.max_speech_ms == 2000
    assert capped._vad.config.threshold == 0.3 and capped._vad.config.min_silence_ms == 250
    assert capped._vad._backend is original._vad._backend
    # 上限があると、続けて話していても 2 秒ごとに区間が切れる
    segments = capped(np.zeros(RATE * 7, dtype=np.float32), RATE)
    assert len(segments) >= 3
    assert max(end - start for start, end in segments) <= 2.1


def test_min_silence_option_merges_segments_and_is_in_the_label() -> None:
    """区間を閉じるまでの無音の長さを変えると、短い間で区間が切れなくなる。ほかの値は preset のまま (#488 段階 3)。"""
    from benchmarks.longform.runner import _with_vad_config
    from livecap_cli.vad import VADConfig, VADFileSegmenter, VADProcessor

    assert EngineSpec.parse("qwen3asr", min_silence_ms=1000).label == "qwen3asr-sil1000ms"
    assert EngineSpec.parse("qwen3asr", max_speech_ms=15000, min_silence_ms=500).label == "qwen3asr-max15000ms-sil500ms"
    with pytest.raises(ValueError):
        EngineSpec.parse("qwen3asr", min_silence_ms=0)

    class Backend:
        """1 秒話して 0.32 秒黙る、をくり返す (1 フレーム 32 ms)。"""

        name = "fake"
        frame_size = 512

        def __init__(self) -> None:
            self.frame = 0

        def process(self, frame):
            self.frame += 1
            return 1.0 if self.frame % 41 < 31 else 0.0

        def reset(self):
            self.frame = 0

    config = VADConfig(threshold=0.5, min_silence_ms=250, speech_pad_ms=64)
    original = VADFileSegmenter(VADProcessor(config=config, backend=Backend()))
    merged = _with_vad_config(original, min_silence_ms=1000)
    assert merged._vad.config.min_silence_ms == 1000
    assert (merged._vad.config.threshold, merged._vad.config.speech_pad_ms) == (0.5, 64)
    assert merged._vad.config.max_speech_ms == original._vad.config.max_speech_ms
    audio = np.zeros(RATE * 8, dtype=np.float32)
    assert len(original(audio, RATE)) >= 5  # 0.32 秒の間ごとに切れる
    assert len(merged(audio, RATE)) == 1  # 1 秒より短い間では切れない


ENV_A = {"platform": "Linux-x86_64", "python": "3.12.0", "torch": "2.9.1", "gpu": "GPU A", "device": "cuda"}
ENV_B = {"platform": "Linux-x86_64", "python": "3.12.0", "torch": "2.9.1", "gpu": "GPU B", "device": "cuda"}


def _timed_record(spans: list[list], process_secs: list[float] | None, env: dict | None = ENV_A) -> dict:
    """区間の記録と、区間ごとの処理の時間 (``None`` なら記録を足す前の形) と、測った環境を持つ動画の記録。"""
    confidence = {
        "no_speech_prob": None, "avg_logprob": -0.1, "compression_ratio": None, "token_confidence_mean": None, "raw": {},
    }
    details = []
    for n, (_, _, outcome) in enumerate(spans):
        asr_called = not outcome.startswith("energy_gate")
        detail = {
            "energy_dbfs": -20.0, "text": "はい" if asr_called else None, "confidence": confidence if asr_called else None,
        }
        if process_secs is not None:
            detail["process_sec"] = process_secs[n]
        details.append(detail)
    record = {
        "success": True, "error": None, "elapsed_sec": 1.0, "duration_sec": 10.0, "drop_counts": {},
        "segments": [[s, e, "はい"] for s, e, o in spans if o == "asr"], "vad_segments": spans, "segment_details": details,
    }
    if process_secs is not None and env is not None:
        record["timing_env"] = env
    return record


def _timed_videos(n: int) -> list[Yodas2Video]:
    from benchmarks.common.yodas2 import Yodas2Segment

    reference = (Yodas2Segment(0.0, 1.0, "はい"),)
    return [
        Yodas2Video(f"TIMEDTIMED{i}", "test", "1", 10.0, "other", (), -20.0, "ja000", "00000001", reference) for i in range(n)
    ]


def _write_label(out: Path, label: str, records: list[dict], videos: list[Yodas2Video]) -> None:
    (out / label).mkdir()
    (out / label / "run.json").write_text(json.dumps({"load_sec": 1.0}), encoding="utf-8")
    for video, record in zip(videos, records):
        (out / label / f"{video.audio_id}.json").write_text(json.dumps(record), encoding="utf-8")


def test_asr_wait_is_estimated_from_the_segment_times(tmp_path: Path) -> None:
    """ASR の結果が出るまでの待ちを、区間を閉じた時刻と区間ごとの処理の時間から推定する (#488 段階 3、PR #524 F1)。

    区間は閉じた時刻に処理を始め、前の区間の処理が終わっていなければ待つ。字幕を出した区間について、区間内の
    各時点からの待ち (区間の長さで重み付け) と、区間を閉じてからの待ち (区間ごとに 1 つ) を分けて出す。
    """
    videos = _timed_videos(1)
    spans = [[0.0, 2.0, "asr"], [2.0, 3.0, "asr"], [5.0, 6.0, "energy_gate:low_rms"], [6.0, 8.0, "asr"]]
    _write_label(tmp_path, "timed", [_timed_record(spans, [1.5, 0.5, 0.0, 0.2])], videos)
    _write_label(tmp_path, "untimed", [_timed_record(spans, None)], videos)

    results = summarize(tmp_path, ["timed", "untimed"], videos, split="test", dataset=YODAS2)["results"]

    # 結果の時刻: 1 つ目 2.0 + 1.5 = 3.5、2 つ目は 1 つ目を待って 3.5 + 0.5 = 4.0、EnergyGate の区間は字幕を出さない、
    # 4 つ目 8.0 + 0.2 = 8.2。区間内の各時点からは [1.5, 3.5]・[1.0, 2.0]・[0.2, 2.2] に一様 (重み 2・1・2)、
    # 区間を閉じてからは 1.5・1.0・0.2
    speed = results["timed"]["speed"]
    assert speed["asr_wait_from_points_sec"] == {"p50": 1.73, "p95": 3.25, "max": 3.5}
    assert speed["asr_wait_from_segment_end_sec"] == {"p50": 1.0, "p95": 1.5, "max": 1.5}
    assert speed["asr_wait_env"] == ENV_A and "asr_wait_unavailable" not in speed
    # 処理の時間の記録が無い結果には、項目ごと出さない (記録を足す前の集計の形を変えない)
    assert not any(key.startswith("asr_wait") for key in results["untimed"]["speed"])
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "## ASR の結果が出るまでの待ち (ファイルでの処理の時間からの推定、秒)" in md
    assert "| `timed` | 1.73 | 3.25 | 3.5 | 1.00 | 1.50 | 1.5 | GPU A・Linux-x86_64 |" in md
    assert "| `untimed` | — | — | — | — | — | — | 処理の時間を記録する前の結果 |" in md
    assert "実際の発話の終わりから字幕が出るまでの遅れではない" in md

    # どの結果にも処理の時間が無ければ、節を出さない
    summarize(tmp_path, ["untimed"], videos, split="test", dataset=YODAS2)
    assert "ASR の結果が出るまでの待ち" not in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_the_wait_from_points_grows_with_the_segment_but_the_wait_after_closing_does_not(tmp_path: Path) -> None:
    """区間内の各時点からの待ちは区間が長いほど大きく、区間を閉じてからの待ちは処理の時間だけ (PR #524 F1)。

    2 つを分けて出すのは、区間の長い設定が、閉じてからの遅れは同じでも、各時点からの値で不利に見えるため。
    """
    videos = _timed_videos(1)
    _write_label(tmp_path, "short", [_timed_record([[0.0, 1.0, "asr"]], [0.2])], videos)
    _write_label(tmp_path, "long", [_timed_record([[0.0, 10.0, "asr"]], [0.2])], videos)

    results = summarize(tmp_path, ["short", "long"], videos, split="test", dataset=YODAS2)["results"]

    assert results["short"]["speed"]["asr_wait_from_points_sec"]["p95"] == 1.15
    assert results["long"]["speed"]["asr_wait_from_points_sec"]["p95"] == 9.7
    for label in ("short", "long"):
        assert results[label]["speed"]["asr_wait_from_segment_end_sec"] == {"p50": 0.2, "p95": 0.2, "max": 0.2}


def test_asr_wait_is_not_shown_when_the_timings_are_mixed_or_missing(tmp_path: Path) -> None:
    """別の環境で測った時間が混ざった・環境の記録が無い・一部に時間が無い結果には、待ちを出さず理由を出す (PR #524 F2)。"""
    videos = _timed_videos(2)
    spans = [[0.0, 2.0, "asr"]]
    _write_label(tmp_path, "mixed", [_timed_record(spans, [0.5], ENV_A), _timed_record(spans, [0.5], ENV_B)], videos)
    _write_label(tmp_path, "noenv", [_timed_record(spans, [0.5], None), _timed_record(spans, [0.5], None)], videos)
    _write_label(tmp_path, "partial", [_timed_record(spans, [0.5], ENV_A), _timed_record(spans, None)], videos)
    _write_label(tmp_path, "same", [_timed_record(spans, [0.5], ENV_B), _timed_record(spans, [0.5], ENV_B)], videos)
    # 同じ GPU・同じ版でも、OS か ASR を動かした装置が違えば別の環境 (PR #524 F2)
    windows = {**ENV_A, "platform": "Windows-AMD64"}
    _write_label(tmp_path, "os", [_timed_record(spans, [0.5], ENV_A), _timed_record(spans, [0.5], windows)], videos)
    on_cpu = {**ENV_A, "device": "cpu"}
    _write_label(tmp_path, "device", [_timed_record(spans, [0.5], ENV_A), _timed_record(spans, [0.5], on_cpu)], videos)
    # 装置を記録する前の環境 (OS も無い)。値は出すが、装置は未確認と出し、見えている GPU を装置として出さない
    before = {"python": "3.12.0", "torch": "2.9.1", "gpu": "GPU A"}
    _write_label(tmp_path, "nodevice", [_timed_record(spans, [0.5], before), _timed_record(spans, [0.5], before)], videos)

    labels = ["mixed", "noenv", "partial", "same", "os", "device", "nodevice"]
    results = summarize(tmp_path, labels, videos, split="test", dataset=YODAS2)["results"]

    for label, reason in (
        ("mixed", "mixed_env"), ("noenv", "unknown_env"), ("partial", "untimed"), ("os", "mixed_env"), ("device", "mixed_env"),
    ):
        speed = results[label]["speed"]
        assert speed["asr_wait_unavailable"] == reason, label
        assert not {"asr_wait_from_points_sec", "asr_wait_from_segment_end_sec", "asr_wait_env"} & set(speed), label
    assert results["same"]["speed"]["asr_wait_env"] == ENV_B
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| `mixed` | — | — | — | — | — | — | 測った環境が違う動画が混ざっている (別の環境で再開した) |" in md
    assert "| `noenv` | — | — | — | — | — | — | 測った環境の記録が無い動画がある |" in md
    assert "| `partial` | — | — | — | — | — | — | 処理の時間の記録が無い動画・区間がある |" in md
    assert "| `same` | 1.50 | " in md
    assert results["nodevice"]["speed"]["asr_wait_env"] == before
    assert "| 実行した装置は未確認 (見えている GPU: GPU A) |" in md


def test_resuming_in_another_environment_hides_the_wait(tmp_path: Path, fake_cli, monkeypatch) -> None:
    """動画ごとの記録に測った環境を残し、別の環境で再開した結果の待ちは出さない。やり直せば出る (PR #524 F2)。"""
    from benchmarks.common.yodas2 import Yodas2Segment
    from benchmarks.longform import runner

    audio_dir, out_dir, plain = _two_videos(tmp_path)
    reference = (Yodas2Segment(0.0, 1.0, "区間"),)  # 採点に正解が要る
    videos = [Yodas2Video(v.audio_id, "test", "1", 3.0, "other", (), -20.0, "ja000", "00000001", reference) for v in plain]
    spec = EngineSpec("qwen3asr")
    monkeypatch.setattr(runner, "_engine_device", lambda engine: "cuda")
    monkeypatch.setattr(runner, "_versions", lambda: dict(ENV_A))
    dest = transcribe_videos(spec, videos[:1], dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert json.loads((dest / "AAAAAAAAAAA.json").read_text(encoding="utf-8"))["timing_env"] == ENV_A
    # 残りを別の環境で再開する。run.json はこの実行の環境に書き換わるが、前の動画の記録は環境 A のまま
    monkeypatch.setattr(runner, "_versions", lambda: dict(ENV_B))
    transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")
    assert json.loads((dest / "run.json").read_text(encoding="utf-8"))["versions"] == ENV_B
    assert json.loads((dest / "AAAAAAAAAAA.json").read_text(encoding="utf-8"))["timing_env"] == ENV_A
    speed = summarize(out_dir, [spec.label], videos, split="test", dataset=YODAS2)["results"][spec.label]["speed"]
    assert speed["asr_wait_unavailable"] == "mixed_env" and "asr_wait_from_points_sec" not in speed

    # 同じ環境で全部やり直せば出る
    transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu", force=True)
    speed = summarize(out_dir, [spec.label], videos, split="test", dataset=YODAS2)["results"][spec.label]["speed"]
    assert speed["asr_wait_env"] == ENV_B and "asr_wait_unavailable" not in speed


def test_a_cpu_run_is_shown_as_cpu_even_when_a_gpu_is_visible(tmp_path: Path, fake_cli, monkeypatch) -> None:
    """GPU が見えていても、CPU で動かした結果は、測った環境を CPU と出す (PR #524 F2)。

    見えている GPU (``gpu``) は残すが、ASR を動かした装置 (``device``) と分けて記録する。OS も残す。
    """
    import platform
    import sys
    from types import SimpleNamespace

    from benchmarks.common.yodas2 import Yodas2Segment

    cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_name=lambda index: "GPU X",
        reset_peak_memory_stats=lambda: None,
        max_memory_reserved=lambda: 0,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="2.9.1", cuda=cuda))
    fake_cli.device = "cpu"  # 選んだ装置を device に持つ engine (ReazonSpeech・WhisperS2T と同じ)
    audio_dir, out_dir, plain = _two_videos(tmp_path)
    reference = (Yodas2Segment(0.0, 1.0, "区間"),)
    videos = [Yodas2Video(v.audio_id, "test", "1", 3.0, "other", (), -20.0, "ja000", "00000001", reference) for v in plain]
    spec = EngineSpec("qwen3asr")
    dest = transcribe_videos(spec, videos, dataset=YODAS2, audio_dir=audio_dir, out_dir=out_dir, device="cpu")

    env = json.loads((dest / "AAAAAAAAAAA.json").read_text(encoding="utf-8"))["timing_env"]
    os_name = f"{platform.system()}-{platform.machine()}"
    assert (env["device"], env["gpu"], env["platform"]) == ("cpu", "GPU X", os_name)
    speed = summarize(out_dir, [spec.label], videos, split="test", dataset=YODAS2)["results"][spec.label]["speed"]
    assert speed["asr_wait_env"]["device"] == "cpu"
    row = next(line for line in (out_dir / "summary.md").read_text(encoding="utf-8").splitlines() if line.endswith(f"| CPU・{os_name} |"))
    assert "GPU X" not in row


def test_the_device_is_the_one_the_engine_chose(monkeypatch) -> None:
    """ASR を動かした装置は、engine が選んだ値から取る。分からなければ unknown (PR #524 F2)。

    torch の engine は選んだ装置を ``torch_device`` に持ち、``device`` は渡された値のまま。WhisperS2T と
    ReazonSpeech は選んだ装置を ``device`` に持つ。
    """
    from types import SimpleNamespace

    from benchmarks.longform import runner

    monkeypatch.setattr(runner, "_cuda_visible", lambda: True)
    cases = [
        (SimpleNamespace(torch_device="cuda", device=None), "cuda"),  # 自動で GPU を選んだ torch の engine
        (SimpleNamespace(torch_device="cpu", device="cuda"), "cpu"),  # 渡された値ではなく、選んだ値を見る
        (SimpleNamespace(device="cpu"), "cpu"),
        (SimpleNamespace(device="cuda"), "cuda"),
        (SimpleNamespace(device=None), "unknown"),  # 自動のまま、選んだ値を持たない
        (SimpleNamespace(device="auto"), "unknown"),
        (SimpleNamespace(), "unknown"),
    ]
    for engine, expected in cases:
        assert runner._engine_device(engine) == expected, engine
    # CUDA が見えないのに cuda なら、選んだ値ではない
    monkeypatch.setattr(runner, "_cuda_visible", lambda: False)
    assert runner._engine_device(SimpleNamespace(device="cuda")) == "unknown"
    assert runner._engine_device(SimpleNamespace(torch_device="cpu")) == "cpu"


def test_vad_stats_are_not_shown_for_part_of_the_videos(tmp_path: Path) -> None:
    """VAD の記録が一部の動画にしか無いとき、その値を全体の値に見せない (#502 F4)。"""
    from benchmarks.common.yodas2 import Yodas2Segment

    run_dir = tmp_path / "qwen3asr"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps({"load_sec": 1.0}), encoding="utf-8")
    videos = [
        Yodas2Video(aid, "test", "1", 10.0, "other", (), -20.0, "ja000", "00000001", (Yodas2Segment(0.0, 1.0, "はい"),))
        for aid in ("OLDOLDOLDOL", "NEWNEWNEWNE")
    ]
    base = {"success": True, "error": None, "elapsed_sec": 1.0, "duration_sec": 10.0, "segments": [[0.0, 1.0, "はい"]]}
    old = base | {"drop_counts": {"energy_gate:low_rms": 1}}  # 記録を足す前の結果
    new = base | {"drop_counts": {}, "vad_segments": [[0.0, 1.0, "asr"]]}
    for aid, record in zip(("OLDOLDOLDOL", "NEWNEWNEWNE"), (old, new)):
        (run_dir / f"{aid}.json").write_text(json.dumps(record), encoding="utf-8")

    speed = summarize(tmp_path, ["qwen3asr"], videos, split="test", dataset=YODAS2)["results"]["qwen3asr"]["speed"]
    assert speed["vad_coverage"] == {"recorded": 1, "mismatch": 0, "absent": 1}
    assert speed["segment_basis"] == "output" and speed["dropped_sec"] is None
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "未集計 (VAD の記録 1/2 本)" in md and "1.0 / 1 (出力)" in md

    # VAD が 1 区間も切らなかった動画も「記録あり」。全部そろえば VAD の値を出す
    (run_dir / "OLDOLDOLDOL.json").write_text(json.dumps(base | {"drop_counts": {}, "vad_segments": []}), encoding="utf-8")
    speed = summarize(tmp_path, ["qwen3asr"], videos, split="test", dataset=YODAS2)["results"]["qwen3asr"]["speed"]
    assert speed["segment_basis"] == "vad" and speed["dropped_sec"] == {}
    assert "| `qwen3asr` | なし | なし |" in (tmp_path / "summary.md").read_text(encoding="utf-8")
