"""``scripts/prepare_earnings22_audio.py`` の取得と変換 (#488)。

取ってきたファイルは一覧の SHA-256 と大きさで確かめる。音声は 16 kHz・モノラル・16 bit にし、**音量は変えない**。
ネットワークは使わない (``file://`` の URL で取得を確かめる)。
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("scipy")

from benchmarks.common.earnings22 import SOURCE_COMMIT  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "prepare_earnings22_audio.py"


def _load_module():
    """Import by path: ``scripts`` is not an importable package."""
    spec = importlib.util.spec_from_file_location("_prepare_earnings22_audio", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = _load_module()


def test_urls_are_pinned_to_the_source_commit() -> None:
    assert prepare._media_url("4474506") == (
        f"https://media.githubusercontent.com/media/revdotcom/speech-datasets/{SOURCE_COMMIT}/earnings22/media/4474506.mp3"
    )
    assert prepare._reference_url("4474506") == (
        f"https://raw.githubusercontent.com/revdotcom/speech-datasets/{SOURCE_COMMIT}/"
        "earnings22/transcripts/nlp_references/4474506.nlp"
    )


def test_fetch_downloads_checks_and_reuses(tmp_path: Path) -> None:
    source = tmp_path / "remote.bin"
    source.write_bytes(b"earnings call")
    sha = hashlib.sha256(b"earnings call").hexdigest()
    dest = tmp_path / "cache" / "1.mp3"

    assert prepare.fetch(source.as_uri(), dest, sha, 13) == dest
    assert dest.read_bytes() == b"earnings call"
    # 一覧と同じ中身があれば取りにいかない (URL が無くても使える)
    assert prepare.fetch((tmp_path / "gone.bin").as_uri(), dest, sha, 13) == dest


def test_fetch_refuses_a_file_that_differs_from_the_manifest(tmp_path: Path) -> None:
    source = tmp_path / "remote.bin"
    source.write_bytes(b"something else")
    dest = tmp_path / "cache" / "1.mp3"
    with pytest.raises(ValueError, match="differs from the manifest"):
        prepare.fetch(source.as_uri(), dest, hashlib.sha256(b"earnings call").hexdigest(), 13)
    assert not dest.exists() and not list(dest.parent.iterdir())  # 途中のファイルも残さない


def test_convert_makes_16k_mono_without_changing_the_level(tmp_path: Path) -> None:
    rate = 44100
    t = np.arange(rate) / rate
    tone = (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    src = tmp_path / "call.wav"  # mp3 の復号は libsndfile に任せるので、ここでは WAV で変換を確かめる
    sf.write(src, np.stack([tone, tone], axis=1), rate, subtype="PCM_16")

    seconds = prepare.convert(src, tmp_path / "call16k.wav")

    audio, out_rate = sf.read(tmp_path / "call16k.wav", dtype="float32")
    info = sf.info(tmp_path / "call16k.wav")
    assert (out_rate, info.channels, info.subtype) == (16000, 1, "PCM_16")
    assert seconds == pytest.approx(1.0) and len(audio) == 16000
    assert np.abs(audio).max() == pytest.approx(0.25, abs=0.01)


def _prepared_call(out: Path, seconds: float) -> dict[str, str]:
    (out / "references").mkdir(parents=True)
    (out / "references" / "1234567.nlp").write_bytes(b"token|speaker\n")
    sf.write(out / "1234567.wav", np.zeros(int(seconds * 16000), dtype=np.int16), 16000, subtype="PCM_16")
    return {"file_id": "1234567", "duration_sec": "60.0", "reference_sha256": hashlib.sha256(b"token|speaker\n").hexdigest()}


def test_a_prepared_call_is_reused_only_when_audio_and_reference_match(tmp_path: Path) -> None:
    """一覧の長さと合わない WAV は作り直す。mp3 の復号の違いの分 (0.5 秒まで) は許す (PR #523 F2)。"""
    row = _prepared_call(tmp_path, 60.3)
    assert prepare._problem(row, tmp_path) is None
    sf.write(tmp_path / "1234567.wav", np.zeros(3 * 16000, dtype=np.int16), 16000, subtype="PCM_16")
    assert "audio 3.000 s long" in prepare._problem(row, tmp_path)
    (tmp_path / "references" / "1234567.nlp").write_bytes(b"other\n")
    assert prepare._problem(row, tmp_path) == "reference missing or differs from the manifest"
