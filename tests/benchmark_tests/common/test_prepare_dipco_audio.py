"""``scripts/prepare_dipco_audio.py`` の取り出しと、近くのマイクの音を足す処理 (#488)。

**音量は変えない** (4 人の近くのマイクを 16 bit の整数のまま足し、範囲を超えた分だけ切る)。ネットワークは使わない。
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")

from benchmarks.common.dipco import close_talk_member, transcription_member  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "prepare_dipco_audio.py"


def _load_module():
    """Import by path: ``scripts`` is not an importable package."""
    spec = importlib.util.spec_from_file_location("_prepare_dipco_audio", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = _load_module()


def _wav(samples: np.ndarray, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples.astype(np.int16), rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_mix_adds_the_integers_and_clips_only_what_overflows(tmp_path: Path) -> None:
    tracks = [
        np.array([1000, 30000, -30000, 5], dtype=np.int16),
        np.array([2000, 30000, -30000], dtype=np.int16),  # 短いものの後ろは無音とみなす
    ]
    paths = []
    for n, t in enumerate(tracks):
        paths.append(tmp_path / f"p{n}.wav")
        paths[-1].write_bytes(_wav(t))
    seconds, clipped = prepare.mix(paths, tmp_path / "mix.wav")
    mixed, rate = sf.read(tmp_path / "mix.wav", dtype="int16")
    assert rate == 16000 and seconds == 4 / 16000
    assert mixed.tolist() == [3000, 32767, -32768, 5]
    assert clipped == 2


def test_mix_refuses_audio_that_is_not_16k_mono(tmp_path: Path) -> None:
    path = tmp_path / "p.wav"
    path.write_bytes(_wav(np.zeros(10), rate=48000))
    with pytest.raises(ValueError, match="16 kHz mono"):
        prepare.mix([path], tmp_path / "mix.wav")


def test_extract_takes_only_the_listed_files_checks_them_and_mixes_each_session(tmp_path: Path, monkeypatch) -> None:
    participants = ["P01", "P02", "P03", "P04"]
    transcript = json.dumps([{"session_id": "S99", "speaker_id": "P01", "words": "hi"}]).encode("utf-8")
    members = {transcription_member("dev", "S99"): transcript}
    for n, p in enumerate(participants):
        members[close_talk_member("dev", "S99", p)] = _wav(np.full(160, 100 * (n + 1)))
    far_field = "Dipco/audio/dev/S99_U01.CH1.wav"
    archive = tmp_path / "DipCo.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, data in {**members, far_field: _wav(np.zeros(160))}.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    sources = {m: {"sha256": hashlib.sha256(d).hexdigest(), "bytes": str(len(d))} for m, d in members.items()}
    monkeypatch.setattr(prepare, "load_sources", lambda: sources)
    row = {"session": "S99", "split": "dev", "dipco_split": "dev", "participants": ",".join(participants), "duration_sec": "0.01"}
    out = tmp_path / "out"

    assert prepare.extract(archive, [row], out) == {"S99"}

    assert sorted(p.name for p in out.iterdir()) == ["S99.wav", "transcriptions"]  # 作業用の WAV は残さない
    assert (out / "transcriptions" / "S99.json").read_bytes() == transcript
    mixed, _ = sf.read(out / "S99.wav", dtype="int16")
    assert mixed.tolist() == [1000] * 160  # 100 + 200 + 300 + 400、音量は変えない

    # 元の版と違うファイルなら止まる
    sources[close_talk_member("dev", "S99", "P02")]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sources.tsv"):
        prepare.extract(archive, [row], tmp_path / "again")
