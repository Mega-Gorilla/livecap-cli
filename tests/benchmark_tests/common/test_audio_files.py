"""用意した音声を、書き起こしに渡せるかの確かめ (``benchmarks.common.audio_files``、PR #523 F2)。

16 kHz・モノラル・16 bit の WAV で、長さが一覧と許す差の内なら使える。壊れたファイル、途中で切れたファイル、
長さの違う別の音声は使わない。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")

from benchmarks.common.audio_files import prepared_wav_problem  # noqa: E402


def _write(path: Path, frames: int, *, rate: int = 16000, channels: int = 1, subtype: str = "PCM_16") -> Path:
    sf.write(path, np.zeros((frames, channels), dtype=np.float32), rate, subtype=subtype)
    return path


def test_a_wav_of_the_listed_length_is_usable(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.wav", 48000)
    assert prepared_wav_problem(path, 3.0, 0.0) is None
    # 許す差の内なら使える (Earnings-22 の mp3 の復号の違い)
    assert prepared_wav_problem(path, 3.3, 0.5) is None


def test_a_wav_of_another_length_is_not_usable(tmp_path: Path) -> None:
    """一覧で 60 秒の回に 3 秒の音声を置いても、用意済みとして使わない (RTF の分母は一覧の長さ)。"""
    path = _write(tmp_path / "a.wav", 48000)
    assert "manifest says 60.000 s" in prepared_wav_problem(path, 60.0, 0.5)
    # 1 サンプルでも違えば使わない (DiPCo は許す差 0)
    assert prepared_wav_problem(_write(tmp_path / "b.wav", 48001), 3.0, 0.0) is not None


def test_a_cut_wav_is_not_usable(tmp_path: Path) -> None:
    """途中で切れた WAV は、ヘッダーではなく残っているサンプル数で長さを見る。"""
    path = _write(tmp_path / "a.wav", 16000)
    path.write_bytes(path.read_bytes()[: 44 + 8000])
    assert "0.250 s long" in prepared_wav_problem(path, 1.0, 0.5)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"rate": 44100}, "44100 Hz x 1"),
        ({"channels": 2}, "16000 Hz x 2"),
        ({"subtype": "FLOAT"}, "WAV FLOAT"),
    ],
)
def test_a_wav_in_another_format_is_not_usable(tmp_path: Path, kwargs: dict, expected: str) -> None:
    rate = kwargs.get("rate", 16000)
    path = _write(tmp_path / "a.wav", rate, **kwargs)
    assert expected in prepared_wav_problem(path, 1.0, 0.5)


def test_a_missing_or_unreadable_file_is_not_usable(tmp_path: Path) -> None:
    assert prepared_wav_problem(tmp_path / "none.wav", 1.0, 0.5) == "missing"
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"not audio")
    assert prepared_wav_problem(broken, 1.0, 0.5).startswith("unreadable as audio")
