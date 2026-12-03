"""長尺の評価の音声を、書き起こしに渡す形 (16 kHz・モノラル・16 bit の WAV) で書く (#488)。

取り出しの script (``scripts/prepare_*_audio.py``) が使う。**音量は変えない** (元の音量の差も評価の対象)。
"""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np

__all__ = ["TARGET_RATE", "prepared_wav_problem", "write_16k_mono"]

TARGET_RATE = 16000


def write_16k_mono(audio: np.ndarray, rate: int, dest: Path) -> float:
    """``audio`` (float、``(サンプル数, チャンネル数)``) を 16 kHz・モノラル・16 bit にして書く。長さ (秒) を返す。

    チャンネルは平均し、16 kHz でなければ ``resample_poly`` で変える。±1 を超えた分は切る。途中で止めても
    中途半端なファイルが残らないよう、一時ファイルに書いてから置き換える。
    """
    import soundfile as sf
    from scipy.signal import resample_poly

    mono = audio.mean(axis=1)
    if rate != TARGET_RATE:
        g = gcd(TARGET_RATE, rate)
        mono = resample_poly(mono, TARGET_RATE // g, rate // g)
    tmp = dest.with_suffix(".tmp.wav")
    sf.write(tmp, np.clip(mono, -1.0, 1.0), TARGET_RATE, subtype="PCM_16")
    tmp.replace(dest)
    return len(mono) / TARGET_RATE


def prepared_wav_problem(path: Path, expected_sec: float, tolerance_sec: float) -> str | None:
    """用意した音声が使えるかを確かめる。使えれば ``None``、使えなければ理由を返す。

    書き起こしに渡す形 (16 kHz・モノラル・16 bit の WAV) で、長さが一覧の ``expected_sec`` と ``tolerance_sec`` 秒
    以内で合えば使える。壊れたファイルや、長さの違う別の音声を、用意済みとして使い続けないため (書き起こしの RTF の
    分母は一覧の長さ。PR #523 F2)。音の中身は見ない (同じ長さの別の音声は通る)。
    """
    import soundfile as sf

    if not path.is_file():
        return "missing"
    try:
        info = sf.info(str(path))
    except RuntimeError as exc:  # 読めないファイル (soundfile.LibsndfileError は RuntimeError の子)
        return f"unreadable as audio ({exc})"
    if (info.format, info.subtype, info.samplerate, info.channels) != ("WAV", "PCM_16", TARGET_RATE, 1):
        return (
            f"not a {TARGET_RATE} Hz mono PCM_16 WAV "
            f"(got {info.format} {info.subtype}, {info.samplerate} Hz x {info.channels})"
        )
    if abs(info.frames - round(expected_sec * TARGET_RATE)) > round(tolerance_sec * TARGET_RATE):
        return (
            f"{info.frames / TARGET_RATE:.3f} s long, but the manifest says {expected_sec:.3f} s "
            f"(tolerance {tolerance_sec} s)"
        )
    return None
