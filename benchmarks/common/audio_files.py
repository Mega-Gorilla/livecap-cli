"""長尺の評価の音声を、書き起こしに渡す形 (16 kHz・モノラル・16 bit の WAV) で書く (#488)。

取り出しの script (``scripts/prepare_*_audio.py``) が使う。**音量は変えない** (元の音量の差も評価の対象)。
"""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np

__all__ = ["TARGET_RATE", "write_16k_mono"]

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
