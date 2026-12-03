#!/usr/bin/env python3
"""Earnings-22 subset10 の英語の長尺評価データの音声と正解を用意する (#488)。

リポジトリにあるのは一覧 (``benchmarks/data/earnings22/manifest.tsv``) だけ。この script が、Rev の GitHub
(``revdotcom/speech-datasets``、commit を固定) から次のものを取り、``tests/assets/prepared/earnings22/`` に置く。

- ``<id>.wav``: 音声 (mp3、Git LFS) を 16 kHz・モノラル・16 bit にしたもの。**音量は変えない**。mp3 の復号は
  soundfile (libsndfile) に任せる
- ``references/<id>.nlp``: 正解 (元の Earnings-22 の書き起こし、CC BY-SA 4.0)。そのまま
- ``_source/<id>.mp3``: 取ってきた mp3 (合わせて 186 MB。次に用意し直すときに使う。消してもよい。``--cache-dir`` で場所を変えられる)

取ってきたファイルは SHA-256 (と mp3 は大きさ) を一覧と照らし、違えば止まる。どれも Git に入れない
(``tests/assets/prepared/`` は .gitignore に入っている)。音声の条件は元のリポジトリに書かれていない
(``docs/guides/benchmark/english-longform-dataset.md``)。

Usage:
    python scripts/prepare_earnings22_audio.py                # 全部 (10 本、11.1 時間)
    python scripts/prepare_earnings22_audio.py --split dev    # 調整用だけ (5 本)
    python scripts/prepare_earnings22_audio.py --dry-run      # 取る本数と長さを出すだけ

必要なもの: ``soundfile`` (mp3 を読める libsndfile 1.1 以上)、``scipy``、``numpy`` (どれも本体の依存)。
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.common.audio_files import write_16k_mono  # noqa: E402
from benchmarks.common.earnings22 import (  # noqa: E402
    AUDIO_DIR,
    SOURCE_COMMIT,
    SOURCE_REPO,
    SPLITS,
    media_path,
    read_manifest,
    reference_path,
)

#: 一覧の ID は数字だけ (出力のファイル名に使う)
SAFE_ID = re.compile(r"^\d{5,10}$")


def _media_url(file_id: str) -> str:
    return f"https://media.githubusercontent.com/media/{SOURCE_REPO}/{SOURCE_COMMIT}/{media_path(file_id)}"


def _reference_url(file_id: str) -> str:
    return f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}/{reference_path(file_id)}"


def _matches(path: Path, sha256: str, size: int | None = None) -> bool:
    if not path.exists() or (size is not None and path.stat().st_size != size):
        return False
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest() == sha256


def fetch(url: str, dest: Path, sha256: str, size: int | None = None) -> Path:
    """``dest`` が一覧と同じ中身ならそのまま、違えば ``url`` から取り直す。取ったものも一覧と照らす。

    Raises:
        ValueError: 取ったファイルの SHA-256 か大きさが一覧と違う
    """
    if _matches(dest, sha256, size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as fh:
            while chunk := response.read(1 << 20):
                fh.write(chunk)
    except BaseException:
        tmp.unlink(missing_ok=True)  # 途中で切れたものを残さない
        raise
    if not _matches(tmp, sha256, size):
        tmp.unlink()
        raise ValueError(f"{url} differs from the manifest (SHA-256 or size)")
    tmp.replace(dest)
    return dest


def convert(mp3: Path, dest: Path) -> float:
    """mp3 を 16 kHz・モノラル・16 bit の WAV にする。長さ (秒) を返す。"""
    import soundfile as sf

    audio, rate = sf.read(mp3, dtype="float32", always_2d=True)
    return write_16k_mono(audio, rate, dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=SPLITS, action="append", help="用意する split (複数可。既定は全部)")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR, help=f"出力先 (既定: {AUDIO_DIR})")
    parser.add_argument("--cache-dir", type=Path, help="mp3 の置き場所 (既定: <出力先>/_source)")
    parser.add_argument("--force", action="store_true", help="すでにある WAV と正解も作り直す (mp3 は一覧と同じなら使う)")
    parser.add_argument("--dry-run", action="store_true", help="取る本数と長さを出すだけ")
    args = parser.parse_args()

    rows = [r for r in read_manifest() if not args.split or r["split"] in args.split]
    bad = [r["file_id"] for r in rows if not SAFE_ID.match(r["file_id"])]
    if bad:
        print(f"一覧に想定外の ID がある: {bad[:3]}", file=sys.stderr)
        return 2
    out_dir: Path = args.output_dir
    todo = [
        r for r in rows
        if args.force
        or not (out_dir / f"{r['file_id']}.wav").exists()
        or not _matches(out_dir / "references" / f"{r['file_id']}.nlp", r["reference_sha256"])
    ]
    hours = sum(float(r["duration_sec"]) for r in todo) / 3600
    mb = sum(int(r["media_bytes"]) for r in todo) / 1e6
    print(f"{len(rows)} 本のうち {len(todo)} 本 ({hours:.1f} 時間、mp3 は {mb:.0f} MB) を用意する ({SOURCE_REPO} {SOURCE_COMMIT[:7]})")
    if args.dry_run or not todo:
        return 0
    cache: Path = args.cache_dir or out_dir / "_source"
    for n, row in enumerate(todo, 1):
        file_id = row["file_id"]
        fetch(_reference_url(file_id), out_dir / "references" / f"{file_id}.nlp", row["reference_sha256"])
        mp3 = fetch(
            _media_url(file_id), cache / f"{file_id}.mp3", row["media_sha256"], int(row["media_bytes"])
        )
        seconds = convert(mp3, out_dir / f"{file_id}.wav")
        expected = float(row["duration_sec"])
        note = "" if abs(seconds - expected) < 0.01 else f"  (一覧の長さ {expected:.2f} 秒と違う)"
        print(f"[{n}/{len(todo)}] {file_id} ({row['country']}): {seconds:.1f} 秒{note}", flush=True)
    print(f"完了: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
