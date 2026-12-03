#!/usr/bin/env python3
"""DiPCo の英語の長尺評価データの音声と書き起こしを用意する (#488)。

リポジトリにあるのは一覧 (``benchmarks/data/dipco/manifest.tsv``) と、元のファイルの SHA-256
(``benchmarks/data/dipco/sources.tsv``) だけ。この script が、Amazon の DiPCo (Zenodo 8122551、CDLA-Permissive 1.0)
の ``DipCo.tgz`` から次のものを取り出し、``tests/assets/prepared/dipco/`` に置く。

- ``<session>.wav``: 参加者 4 人の近くのマイク (close-talk) の音を足した 1 本 (16 kHz・モノラル・16 bit)。
  **音量は変えない** (足して 16 bit の範囲を超えたサンプルは切る。切った数を表示する)
- ``transcriptions/<session>.json``: その回の書き起こし (そのまま)

取り出すファイルは SHA-256 と大きさを ``sources.tsv`` と照らし、違えば止まる。``DipCo.tgz`` は 1 つのファイル
(13.4 GB) で配られているので、``--download`` では全部を落とす。取り出した音声と書き起こしは Git に入れない
(``tests/assets/prepared/`` は .gitignore に入っている)。

Usage:
    python scripts/prepare_dipco_audio.py --tgz D:/data/DipCo.tgz              # 落とし済みの DipCo.tgz から (全部)
    python scripts/prepare_dipco_audio.py --tgz D:/data/DipCo.tgz --split dev  # 調整用だけ
    python scripts/prepare_dipco_audio.py --download                           # Zenodo から落とす (13.4 GB)
    python scripts/prepare_dipco_audio.py --dry-run                            # 取り出す回と本数を出すだけ

必要なもの: ``soundfile``、``numpy`` (どちらも本体の依存)。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.common.dipco import (  # noqa: E402
    AUDIO_DIR,
    DATA_DIR,
    SPLITS,
    close_talk_member,
    load_sources,
    transcription_member,
)

DOWNLOAD_URL = "https://zenodo.org/records/8122551/files/DipCo.tgz?download=1"
RATE = 16000


def _read_manifest() -> list[dict[str, str]]:
    with open(DATA_DIR / "manifest.tsv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def download(dest: Path) -> Path:
    """``DipCo.tgz`` を落とす。途中で切れたら ``.part`` から続きを取る。"""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    start = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(DOWNLOAD_URL, headers={"Range": f"bytes={start}-"} if start else {})
    with urllib.request.urlopen(request, timeout=60) as response:
        if start and response.status != 206:  # 続きを返さない server なら最初から
            start = 0
        with open(part, "ab" if start else "wb") as fh:
            done = start
            while chunk := response.read(1 << 22):
                fh.write(chunk)
                done += len(chunk)
                print(f"\r  {done / 2**30:.2f} GiB", end="", flush=True)
    print()
    part.replace(dest)
    return dest


def _checked(data: bytes, member: str, sources: dict[str, dict[str, str]]) -> bytes:
    expected = sources[member]
    if len(data) != int(expected["bytes"]) or hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError(f"{member} in the archive differs from the DiPCo release listed in sources.tsv")
    return data


def mix(paths: list[Path], dest: Path) -> tuple[float, int]:
    """近くのマイクの WAV を足して書く。長さ (秒) と、16 bit の範囲を超えて切ったサンプルの数を返す。

    16 bit の整数のまま足すので、ffmpeg の ``amix=normalize=0`` (重みを 1 にして足し、16 bit に戻す) と同じ値になる。
    長さが違えば、短いものの後ろを無音とみなす。
    """
    import numpy as np
    import soundfile as sf

    tracks = []
    for path in paths:
        audio, rate = sf.read(path, dtype="int16", always_2d=True)
        if rate != RATE or audio.shape[1] != 1:
            raise ValueError(f"{path}: expected 16 kHz mono, got {rate} Hz x {audio.shape[1]}")
        tracks.append(audio[:, 0].astype(np.int32))
    total = np.zeros(max(len(t) for t in tracks), dtype=np.int32)
    for t in tracks:
        total[: len(t)] += t
    clipped = int(np.count_nonzero((total > 32767) | (total < -32768)))
    tmp = dest.with_suffix(".tmp.wav")
    sf.write(tmp, np.clip(total, -32768, 32767).astype(np.int16), RATE, subtype="PCM_16")
    tmp.replace(dest)
    return len(total) / RATE, clipped


def extract(archive: Path, rows: list[dict[str, str]], out_dir: Path) -> set[str]:
    """``DipCo.tgz`` を先頭から読み、要る回の近くのマイクと書き起こしを取り出す。用意できた回を返す。"""
    sources = load_sources()
    wanted: dict[str, tuple[str, str]] = {}  # 中の名前 → (回, 種類)
    for row in rows:
        session, split = row["session"], row["dipco_split"]
        wanted[transcription_member(split, session)] = (session, "json")
        for p in row["participants"].split(","):
            wanted[close_talk_member(split, session, p)] = (session, p)
    work = out_dir / "_work"
    work.mkdir(parents=True, exist_ok=True)
    (out_dir / "transcriptions").mkdir(parents=True, exist_ok=True)
    got: dict[str, set[str]] = {row["session"]: set() for row in rows}
    done: set[str] = set()
    by_session = {row["session"]: row for row in rows}
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            if member.name not in wanted or not member.isfile():
                continue
            session, kind = wanted[member.name]
            src = tar.extractfile(member)
            if src is None:
                continue
            data = _checked(src.read(), member.name, sources)
            if kind == "json":
                (out_dir / "transcriptions" / f"{session}.json").write_bytes(data)
            else:
                (work / f"{session}_{kind}.wav").write_bytes(data)
            got[session].add(kind)
            row = by_session[session]
            participants = row["participants"].split(",")
            if got[session] == {"json", *participants}:
                parts = [work / f"{session}_{p}.wav" for p in participants]
                seconds, clipped = mix(parts, out_dir / f"{session}.wav")
                for path in parts:
                    path.unlink()
                expected = float(row["duration_sec"])
                note = "" if abs(seconds - expected) < 0.01 else f"  (一覧の長さ {expected:.2f} 秒と違う)"
                print(f"  {session}: {seconds:.1f} 秒、16 bit を超えて切ったサンプル {clipped}{note}", flush=True)
                done.add(session)
                if done == set(got):
                    break
    if not any(work.iterdir()):
        work.rmdir()
    return done


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--tgz", type=Path, help="落とし済みの DipCo.tgz")
    source.add_argument("--download", action="store_true", help="DipCo.tgz を Zenodo から落とす (13.4 GB)")
    parser.add_argument("--split", choices=SPLITS, action="append", help="用意する split (複数可。既定は全部)")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR, help=f"出力先 (既定: {AUDIO_DIR})")
    parser.add_argument("--cache-dir", type=Path, help="--download の置き場所 (既定: <出力先>/_source)")
    parser.add_argument("--force", action="store_true", help="すでにある回も取り出し直す")
    parser.add_argument("--dry-run", action="store_true", help="取り出す回と長さを出すだけ")
    args = parser.parse_args()

    rows = [r for r in _read_manifest() if not args.split or r["split"] in args.split]
    out_dir: Path = args.output_dir
    todo = [
        r for r in rows
        if args.force
        or not (out_dir / f"{r['session']}.wav").exists()
        or not (out_dir / "transcriptions" / f"{r['session']}.json").exists()
    ]
    hours = sum(float(r["duration_sec"]) for r in todo) / 3600
    print(f"{len(rows)} 回のうち {len(todo)} 回 ({hours:.1f} 時間) を取り出す: {' '.join(r['session'] for r in todo)}")
    if args.dry_run or not todo:
        return 0
    if args.tgz is None and not args.download:
        parser.error("--tgz <DipCo.tgz> か --download が要る")
    archive = args.tgz or download((args.cache_dir or out_dir / "_source") / "DipCo.tgz")
    done = extract(archive, todo, out_dir)
    missing = sorted({r["session"] for r in todo} - done)
    if missing:
        print(f"DipCo.tgz から用意できなかった回: {missing}", file=sys.stderr)
        return 1
    print(f"完了: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
