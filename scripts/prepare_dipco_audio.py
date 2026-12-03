#!/usr/bin/env python3
"""DiPCo の英語の長尺評価データの音声と書き起こしを用意する (#488)。

リポジトリにあるのは一覧 (``benchmarks/data/dipco/manifest.tsv``) と、元のファイルの SHA-256
(``benchmarks/data/dipco/sources.tsv``) だけ。この script が、Amazon の DiPCo (Zenodo 8122551、CDLA-Permissive 1.0)
の ``DipCo.tgz`` から次のものを取り出し、``tests/assets/prepared/dipco/`` に置く。

- ``<session>.wav``: 参加者 4 人の近くのマイク (close-talk) の音を足した 1 本 (16 kHz・モノラル・16 bit)。
  **音量は変えない** (足して 16 bit の範囲を超えたサンプルは切る。切った数を表示する)
- ``transcriptions/<session>.json``: その回の書き起こし (そのまま)

取り出すファイルは SHA-256 と大きさを ``sources.tsv`` と照らし、違えば止まる。``DipCo.tgz`` は 1 つのファイル
(13.4 GB) で配られているので、``--download`` では全部を落とす。落としたものは、大きさと MD5 が Zenodo の値と
合ったときだけ ``DipCo.tgz`` にする (途中で切れたら ``.part`` のまま残し、次に続きから取る)。取り出した音声と
書き起こしは Git に入れない (``tests/assets/prepared/`` は .gitignore に入っている)。

すでにある回は、音声 (16 kHz・モノラル・16 bit で、長さが一覧とサンプル数まで合う) と書き起こし (SHA-256) を
確かめ、合わなければ取り出し直す。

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
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.common.audio_files import prepared_wav_problem  # noqa: E402
from benchmarks.common.dipco import (  # noqa: E402
    AUDIO_DIR,
    DATA_DIR,
    DURATION_TOLERANCE_SEC,
    SPLITS,
    close_talk_member,
    load_sources,
    transcription_member,
)

DOWNLOAD_URL = "https://zenodo.org/records/8122551/files/DipCo.tgz?download=1"
#: ``DipCo.tgz`` の大きさと MD5 (Zenodo が公開している値。https://zenodo.org/api/records/8122551 の ``files``)
ARCHIVE_BYTES = 13_415_522_146
ARCHIVE_MD5 = "2297eb9334f3b90e02b54b708e501b24"
RATE = 16000
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


def _read_manifest() -> list[dict[str, str]]:
    with open(DATA_DIR / "manifest.tsv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(dest: Path, *, url: str = DOWNLOAD_URL, size: int = ARCHIVE_BYTES, md5: str = ARCHIVE_MD5) -> Path:
    """``DipCo.tgz`` を落とす。途中で切れたら ``.part`` から続きを取る。

    大きさと MD5 が Zenodo の値 (``size`` ``md5``) と合ったときだけ ``dest`` にする。途中で切れた応答 (読み終わっても
    例外にならないことがある) を完成品として残し、次から使い続けないため (PR #523 F3)。すでにある ``dest`` も
    大きさを照らす。続きを頼んで ``206`` が返れば、``Content-Range`` が ``.part`` の続きで、総バイト数が ``size``
    かを確かめてから足す。

    Raises:
        ValueError: すでにある ``dest`` の大きさが違う。続きの応答の範囲が ``.part`` の続きでない。落としたものの
            大きさか MD5 が違う (どれもファイルは消さない。短ければ、もう一度実行すると続きから取る)
    """
    if dest.exists():
        if dest.stat().st_size != size:
            raise ValueError(f"{dest} is {dest.stat().st_size} bytes, not {size} (DipCo.tgz); remove it and run again")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    start = part.stat().st_size if part.exists() else 0
    if start < size:
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
        with urllib.request.urlopen(request, timeout=60) as response:
            if start and response.status == 206:
                got = _CONTENT_RANGE.fullmatch((response.headers.get("Content-Range") or "").strip())
                if got is None or tuple(map(int, got.groups())) != (start, size - 1, size):
                    raise ValueError(
                        f"the resumed download covers {response.headers.get('Content-Range')!r}, "
                        f"not bytes {start}-{size - 1}/{size}; {part} is kept as it was"
                    )
            elif start:  # 続きを返さない server なら最初から
                start = 0
            with open(part, "ab" if start else "wb") as fh:
                done = start
                while chunk := response.read(1 << 22):
                    fh.write(chunk)
                    done += len(chunk)
                    print(f"\r  {done / 2**30:.2f} GiB", end="", flush=True)
        print()
    got_bytes = part.stat().st_size
    if got_bytes < size:
        raise ValueError(f"{part} is {got_bytes} of {size} bytes: the download stopped early (run again to resume)")
    if got_bytes > size:
        raise ValueError(f"{part} is {got_bytes} bytes, more than {size}; remove it and run again")
    print("  MD5 を確かめる", flush=True)
    if _md5(part) != md5:
        raise ValueError(f"{part} has the size of DipCo.tgz but not its MD5; remove it and run again")
    part.replace(dest)
    return dest


def _problem(row: dict[str, str], out_dir: Path, sources: dict[str, dict[str, str]]) -> str | None:
    """すでにある回の音声と書き起こしが、そのまま使えるか。使えれば ``None``、使えなければ理由を返す。"""
    session = row["session"]
    transcript = out_dir / "transcriptions" / f"{session}.json"
    if not transcript.is_file():
        return "transcription missing"
    expected = sources[transcription_member(row["dipco_split"], session)]["sha256"]
    if hashlib.sha256(transcript.read_bytes()).hexdigest() != expected:
        return "transcription differs from sources.tsv"
    problem = prepared_wav_problem(out_dir / f"{session}.wav", float(row["duration_sec"]), DURATION_TOLERANCE_SEC)
    return None if problem is None else f"audio {problem}"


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
    finished: set[str] = set()  # 足し終えた回 (一覧と合わなかった回も含む)
    done: set[str] = set()  # 用意できた回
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
                wav = out_dir / f"{session}.wav"
                seconds, clipped = mix(parts, wav)
                for path in parts:
                    path.unlink()
                finished.add(session)
                problem = prepared_wav_problem(wav, float(row["duration_sec"]), DURATION_TOLERANCE_SEC)
                if problem is None:
                    print(f"  {session}: {seconds:.1f} 秒、16 bit を超えて切ったサンプル {clipped}", flush=True)
                    done.add(session)
                else:  # 一覧と合わない音声を、用意できたものとして残さない
                    wav.unlink()
                    print(f"  {session}: 足した音声が一覧と合わない ({problem})", file=sys.stderr, flush=True)
                if finished == set(got):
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
    sources = load_sources()
    problems = {r["session"]: "--force" if args.force else _problem(r, out_dir, sources) for r in rows}
    todo = [r for r in rows if problems[r["session"]]]
    hours = sum(float(r["duration_sec"]) for r in todo) / 3600
    print(f"{len(rows)} 回のうち {len(todo)} 回 ({hours:.1f} 時間) を取り出す: {' '.join(r['session'] for r in todo)}")
    for r in todo:
        if (out_dir / f"{r['session']}.wav").exists() and not args.force:
            print(f"  {r['session']}: 用意したものを取り出し直す ({problems[r['session']]})")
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
