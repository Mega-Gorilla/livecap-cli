"""``scripts/prepare_dipco_audio.py`` の取り出しと、近くのマイクの音を足す処理 (#488)。

**音量は変えない** (4 人の近くのマイクを 16 bit の整数のまま足し、範囲を超えた分だけ切る)。ネットワークは使わない
(``DipCo.tgz`` を落とす処理は、標準ライブラリの HTTP 応答をメモリの上で作って確かめる)。
"""

from __future__ import annotations

import hashlib
import http.client
import importlib.util
import io
import json
import sys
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


def test_extract_does_not_keep_a_mix_whose_length_differs_from_the_manifest(tmp_path: Path, monkeypatch) -> None:
    participants = ["P01", "P02", "P03", "P04"]
    members = {transcription_member("dev", "S99"): b"[]"}
    for p in participants:
        members[close_talk_member("dev", "S99", p)] = _wav(np.full(160, 100))
    archive = tmp_path / "DipCo.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    sources = {m: {"sha256": hashlib.sha256(d).hexdigest(), "bytes": str(len(d))} for m, d in members.items()}
    monkeypatch.setattr(prepare, "load_sources", lambda: sources)
    row = {"session": "S99", "split": "dev", "dipco_split": "dev", "participants": ",".join(participants), "duration_sec": "0.02"}
    out = tmp_path / "out"

    assert prepare.extract(archive, [row], out) == set()  # 一覧は 0.02 秒、足した音声は 0.01 秒
    assert not (out / "S99.wav").exists()


# --- すでにある回を使うか (PR #523 F2)


def _prepared_session(out: Path, seconds: float) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    (out / "transcriptions").mkdir(parents=True)
    (out / "transcriptions" / "S99.json").write_bytes(b"[]")
    (out / "S99.wav").write_bytes(_wav(np.zeros(int(seconds * 16000))))
    sources = {transcription_member("dev", "S99"): {"sha256": hashlib.sha256(b"[]").hexdigest(), "bytes": "2"}}
    row = {"session": "S99", "split": "dev", "dipco_split": "dev", "participants": "P01,P02,P03,P04", "duration_sec": "60.0"}
    return row, sources


def test_a_prepared_session_is_reused_only_when_audio_and_transcription_match(tmp_path: Path) -> None:
    row, sources = _prepared_session(tmp_path, 60.0)
    assert prepare._problem(row, tmp_path, sources) is None
    (tmp_path / "S99.wav").write_bytes(_wav(np.zeros(3 * 16000)))  # 一覧は 60 秒、置いてあるのは 3 秒
    assert "audio 3.000 s long" in prepare._problem(row, tmp_path, sources)
    (tmp_path / "transcriptions" / "S99.json").write_bytes(b"[{}]")
    assert prepare._problem(row, tmp_path, sources) == "transcription differs from sources.tsv"


def test_main_extracts_again_a_session_whose_audio_does_not_match(tmp_path: Path, monkeypatch, capsys) -> None:
    row, sources = _prepared_session(tmp_path, 3.0)
    monkeypatch.setattr(prepare, "_read_manifest", lambda: [row])
    monkeypatch.setattr(prepare, "load_sources", lambda: sources)
    monkeypatch.setattr(sys, "argv", ["prepare_dipco_audio.py", "--output-dir", str(tmp_path), "--dry-run"])

    assert prepare.main() == 0

    out = capsys.readouterr().out
    assert "1 回のうち 1 回" in out and "S99: 用意したものを取り出し直す (audio 3.000 s long" in out


# --- DipCo.tgz を落とす (PR #523 F3)

BODY = bytes(range(100))


class _Socket:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def makefile(self, *args, **kwargs):
        return io.BytesIO(self._data)


def _response(status: str, headers: dict[str, str], body: bytes) -> http.client.HTTPResponse:
    """標準ライブラリの HTTP 応答 (``Content-Length`` より短い本文は、読み終わっても例外にならない)。"""
    head = f"HTTP/1.1 {status}\r\n" + "".join(f"{k}: {v}\r\n" for k, v in headers.items()) + "\r\n"
    response = http.client.HTTPResponse(_Socket(head.encode("latin-1") + body))
    response.begin()
    return response


@pytest.fixture
def server(monkeypatch):
    """``urlopen`` を差し替える。``replies`` に積んだ応答を順に返し、頼まれた ``Range`` を ``ranges`` に残す。"""

    class Server:
        replies: list[http.client.HTTPResponse] = []
        ranges: list[str | None] = []

    def urlopen(request, timeout=None):
        Server.ranges.append(request.get_header("Range"))
        return Server.replies.pop(0)

    monkeypatch.setattr(prepare.urllib.request, "urlopen", urlopen)
    return Server


def _download(dest: Path) -> Path:
    return prepare.download(dest, url="https://example.invalid/DipCo.tgz", size=100, md5=hashlib.md5(BODY).hexdigest())


def test_a_short_download_stays_part_and_resumes(tmp_path: Path, server) -> None:
    dest = tmp_path / "DipCo.tgz"
    part = tmp_path / "DipCo.tgz.part"
    server.replies.append(_response("200 OK", {"Content-Length": "100"}, BODY[:5]))  # 5 バイトで切れる

    with pytest.raises(ValueError, match="5 of 100 bytes"):
        _download(dest)
    assert not dest.exists() and part.read_bytes() == BODY[:5]  # 完成品にしない

    server.replies.append(_response("206 Partial Content", {"Content-Range": "bytes 5-99/100", "Content-Length": "95"}, BODY[5:]))
    assert _download(dest) == dest
    assert server.ranges == [None, "bytes=5-"]
    assert dest.read_bytes() == BODY and not part.exists()
    assert _download(dest) == dest and len(server.ranges) == 2  # 完成品は落とし直さない


@pytest.mark.parametrize("content_range", ["bytes 0-99/100", "bytes 5-99/200", "bytes 5-98/100", None])
def test_a_resume_that_does_not_continue_the_part_is_refused(tmp_path: Path, server, content_range) -> None:
    part = tmp_path / "DipCo.tgz.part"
    part.write_bytes(BODY[:5])
    headers = {"Content-Length": "95"} | ({"Content-Range": content_range} if content_range else {})
    server.replies.append(_response("206 Partial Content", headers, BODY[5:]))

    with pytest.raises(ValueError, match="not bytes 5-99/100"):
        _download(tmp_path / "DipCo.tgz")
    assert part.read_bytes() == BODY[:5]  # 足さない


def test_a_server_that_ignores_the_range_starts_over(tmp_path: Path, server) -> None:
    (tmp_path / "DipCo.tgz.part").write_bytes(b"x" * 5)
    server.replies.append(_response("200 OK", {"Content-Length": "100"}, BODY))
    assert _download(tmp_path / "DipCo.tgz").read_bytes() == BODY


def test_a_download_with_another_md5_is_not_kept_as_the_archive(tmp_path: Path, server) -> None:
    server.replies.append(_response("200 OK", {"Content-Length": "100"}, bytes(100)))
    with pytest.raises(ValueError, match="not its MD5"):
        _download(tmp_path / "DipCo.tgz")
    assert not (tmp_path / "DipCo.tgz").exists()


def test_an_existing_archive_of_another_size_is_refused(tmp_path: Path, server) -> None:
    (tmp_path / "DipCo.tgz").write_bytes(BODY[:5])
    with pytest.raises(ValueError, match="remove it"):
        _download(tmp_path / "DipCo.tgz")
    assert server.ranges == []


def test_the_pinned_archive_is_the_zenodo_release() -> None:
    assert (prepare.ARCHIVE_BYTES, prepare.ARCHIVE_MD5) == (13_415_522_146, "2297eb9334f3b90e02b54b708e501b24")
