"""DiPCo の英語の長尺評価データ (benchmarks/data/dipco、#488) と、その読み込みの test。

一覧が、文書に書いた決まり (公式の dev / eval、4 人の近くのマイク、取り出す元の SHA-256) を満たしているかも確かめる。
書き起こしそのものはリポジトリに無いので、読み込みは小さな作り物で確かめる。
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.common import dipco
from benchmarks.common.reference_tags import UNSCORED_WORD

MANIFEST_HEADER = "session\tsplit\tdipco_split\tparticipants\tduration_sec\n"


def _utterance(speaker: str, start: str, end: str, words: str, session: str = "S99") -> dict:
    return {
        "session_id": session,
        "speaker_id": speaker,
        "words": words,
        "start_time": {"close-talk": start, "U01": start},
        "end_time": {"close-talk": end, "U01": end},
    }


def _write(tmp_path: Path, utterances: list[dict], *, sha: str | None = None) -> tuple[Path, Path]:
    """作り物の一覧・元の SHA-256・書き起こしを置き、(data_dir, audio_dir) を返す。"""
    data_dir, audio_dir = tmp_path / "data", tmp_path / "audio"
    (audio_dir / "transcriptions").mkdir(parents=True)
    data_dir.mkdir()
    raw = json.dumps(utterances).encode("utf-8")
    (audio_dir / "transcriptions" / "S99.json").write_bytes(raw)
    (data_dir / "manifest.tsv").write_text(MANIFEST_HEADER + "S99\tdev\tdev\tP01,P02,P03,P04\t60.5\n", encoding="utf-8")
    member = dipco.transcription_member("dev", "S99")
    digest = sha or hashlib.sha256(raw).hexdigest()
    (data_dir / "sources.tsv").write_text(f"member\tsha256\tbytes\n{member}\t{digest}\t{len(raw)}\n", encoding="utf-8")
    return data_dir, audio_dir


class TestLoadSessions:
    def test_utterances_are_ordered_by_close_talk_time_and_overlaps_are_kept_whole(self, tmp_path: Path) -> None:
        data_dir, audio_dir = _write(
            tmp_path,
            [
                _utterance("P02", "0:00:05.00", "0:00:07.00", "yes please"),
                _utterance("P01", "0:00:01.00", "0:00:06.00", "would you like some more wine [noise]"),
                _utterance("P03", "0:00:05.00", "0:00:06.50", "[unintelligible] me too"),
            ],
        )
        (session,) = dipco.load_sessions("dev", data_dir=data_dir, audio_dir=audio_dir)
        assert (session.audio_id, session.split, session.duration_sec, session.speaker) == ("S99", "dev", 60.5, "P01-P04")
        # 開始の順、同じなら終了の順 (P03 が P02 より先に終わる)。重なった発話も切らない
        assert [(u.speaker_id, u.start) for u in session.utterances] == [("P01", 1.0), ("P03", 5.0), ("P02", 5.0)]
        # 発話の境目では区切らず、書かれていない話し声だけ採点しない区間にする
        assert session.reference_parts() == [
            ("would you like some more wine", True),
            (UNSCORED_WORD, False),
            ("me too yes please", True),
        ]
        # 発話ごとにも同じ扱い (実時間で流して、発話の終わりの語を字幕と照らすのに使う)
        assert [u.reference_parts() for u in session.utterances] == [
            [("would you like some more wine", True)],
            [(UNSCORED_WORD, False), ("me too", True)],
            [("yes please", True)],
        ]

    def test_an_unknown_tag_stops_when_loading(self, tmp_path: Path) -> None:
        data_dir, audio_dir = _write(tmp_path, [_utterance("P01", "0:00:01.00", "0:00:02.00", "hello [cough]")])
        with pytest.raises(ValueError, match="unknown tag"):
            dipco.load_sessions(data_dir=data_dir, audio_dir=audio_dir)

    def test_a_transcription_that_differs_from_the_release_stops(self, tmp_path: Path) -> None:
        data_dir, audio_dir = _write(tmp_path, [_utterance("P01", "0:00:01.00", "0:00:02.00", "hello")], sha="0" * 64)
        with pytest.raises(ValueError, match="SHA-256"):
            dipco.load_sessions(data_dir=data_dir, audio_dir=audio_dir)

    def test_an_utterance_of_someone_not_in_the_manifest_stops(self, tmp_path: Path) -> None:
        data_dir, audio_dir = _write(tmp_path, [_utterance("P09", "0:00:01.00", "0:00:02.00", "hello")])
        with pytest.raises(ValueError, match="not in the manifest"):
            dipco.load_sessions(data_dir=data_dir, audio_dir=audio_dir)

    def test_a_missing_transcription_tells_how_to_prepare_it(self, tmp_path: Path) -> None:
        data_dir, audio_dir = _write(tmp_path, [])
        (audio_dir / "transcriptions" / "S99.json").unlink()
        with pytest.raises(FileNotFoundError, match="prepare_dipco_audio.py"):
            dipco.load_sessions(data_dir=data_dir, audio_dir=audio_dir)

    def test_an_unknown_split_stops(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="unknown split"):
            dipco.load_sessions("dev_unverified")


@pytest.fixture(scope="module")
def manifest() -> list[dict[str, str]]:
    with open(dipco.DATA_DIR / "manifest.tsv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


class TestDataset:
    def test_splits_are_the_official_dev_and_eval(self, manifest) -> None:
        by_split = {s: sorted(r["session"] for r in manifest if r["split"] == s) for s in dipco.SPLITS}
        assert by_split == {"dev": ["S02", "S04", "S05", "S09", "S10"], "test": ["S01", "S03", "S06", "S07", "S08"]}
        assert {r["dipco_split"] for r in manifest if r["split"] == "dev"} == {"dev"}
        assert {r["dipco_split"] for r in manifest if r["split"] == "test"} == {"eval"}

    def test_sizes_match_the_documentation(self, manifest) -> None:
        hours = {s: round(sum(float(r["duration_sec"]) for r in manifest if r["split"] == s) / 3600, 2) for s in dipco.SPLITS}
        assert hours == {"dev": 2.73, "test": 2.6}
        groups = {s: len({r["participants"] for r in manifest if r["split"] == s}) for s in dipco.SPLITS}
        assert groups == {"dev": 4, "test": 4}  # S09 と S10、S06 と S07 は同じ組

    def test_every_session_has_four_participants(self, manifest) -> None:
        for row in manifest:
            participants = row["participants"].split(",")
            assert len(participants) == 4 and participants == sorted(participants), row["session"]

    def test_sources_list_exactly_the_files_the_preparation_takes(self, manifest) -> None:
        wanted = set()
        for row in manifest:
            wanted.add(dipco.transcription_member(row["dipco_split"], row["session"]))
            wanted |= {dipco.close_talk_member(row["dipco_split"], row["session"], p) for p in row["participants"].split(",")}
        sources = dipco.load_sources()
        assert set(sources) == wanted
        for member, row in sources.items():
            assert len(row["sha256"]) == 64 and int(row["bytes"]) > 0, member


@pytest.mark.skipif(
    not (dipco.AUDIO_DIR / "transcriptions").exists(), reason="DiPCo is not prepared (scripts/prepare_dipco_audio.py)"
)
def test_the_prepared_transcriptions_load() -> None:
    sessions = dipco.load_sessions()
    assert len(sessions) == 10
    assert all(any(keep for _, keep in s.reference_parts()) for s in sessions)
