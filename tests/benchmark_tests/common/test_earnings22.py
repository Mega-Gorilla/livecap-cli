"""Earnings-22 subset10 の英語の長尺評価データ (benchmarks/data/earnings22、#488) と、その読み込みの test。

一覧が、文書に書いた決まり (5 か国から 2 本ずつ、国ごとに ID の小さい方を dev) を満たしているかも確かめる。
正解の書き起こしはリポジトリに無い (CC BY-SA 4.0) ので、読み込みは小さな作り物で確かめる。
"""

from __future__ import annotations

import collections
import hashlib
from pathlib import Path

import pytest

from benchmarks.common import earnings22
from benchmarks.common.reference_tags import UNSCORED_WORD

HEADER = "token|speaker|ts|endTs|punctuation|prepunctuation|case|tags\n"
MANIFEST_HEADER = "file_id\tsplit\tcountry\tduration_sec\tmedia_sha256\tmedia_bytes\treference_sha256\n"


def _nlp(*tokens: str) -> bytes:
    return (HEADER + "".join(f"{t}|0|||||LC|[]\n" for t in tokens)).encode("utf-8")


def _write(tmp_path: Path, raw: bytes, *, sha: str | None = None) -> tuple[Path, Path]:
    """作り物の一覧と正解を置き、(data_dir, audio_dir) を返す。"""
    data_dir, audio_dir = tmp_path / "data", tmp_path / "audio"
    (audio_dir / "references").mkdir(parents=True)
    data_dir.mkdir()
    (audio_dir / "references" / "1234567.nlp").write_bytes(raw)
    digest = sha or hashlib.sha256(raw).hexdigest()
    (data_dir / "manifest.tsv").write_text(
        MANIFEST_HEADER + f"1234567\tdev\tUK\t3600.5\t{'a' * 64}\t100\t{digest}\n", encoding="utf-8"
    )
    return data_dir, audio_dir


class TestLoadCalls:
    def test_tokens_are_joined_and_tags_become_unscored_spans_or_disappear(self, tmp_path: Path) -> None:
        raw = _nlp("Good", "morning", "<laugh>", "revenue", "grew", "<inaudible>", "Mm-hmm", "<affirmative>", "thanks")
        data_dir, audio_dir = _write(tmp_path, raw)
        (call,) = earnings22.load_calls("dev", data_dir=data_dir, audio_dir=audio_dir)
        assert (call.audio_id, call.split, call.speaker, call.duration_sec) == ("1234567", "dev", "UK", 3600.5)
        assert call.reference_parts() == [
            ("Good morning revenue grew", True),
            (UNSCORED_WORD, False),
            ("Mm-hmm thanks", True),
        ]

    def test_a_file_that_is_not_an_nlp_reference_stops(self, tmp_path: Path) -> None:
        data_dir, audio_dir = _write(tmp_path, b"word,speaker\nhello,0\n")
        with pytest.raises(ValueError, match="token\\|"):
            earnings22.load_calls(data_dir=data_dir, audio_dir=audio_dir)

    def test_an_unknown_tag_stops_when_loading(self, tmp_path: Path) -> None:
        data_dir, audio_dir = _write(tmp_path, _nlp("hello", "<cough>"))
        with pytest.raises(ValueError, match="unknown tag"):
            earnings22.load_calls(data_dir=data_dir, audio_dir=audio_dir)

    def test_a_reference_that_differs_from_the_pinned_commit_stops(self, tmp_path: Path) -> None:
        data_dir, audio_dir = _write(tmp_path, _nlp("hello"), sha="0" * 64)
        with pytest.raises(ValueError, match="SHA-256"):
            earnings22.load_calls(data_dir=data_dir, audio_dir=audio_dir)

    def test_a_missing_reference_tells_how_to_prepare_it(self, tmp_path: Path) -> None:
        data_dir, audio_dir = _write(tmp_path, _nlp("hello"))
        (audio_dir / "references" / "1234567.nlp").unlink()
        with pytest.raises(FileNotFoundError, match="prepare_earnings22_audio.py"):
            earnings22.load_calls(data_dir=data_dir, audio_dir=audio_dir)

    def test_an_unknown_split_stops(self) -> None:
        with pytest.raises(ValueError, match="unknown split"):
            earnings22.load_calls("dev_unverified")


@pytest.fixture(scope="module")
def manifest() -> list[dict[str, str]]:
    return earnings22.read_manifest()


class TestDataset:
    def test_two_calls_from_each_of_five_countries_with_the_smaller_id_in_dev(self, manifest) -> None:
        by_country = collections.defaultdict(dict)
        for row in manifest:
            by_country[row["country"]][row["split"]] = int(row["file_id"])
        assert sorted(by_country) == ["Australia", "India", "South Africa", "UK", "United States"]
        for country, pair in by_country.items():
            assert set(pair) == {"dev", "test"} and pair["dev"] < pair["test"], country
        assert by_country["United States"]["dev"] == 4474506  # 前に試した 1 本は dev (調整用) に入る

    def test_sizes_match_the_documentation(self, manifest) -> None:
        hours = {s: round(sum(float(r["duration_sec"]) for r in manifest if r["split"] == s) / 3600, 1) for s in earnings22.SPLITS}
        assert hours == {"dev": 5.7, "test": 5.4}
        assert len(manifest) == 10

    def test_every_row_pins_the_source_files(self, manifest) -> None:
        for row in manifest:
            assert row["file_id"].isdigit(), row
            assert len(row["media_sha256"]) == len(row["reference_sha256"]) == 64, row["file_id"]
            assert int(row["media_bytes"]) > 1_000_000, row["file_id"]

    def test_source_paths_are_in_the_pinned_repository_layout(self) -> None:
        assert earnings22.media_path("4474506") == "earnings22/media/4474506.mp3"
        assert earnings22.reference_path("4474506") == "earnings22/transcripts/nlp_references/4474506.nlp"
        assert len(earnings22.SOURCE_COMMIT) == 40


@pytest.mark.skipif(
    not (earnings22.AUDIO_DIR / "references").exists(),
    reason="Earnings-22 is not prepared (scripts/prepare_earnings22_audio.py)",
)
def test_the_prepared_references_load() -> None:
    calls = earnings22.load_calls()
    assert len(calls) == 10
    assert all(any(keep for _, keep in c.reference_parts()) for c in calls)
