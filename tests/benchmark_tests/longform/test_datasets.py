"""長尺の評価のデータの選び方 (``--dataset``) と、英語の採点・集計 (benchmarks/longform、#488)。

日本語 (YODAS2) の集計は、英語を足す前と同じ値・同じ文面のまま (``golden/`` は足す前のコードで作った出力)。
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

pytest.importorskip("jiwer")

from benchmarks.common.dipco import DipcoSession, DipcoUtterance  # noqa: E402
from benchmarks.common.error_breakdown import ErrorCounts  # noqa: E402
from benchmarks.common.yodas2 import Yodas2Segment, Yodas2Video  # noqa: E402
from benchmarks.longform.__main__ import DEFAULT_OUT, default_out_dir, main  # noqa: E402
from benchmarks.longform.datasets import DATASETS, DEFAULT_DATASET, get_dataset  # noqa: E402
from benchmarks.longform.report import summarize  # noqa: E402
from benchmarks.longform.scoring import EN_CONDITIONS, EN_MAIN_CONDITION, score_engine  # noqa: E402

GOLDEN = Path(__file__).resolve().parent / "golden"


def _write_run(out: Path, label: str, recordings, hyps: dict[str, list[list]], *, language: str) -> None:
    """書き起こしの記録 (run.json と音声ごとの JSON) を、``transcribe`` が書く形で置く。"""
    run_dir = out / label
    run_dir.mkdir(parents=True, exist_ok=True)
    sha = {r.audio_id: r.audio_id[0].lower() * 64 for r in recordings}
    run = {
        "label": label, "engine_name": "fake", "args": {"engine": "fake", "language": language}, "vad_config": None,
        "vad_backend": None, "settings_id": "0123456789abcdef", "audio_sha256": sha,
        "load_sec": 1.5, "peak_gpu_reserved_mb": 100.0, "versions": {"python": "3.11"},
    }
    (run_dir / "run.json").write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")
    for r in recordings:
        segs = hyps[r.audio_id]
        record = {
            "audio_id": r.audio_id, "label": label, "settings_id": run["settings_id"], "audio_sha256": sha[r.audio_id],
            "success": True, "error": None, "elapsed_sec": 6.0, "duration_sec": r.duration_sec, "rtf": 6.0 / r.duration_sec,
            "drop_counts": {"confidence_filter:reject": 1}, "segments": segs,
            "vad_segments": [[s, e, "asr"] for s, e, _ in segs] + [[9.0, 9.5, "confidence_filter:reject"]],
        }
        (run_dir / f"{r.audio_id}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


class TestRegistry:
    def test_datasets_and_their_languages(self) -> None:
        assert DEFAULT_DATASET == "yodas2-ja"
        assert {n: (d.language, d.metric, d.unit) for n, d in DATASETS.items()} == {
            "yodas2-ja": ("ja", "CER", "文字"),
            "dipco": ("en", "WER", "語"),
            "earnings22": ("en", "WER", "語"),
        }
        assert DATASETS["dipco"].main_condition == DATASETS["earnings22"].main_condition == EN_MAIN_CONDITION
        assert DATASETS["yodas2-ja"].main_condition.key == "fillers-notation_excluded"
        # 英語の主の値は、書かれていない話し声の印に接する挿入も数える。数えない値も並べる (PR #523 F1)
        assert [c.key for c in EN_CONDITIONS] == ["plain-strict", "plain"]
        assert [key for _, key in DATASETS["dipco"].extra_columns] == ["plain"]

    def test_prepared_audio_is_checked_only_where_the_manifest_length_is_exact(self) -> None:
        """DiPCo はサンプル数まで、Earnings-22 は mp3 の復号の違いの分まで。YODAS2 は確かめない (PR #523 F2)。"""
        assert {n: d.duration_tolerance_sec for n, d in DATASETS.items()} == {
            "yodas2-ja": None, "dipco": 0.0, "earnings22": 0.5,
        }

    def test_unknown_names_and_splits_stop(self) -> None:
        with pytest.raises(ValueError, match="unknown dataset"):
            get_dataset("ami")
        with pytest.raises(ValueError, match="no split"):
            DATASETS["dipco"].load("dev_unverified")

    def test_default_output_keeps_the_japanese_place(self) -> None:
        assert default_out_dir(DATASETS["yodas2-ja"], "dev") == DEFAULT_OUT / "dev"
        assert default_out_dir(DATASETS["dipco"], "dev") == DEFAULT_OUT / "dipco" / "dev"
        assert default_out_dir(DATASETS["earnings22"], "test") == DEFAULT_OUT / "earnings22" / "test"


class TestCli:
    def test_a_split_the_dataset_does_not_have_stops(self, capsys) -> None:
        with pytest.raises(SystemExit):
            main(["score", "--dataset", "dipco", "--split", "dev_unverified"])
        assert "has no split 'dev_unverified'" in capsys.readouterr().err

    def test_drops_is_only_for_yodas2(self, capsys) -> None:
        """drops は字幕の時刻と区間の印を使うので、英語のデータでは使えない。"""
        with pytest.raises(SystemExit):
            main(["drops", "--dataset", "earnings22", "--split", "dev"])
        assert "drops supports only yodas2-ja" in capsys.readouterr().err

    def test_score_uses_the_dataset_and_its_default_output(self, tmp_path: Path, monkeypatch, capsys) -> None:
        import benchmarks.longform.__main__ as entry

        session = _session("S90", [(0.0, 2.0, "P01", "hello there")])
        dataset = DATASETS["dipco"]
        monkeypatch.setattr(entry, "DEFAULT_OUT", tmp_path)
        monkeypatch.setitem(DATASETS, "dipco", dataclasses.replace(dataset, loader=lambda split: [session]))
        _write_run(tmp_path / "dipco" / "dev", "fake-asr", [session], {"S90": [[0.0, 2.0, "Hello there!"]]}, language="en")

        assert main(["score", "--dataset", "dipco", "--split", "dev"]) == 0

        summary = json.loads((tmp_path / "dipco" / "dev" / "summary.json").read_text(encoding="utf-8"))
        assert (summary["dataset"], summary["language"], summary["split"]) == ("dipco", "en", "dev")
        assert summary["results"]["fake-asr"]["scores"]["plain-strict"]["pooled"]["rate"] == 0.0
        assert "WER" in capsys.readouterr().out


def _session(audio_id: str, utterances: list[tuple[float, float, str, str]], participants=("P01", "P02", "P03", "P04")):
    return DipcoSession(
        audio_id, "dev", "dev", tuple(participants), 60.0, tuple(DipcoUtterance(*u) for u in utterances)
    )


class TestEnglishScoring:
    def test_wer_counts_words_and_skips_unscored_speech(self) -> None:
        session = _session("S90", [(0.0, 3.0, "P01", "we expect [unintelligible] growth"), (3.0, 5.0, "P02", "twenty five percent")])
        hyp = {"S90": [(0.0, 3.0, "We expect strong growth."), (3.0, 5.0, "Twenty-five per cent.")]}
        score = score_engine([session], hyp, EN_MAIN_CONDITION, lang="en")
        # 書かれていない話し声に当たった "strong" は数えない。数の書き方の違いは Whisper の英語の正規化がそろえる
        assert score.pooled == ErrorCounts(reference_length=4)
        wrong = {"S90": [(0.0, 3.0, "we expect growth"), (3.0, 5.0, "twenty percent")]}
        assert score_engine([session], wrong, EN_MAIN_CONDITION, lang="en").pooled == ErrorCounts(
            substitutions=1, reference_length=4
        )

    def test_insertions_at_another_time_are_counted_even_next_to_unscored_speech(self) -> None:
        """印とは別の時刻に出た余分な語は、文の上で印の隣に並んでも、主の値では数える (PR #523 F1)。

        書かれていない話し声は 4〜5 秒、ASR が誤って出した 50 語は 2〜3 秒。時刻を見ない突き合わせでは、50 語が印の
        隣に並ぶ。印は 1 語として扱うので、1 語は印に当たって数えず、残りの 49 語を挿入として数える。
        """
        session = _session(
            "S90", [(0.0, 2.0, "P01", "hello there everyone"), (4.0, 5.0, "P02", "[unintelligible]"), (6.0, 8.0, "P01", "good night")]
        )
        hyp = {"S90": [(0.0, 2.0, "Hello there, everyone."), (2.0, 3.0, "wrong " * 50), (6.0, 8.0, "Good night.")]}
        main, lenient = (score_engine([session], hyp, c, lang="en").pooled for c in EN_CONDITIONS)
        assert main == ErrorCounts(insertions=49, reference_length=5)
        assert lenient == ErrorCounts(reference_length=5)  # 印に接する挿入を数えない値は、上限なく数えない
        # ASR が印の話し声に何も出さなければ、どちらも誤りにしない
        quiet = {"S90": [(0.0, 2.0, "Hello there, everyone."), (6.0, 8.0, "Good night.")]}
        assert {score_engine([session], quiet, c, lang="en").pooled for c in EN_CONDITIONS} == {ErrorCounts(reference_length=5)}

    def test_english_summary_reports_wer_by_group(self, tmp_path: Path) -> None:
        a = _session("S90", [(0.0, 2.0, "P01", "good evening everyone")])
        b = _session("S91", [(0.0, 2.0, "P05", "thank you very much")], participants=("P05", "P06", "P07", "P08"))
        _write_run(
            tmp_path, "fake-asr", [a, b],
            {"S90": [[0.0, 2.0, "Good evening, everyone."]], "S91": [[0.0, 2.0, "Thank you so much."]]},
            language="en",
        )
        summary = summarize(tmp_path, ["fake-asr"], [a, b], split="dev", dataset=DATASETS["dipco"])

        assert (summary["dataset"], summary["language"], summary["main_condition"]) == ("dipco", "en", "plain-strict")
        scores = summary["results"]["fake-asr"]["scores"]
        assert list(scores) == ["plain-strict", "plain"]
        assert scores["plain-strict"]["pooled"]["rate"] == scores["plain"]["pooled"]["rate"] == pytest.approx(1 / 7)
        assert scores["plain-strict"]["by_speaker"]["P05-P08"]["rate"] == pytest.approx(1 / 4)
        md = (tmp_path / "summary.md").read_text(encoding="utf-8")
        assert md.startswith("# 長尺の評価: DiPCo 英語 (近くのマイクを足した音声) `dev` (2 本、2 組、")
        assert "| ASR | WER | 置換 | 脱落 | 挿入 | 組平均 | 印の隣の挿入を数えない | RTF |" in md
        assert "## 組ごとの WER (`plain-strict`、%)" in md and "| P01-P04 | P05-P08 |" in md
        assert "正解の総語数" in md and "印のところで余分に出た語は挿入として数える" in md
        assert "数字をそろえる" not in md and "CER" not in md


def test_japanese_summary_is_unchanged(tmp_path: Path) -> None:
    """日本語の summary.md は英語を足す前と同じ文面、summary.json は足した 2 つの key のほかは同じ値。"""
    videos = [
        Yodas2Video("A", "dev", "1", 120.0, "other", (), -20.0, "ja000", "00000001", (
            Yodas2Segment(0.0, 2.0, "今日はいい天気です", "ok"),
            Yodas2Segment(2.0, 4.0, "ギットハブ", "notation"),
            Yodas2Segment(4.0, 6.0, "えっと散歩に行きます", "ok"),
            Yodas2Segment(6.0, 8.0, "聞き取れない", "excluded"),
        )),
        Yodas2Video("B", "dev", "2", 60.0, "other", (), -25.0, "ja000", "00000002", (
            Yodas2Segment(0.0, 3.0, "3つのりんごを買いました", "ok"),
            Yodas2Segment(3.0, 5.0, "出来ることをします", "ok"),
        )),
    ]
    hyps = {
        "A": [[0.0, 2.1, "今日はいい天気"], [2.1, 4.0, "GitHub"], [4.0, 6.0, "散歩に行きます"], [6.0, 8.0, "なにか"]],
        "B": [[0.0, 3.0, "三つのリンゴを買いました"], [3.0, 5.0, "できることをします"]],
    }
    _write_run(tmp_path, "fake-asr", videos, hyps, language="ja")

    summary = summarize(tmp_path, ["fake-asr"], videos, split="dev", dataset=DATASETS["yodas2-ja"])

    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert md == (GOLDEN / "yodas2_ja_summary.md").read_text(encoding="utf-8")
    golden = json.loads((GOLDEN / "yodas2_ja_summary.json").read_text(encoding="utf-8"))
    assert (summary.pop("dataset"), summary.pop("language")) == ("yodas2-ja", "ja")
    assert summary == golden
    written = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert {k: v for k, v in written.items() if k not in ("dataset", "language")} == golden
