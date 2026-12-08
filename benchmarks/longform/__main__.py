"""長尺の評価 (#488)。データは --dataset で選ぶ (既定: YODAS2 の日本語)。

    # 1. 音声を用意する (最終評価用だけなら --split test)
    python scripts/prepare_yodas2_audio.py --split test

    # 2. 書き起こす (CLI の transcribe と同じ部品・既定値。ASR ごとに別の process で回すとよい)
    python -m benchmarks.longform transcribe --split test --engine qwen3asr_large
    python -m benchmarks.longform transcribe --split test --engine whispers2t:large-v3

    # 3. 採点して summary.json / summary.md を書く
    python -m benchmarks.longform score --split test

    # 英語 (DiPCo と Earnings-22 は測るものが違うので、別々に書き起こして採点する)
    python scripts/prepare_dipco_audio.py --tgz <DipCo.tgz> --split dev
    python -m benchmarks.longform transcribe --dataset dipco --split dev --engine whispers2t:large-v3
    python -m benchmarks.longform score --dataset dipco --split dev
    python scripts/prepare_earnings22_audio.py --split dev
    python -m benchmarks.longform transcribe --dataset earnings22 --split dev --engine whispers2t:large-v3
    python -m benchmarks.longform score --dataset earnings22 --split dev

    # 実験: EnergyGate を外す、VAD の backend を変える (結果は '<engine>-gateoff' などに分けて保存する)
    python -m benchmarks.longform transcribe --split dev --engine qwen3asr --engine-min-rms off
    python -m benchmarks.longform transcribe --split dev --engine qwen3asr --vad silero --engine-min-rms off

    # 実験: VAD の区間の上限と、区間を閉じるまでの無音の長さを変える ('<engine>-max15000ms-sil1000ms')
    python -m benchmarks.longform transcribe --dataset earnings22 --split dev --engine qwen3asr_large \\
        --max-speech-ms 15000 --min-silence-ms 1000

    # 実時間で流して、参照発話区間の終わりから確定字幕が出るまでを測る (DiPCo。replay/summary.md)
    python -m benchmarks.longform replay --dataset dipco --split dev --engine qwen3asr_large \\
        --max-speech-ms 15000 --audio-id S02 --audio-id S09
    # 同じ音声を、GUI と同じく途中結果を受け取って流す (replay-interim/summary.md。上の replay/ と確定の区間を照らす)
    python -m benchmarks.longform replay --dataset dipco --split dev --engine qwen3asr_large \\
        --max-speech-ms 15000 --audio-id S02 --audio-id S09 --interim

    # EnergyGate を外した記録から、EnergyGate と filter の閾値を変えた結果を計算する (drops.json / drops.md。YODAS2 だけ)
    python -m benchmarks.longform drops --split dev --verify-dir <既定で書き起こした出力先> \\
        --reference-label whispers2t-large-v3-gateoff
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from livecap_cli.cli import _parse_engine_min_rms

from .datasets import DATASETS, DEFAULT_DATASET, LongformDataset
from .runner import VAD_BACKENDS

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "benchmark_results" / "longform"
#: どのデータにもある split の和 (データに無い split は、読んだあとに止める)
_ALL_SPLITS = tuple(dict.fromkeys(s for d in DATASETS.values() for s in d.splits))
#: drops が使える data (字幕の時刻と、区間の印 (表記だけ違う区間など) を使う)
_DROPS_DATASETS = ("yodas2-ja",)


def default_out_dir(dataset: LongformDataset, split: str) -> Path:
    """既定の出力先。YODAS2 日本語は ``benchmark_results/longform/<split>``、ほかは ``.../<dataset>/<split>``。"""
    return DEFAULT_OUT / dataset.out_subdir / split if dataset.out_subdir else DEFAULT_OUT / split


def _add_common(p: argparse.ArgumentParser, *, default_split: str) -> None:
    p.add_argument(
        "--dataset", choices=tuple(DATASETS), default=DEFAULT_DATASET,
        help=f"評価のデータ (既定: {DEFAULT_DATASET})。英語は dipco と earnings22 を別々に測る",
    )
    p.add_argument("--split", choices=_ALL_SPLITS, default=default_split, help="dev (調整用) か test (最終評価用)")
    p.add_argument(
        "--out-dir", type=Path, default=None,
        help=f"既定: {DEFAULT_OUT}/<split> (YODAS2 日本語)、{DEFAULT_OUT}/<dataset>/<split> (ほかのデータ)",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.longform", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("transcribe", help="CLI と同じ部品で書き起こす")
    t.add_argument("--engine", required=True, help="engine id。whispers2t は 'whispers2t:large-v3' のようにサイズを付けられる")
    _add_common(t, default_split="test")
    t.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto", help="CLI の --device と同じ (既定: auto)")
    t.add_argument("--audio-dir", type=Path, default=None, help="音声の場所 (既定: データごとの取り出し先)")
    t.add_argument("--force", action="store_true", help="書き起こし済みの音声もやり直す")
    t.add_argument(
        "--max-speech-ms", type=int, default=None,
        help="VAD の区間の長さの上限 (ミリ秒、実験用)。既定は CLI と同じ preset の値。結果は '<engine>-max<N>ms' に分けて保存する",
    )
    t.add_argument(
        "--min-silence-ms", type=int, default=None,
        help="VAD が区間を閉じるまでの無音の長さ (ミリ秒、実験用)。既定は CLI と同じ preset の値。"
        "結果は '<engine>-sil<N>ms' に分けて保存する",
    )
    t.add_argument(
        "--vad", choices=VAD_BACKENDS, default=None,
        help="VAD の backend (実験用、CLI の --vad と同じ)。その backend の、その engine 用の preset を使う。"
        "既定は CLI と同じ auto。結果は '<engine>-vad<backend>' に分けて保存する",
    )
    t.add_argument(
        "--engine-min-rms", type=_parse_engine_min_rms, default=None,
        help="EnergyGate の閾値 (dBFS、実験用、CLI の --engine-min-rms と同じ)。'off' で外す。既定は CLI と同じ。"
        "結果は '<engine>-gateoff' や '<engine>-gate-50db' に分けて保存する",
    )

    r = sub.add_parser(
        "replay",
        help="CLI の realtime と同じ部品に音声を実時間で流し、参照発話区間の終わりから確定字幕が出るまでを測る"
        " (正解に発話ごとの時刻があるデータだけ。今は DiPCo。ほかのデータは診断の値だけ)",
    )
    r.add_argument("--engine", required=True, help="engine id (transcribe と同じ)")
    _add_common(r, default_split="dev")
    r.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto", help="CLI の --device と同じ (既定: auto)")
    r.add_argument("--audio-dir", type=Path, default=None, help="音声の場所 (既定: データごとの取り出し先)")
    r.add_argument("--audio-id", action="append", required=True, help="流す音声 (くり返して複数を渡せる)")
    r.add_argument("--max-speech-ms", type=int, default=None, help="transcribe と同じ (結果は同じ label に分ける)")
    r.add_argument("--min-silence-ms", type=int, default=None, help="transcribe と同じ")
    r.add_argument(
        "--interim", action="store_true",
        help="GUI と同じく途中結果を受け取って流す (on_interim を登録する)。ASR の回数と時間を確定と途中結果に分け、"
        "途中結果の遅れを残す。結果は同じ label の replay-interim/ に書く (既定: CLI の realtime と同じく受け取らない)",
    )

    s = sub.add_parser("score", help="採点して summary.json / summary.md を書く")
    _add_common(s, default_split="test")
    s.add_argument("--labels", default=None, help="採点する ASR (カンマ区切り。既定: out-dir にあるもの全部)")

    d = sub.add_parser(
        "drops", help="EnergyGate を外した記録から、EnergyGate と filter の閾値を変えた結果を計算して drops.json / drops.md を書く",
    )
    _add_common(d, default_split="dev")
    d.add_argument("--labels", default=None, help="分析する記録 (カンマ区切り。既定: out-dir の EnergyGate を外した記録全部)")
    d.add_argument(
        "--verify-dir", type=Path, default=None,
        help="CLI の既定で書き起こした結果の出力先 (動画の一部でよい)。'<engine>-gateoff' を '<engine>' と区間ごとに照らす",
    )
    d.add_argument(
        "--reference-label", default=None,
        help="字幕の無い区間で、ほかの ASR が文を出したかを見るのに使う記録 (out-dir の label。例: whispers2t-large-v3-gateoff)",
    )

    args = parser.parse_args(argv)
    dataset = DATASETS[args.dataset]
    if args.split not in dataset.splits:
        parser.error(f"--dataset {dataset.name} has no split {args.split!r} (choose from {', '.join(dataset.splits)})")
    if args.command == "drops" and dataset.name not in _DROPS_DATASETS:
        parser.error(
            f"drops supports only {', '.join(_DROPS_DATASETS)}: it uses the caption times and the marks of the captions"
        )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = args.out_dir or default_out_dir(dataset, args.split)
    videos = dataset.load(args.split)

    if args.command == "transcribe":
        from .runner import EngineSpec, transcribe_videos

        spec = EngineSpec.parse(
            args.engine, max_speech_ms=args.max_speech_ms, vad=args.vad, engine_min_rms=args.engine_min_rms,
            min_silence_ms=args.min_silence_ms,
        )
        dest = transcribe_videos(
            spec, videos, dataset=dataset, audio_dir=args.audio_dir or dataset.audio_dir, out_dir=out_dir,
            device=args.device, force=args.force,
        )
        print(f"done: {dest}")
        return 0

    if args.command == "replay":
        from .replay import replay_dir, replay_videos, summarize_replay
        from .runner import EngineSpec

        by_id = {v.audio_id: v for v in videos}
        unknown = [a for a in args.audio_id if a not in by_id]
        if unknown:
            parser.error(f"--audio-id {unknown[0]!r} is not in {dataset.name} {args.split}")
        chosen = [by_id[a] for a in dict.fromkeys(args.audio_id)]
        spec = EngineSpec.parse(args.engine, max_speech_ms=args.max_speech_ms, min_silence_ms=args.min_silence_ms)
        replay_videos(
            spec, chosen, dataset=dataset, audio_dir=args.audio_dir or dataset.audio_dir, out_dir=out_dir,
            device=args.device, interim=args.interim,
        )
        summarize_replay(out_dir / spec.label, chosen, interim=args.interim)
        print((replay_dir(out_dir / spec.label, args.interim) / "summary.md").read_text(encoding="utf-8"))
        return 0

    if args.command == "drops":
        from .drops import analyze, gate_off_labels

        labels = args.labels.split(",") if args.labels else gate_off_labels(out_dir)
        if not labels:
            print(f"no transcriptions made with the EnergyGate off in {out_dir}", file=sys.stderr)
            return 1
        analyze(out_dir, labels, videos, split=args.split, verify_dir=args.verify_dir, reference_label=args.reference_label)
        print((out_dir / "drops.md").read_text(encoding="utf-8"))
        return 0

    from .report import summarize

    labels = args.labels.split(",") if args.labels else sorted(p.name for p in out_dir.iterdir() if (p / "run.json").exists())
    if not labels:
        print(f"no transcriptions in {out_dir}", file=sys.stderr)
        return 1
    summarize(out_dir, labels, videos, split=args.split, dataset=dataset)
    print((out_dir / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
