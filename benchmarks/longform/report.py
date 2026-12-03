"""長尺の評価の結果をまとめる (#488)。``summary.json`` と ``summary.md`` を書く。"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Sequence

from .datasets import LongformDataset
from .recording import LongformRecording
from .runner import _read_record, load_hypotheses
from .scoring import score_engine

__all__ = ["summarize"]


def _caption_waits(record: dict) -> list[tuple[float, float]]:
    """1 本の音声で、字幕を出した区間ごとに、話した各時点から字幕が確定するまでの待ちの範囲 (秒) を返す。

    リアルタイムと同じく、区間は VAD が閉じた時刻 (区間の終わり) に処理を始め、前の区間の処理が終わって
    いなければ待つ (1 つずつ順に処理する) として、確定の時刻を出す。処理の時間は、ファイルで書き起こしたときに
    測った ``process_sec``。区間 [始め, 終わり] の各時点 t の待ちは「確定の時刻 − t」なので、
    [確定 − 終わり, 確定 − 始め] に一様に広がる。途中結果の書き起こし直しの分は入らない (#488 段階 3)。
    """
    finished = 0.0
    waits = []
    for (start, end, outcome), detail in zip(record["vad_segments"], record["segment_details"]):
        finished = max(end, finished) + detail["process_sec"]
        if outcome == "asr":
            waits.append((finished - end, finished - start))
    return waits


def _wait_quantile(waits: Sequence[tuple[float, float]], q: float) -> float:
    """待ちの範囲を、話した時間で重み付けして並べたときの ``q`` 分位 (秒)。"""
    total = sum(hi - lo for lo, hi in waits)

    def share_below(x: float) -> float:
        return sum(min(max(x - lo, 0.0), hi - lo) for lo, hi in waits) / total

    low, high = min(lo for lo, _ in waits), max(hi for _, hi in waits)
    for _ in range(50):  # 範囲 (多くて数百秒) を 2^50 に分ければ、丸める桁より十分細かい
        mid = (low + high) / 2
        if share_below(mid) < q:
            low = mid
        else:
            high = mid
    return high


def _speed(run_dir: Path, videos: Sequence[LongformRecording]) -> dict:
    elapsed = duration = 0.0
    drops: dict[str, int] = {}
    seg_secs: list[float] = []
    dropped_sec: dict[str, float] = {}
    vad_secs: list[float] = []
    # VAD の区間ごとの記録: ある (0 区間も含む) / 対応が取れなかった / 無い (記録を足す前の結果)
    coverage = {"recorded": 0, "mismatch": 0, "absent": 0}
    # 字幕が確定するまでの待ち。全部の動画の全部の区間に処理の時間 (process_sec) があるときだけ出す
    waits: list[tuple[float, float]] | None = []
    for video in videos:
        record = _read_record(run_dir / f"{video.audio_id}.json")  # load_hypotheses と同じ検査
        elapsed += record["elapsed_sec"]
        duration += record["duration_sec"]
        seg_secs += [e - s for s, e, _ in record["segments"]]
        if "vad_segments" in record:
            coverage["recorded"] += 1
            for s, e, outcome in record["vad_segments"]:
                vad_secs.append(e - s)
                if outcome not in ("asr", "empty"):
                    dropped_sec[outcome] = dropped_sec.get(outcome, 0.0) + (e - s)
            details = record.get("segment_details")
            if waits is not None and details is not None and all("process_sec" in d for d in details):
                waits += _caption_waits(record)
            else:
                waits = None
        else:
            coverage["mismatch" if "vad_segments_mismatch" in record else "absent"] += 1
            waits = None
        for reason, n in record["drop_counts"].items():
            drops[reason] = drops.get(reason, 0) + n
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    # 全部の動画に VAD の記録があるときだけ、VAD の値を使う。一部だけの値を全体の値に見せない
    full = coverage["recorded"] == len(videos)
    secs = vad_secs if full else seg_secs
    speed = {
        "rtf": elapsed / duration,
        "elapsed_sec": elapsed,
        "load_sec": run.get("load_sec"),
        "peak_gpu_reserved_mb": run.get("peak_gpu_reserved_mb"),
        "drop_counts": drops,
        # 全部に記録があれば VAD の区間 (落ちたものを含む)、無ければ ASR の出力の残った区間
        "segment_sec_median": statistics.median(secs) if secs else 0.0,
        "segment_sec_max": max(secs, default=0.0),
        "segment_basis": "vad" if full else "output",
        "vad_coverage": coverage,
        # 落ちた区間の長さの合計。全部に記録が無ければ出さない (None)
        "dropped_sec": {k: round(v, 1) for k, v in sorted(dropped_sec.items())} if full else None,
        "args": run.get("args"),
        "engine_name": run.get("engine_name"),
        # engine の書き起こし方の世代 (#518)。世代を記録する前の run.json は 1
        "engine_revision": run.get("engine_revision", 1),
        "versions": run.get("versions"),
    }
    # 記録を足す前の結果 (日本語の集計など) には、項目ごと出さない
    if waits:
        speed["caption_wait_sec"] = {
            "p50": round(_wait_quantile(waits, 0.5), 2),
            "p95": round(_wait_quantile(waits, 0.95), 2),
            "max": round(max(hi for _, hi in waits), 2),
        }
    return speed


def _pct(x: float) -> str:
    return f"{x * 100:.2f}"


def summarize(
    out_dir: Path,
    labels: Sequence[str],
    videos: Sequence[LongformRecording],
    *,
    split: str,
    dataset: LongformDataset,
) -> dict:
    """``labels`` の ASR を ``dataset`` の決まりで採点し、``out_dir/summary.json`` と ``out_dir/summary.md`` を書く。"""
    main = dataset.main_condition
    results: dict[str, dict] = {}
    for label in labels:
        run_dir = out_dir / label
        hyps = load_hypotheses(run_dir, videos)
        scores = {c.key: score_engine(videos, hyps, c, lang=dataset.language) for c in dataset.conditions}
        results[label] = {"speed": _speed(run_dir, videos), "scores": {k: s.to_dict() for k, s in scores.items()}}

    hours = sum(v.duration_sec for v in videos) / 3600
    speakers = sorted({v.speaker for v in videos})
    summary = {
        "dataset": dataset.name,
        "language": dataset.language,
        "split": split,
        "videos": len(videos),
        "speakers": len(speakers),
        "hours": round(hours, 2),
        "main_condition": main.key,
        "results": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    metric, label_s = dataset.metric, dataset.speaker_label
    extra = dataset.extra_columns
    ranked = sorted(labels, key=lambda lb: results[lb]["scores"][main.key]["pooled"]["rate"])
    lines = [
        f"# 長尺の評価: {dataset.title} `{split}` ({len(videos)} 本、{len(speakers)} {dataset.speaker_unit}、{hours:.1f} 時間)",
        "",
        f"主の値は `{main.key}` ({dataset.condition_note}) の {metric} (%)。"
        f"全体は誤りの総数 ÷ 正解の総{dataset.unit}数、{label_s}平均は{dataset.speaker_note}ごとの {metric} の平均。",
        "",
        f"| ASR | {metric} | 置換 | 脱落 | 挿入 | {label_s}平均 | "
        + "".join(f"{head} | " for head, _ in extra)
        + "RTF | 読み込み (秒) | GPU (torch, MB) | 区間の長さ (中央 / 最長, 秒) |",
        "|---|" + "---:|" * (9 + len(extra)),
    ]
    for label in ranked:
        sc = results[label]["scores"]
        p = sc[main.key]["pooled"]
        n = p["reference_length"]
        sp = results[label]["speed"]
        gpu = sp["peak_gpu_reserved_mb"]
        lines.append(
            f"| `{label}` | **{_pct(p['rate'])}** | {_pct(p['substitutions'] / n)} | {_pct(p['deletions'] / n)} | "
            f"{_pct(p['insertions'] / n)} | {_pct(sc[main.key]['speaker_mean_rate'])} | "
            + "".join(f"{_pct(sc[key]['pooled']['rate'])} | " for _, key in extra)
            + f"{sp['rtf']:.3f} | {sp['load_sec']} | "
            f"{'' if gpu is None else round(gpu)} | {sp['segment_sec_median']:.1f} / {sp['segment_sec_max']:.0f} "
            f"({'VAD' if sp['segment_basis'] == 'vad' else '出力'}) |"
        )
    heads = "".join(f"「{head}」" for head, _ in extra)
    lines += [
        "",
        (f"{heads}は、{dataset.extra_note}" if extra else "")
        + "GPU は torch が確保した量の最大で、CTranslate2 (whispers2t) や ONNX Runtime の分は数えない。"
        "区間の長さは、全部の動画に VAD の区間ごとの記録 (`vad_segments`) があれば落ちた区間も含めた VAD の区間 (VAD)、"
        "1 本でも無ければ ASR の出力の残った区間 (出力) の長さ。",
        "",
    ]
    if any("caption_wait_sec" in results[label]["speed"] for label in ranked):
        lines += ["## 字幕が確定するまでの待ち (推定、秒)", "", "| ASR | P50 | P95 | 最長 |", "|---|---:|---:|---:|"]
        for label in ranked:
            wait = results[label]["speed"].get("caption_wait_sec")
            cells = ("—",) * 3 if wait is None else (f"{wait['p50']:.2f}", f"{wait['p95']:.2f}", f"{wait['max']:.1f}")
            lines.append(f"| `{label}` | " + " | ".join(cells) + " |")
        lines += [
            "",
            "話した各時点から、その部分の字幕が確定するまでの時間を、話した時間で重み付けして並べた値。字幕を出した"
            "区間だけを数える。区間は VAD が閉じた時刻に処理を始め、前の区間の処理が終わっていなければ待つとして、"
            "ファイルで書き起こしたときの区間ごとの処理の時間 (EnergyGate・ASR・filter) から確定の時刻を出した。"
            "リアルタイムの途中結果の書き起こし直しの分は入らず、処理の時間は測った GPU で変わる。"
            "「—」は、処理の時間の記録が無い動画がある。",
            "",
        ]
    lines += [
        f"## {label_s}ごとの {metric} (`{main.key}`、%)",
        "",
        "| ASR | " + " | ".join(speakers) + " |",
        "|---|" + "---:|" * len(speakers),
    ]
    for label in ranked:
        by = results[label]["scores"][main.key]["by_speaker"]
        lines.append(f"| `{label}` | " + " | ".join(_pct(by[s]["rate"]) for s in speakers) + " |")
    lines += [
        "", "## drop の内訳 (EnergyGate / confidence filter で落ちた区間の数と、その長さの合計)", "",
        "| ASR | 区間の数 | 長さの合計 (秒) |", "|---|---|---|",
    ]
    for label in ranked:
        sp = results[label]["speed"]
        drops = sp["drop_counts"]
        secs = sp["dropped_sec"]
        cov = sp["vad_coverage"]
        if secs is None:  # 一部の動画の値を全体の値に見せない
            seconds = f"未集計 (VAD の記録 {cov['recorded']}/{len(videos)} 本"
            seconds += f"、対応が取れなかった {cov['mismatch']} 本)" if cov["mismatch"] else ")"
        else:
            seconds = ", ".join(f"{k}={v}" for k, v in secs.items()) or "なし"
        lines.append(f"| `{label}` | {', '.join(f'{k}={v}' for k, v in sorted(drops.items())) or 'なし'} | {seconds} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
