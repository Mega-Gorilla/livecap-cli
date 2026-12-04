"""長尺の評価の結果をまとめる (#488)。``summary.json`` と ``summary.md`` を書く。"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Sequence

from .datasets import LongformDataset
from .recording import LongformRecording
from .runner import _read_record, load_hypotheses
from .scoring import score_engine

__all__ = ["summarize"]


def _asr_waits(record: dict) -> tuple[list[tuple[float, float]], list[float]]:
    """1 本の音声で、字幕を出した区間ごとに、ASR の結果が出るまでの待ち (秒、推定) を返す (#488 段階 3)。

    リアルタイムと同じく、区間は VAD が閉じた時刻 (区間の終わり) に処理を始め、前の区間の処理が終わって
    いなければ待つ (1 つずつ順に処理する) として、ASR の結果が出る時刻を出す。処理の時間は、ファイルで
    書き起こしたときに測った ``process_sec`` (EnergyGate・ASR・filter)。返すのは次の 2 つ。

    - VAD 区間内の各時点から: 区間 [始め, 終わり] の各時点 t の待ちは「結果の時刻 − t」なので、
      [結果 − 終わり, 結果 − 始め] に一様に広がる。区間には、前後の余白と、区間の中の短い無音も入る
    - VAD が区間を閉じてから: 「結果の時刻 − 終わり」(前の区間を待つ時間と処理の時間)。区間ごとに 1 つ

    どちらにも、発話の終わりから VAD が区間を閉じるまでの無音の待ちと、短い結果を後ろとまとめる保留
    (``ResultCoalescer``) は入らない。途中結果の書き起こし直しも入らない (CLI の realtime は #360 から動かさない。
    GUI など ``on_interim`` を登録する使い方では動く)。
    """
    finished = 0.0
    points: list[tuple[float, float]] = []
    ends: list[float] = []
    for (start, end, outcome), detail in zip(record["vad_segments"], record["segment_details"]):
        finished = max(end, finished) + detail["process_sec"]
        if outcome == "asr":
            points.append((finished - end, finished - start))
            ends.append(finished - end)
    return points, ends


def _point_quantile(values: Sequence[float], q: float) -> float:
    """区間ごとの値の ``q`` 分位 (秒)。小さい方から数えて ceil(q × 個数) 番目の値 (補間しない)。"""
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q * len(ordered))) - 1]


def _wait_quantile(waits: Sequence[tuple[float, float]], q: float) -> float:
    """待ちの範囲を、区間の長さで重み付けして並べたときの ``q`` 分位 (秒)。"""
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
    # ASR の結果が出るまでの待ちの推定 (#488 段階 3)。全部の動画の全部の区間に処理の時間 (process_sec) があり、
    # 全部の動画を同じ環境 (timing_env) で測ったときだけ出す。再開で別の環境の時間が混ざった値を出さない (PR #524 F2)
    waits: list[tuple[float, float]] = []
    end_waits: list[float] = []
    timed = untimed = 0
    envs: set[str | None] = set()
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
        else:
            coverage["mismatch" if "vad_segments_mismatch" in record else "absent"] += 1
        details = record.get("segment_details")
        if "vad_segments" in record and details is not None and all("process_sec" in d for d in details) and (
            "timing_env" in record or details
        ):
            timed += 1
            env = record.get("timing_env")
            envs.add(None if env is None else json.dumps(env, sort_keys=True))
            points, ends = _asr_waits(record)
            waits += points
            end_waits += ends
        else:
            untimed += 1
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
    # 処理の時間を記録する前の結果 (日本語の集計など) には、項目ごと出さない
    if timed:
        reason = (
            "untimed" if untimed
            else "unknown_env" if None in envs
            else "mixed_env" if len(envs) > 1
            else "no_captions" if not waits
            else None
        )
        if reason:
            speed["asr_wait_unavailable"] = reason
        else:
            speed["asr_wait_from_points_sec"] = {
                "p50": round(_wait_quantile(waits, 0.5), 2),
                "p95": round(_wait_quantile(waits, 0.95), 2),
                "max": round(max(hi for _, hi in waits), 2),
            }
            speed["asr_wait_from_segment_end_sec"] = {
                "p50": round(_point_quantile(end_waits, 0.5), 2),
                "p95": round(_point_quantile(end_waits, 0.95), 2),
                "max": round(max(end_waits), 2),
            }
            speed["asr_wait_env"] = json.loads(next(iter(envs)))
    return speed


#: 待ちの推定を出せない理由 (summary.md の表に書く)
_WAIT_UNAVAILABLE = {
    "untimed": "処理の時間の記録が無い動画・区間がある",
    "unknown_env": "測った環境の記録が無い動画がある",
    "mixed_env": "測った環境が違う動画が混ざっている (別の環境で再開した)",
    "no_captions": "字幕を出した区間が無い",
}


def _wait_cells(stats: dict | None) -> list[str]:
    return ["—"] * 3 if stats is None else [f"{stats['p50']:.2f}", f"{stats['p95']:.2f}", f"{stats['max']:.1f}"]


def _env_note(env: dict[str, str]) -> str:
    """表の「測った環境」の列: ASR を動かした装置 (GPU なら名前、CPU なら CPU) と OS (PR #524 F2)。

    見えている GPU (``gpu``) は、ASR がそれを使ったときだけ装置として出す。装置が分からない記録 (engine から
    分からなかった、または装置を記録する前の結果) は「未確認」とする。
    """
    device, gpu = env.get("device"), env.get("gpu")
    if device == "cpu":
        note = "CPU"
    elif device == "cuda":
        note = gpu or "GPU (名前の記録なし)"
    else:
        note = "実行した装置は未確認" + (f" (見えている GPU: {gpu})" if gpu else "")
    return f"{note}・{env['platform']}" if "platform" in env else note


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
    timed_labels = [
        label for label in ranked
        if "asr_wait_from_points_sec" in results[label]["speed"] or "asr_wait_unavailable" in results[label]["speed"]
    ]
    if timed_labels:
        lines += [
            "## ASR の結果が出るまでの待ち (ファイルでの処理の時間からの推定、秒)",
            "",
            "| ASR | 区間内の各時点から P50 | P95 | 最長 | 区間を閉じてから P50 | P95 | 最長 | 測った環境 |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for label in ranked:
            sp = results[label]["speed"]
            if "asr_wait_env" in sp:
                note = _env_note(sp["asr_wait_env"])
            else:
                note = _WAIT_UNAVAILABLE.get(sp.get("asr_wait_unavailable"), "処理の時間を記録する前の結果")
            cells = _wait_cells(sp.get("asr_wait_from_points_sec")) + _wait_cells(sp.get("asr_wait_from_segment_end_sec"))
            lines.append(f"| `{label}` | " + " | ".join(cells) + f" | {note} |")
        lines += [
            "",
            "字幕を出した区間だけを数える。区間は VAD が閉じた時刻に処理を始め、前の区間の処理が終わっていなければ"
            "待つとして、ファイルで書き起こしたときの区間ごとの処理の時間 (EnergyGate・ASR・filter) から、ASR の結果が"
            "出る時刻を出した。「区間内の各時点から」は、VAD の区間 (前後の余白と、区間の中の短い無音を含む) の各時点から"
            "結果が出るまでの時間を、区間の長さで重み付けして並べた値で、区間が長いほど大きくなる。「区間を閉じてから」は、"
            "VAD が区間を閉じてから結果が出るまで (前の区間を待つ時間と処理の時間) で、区間ごとに 1 つ。",
            "",
            "どちらも、実際の発話の終わりから字幕が出るまでの遅れではない。入らないもの: 発話の終わりから VAD が区間を"
            "閉じるまでの無音の待ち (`min_silence_ms`)、短い結果を後ろとまとめる保留 (`ResultCoalescer`、次の結果か 5 秒分の"
            "音声を待つ)、途中結果の書き起こし直し (CLI の realtime は #360 から動かさない。GUI など途中結果を出す使い方では"
            "動く)。発話の終わりからの遅れは、実時間で流して測る。"
            "処理の時間は、測った環境 (OS・ASR を動かした装置・ライブラリの版) で変わるので、同じ環境で測った結果"
            "どうしだけを比べる。「測った環境」の列は、ASR を動かした装置 (GPU の名前か CPU) と OS。",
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
