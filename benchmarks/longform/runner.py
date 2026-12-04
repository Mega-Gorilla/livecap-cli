"""長尺の評価の書き起こし (#488)。

**CLI の ``livecap-cli transcribe <file>`` と同じ部品で書き起こす。** 引数の既定値 (VAD の preset、
EnergyGate の閾値、confidence filter) は :func:`livecap_cli.cli.build_parser` から得るので、CLI の既定が
変われば評価も追従する。違いは、モデルを 1 回だけ読み込み、複数の動画を続けて処理することだけ
(VAD の segmenter はファイルごとに状態を戻すので、使い回しても結果は変わらない)。

処理の順序は CLI と同じ: VAD で区切る (1 秒ずつ流す) → EnergyGate → 認識 → confidence filter。

出力: ``<out_dir>/<label>/<audio_id>.json`` (区間ごとの文と時刻、処理時間と測った環境、drop の内訳、VAD の区間ごとの
結果、どの設定・どの音声の結果か) と ``<out_dir>/<label>/run.json`` (その出力先で最後に始めた設定と、
動画ごとに正とする音声の SHA-256)。VAD の区間ごとには、EnergyGate が見る音量と、ASR の生の出力 (confidence
filter にかける前の文と confidence の値) も残す (``segment_details``)。EnergyGate や filter の閾値を変えたときの
結果を、書き起こし直さずに計算で出すため (#488 段階 2)。

再開: 今回と同じ設定 (``settings_id``)・同じ音声 (SHA-256) で書き起こしに成功し、項目・型・値の範囲が
そろい、区間ごとの記録 (``segment_details``) もある記録 (:func:`_read_record`) がある動画だけを飛ばす。それ以外
(失敗、読めない、欠けた、違う設定や違う音声の記録、区間ごとの記録を足す前の記録) はやり直す。``run.json`` の設定が今回と違えば、engine を読む前に止まる (違う条件の結果を
上書きしない。``force`` で全部やり直す)。採点 (:func:`load_hypotheses`) も、run.json と違う設定・違う
音声の記録が混ざっていれば止まる。
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from benchmarks.common.audio_files import prepared_wav_problem

from .recording import LongformRecording

if TYPE_CHECKING:
    import argparse

    from livecap_cli.engines.base_engine import EngineConfidence, TranscriptionPart
    from livecap_cli.vad import VADProcessor

    from .datasets import LongformDataset

__all__ = [
    "EngineSpec",
    "SegmentDetail",
    "build_transcribe_args",
    "load_hypotheses",
    "load_segment_details",
    "transcribe_videos",
]

logger = logging.getLogger(__name__)

#: run.json に残す CLI の設定 (結果に効くもの)
_RECORDED_ARGS = (
    "engine", "model_size", "language", "device", "vad", "engine_min_rms", "engine_energy_metric",
    "engine_energy_frame_ms", "noise_gate", "transient_filter", "confidence_filter",
)


#: ``EngineSpec.vad`` に渡せる VAD の backend (CLI の ``--vad`` のうち ``auto`` 以外)
VAD_BACKENDS = ("silero", "tenvad", "webrtc")


@dataclass(frozen=True)
class EngineSpec:
    """測る ASR。``model_size`` は ``whispers2t`` だけが使う (CLI の ``--model-size``)。

    次の 4 つは実験用で、``None`` なら CLI の既定と同じ。変えたものは ``label`` に付き、結果を分けて保存する。

    - ``max_speech_ms``: VAD の区間の長さの上限 (CLI には無い)。``None`` なら preset の値
    - ``min_silence_ms``: VAD が区間を閉じるまでの無音の長さ (CLI には無い)。``None`` なら preset の値。
      長くすると、短い間で区間が切れず、まとまる (#488 段階 3)
    - ``vad``: VAD の backend (CLI の ``--vad``)。``None`` なら ``auto`` (言語と engine で決める)。
      backend を変えても、その backend の、その engine 用の preset を使う
    - ``engine_min_rms``: EnergyGate の閾値 (dBFS、CLI の ``--engine-min-rms``)。``-inf`` で外す
    """

    engine_id: str
    model_size: str | None = None
    max_speech_ms: int | None = None
    vad: str | None = None
    engine_min_rms: float | None = None
    min_silence_ms: int | None = None

    @property
    def label(self) -> str:
        label = f"{self.engine_id}-{self.model_size}" if self.model_size else self.engine_id
        if self.max_speech_ms is not None:
            label += f"-max{self.max_speech_ms}ms"
        if self.min_silence_ms is not None:
            label += f"-sil{self.min_silence_ms}ms"
        if self.vad is not None:
            label += f"-vad{self.vad}"
        if self.engine_min_rms is not None:
            label += "-gateoff" if math.isinf(self.engine_min_rms) else f"-gate{self.engine_min_rms:g}db"
        return label

    @classmethod
    def parse(
        cls,
        text: str,
        *,
        max_speech_ms: int | None = None,
        vad: str | None = None,
        engine_min_rms: float | None = None,
        min_silence_ms: int | None = None,
    ) -> EngineSpec:
        """``"qwen3asr_large"`` や ``"whispers2t:large-v3"`` を読む。"""
        engine_id, _, size = text.partition(":")
        if not engine_id:
            raise ValueError(f"empty engine id in {text!r}")
        if max_speech_ms is not None and max_speech_ms <= 0:
            raise ValueError(f"max_speech_ms must be positive, got {max_speech_ms}")
        if min_silence_ms is not None and min_silence_ms <= 0:
            raise ValueError(f"min_silence_ms must be positive, got {min_silence_ms}")
        if vad is not None and vad not in VAD_BACKENDS:
            raise ValueError(f"vad must be one of {VAD_BACKENDS}, got {vad!r}")
        # CLI と同じく、NaN と +inf は受け付けない (-inf は EnergyGate を外す)
        if engine_min_rms is not None and (math.isnan(engine_min_rms) or engine_min_rms == math.inf):
            raise ValueError(f"engine_min_rms must be a number or -inf, got {engine_min_rms}")
        return cls(engine_id, size or None, max_speech_ms, vad, engine_min_rms, min_silence_ms)


class _RecordingEngine:
    """engine の ``transcribe`` の戻り値 (filter にかける前の文と confidence) を ``last`` に残す。

    CLI の segment transcriber にこれを渡すと、confidence filter が捨てた区間でも、ASR が出した文と
    filter が見た値が分かる。ほかの属性は engine のものをそのまま返す (CLI の処理は変わらない)。
    """

    def __init__(self, engine) -> None:
        self._engine = engine
        self.last = None

    def transcribe(self, audio, sample_rate):
        result = self._engine.transcribe(audio, sample_rate)
        self.last = result
        return result

    def __getattr__(self, name: str):
        return getattr(self._engine, name)


def _vad_changes(spec: EngineSpec) -> dict[str, int]:
    """``spec`` が CLI と同じ preset の VAD から変える値 (``max_speech_ms``・``min_silence_ms`` のうち渡したもの)。"""
    return {
        key: value
        for key, value in (("max_speech_ms", spec.max_speech_ms), ("min_silence_ms", spec.min_silence_ms))
        if value is not None
    }


def _changed_vad(processor: VADProcessor, **changes: int) -> VADProcessor:
    """CLI と同じ preset の ``VADProcessor`` を、``changes`` の値だけ変えて作り直す (backend はそのまま)。

    ファイルの書き起こし (:func:`_with_vad_config`) と、実時間で流す ``replay`` が同じ作り方をするので、同じ設定なら
    同じ VAD の設定と ``settings_id`` になる (#488 段階 3)。
    """
    from dataclasses import replace

    from livecap_cli.vad import VADProcessor

    return VADProcessor(config=replace(processor.config, **changes), backend=processor._backend)


def _with_vad_config(segmenter, **changes: int):
    """CLI と同じ preset の VAD を、``changes`` の値 (``max_speech_ms``・``min_silence_ms``) だけ変えて作り直す。"""
    from livecap_cli.vad import VADFileSegmenter

    return VADFileSegmenter(_changed_vad(segmenter._vad, **changes))  # _vad は CLI の _build_file_segmenter が作ったもの


def build_transcribe_args(spec: EngineSpec, *, device: str = "auto", language: str = "ja"):
    """CLI の ``transcribe`` と同じ既定値の引数を作る (入力ファイルは呼ぶ側で渡す)。

    Raises:
        ValueError: その ASR が ``language`` に対応していない
    """
    from livecap_cli.cli import _create_filter_config, _resolve_default_model_size, build_parser
    from livecap_cli.engines import EngineMetadata

    argv = ["transcribe", "-", "--engine", spec.engine_id, "--language", language, "--device", device]
    if spec.model_size:
        argv += ["--model-size", spec.model_size]
    # 実験で変える設定も CLI の引数として渡し、CLI と同じ検査と解釈を通す
    if spec.vad is not None:
        argv += ["--vad", spec.vad]
    if spec.engine_min_rms is not None:
        argv.append("--engine-min-rms=" + ("off" if math.isinf(spec.engine_min_rms) else repr(spec.engine_min_rms)))
    args = build_parser().parse_args(argv)
    args.language = EngineMetadata.resolve_language(spec.engine_id, args.language)
    # CLI と同じく、大きさを指定しない whispers2t はハードウェアで決める。決めた値が記録 (run.json) に残る
    _resolve_default_model_size(args)
    # CLI と違い、GPU で動かせないときに CPU へ切り替えさせない。切り替えると、記録する条件 (GPU・大きさ) と
    # 違うモデル・装置の結果になり、再開や採点で同じ条件の結果として混ざる (PR #512 F4)。元のエラーで
    # その動画は失敗として残り、やり直す
    args.whisper_allow_cpu_fallback = False
    # confidence filter は、CLI と同じく環境変数 LIVECAP_CONFIDENCE_FILTER が --confidence-filter より優先する。
    # 実際に効く mode を args に書き戻し、記録 (run.json と settings_id) に残す。parser の値のままだと、環境変数で
    # filter を変えた実行の結果が、同じ設定の結果として混ざる (PR #514 F3)
    args.confidence_filter = _create_filter_config(args).mode
    return args


#: 書き起こしの結果と処理の時間に効く、ASR の実行のライブラリ (入っているものだけ、版を記録する)
_RUNTIME_PACKAGES = ("transformers", "ctranslate2", "nemo_toolkit", "onnxruntime", "onnxruntime-gpu", "mistral_common")


def _versions() -> dict[str, str]:
    """実行した環境 (OS・Python・livecap-cli・torch・見えている GPU・ASR の実行のライブラリの版)。

    ``run.json`` の ``versions`` と、動画ごとの記録の ``timing_env`` (処理の時間を測った環境) に、ASR を動かした
    装置 (``device``、``_engine_device``) を足して残す。``gpu`` は CUDA から見えている 1 台目の GPU の名前で、
    ASR がそれを使ったとは限らない (``--device cpu`` や CPU だけの engine でも記録される。PR #524 F2)
    """
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str] = {
        "platform": f"{platform.system()}-{platform.machine()}",
        "python": platform.python_version(),
    }
    for name in ("livecap-cli", *_RUNTIME_PACKAGES):
        with contextlib.suppress(PackageNotFoundError):
            out[name] = version(name)
    with contextlib.suppress(Exception):
        import torch

        out["torch"] = torch.__version__
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
    return out


def _cuda_visible() -> bool:
    with contextlib.suppress(Exception):
        import torch

        return bool(torch.cuda.is_available())
    return False


def _engine_device(engine: object) -> str:
    """ASR を動かす装置: ``"cuda"`` か ``"cpu"``。engine から分からなければ ``"unknown"`` (PR #524 F2)。

    torch の engine (Canary・Parakeet・Qwen3-ASR・Voxtral) は、選んだ装置を ``torch_device`` に持ち、``device``
    は渡された値 (``None`` は自動) のまま。WhisperS2T (CUDA が使えなければ CPU にする) と ReazonSpeech (常に
    CPU) は、選んだ装置を ``device`` に持つ。そこで ``torch_device`` を先に見る。CUDA が見えないのに
    ``"cuda"`` なら、選んだ装置ではなく渡された値なので、分からないとする。WhisperS2T が GPU で動かせない
    ときに CPU でやり直す動きは、評価では止めている (``build_transcribe_args``、PR #512 F4)。
    """
    for attr in ("torch_device", "device"):
        value = getattr(engine, attr, None)
        if value is None:
            continue
        if value == "cpu":
            return "cpu"
        if value == "cuda" and _cuda_visible():
            return "cuda"
        return "unknown"
    return "unknown"


def _reset_peak_gpu() -> None:
    with contextlib.suppress(Exception):
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()


def _peak_gpu_mb() -> float | None:
    with contextlib.suppress(Exception):
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_reserved() / 2**20
    return None


#: 有限でない数を JSON に書くときの文字列と、読み戻した値
_NON_FINITE = {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}


def _json_value(value: Any) -> Any:
    """記録に書く値。有限でない数 (EnergyGate を外した ``-inf``、confidence の ``-inf`` や NaN) は文字列にする。

    JSON の規格に無限大と NaN は無く、そのまま書くと ``-Infinity`` や ``NaN`` になり、厳密な JSON として
    読めない (run.json の設定は集計の ``summary.json`` にも写る)。``null`` にすると「閾値より低い」値が
    「値なし」に変わり、filter の判定が変わる (PR #514 F2)。読むときは :func:`_number_back` で戻す。
    """
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)  # "-inf" / "inf" / "nan"
    return value


def _number_back(value: Any) -> Any:
    """:func:`_json_value` で文字列にした数を戻す。"""
    return _NON_FINITE[value] if isinstance(value, str) else value


def _confidence_json(confidence) -> dict[str, Any]:
    """``EngineConfidence`` を記録に書く形にする (有限でない数は文字列)。"""
    out = asdict(confidence)
    for key in _CONFIDENCE_FIELDS:
        out[key] = _json_value(out[key])
    out["raw"] = {k: _json_value(v) for k, v in out["raw"].items()}
    return out


#: 再開してよいかを決める run.json の項目 (結果に効く設定)。``engine_revision`` は engine の書き起こし方の
#: 世代 (``EngineInfo.transcribe_revision``)。引数が同じでも、書き起こし方を変える修正 (#518 の WhisperS2T など)
#: の前と後の記録を同じ結果として再開に使わないため
_RESUME_KEYS = ("args", "vad_config", "vad_backend", "engine_revision")


def engine_revision(engine_id: str) -> int:
    """engine の書き起こし方の世代 (``EngineInfo.transcribe_revision``)。登録の無い engine は 1。"""
    from livecap_cli.engines.metadata import EngineMetadata

    info = EngineMetadata.get(engine_id)
    return 1 if info is None else info.transcribe_revision


def recorded_engine_revision(run: dict[str, Any]) -> int:
    """run.json の世代。世代を記録する前の run.json は 1 とみなす。"""
    return run.get("engine_revision", 1)


def _resume_view(settings: dict[str, Any]) -> dict[str, Any]:
    """再開の判断と識別子に使う設定 (世代を記録する前の設定は、世代 1 とみなす)。"""
    view = {k: settings.get(k) for k in _RESUME_KEYS}
    view["engine_revision"] = recorded_engine_revision(settings)
    return view


def _run_settings(args: argparse.Namespace, vad: VADProcessor | None, engine_id: str) -> dict[str, Any]:
    """結果に効く設定 (run.json と :func:`_settings_id` の元)。``vad`` は実際に使った ``VADProcessor`` (無ければ ``None``)。

    ファイルの書き起こしと、実時間で流す ``replay`` の両方が使う。CLI はどちらも同じ preset の VAD を作るので、同じ
    設定なら同じ識別子になり、replay がファイルでの記録を同じ設定のものか照らせる (#488 段階 3、PR #525 F2)。
    """
    return {
        "args": {k: _json_value(getattr(args, k)) for k in _RECORDED_ARGS},
        # 実際に使った VAD の設定 (preset の値と、上限や無音の長さを変えたときはその値)
        "vad_config": None if vad is None else {k: getattr(vad.config, k) for k in vad.config.__slots__},
        "vad_backend": None if vad is None else vad._backend.name,
        # engine の書き起こし方の世代 (同じ引数でも、#518 の前後の WhisperS2T の記録を混ぜない)
        "engine_revision": engine_revision(engine_id),
    }


def _settings_id(settings: dict[str, Any]) -> str:
    """結果に効く設定の識別子。run.json と動画ごとの記録の両方に入れ、違う設定の記録を見分ける。

    世代 1 は識別子に入れない。世代を記録する前の記録と同じ識別子になり、書き起こし方が変わっていない
    engine の記録は、そのまま再開に使える。
    """
    view = _resume_view(settings)
    if view["engine_revision"] == 1:
        del view["engine_revision"]
    canonical = json.dumps(view, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _audio_sha256(path: Path) -> str:
    """入力の音声の識別子。同じ ID でも中身の違う音声で書き起こした記録を使い回さない。"""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_number(value: Any) -> bool:
    """有限の数 (bool・NaN・無限大は除く)。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_span(item: Any) -> bool:
    """``[start, end, text]`` で、0 <= start <= end の有限の時刻。"""
    return (
        isinstance(item, list) and len(item) == 3 and _is_number(item[0]) and _is_number(item[1])
        and 0 <= item[0] <= item[1] and isinstance(item[2], str)
    )


#: ``segment_details`` の ``confidence`` に入る数の項目 (``EngineConfidence`` の signal)
_CONFIDENCE_FIELDS = ("no_speech_prob", "avg_logprob", "compression_ratio", "token_confidence_mean")


def _is_float_or_none(value: Any) -> bool:
    """``None``、有限の数、または有限でない数を書いた文字列 (:func:`_json_value`)。"""
    return value is None or _is_number(value) or (isinstance(value, str) and value in _NON_FINITE)


def _is_confidence(conf: Any) -> bool:
    """:func:`_confidence_json` で書いた ``EngineConfidence``。"""
    return (
        isinstance(conf, dict)
        and set(conf) == {*_CONFIDENCE_FIELDS, "raw"}
        and all(_is_float_or_none(conf[k]) for k in _CONFIDENCE_FIELDS)
        and isinstance(conf["raw"], dict)
        and all(_is_float_or_none(v) for v in conf["raw"].values())
    )


def _is_part(item: Any) -> bool:
    """``segment_details`` の ``parts`` の 1 つ (engine が区間を部分に分けて書き起こした、#518)。"""
    return (
        isinstance(item, dict)
        and set(item) == {"text", "start", "end", "confidence"}
        and isinstance(item["text"], str)
        and all(_is_float_or_none(item[k]) for k in ("start", "end"))
        and _is_confidence(item["confidence"])
    )


def _is_detail(item: Any, outcome: str) -> bool:
    """``segment_details`` の 1 区間。ASR を呼んだ区間 (EnergyGate で落ちず、ASR が例外を出さなかった) にだけ
    ``text`` と ``confidence`` がある。``outcome`` は同じ位置の ``vad_segments`` の結果。

    engine が区間を 2 つ以上の部分に分けて書き起こしたときだけ、``parts`` (部分ごとの文・時刻・confidence) と
    ``part_separator`` もある (#518。confidence filter は部分ごとに判定する)。

    ``process_sec`` は、CLI の後段 (EnergyGate・ASR・confidence filter) がその区間にかけた時間 (秒)。ASR の
    結果が出るまでの待ちの推定に使う (#488 段階 3)。記録を足す前の記録には無い。測った環境は、動画ごとの記録の
    ``timing_env`` にある。
    """
    if not isinstance(item, dict):
        return False
    keys = {"energy_dbfs", "text", "confidence"}
    if "process_sec" in item:
        if not (_is_number(item["process_sec"]) and item["process_sec"] >= 0):
            return False
        keys |= {"process_sec"}
    if set(item) not in (keys, keys | {"parts", "part_separator"}):
        return False
    if not _is_number(item["energy_dbfs"]):
        return False
    asr_called = not (outcome.startswith("energy_gate") or outcome == "error")
    if not asr_called:
        return set(item) == keys and item["text"] is None and item["confidence"] is None
    if not (isinstance(item["text"], str) and _is_confidence(item["confidence"])):
        return False
    if "parts" not in item:
        return True
    parts = item["parts"]
    return (
        isinstance(parts, list)
        and len(parts) >= 2
        and all(_is_part(p) for p in parts)
        and isinstance(item["part_separator"], str)
    )


def _record_problem(record: Any) -> str | None:
    """採点が読む項目の有無・型・値の範囲がそろっているか。問題があれば理由を返す (成功・失敗は別に見る)。"""
    if not isinstance(record, dict):
        return "not a JSON object"
    if not isinstance(record.get("success"), bool):
        return "'success' is missing or not a bool"
    # RTF は elapsed_sec ÷ duration_sec なので、長さは正、処理時間は 0 以上の有限の数に限る
    if not (_is_number(record.get("duration_sec")) and record["duration_sec"] > 0):
        return "'duration_sec' is missing or not a finite positive number"
    if not (_is_number(record.get("elapsed_sec")) and record["elapsed_sec"] >= 0):
        return "'elapsed_sec' is missing or not a finite non-negative number"
    drops = record.get("drop_counts")
    if not isinstance(drops, dict) or not all(
        isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in drops.values()
    ):
        return "'drop_counts' is missing or not a mapping of non-negative counts"
    for key, required in (("segments", True), ("vad_segments", False)):
        if not required and key not in record:
            continue
        items = record.get(key)
        if not isinstance(items, list) or not all(_is_span(x) for x in items):
            return f"{key!r} is missing or not a list of [start, end, text] with 0 <= start <= end"
    if "segment_details" in record:  # vad_segments と同じ順・同じ数で、区間ごとの音量と ASR の生の出力
        details = record["segment_details"]
        spans = record.get("vad_segments")
        if not (
            isinstance(details, list) and isinstance(spans, list) and len(details) == len(spans)
            and all(_is_detail(d, s[2]) for d, s in zip(details, spans))
        ):
            return "'segment_details' does not match 'vad_segments' or has a malformed entry"
    if "timing_env" in record:  # 処理の時間を測った環境 (#488 段階 3)。記録を足す前の記録には無い
        env = record["timing_env"]
        if not (isinstance(env, dict) and env and all(isinstance(k, str) and isinstance(v, str) for k, v in env.items())):
            return "'timing_env' is not a non-empty mapping of strings"
    return None


def _read_record(path: Path) -> dict[str, Any]:
    """動画ごとの記録を読み、項目と型を確かめる。

    Raises:
        FileNotFoundError: 記録が無い
        ValueError: 読めない、または採点に要る項目・型がそろっていない
    """
    record = json.loads(path.read_text(encoding="utf-8"))
    problem = _record_problem(record)
    if problem:
        raise ValueError(f"{path}: {problem}")
    return record


def _transcribed(path: Path, settings_id: str, audio_sha256: str) -> bool:
    """今回と同じ設定・同じ音声で書き起こしに成功した、そろった記録があるか。

    失敗した記録、読めない・項目の足りない記録、違う設定や違う音声の記録はやり直す。区間ごとの記録
    (``segment_details``) が無い記録 (記録を足す前の結果) もやり直す。設定と音声が同じでも、閾値を変えた
    計算に使えないため (PR #514 F1)。採点 (:func:`load_hypotheses`) は、区間ごとの記録が無くても読む
    """
    try:
        record = _read_record(path)
    except (OSError, ValueError):
        return False
    return (
        record["success"] is True
        and record.get("settings_id") == settings_id
        and record.get("audio_sha256") == audio_sha256
        and "segment_details" in record
    )


def _check_resumable(dest: Path, settings: dict[str, Any]) -> None:
    """``dest`` に前の結果があるとき、今回の設定で続けてよいか。違えば止める (別の条件の結果を上書きしない)。

    run.json は、その出力先で最後に始めた書き起こしの設定。同じなら、違う設定の記録 (``--force`` を途中で
    止めたときの残り) は ``_transcribed`` がやり直しに回す。

    Raises:
        RuntimeError: 前の設定が分からない、または今回と違う
    """
    has_records = dest.is_dir() and any(p.suffix == ".json" and p.name != "run.json" for p in dest.iterdir())
    try:
        previous = json.loads((dest / "run.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        if not has_records:
            return  # 初めての出力先
        previous = {}
    except (OSError, ValueError):
        previous = {}
    # JSON に直して比べる (tuple と list の違いなどを無視する)。世代を記録する前の run.json は世代 1
    previous_view, current_view = _resume_view(previous), _resume_view(json.loads(json.dumps(settings)))
    differ = [k for k in _RESUME_KEYS if previous_view[k] != current_view[k]]
    if differ:
        raise RuntimeError(
            f"{dest} has results made with different or unknown settings ({', '.join(differ)}). "
            "Use --force to redo every video, or --out-dir for a separate run."
        )


def transcribe_videos(
    spec: EngineSpec,
    videos: Sequence[LongformRecording],
    *,
    dataset: LongformDataset,
    audio_dir: Path,
    out_dir: Path,
    device: str = "auto",
    force: bool = False,
) -> Path:
    """音声を書き起こし、``<out_dir>/<label>/`` に保存する。保存先を返す。

    ``dataset`` の言語を CLI の ``--language`` として渡す (VAD の preset も、その言語のものになる)。``run.json`` には
    データの名前も残す (結果に効く設定ではないので、再開の判断と ``settings_id`` には入れない。言語は設定に入る)。

    Raises:
        FileNotFoundError: 音声が無い (``dataset.prepare_command`` で取る)
        ValueError: 音声が書き起こしに渡す形 (16 kHz・モノラル・16 bit の WAV) でないか、長さが一覧と合わない
            (``dataset.duration_tolerance_sec`` があるデータだけ確かめる。``dataset.prepare_command`` で作り直す)
        RuntimeError: 書き起こし済みの結果と設定が違う (``force`` でやり直すか、別の ``out_dir`` にする)。
            または、書き起こしに失敗した動画が残った (記録は保存してあり、同じ呼び出しでやり直せる)
    """
    from livecap_cli import cli
    from livecap_cli.audio import _segment_energy_dbfs
    from livecap_cli.runtime import configure_pytorch_runtime
    from livecap_cli.transcription import FileTranscriptionPipeline

    dest = out_dir / spec.label
    # 書き起こし済みかを音声の中身で確かめるので、全部の動画の音声が要る
    missing = [v.audio_id for v in videos if not (audio_dir / f"{v.audio_id}.wav").exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} audio files are missing in {audio_dir} (first: {missing[0]}). "
            f"Run: {dataset.prepare_command}"
        )
    # 壊れた音声や別の音声を書き起こして、一覧の長さで RTF を出さない (PR #523 F2)
    tolerance = dataset.duration_tolerance_sec
    if tolerance is not None:
        problems = [
            (v.audio_id, prepared_wav_problem(audio_dir / f"{v.audio_id}.wav", v.duration_sec, tolerance)) for v in videos
        ]
        bad = [(audio_id, problem) for audio_id, problem in problems if problem]
        if bad:
            raise ValueError(
                f"{len(bad)} audio files in {audio_dir} do not match the manifest (first: {bad[0][0]}: {bad[0][1]}). "
                f"Run: {dataset.prepare_command}"
            )
    configure_pytorch_runtime()
    args = build_transcribe_args(spec, device=device, language=dataset.language)
    # CLI の _transcribe_file と同じ部品・同じ順序 (segmenter → preprocessor → engine → transcriber)
    segmenter = cli._build_file_segmenter(args)
    vad_changes = _vad_changes(spec)
    if vad_changes:
        segmenter = _with_vad_config(segmenter, **vad_changes)
    vad = getattr(segmenter, "_vad", None)  # VADFileSegmenter の VADProcessor (テストの偽物には無い)
    settings = _run_settings(args, vad, spec.engine_id)
    settings_id = _settings_id(settings)
    if not force:  # 前の結果があれば、設定が同じかを engine を読み込む前に確かめる
        _check_resumable(dest, settings)
    audio_ids = {v.audio_id: _audio_sha256(audio_dir / f"{v.audio_id}.wav") for v in videos}
    todo = [
        v for v in videos
        if force or not _transcribed(dest / f"{v.audio_id}.json", settings_id, audio_ids[v.audio_id])
    ]
    if not todo:
        logger.info("%s: all %d videos already transcribed", spec.label, len(videos))
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    audio_preprocessor = cli._build_audio_preprocessor(args)
    pipeline = None
    engine = None
    try:
        _reset_peak_gpu()
        load_started = time.perf_counter()
        engine = cli._load_engine(args)
        load_sec = time.perf_counter() - load_started
        # VAD が切った区間と、区間ごとの結果 (認識した / EnergyGate / filter で落ちた) を残す。
        # pipeline は区間を順に 1 つずつ処理し、長さ 0 の区間だけを飛ばす (file_pipeline._transcribe_segments)
        spans: list[tuple[float, float, int]] = []

        def recording_segmenter(audio, sample_rate):
            found = list(segmenter(audio, sample_rate))
            spans[:] = [(float(s), float(e), sample_rate) for s, e in found]
            return found

        pipeline = FileTranscriptionPipeline(segmenter=recording_segmenter, audio_preprocessor=audio_preprocessor)
        # 動画ごとの、いま正とする音声の SHA-256。同じ設定の前の実行の分に、今回の分を上書きして足す。
        # 記録を書き直す前に run.json へ書くので、途中で止めても、古い音声の記録は採点で見分けられる
        try:
            previous = json.loads((dest / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = {}
        audio_map = dict(previous.get("audio_sha256") or {}) if previous.get("settings_id") == settings_id else {}
        audio_map.update(audio_ids)
        # 処理の時間を測った環境。run.json は最後に始めた実行の値に書き換わるので、動画ごとの記録にも残し、
        # 再開で別の環境の時間が混ざったら、集計が待ちの推定を出さない。見えている GPU とは別に、読み込んだ engine が
        # 選んだ装置を残し、OS・装置が違えば別の環境とする (PR #524 F2)
        env = {**_versions(), "device": _engine_device(engine)}
        (dest / "run.json").write_text(
            json.dumps(
                {
                    "label": spec.label,
                    "dataset": dataset.name,
                    "engine_name": engine.get_engine_name(),
                    **settings,
                    "settings_id": settings_id,
                    "audio_sha256": dict(sorted(audio_map.items())),
                    "load_sec": round(load_sec, 2),
                    "versions": env,
                },
                ensure_ascii=False,
                indent=1,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        recorder = _RecordingEngine(engine)
        for n, video in enumerate(todo, 1):
            path = audio_dir / f"{video.audio_id}.wav"
            base_transcriber = cli._build_segment_transcriber(args, recorder, path)
            outcomes: list[str] = []
            # 区間ごとの、EnergyGate が見る音量と、ASR の生の出力 (filter にかける前)。EnergyGate や filter の
            # 閾値を変えたときの結果を、書き起こし直さずに計算で出すため (#488 段階 2)。音量は EnergyGate を
            # 外していても測る
            details: list[dict[str, Any]] = []

            def transcriber(audio, sample_rate, _base=base_transcriber, _out=outcomes, _details=details):
                detail: dict[str, Any] = {
                    "energy_dbfs": _segment_energy_dbfs(
                        audio, sample_rate, metric=args.engine_energy_metric, frame_ms=args.engine_energy_frame_ms
                    ),
                    "text": None,
                    "confidence": None,
                }
                _details.append(detail)
                recorder.last = None
                # CLI の後段がこの区間にかけた時間。ASR の結果が出るまでの待ちの推定に使う (#488 段階 3)
                segment_started = time.perf_counter()
                try:
                    outcome = _base(audio, sample_rate)
                except Exception:
                    _out.append("error")
                    raise
                detail["process_sec"] = round(time.perf_counter() - segment_started, 4)
                if recorder.last is not None:  # ASR を呼んだ (EnergyGate で落ちなかった)
                    detail["text"] = recorder.last.text
                    detail["confidence"] = _confidence_json(recorder.last.engine_confidence)
                    if recorder.last.parts:  # filter は部分ごとに判定するので、部分も残す (#518)
                        detail["parts"] = [
                            {
                                "text": p.text,
                                "start": _json_value(p.start),
                                "end": _json_value(p.end),
                                "confidence": _confidence_json(p.engine_confidence),
                            }
                            for p in recorder.last.parts
                        ]
                        detail["part_separator"] = recorder.last.part_separator
                _out.append(outcome.drop_reason or ("asr" if outcome.text.strip() else "empty"))
                return outcome
            started = time.perf_counter()
            result = pipeline.process_file(
                path, segment_transcriber=transcriber, write_subtitles=False, write_translated_subtitles=False
            )
            elapsed = time.perf_counter() - started
            # 区間の一部で ASR が落ちた動画も、成功として残さない (pipeline は一部の失敗なら成功にする、#362)。
            # 落ちた区間の文字が抜けたまま採点され、再開でもやり直されないため (PR #512 F4)
            failed_segments = outcomes.count("error")
            processed = [(s, e) for s, e, sr in spans if int(e * sr) > int(s * sr)]
            # VAD の区間と区間ごとの結果の対応が取れない動画も、成功として残さない。区間ごとの記録
            # (vad_segments・segment_details) が無いと、drop の集計にも閾値を変えた計算にも使えず、成功のままだと
            # 再開でもやり直されないため (PR #514 F1)
            matched = len(processed) == len(outcomes) == len(details)
            success = result.success and failed_segments == 0 and matched
            error = result.error
            if result.success and failed_segments:
                error = f"{failed_segments} of {len(outcomes)} segments failed in the ASR"
            elif result.success and not matched:
                error = (
                    f"VAD spans ({len(processed)}) and segment results ({len(outcomes)}) do not match; "
                    "the per-segment records were not saved"
                )
            record = {
                "audio_id": video.audio_id,
                "label": spec.label,
                # どの設定・どの音声の結果か (再開と採点で、違う実行の記録を使わない)
                "settings_id": settings_id,
                "audio_sha256": audio_ids[video.audio_id],
                "success": success,
                "error": error,
                "elapsed_sec": round(elapsed, 3),
                "duration_sec": video.duration_sec,
                "rtf": round(elapsed / video.duration_sec, 5),
                "drop_counts": result.metadata.get("drop_counts") or {},
                "segments": [[round(s.start, 3), round(s.end, 3), s.text] for s in result.subtitles],
                "timing_env": env,
            }
            if matched:
                record["vad_segments"] = [[round(s, 3), round(e, 3), o] for (s, e), o in zip(processed, outcomes)]
                record["segment_details"] = details
            else:  # 対応が取れないときは、取れない旨だけ残す (推測で並べない)
                record["vad_segments_mismatch"] = {"spans": len(processed), "outcomes": len(outcomes)}
            tmp = dest / f"{video.audio_id}.json.tmp"
            # 厳密な JSON で書く (有限でない数は _json_value で文字列にしてある。残っていれば書かずに止める)
            tmp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            tmp.replace(dest / f"{video.audio_id}.json")
            logger.info(
                "%s [%d/%d] %s: %d segments, RTF %.3f%s",
                spec.label, n, len(todo), video.audio_id, len(record["segments"]), record["rtf"],
                "" if success else f" (error: {error})",
            )
        peak = _peak_gpu_mb()
        if peak is not None:
            run = json.loads((dest / "run.json").read_text(encoding="utf-8"))
            run["peak_gpu_reserved_mb"] = round(peak, 1)
            (dest / "run.json").write_text(
                json.dumps(run, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8"
            )
    finally:
        # CLI と同じ順序で片付ける (pipeline → engine)
        for closer in (getattr(pipeline, "close", None), getattr(engine, "cleanup", None)):
            if closer is not None:
                with contextlib.suppress(Exception):
                    closer()
    failed = [
        v.audio_id for v in videos
        if not _transcribed(dest / f"{v.audio_id}.json", settings_id, audio_ids[v.audio_id])
    ]
    if failed:  # 黙って終えない (採点は失敗を空の出力として扱わず止まるので、ここで先に知らせる)
        raise RuntimeError(
            f"{spec.label}: {len(failed)} of {len(videos)} videos were not transcribed (first: {failed[0]}). "
            "Run the same command again to retry them."
        )
    return dest


def load_hypotheses(run_dir: Path, videos: Sequence[LongformRecording]) -> dict[str, list[tuple[float, float, str]]]:
    """``transcribe_videos`` の出力を読む。

    どの記録も、run.json と同じ設定 (``settings_id``) で、run.json がその動画について正とする音声
    (``audio_sha256``) から書き起こしたものでなければ採点しない。``settings_id`` は記録を足す前の出力には
    無い。その場合は、run.json にも全部の記録にも無いときだけ、確かめられない旨を警告して読む
    (一部の記録にだけあるなら、違う実行が混ざっているので止める)。

    Raises:
        FileNotFoundError: 書き起こしが無い動画がある
        ValueError: 読めない、または採点に要る項目・型・値の範囲がそろっていない記録がある
        RuntimeError: 書き起こしに失敗した動画、run.json と違う設定の記録、または run.json と違う音声の記録がある
    """
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    expected = run.get("settings_id")
    audio_map = run.get("audio_sha256") if isinstance(run.get("audio_sha256"), dict) else {}
    out: dict[str, list[tuple[float, float, str]]] = {}
    failed, foreign, stale = [], [], []
    for video in videos:
        record = _read_record(run_dir / f"{video.audio_id}.json")
        if record.get("settings_id") != expected:
            foreign.append(video.audio_id)
        elif expected is not None and (
            audio_map.get(video.audio_id) is None or record.get("audio_sha256") != audio_map[video.audio_id]
        ):
            stale.append(video.audio_id)
        if not record["success"]:
            failed.append(f"{video.audio_id}: {record.get('error')}")
        out[video.audio_id] = [(float(s), float(e), t) for s, e, t in record["segments"]]
    if foreign:
        raise RuntimeError(
            f"{len(foreign)} records in {run_dir} were made with settings other than run.json "
            f"(first: {foreign[0]}). Run transcribe again to redo them."
        )
    if stale:
        raise RuntimeError(
            f"{len(stale)} records in {run_dir} were made from audio other than run.json's "
            f"(first: {stale[0]}). Run transcribe again to redo them."
        )
    if failed:
        raise RuntimeError(f"transcription failed for {len(failed)} videos in {run_dir}: {failed[:3]}")
    if expected is None:
        logger.warning("%s: written before settings_id was recorded; cannot check that all records share one run", run_dir)
    return out


@dataclass(frozen=True)
class SegmentDetail:
    """VAD の 1 区間の記録 (:func:`load_segment_details`)。

    ``outcome`` は CLI の後段の結果 (``asr`` / ``empty`` / ``energy_gate:*`` / ``confidence_filter:*``)。
    ``text`` と ``confidence`` は ASR を呼んだ区間だけにあり、filter が捨てた区間でも ASR の出力のまま。
    ``parts`` と ``part_separator`` は、engine が区間を 2 つ以上の部分に分けて書き起こしたときだけある
    (``TranscriptionResult`` と同じ。filter は部分ごとに判定する、#518)。
    """

    start: float
    end: float
    outcome: str
    energy_dbfs: float
    text: str | None
    confidence: EngineConfidence | None
    parts: tuple[TranscriptionPart, ...] = ()
    part_separator: str = ""


def load_segment_details(run_dir: Path, videos: Sequence[LongformRecording]) -> dict[str, list[SegmentDetail]]:
    """区間ごとの記録を読む。EnergyGate や filter の閾値を変えた結果を計算するため (#488 段階 2)。

    :func:`load_hypotheses` と同じ確かめ (設定・音声・失敗) をしたうえで、**全部の動画に区間ごとの記録があること**を
    確かめる。一部の動画だけで計算した値を、全体の値に見せないため。有限でない数は、書いたときの文字列から
    元の数に戻す (``avg_logprob`` の ``-inf`` は ``-inf`` のままなので、filter の判定が書き起こしたときと同じになる)。

    Raises:
        FileNotFoundError, ValueError: :func:`load_hypotheses` と同じ
        RuntimeError: :func:`load_hypotheses` と同じ。または、区間ごとの記録が無い動画がある (記録を足す前の
            結果。同じ設定で transcribe をもう一度実行すると、その動画だけ書き起こし直す)
    """
    from livecap_cli.engines.base_engine import EngineConfidence, TranscriptionPart

    def _confidence_back(conf: dict[str, Any]) -> EngineConfidence:
        return EngineConfidence(
            **{k: _number_back(conf[k]) for k in _CONFIDENCE_FIELDS},
            raw={k: _number_back(v) for k, v in conf["raw"].items()},
        )

    load_hypotheses(run_dir, videos)
    out: dict[str, list[SegmentDetail]] = {}
    missing: list[str] = []
    for video in videos:
        record = _read_record(run_dir / f"{video.audio_id}.json")
        if "segment_details" not in record:
            missing.append(video.audio_id)
            continue
        items = []
        for (start, end, outcome), detail in zip(record["vad_segments"], record["segment_details"]):
            conf = detail["confidence"]
            confidence = None if conf is None else _confidence_back(conf)
            parts = tuple(
                TranscriptionPart(
                    text=p["text"],
                    engine_confidence=_confidence_back(p["confidence"]),
                    start=_number_back(p["start"]),
                    end=_number_back(p["end"]),
                )
                for p in detail.get("parts", ())
            )
            items.append(
                SegmentDetail(
                    float(start), float(end), outcome, float(detail["energy_dbfs"]), detail["text"], confidence,
                    parts=parts, part_separator=detail.get("part_separator", ""),
                )
            )
        out[video.audio_id] = items
    if missing:
        raise RuntimeError(
            f"{len(missing)} of {len(videos)} records in {run_dir} have no per-segment records (first: {missing[0]}). "
            "Run transcribe again with the same settings to record them."
        )
    return out
