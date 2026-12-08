"""ASR engine 内部の信頼度信号を見て、字幕に出る前に「非音声」判定 output を弾く filter。

PR-A.0 ([#309]) で expose した `TranscriptionResult.engine_confidence` を読み、
WhisperS2T の ``no_speech_prob`` / Parakeet_ja の ``token_confidence_mean`` で
非音声と判定された output を ``None`` drop する (Phase 1 Layer 3 / Issue #308 v3.1)。

設計判断 (Issue #308 v3.1 + codex-review #310 Item 4):

- ``apply_filter()`` は ``Optional[TranscriptionResult]`` を返す。``None`` 戻りは
  caller (`stream.py` 3 経路) で ``return None`` の silent drop を意味する。
  旧設計 (``text=""`` で後段に渡す) は coalescer 側で空 text propagation が
  起きるため不採用。
- ``mode`` が ``"off"`` の時は filter を完全 skip、log 出力もしない (旧挙動)。
- ``mode`` が ``"observe"`` の時は **pass / reject 両方を JSON 構造化 log** で
  出力、reject はしない (PR-A.3 calibration 用の data 収集)。reject だけ
  だと閾値マージン / speech recall 側の安全域を解析できないため、必ず
  pass 側も記録する (codex-review #310 Item 4 対応)。
- ``mode`` が ``"on"`` (default) の時は reject 時に JSON log + ``None`` 返却。
  pass 側は log しない (production で spam 防止)。
- ``engine_confidence.is_available is False`` の結果は pass-through
  (fail-open)。qwen3asr の auto-detect mode (``--language=auto``、wrapper
  fallback path) や、各 engine が score 抽出に失敗した case が該当する。
  fail-open は意図的な設計で、信号不在の場合に silently 全 reject される
  ことを防ぐ。Voxtral は PR-A.4.1 ([#311]) から
  ``avg_logprob`` を populate するため filter 対象 (下記 strict gate)。Canary
  は PR-A.4.2 ([#311]) から ``token_confidence_mean`` を populate するため
  filter 対象 (Parakeet_ja と同 ``token_conf_threshold`` を共用)。Parakeet
  英語は PR-A.4.3 ([#316]) から同 ``token_confidence_mean`` を populate する
  (NeMo TDT + ``preserve_alignments`` 経由、Parakeet_ja と同 helper を流用)。
  **ReazonSpeech は PR-A.5.1 ([#317]) から ``avg_logprob`` (sherpa-onnx の
  ``ys_log_probs`` mean、負の log probability) を populate するため filter
  対象 (Voxtral と同 path、ただし engine-specific threshold を使用)。
  qwen3asr は PR-A.5.2 ([#318]) から wrapper bypass + ``output_scores=True
  + repetition_penalty=1.1 + no_repeat_ngram_size=3`` 経由で ``avg_logprob``
  を populate (両言語 en/ja で Phase 1 probe 確認)。**
- threshold は **[#334] PR-4 で Phase 2 report ([calibration-japan-engines-phase2-2026-07.md]
  §4.1) の Pareto gate 適用値を default に採用** (WhisperS2T: ``0.71``、
  Parakeet (ja/en) / Canary: ``0.001``、Voxtral: ``-1.0`` [PR-A.4.1 smoke
  verify 2026-06-11、 Phase 2 未 calibrate で不変]、ReazonSpeech: ``-0.40``、
  qwen3asr: ``-0.42``)。旧 default (PR-A.0 / PR-A.5.X smoke verify 値、
  ``0.5`` / ``0.005`` / ``-0.2`` / ``-0.3``) から Phase 2 augmented corpus
  1375 sample の再 calibration 結果に基づく更新。``FilterConfig``
  の constructor kwargs で override 可能 (sweep harness が PR-A.3 で
  programmatic に threshold を sweep するため、``avg_logprob_threshold=None``
  で **global fallback only** opt-out 可能。engine-specific dict entries は
  独立に active のまま残る — 完全 off にしたい場合は dict も空にする
  必要あり、後述)。
- PR-A.5.1 (Issue #317) で engine-specific threshold dict
  (``avg_logprob_thresholds: Dict[str, float]``) を追加。Voxtral と
  ReazonSpeech / qwen3asr は同 ``avg_logprob`` field を共用するが分布が
  桁違いのため engine-specific threshold が必要 ([#334] PR-4 で Phase 2
  report §4.1 の Pareto 値に更新: ReazonSpeech ``-0.40`` / qwen3-asr
  ``-0.42``)。``voxtral`` は
  margin +1.0 が大きく global ``avg_logprob_threshold = -1.0`` で十分なため
  engine-specific dict には load せず global fallback path を使う (design
  choice、技術負債ではない)。**Opt-out 規約 (codex-review Point 4)**:
  ``avg_logprob_threshold=None`` のみで global は off になるが
  ``avg_logprob_thresholds["reazonspeech"]`` 等は active のまま。完全 off
  には ``FilterConfig(avg_logprob_threshold=None, avg_logprob_thresholds={})``
  と両方を空に。

Log format: ``confidence_filter[<mode>]: <JSON>``。JSON は PR-A.3 parser が
壊れにくい安定 format。schema は ``_decision_to_dict()`` を参照。

**部分ごとの判定 (#518)**: engine が 1 つの区間を 2 つ以上の部分に分けて書き起こし、
``TranscriptionResult.parts`` に載せたとき (WhisperS2T が 29 秒を超える区間を分けたときなど) は、部分ごとに
判定し、捨てる部分の文だけを除く。全部の部分を捨てたときだけ、区間ごと捨てる (``None``)。区間全体の値
(部分の長さで重み付けした平均) で判定すると、非発話の長い部分に引きずられて、はっきりした発話の部分まで
捨てるため。log は部分ごとに 1 件出し、``"part": "1/3"`` のように番号を付ける。

PR-A.1 では CLI flag (``--confidence-filter``) と env var
(``LIVECAP_CONFIDENCE_FILTER``) で mode のみ override 可能。per-threshold CLI flag
は PR-A.3 calibration 結果次第で追加判断 (本 PR では追加しない)。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Literal, Optional, Tuple

from ..engines.base_engine import EngineConfidence, TranscriptionResult, combine_part_confidences

logger = logging.getLogger(__name__)


FilterMode = Literal["off", "observe", "on"]


@dataclass(frozen=True)
class FilterConfig:
    """Confidence filter の設定。

    Attributes:
        mode: ``"off"`` (filter なし) / ``"observe"`` (判定 + log のみ) /
            ``"on"`` (default、reject 適用)。
        no_speech_threshold: WhisperS2T の ``no_speech_prob`` が **これより上** なら reject。

            **Default: ``0.71``** ([#334] PR-4 で Phase 2 report §2.3 Pareto relaxed_B
            適用、旧 ``0.5`` から更新)。公式 Whisper default ``0.6`` 近傍。 Phase 2
            augmented corpus 1375 sample で F1=0.901 / clean_frr 2.67% / SNR≥5 全て ≤ 2%。
            旧 ``0.5`` は PR-A.0 実機 verify 値 (Phase 1 report §2、 speech ``0.036``
            vs non-speech ``0.66`` で 100% 分類可能) だが、 Layer 2/3 augmented corpus
            では desk_tap/applause 系の ``0.63``-``0.66`` を pass させる trade-off で
            clean speech recall を上げるほうが Pareto gate 通過に有利。

            公式 Whisper は加えて ``avg_logprob <= -1.0`` との **AND logic** で skip
            判定するが、livecap-cli は ``no_speech_prob`` 単独で reject (strict gate
            設計、本 module docstring の「strict gating ルール」参照)。AND logic への
            移行は Issue #334 Finding 4 で継続検討。
        token_conf_threshold: Parakeet/Canary の ``token_confidence_mean`` が **これより
            下** なら reject。

            **Default: ``0.001``** ([#334] PR-4 で Phase 2 report §2.4 Pareto strict
            適用、旧 ``0.005`` から更新)。 Phase 2 で Parakeet_ja F1=0.961 / clean 0.67% /
            false reject 39→11 (72% 削減)、 non_speech recall 97.9%→94.1% の trade-off。
            collateral: Parakeet_en / Canary も同 scalar を共用 (Phase 2 未 calibrate だが
            speech mean 実測から新 threshold ``0.001`` 対しても margin 十分)。

            engine 別 speech mean 実測 (Phase 1 report §2 F2、 参考値):

            - Parakeet ja (CTC): ≈ ``0.0504`` (新 threshold から 50× margin)
            - Parakeet en (TDT): ≈ ``0.2452`` (新 threshold から 245× margin)
            - Canary en (AED): ≈ ``0.0724`` (新 threshold から 72× margin)

            **典型 NeMo confidence (0.85+) ではなく低 scale の signal** (raw emission
            probability)。**threshold を高い値 (例 ``0.5``) に変更すると全 speech が
            false reject される深刻 regression** が起きるため要注意。
        avg_logprob_threshold: Voxtral 等の ``avg_logprob`` 用 strict-gated
            **global default** threshold (PR-A.4.1 Issue #311)。
            ``no_speech_prob`` / ``token_confidence_mean`` の両方が None の
            時のみ評価される (WhisperS2T 退行回避)。PR-A.4.1 実機 smoke
            verify (2026-06-11) で Voxtral speech mean -0.42 vs non-speech
            -1.53 → margin +1.0 → midpoint -1.02 → ``-1.0`` で 100% 分類可能。
            ``avg_logprob_thresholds`` dict に entry がない engine で fallback。
        avg_logprob_thresholds: **engine-specific** ``avg_logprob`` threshold の
            dict (PR-A.5.1 Issue #317)。``engine_name`` で lookup、entry なし
            時は ``avg_logprob_threshold`` (global) に fallback。Voxtral は
            margin +1.0 が大きく global ``-1.0`` で十分なため dict に load
            しない (design choice)。

            **Default entries** ([#334] PR-4 で Phase 2 report §4.1 Pareto 値に更新):

            - ``reazonspeech``: ``-0.40`` (Phase 2 §2.1 Pareto relaxed_B、 Phase 2
              の話し声 699 件で FRR 3.86% / clean 2.90%。 旧 PR-A.5.1 default
              ``-0.2`` は Phase 1 の clean 449 件で FRR 42.5% — corpus が違うので
              同じ条件の比較ではない)
            - ``qwen3-asr``: ``-0.42`` (Phase 2 §2.2 Pareto relaxed_C、 JA/EN 両方
              に単一 dict key で適用、 旧 PR-A.5.2 default ``-0.3`` から変更)

            **Opt-out 規約 (PR-A.5.1 codex-review Point 4 で明示)**:

            - ``avg_logprob_threshold=None``: **global fallback のみ off**。
              ``avg_logprob_thresholds`` dict に entry がある engine
              (ReazonSpeech default) は引き続き active のまま。
            - 全 avg_logprob 判定を完全 off にしたい場合は **両方を空に**:
              ``FilterConfig(avg_logprob_threshold=None,
              avg_logprob_thresholds={})`` を渡す。
            - ReazonSpeech のみ off にしたい場合は dict から削除 or
              ``FilterConfig(avg_logprob_thresholds={})`` (Voxtral は
              ``avg_logprob_threshold`` 経由で fallback)。
        compression_ratio_threshold: Whisper の hallucination signal (公式 default
            ``2.4``) 用 reject threshold。**extract logic は実装済** (``whispers2t_engine.py``
            の ``_extract_engine_confidence``)、ただし **現 CTranslate2 backend (少なくとも
            WhisperS2T base) で ``compression_ratio`` は常に ``None``** (``whispers2t_engine.py:31-33``
            smoke verify 済)。forward-compatibility のため field のみ保持、``should_reject``
            内で未参照 (Issue #334 Finding 5)。enable には (1) どの backend / model-size で
            populate されるか実機 verify、(2) Whisper 公式 default ``2.4`` を採用するか
            calibration、の 2 段階が必要。
    """

    mode: FilterMode = "on"
    # WhisperS2T: Phase 2 report ([#334] PR-4) §2.3 Pareto relaxed_B pass
    # (clean 2.67%、 SNR≥5 全て ≤ 2%、 F1=0.901)、 Whisper 公式 0.6 近傍。
    # 旧 default 0.5 は PR-A.0 実機 verify 値 (Phase 1 report §2)、
    # 新 default 0.71 に変更。
    no_speech_threshold: float = 0.71
    # Parakeet_ja: Phase 2 report §2.4 Pareto strict pass (clean 0.67%、
    # F1=0.961、 false reject 39→11 で 72% 削減)。 collateral: Parakeet_en /
    # Canary も同 scalar を共有 — Phase 2 未 calibrate だが speech mean 実測
    # (Parakeet_en 0.2452 / Canary 0.0724、 Phase 1 F2) から新 threshold 0.001
    # まで margin 十分。 旧 default 0.005 は PR-A.0 実機 verify 値。
    token_conf_threshold: float = 0.001
    avg_logprob_threshold: Optional[float] = -1.0
    avg_logprob_thresholds: Dict[str, float] = field(default_factory=lambda: {
        # ReazonSpeech: Phase 2 report ([#334] PR-4) §2.1 Pareto relaxed_B
        # (clean 2.9%、 SNR≥5 全て ≤ 4%、 F1=0.929)、 int8/float32 完全同一。
        # 旧 default -0.2 (PR-A.5.1 [#317] smoke verify 2026-06-11) は、 Phase 1
        # (clean 449 件) で FRR 42.5%。 新 default -0.40 は Phase 2 (話し声 699 件)
        # で FRR 3.86%。 corpus が違うので、 同じ条件の比較ではない。
        "reazonspeech": -0.40,
        # Qwen3-ASR: Phase 2 report ([#334] PR-4) §2.2 Pareto relaxed_C
        # (JA clean 2.23%、 F1=0.955、 SNR 10 dB borderline 6%)。 SNR 10 dB は
        # Layer 4 (production observe replay) 完了後に再確認。 単一 dict key で
        # JA/EN 両方に適用 — EN Phase 1 probe (speech -0.05、 applause -1.08)
        # は新 threshold -0.42 で safety verify 済 (speech pass 維持 / applause
        # reject 維持)。 旧 default -0.3 (PR-A.5.2 [#318] smoke verify 2026-06-12)
        # から permissive 方向に -0.12 変化。 F9 (engine+language subkey) は
        # EN calibration の別 Phase (Issue #338 の future) 完了後に対応。
        "qwen3-asr": -0.42,
    })
    compression_ratio_threshold: Optional[float] = None


@dataclass(frozen=True)
class FilterDecision:
    """Filter 判定の structured log entry。

    PR-A.3 calibration が parse 可能な形式で、reject 理由を engine_confidence
    込みで永続化できる。

    Attributes:
        source_id: StreamTranscriber の source 識別子 (mic 名 / file path 等)。
        engine: ``engine.get_engine_name()`` の値。
        text: ASR engine が生成した text (reject されても保持)。
        decision: ``"pass"`` か ``"reject"``。observe モードでも reject 判定は記録。
        reason: reject 理由 (例: ``"no_speech_prob 0.85 > 0.71"``)。pass の場合 None。
        engine_confidence: 判定に使った engine_confidence (signal 全体)。
        is_interim: この判定が interim path (``_transcribe_interim``) 由来なら
            ``True``、final segment path (``_transcribe_segment`` / async 版)
            由来なら ``False`` ([Issue #351])。 default ``False`` で backward
            compat 維持 (既存 caller / legacy log は final 相当扱い、 但し
            legacy log の interim/final は本質的に区別不能なので caveat あり)。
            calibration harness (``parse_observe.py``) は default で
            ``is_interim=True`` entry を除外する想定 (別 PR で対応)。
        part: 部分ごとに判定したとき (``TranscriptionResult.parts``、#518) の番号 (``"1/3"`` など)。
            結果全体を判定したときは ``None`` (log の JSON に ``"part"`` を出さない)。
    """

    source_id: str
    engine: str
    text: str
    decision: Literal["pass", "reject"]
    reason: Optional[str]
    engine_confidence: EngineConfidence
    is_interim: bool = False
    part: Optional[str] = None


def _engine_id_from_name(engine_name: Optional[str]) -> Optional[str]:
    """Display engine name から threshold lookup 用 ID を抽出 (PR-A.5.1 codex-review Point 1)。

    ``StreamTranscriber`` は ``engine.get_engine_name()`` の戻り値を
    ``apply_filter(engine_name=...)`` に渡す。これは display 用 string
    (例: ``"ReazonSpeech K2 (CPU, Int8)"``) で、各 engine が
    ``self.engine_name`` attribute に持つ ID (例: ``"reazonspeech"``) と
    異なる。本 helper は前者から後者を抽出して
    ``FilterConfig.avg_logprob_thresholds`` の dict key と照合可能にする。

    抽出ロジック (strip + lowercase + first whitespace-separated word):

    - ``"ReazonSpeech K2 (CPU, Int8)"`` → ``"reazonspeech"``
    - ``"ReazonSpeech K2 (CPU, Float32)"`` → ``"reazonspeech"``
    - ``"WhisperS2T base"`` → ``"whispers2t"``
    - ``"voxtral"`` → ``"voxtral"``
    - ``"canary"`` → ``"canary"``
    - ``"MockEngine"`` → ``"mockengine"``
    - ``None`` / ``""`` / 空白のみ → ``None``

    既存 engine が ``engine_name`` attribute (ID) として小文字単一 word を
    持つ慣習 (``reazonspeech_engine.py:41`` ``self.engine_name = 'reazonspeech'``、
    ``voxtral_engine.py:148``、``canary_engine.py:104``、
    ``whispers2t_engine.py:161``) と整合する。
    """
    if not engine_name:
        return None
    stripped = engine_name.strip()
    if not stripped:
        return None
    return stripped.lower().split()[0]


def should_reject(
    result: TranscriptionResult,
    config: FilterConfig,
    engine_name: Optional[str] = None,
) -> Tuple[bool, Optional[str]]:
    """Filter 判定。``(rejected, reason)`` を返す。

    判定順位:

    1. ``engine_confidence.is_available is False`` → fail-open (pass、reason=None)
    2. ``no_speech_prob > config.no_speech_threshold`` → reject (WhisperS2T 主)
    3. ``token_confidence_mean < config.token_conf_threshold`` → reject
       (Parakeet (ja/en) / Canary 主)
    4. **strict-gated** ``avg_logprob < threshold`` → reject
       (Voxtral / ReazonSpeech 主、PR-A.4.1 / PR-A.5.1 で追加)。threshold は
       ``config.avg_logprob_thresholds[engine_name]`` (engine-specific) →
       ``config.avg_logprob_threshold`` (global fallback) の順で lookup。
    5. それ以外 → pass

    各 signal は None を許容 (engine ごとに populate される field が異なるため)。

    PR-A.4.1 (Issue #311 v2.1) の strict gating ルール:

    - WhisperS2T は ``no_speech_prob`` **と** ``avg_logprob`` を両方 populate
      する (``whispers2t_engine.py:18-77``)。avg_logprob の global 判定を
      入れると、no_speech_prob が pass でも avg_logprob で false reject される
      退行が起きる。
    - そのため avg_logprob 判定は ``no_speech_prob is None`` AND
      ``token_confidence_mean is None`` の時のみ評価する (strict gate)。
    - Voxtral / ReazonSpeech のように avg_logprob だけ populate する engine
      では active になり、WhisperS2T / Parakeet (ja/en) / Canary は早期
      return で avg_logprob 経路に到達しない (退行ゼロ)。

    PR-A.5.1 (Issue #317) の engine-specific threshold:

    - Voxtral と ReazonSpeech は ``avg_logprob`` field を共用するが分布が
      桁違い (Voxtral speech -0.42 vs ReazonSpeech speech -0.11、Voxtral
      non-speech -1.53 vs ReazonSpeech non-speech -0.45)。global ``-1.0``
      threshold は ReazonSpeech には機能しない (全 pass)。
    - ``config.avg_logprob_thresholds: Dict[str, float]`` で engine-specific
      threshold を lookup。dict に entry がない engine (e.g. ``voxtral``) は
      ``config.avg_logprob_threshold`` (global default ``-1.0``) を使用
      (Voxtral は margin +1.0 が大きく global で十分、design choice)。
    - user が ``avg_logprob_threshold=None`` を渡すと **global fallback の
      みが off** になる。engine-specific dict (``avg_logprob_thresholds``)
      に entry がある engine (ReazonSpeech 等) は引き続き active。avg_logprob
      判定経路を完全 opt-out するには ``FilterConfig(avg_logprob_threshold
      =None, avg_logprob_thresholds={})`` のように両方を空にする
      (PR-A.5.1 codex-review Point 4 で仕様明示)。
    """
    ec = result.engine_confidence
    if not ec.is_available:
        return False, None

    if (
        ec.no_speech_prob is not None
        and ec.no_speech_prob > config.no_speech_threshold
    ):
        return True, (
            f"no_speech_prob {ec.no_speech_prob:.3f} > {config.no_speech_threshold}"
        )

    if (
        ec.token_confidence_mean is not None
        and ec.token_confidence_mean < config.token_conf_threshold
    ):
        return True, (
            f"token_confidence_mean {ec.token_confidence_mean:.5f} "
            f"< {config.token_conf_threshold}"
        )

    # PR-A.4.1 / PR-A.5.1: avg_logprob は他 signal 不在時のみ判定。
    # WhisperS2T も avg_logprob を populate するが、no_speech_prob path で
    # 既に処理済のためここでは見ない (false positive 回避)。
    # engine-specific threshold (PR-A.5.1) → global fallback の順で lookup。
    # **PR-A.5.1 codex-review Point 1 (HIGH)**: engine_name は display 用
    # string ("ReazonSpeech K2 (CPU, Int8)" 等) で渡されるため、dict key
    # (engine ID "reazonspeech") と一致しない。``_engine_id_from_name()``
    # で normalize してから lookup する。
    if (
        ec.no_speech_prob is None
        and ec.token_confidence_mean is None
        and ec.avg_logprob is not None
    ):
        threshold: Optional[float] = None
        engine_id = _engine_id_from_name(engine_name)
        if engine_id is not None:
            threshold = config.avg_logprob_thresholds.get(engine_id)
        if threshold is None:
            threshold = config.avg_logprob_threshold
        if threshold is not None and ec.avg_logprob < threshold:
            # debug 用に display name + 抽出 ID 両方を log (Point 1 検証可能に)
            if engine_name and engine_id and engine_id != engine_name.lower():
                engine_tag = f" (engine={engine_name}, id={engine_id})"
            elif engine_name:
                engine_tag = f" (engine={engine_name})"
            else:
                engine_tag = ""
            return True, (
                f"avg_logprob {ec.avg_logprob:.3f} < {threshold}{engine_tag}"
            )

    return False, None


def _decision_to_dict(decision: "FilterDecision") -> Dict[str, Any]:
    """``FilterDecision`` を PR-A.3 parser が読みやすい dict に変換 (Item 4 対応)。

    ``engine_confidence`` を inline 展開し、schema を:

    .. code-block:: json

        {
            "source_id": "default",
            "engine": "whispers2t",
            "text": "...",
            "decision": "reject",
            "reason": "no_speech_prob 0.800 > 0.71",
            "is_interim": false,
            "engine_confidence": {
                "no_speech_prob": 0.8,
                "avg_logprob": null,
                "compression_ratio": null,
                "token_confidence_mean": null,
                "is_available": true
            }
        }

    に固定する。`pass` 判定では ``reason`` が ``null`` になる。 ``is_interim``
    は [Issue #351] で追加 (interim path 由来なら ``true``、 final path 由来なら
    ``false``、 default ``false`` で backward compat)。 calibration parser
    は jsonl で受けて pandas DataFrame 等に load 可能。
    """
    ec = decision.engine_confidence
    out: Dict[str, Any] = {
        "source_id": decision.source_id,
        "engine": decision.engine,
        "text": decision.text,
        "decision": decision.decision,
        "reason": decision.reason,
        "is_interim": decision.is_interim,
        "engine_confidence": {
            "no_speech_prob": ec.no_speech_prob,
            "avg_logprob": ec.avg_logprob,
            "compression_ratio": ec.compression_ratio,
            "token_confidence_mean": ec.token_confidence_mean,
            "is_available": ec.is_available,
        },
    }
    if decision.part is not None:  # 部分ごとの判定 (#518) だけに付ける。結果全体の判定の schema は変えない
        out["part"] = decision.part
    return out


@dataclass(frozen=True)
class _UnitDecision:
    """判定の 1 単位 (結果全体、または部分の 1 つ) の判定。"""

    part: Optional[str]
    text: str
    engine_confidence: EngineConfidence
    rejected: bool
    reason: Optional[str]


def _judge(result: TranscriptionResult, config: FilterConfig, engine_name: str) -> List[_UnitDecision]:
    """判定する単位ごとの判定。部分が 2 つ以上なら部分ごと、そうでなければ結果全体を 1 つとして判定する (#518)。"""
    parts = result.parts
    if len(parts) < 2:
        rejected, reason = should_reject(result, config, engine_name=engine_name)
        return [_UnitDecision(None, result.text, result.engine_confidence, rejected, reason)]
    decisions = []
    for i, part in enumerate(parts, start=1):
        unit = TranscriptionResult(text=part.text, confidence=result.confidence, engine_confidence=part.engine_confidence)
        rejected, reason = should_reject(unit, config, engine_name=engine_name)
        decisions.append(_UnitDecision(f"{i}/{len(parts)}", part.text, part.engine_confidence, rejected, reason))
    return decisions


def _kept(result: TranscriptionResult, decisions: List[_UnitDecision]) -> Optional[TranscriptionResult]:
    """捨てなかった単位で結果を作り直す。全部捨てたら ``None``、何も捨てなければ ``result`` そのまま。"""
    if all(d.rejected for d in decisions):
        return None
    if not any(d.rejected for d in decisions):
        return result
    kept = tuple(part for part, d in zip(result.parts, decisions) if not d.rejected)
    if len(kept) == 1:
        return replace(result, text=kept[0].text, engine_confidence=kept[0].engine_confidence, parts=(), part_separator="")
    return replace(
        result,
        text=result.part_separator.join(p.text for p in kept),
        engine_confidence=combine_part_confidences(kept),
        parts=kept,
    )


def filter_result(
    result: TranscriptionResult, config: FilterConfig, *, engine_name: str
) -> Optional[TranscriptionResult]:
    """``apply_filter`` と同じ判定で、filter を通した結果を返す (log は出さない)。

    mode が ``"on"`` でなければ ``result`` そのまま。部分 (``result.parts``) があれば部分ごとに判定し、捨てる部分の
    文を除いた結果を返す。全部捨てたら ``None``。長尺の評価で閾値を変えた出力を計算するとき
    (``benchmarks.longform.drops``) に、CLI と同じ判定にするため。
    """
    if config.mode != "on":
        return result
    return _kept(result, _judge(result, config, engine_name))


def apply_filter(
    result,
    config: FilterConfig,
    *,
    source_id: str,
    engine_name: str,
    is_interim: bool = False,
) -> Optional[TranscriptionResult]:
    """Filter を適用し、reject 時は ``None`` を返す。

    Modes:

    - ``"off"``: filter を skip。log 出力もしない (旧 PR-A.0 挙動)。
    - ``"observe"``: 判定 + **pass / reject 両方** JSON log。result は素通り
      (PR-A.3 calibration 用の data 収集、codex-review #310 Item 4 対応)。
    - ``"on"``: 判定 + **reject 時のみ** JSON log + ``None`` 返却 (silent drop)。
      pass は production で spam 防止のため log しない。

    Log format: ``"confidence_filter[<mode>]: <JSON>"``。JSON schema は
    ``_decision_to_dict()`` を参照。

    fail-open:

    - ``engine_confidence.is_available is False`` の結果は pass-through。
      qwen3asr auto-detect mode (``--language=auto``、wrapper fallback path)
      や score 抽出失敗時などが該当する。Voxtral は PR-A.4.1 ([#311]) から
      avg_logprob を populate するため filter 対象 (strict-gated、
      ``should_reject`` docstring 参照)。Canary は PR-A.4.2 ([#311]) から
      token_confidence_mean を populate するため filter 対象 (Parakeet_ja
      と同 path 共用)。ReazonSpeech は PR-A.5.1 ([#317]) から、qwen3asr
      (language 明示時) は PR-A.5.2 ([#318]) から avg_logprob を populate
      するため filter 対象 (それぞれ engine-specific threshold)。
    Args:
        result: ASR engine の戻り値 (必ず ``TranscriptionResult``)。
            Issue #321 PR #3 で旧 tuple/dict adapter fallback を削除済、
            契約違反は ``AttributeError`` を raise して fail-fast
            (``TranscriptionEngine`` Protocol docstring 参照)。
        config: filter mode + thresholds。
        source_id: log 用の source 識別子。
        engine_name: log 用の engine 名 (``engine.get_engine_name()`` の値)。
        is_interim: この判定が interim path (``_transcribe_interim``) 由来かを
            示す flag ([Issue #351])。 default ``False`` (final segment path
            由来を想定、 backward compat 維持)。 log entry の
            ``"is_interim"`` field に反映され、 calibration harness
            (``parse_observe.py``) が interim を除外するのに使う想定。
            legacy log (この field 追加前の entry) の interim/final は本質的に
            区別不能なので、 harness 側 default 挙動は ``is_interim=False``
            相当の final assumption で parse する compromise を取る予定
            (別 PR、 [Issue #351] PR 2 で対応)。

    Returns:
        ``"on"`` モードで reject 時のみ ``None``。部分 (``result.parts``) の一部だけを捨てたときは、捨てなかった
        部分で作り直した結果 (#518)。それ以外は result そのまま。
    """
    if config.mode == "off":
        return result

    # PR-A.5.1 (Issue #317): engine_name を pass-through で
    # engine-specific threshold lookup を有効化。部分があれば部分ごとに判定する (#518)
    decisions = _judge(result, config, engine_name)

    # Log 出力規約 (codex-review #310 Item 4):
    # - observe: pass/reject 両方を log (calibration 用 data 収集)
    # - on: reject のみ log (production spam 防止)
    for unit in decisions:
        if config.mode == "observe" or unit.rejected:
            decision = FilterDecision(
                source_id=source_id,
                engine=engine_name,
                text=unit.text,
                decision="reject" if unit.rejected else "pass",
                reason=unit.reason,
                engine_confidence=unit.engine_confidence,
                is_interim=is_interim,
                part=unit.part,
            )
            log_payload = json.dumps(_decision_to_dict(decision), ensure_ascii=False)
            logger.info("confidence_filter[%s]: %s", config.mode, log_payload)

    if config.mode == "on":
        return _kept(result, decisions)

    return result
