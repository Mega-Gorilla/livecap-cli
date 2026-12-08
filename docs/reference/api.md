# API リファレンス

livecap-cli をライブラリとして使用するための API リファレンスです。

## 目次

- [インポート](#インポート)
- [EngineFactory](#enginefactory)
- [EngineMetadata.recommend()](#enginemetadatarecommend-issue-286)
- [MicrophoneSource](#microphonesource)
- [DeviceInfo](#deviceinfo)
- [StreamTranscriber](#streamtranscriber)
- [TranscriptionResult](#transcriptionresult)
- [VADConfig](#vadconfig)
- [NoiseGate](#noisegate)
- [NoiseAnalysis / analyze_noise_samples](#noiseanalysis--analyze_noise_samples)
- [FileTranscriptionPipeline](#filetranscriptionpipeline)
- [build_srt / write_srt](#build_srt--write_srt-srt-serializer-issue-363)
- [Resource 設定と readback (livecap_cli.resources)](#resource-設定と-readback-livecap_cliresources-issue-375)
- [ASCII path 保証 (livecap_cli.paths)](#ascii-path-保証-livecap_clipaths-issue-375)
- [CUDA メモリの解放 (livecap_cli.runtime)](#cuda-メモリの解放-livecap_cliruntime-issue-462)

---

## インポート

```python
from livecap_cli import (
    # エンジン
    EngineFactory,
    EngineMetadata,
    EngineInfo,

    # 音声ソース
    MicrophoneSource,
    FileSource,
    AudioSource,
    DeviceInfo,

    # 文字起こし
    StreamTranscriber,
    TranscriptionResult,
    InterimResult,
    FileTranscriptionPipeline,
    build_srt,      # SRT serializer (Issue #363)
    write_srt,

    # VAD
    VADConfig,
    VADProcessor,
    VADSegment,
    VADState,

    # エラー
    TranscriptionError,
    EngineError,
)

# Audio utilities (ノイズゲート / キャリブレーション)
from livecap_cli.audio import (
    NoiseGate,
    NoiseAnalysis,
    analyze_noise_samples,
)
```

---

## EngineFactory

ASR エンジンの作成・管理を行うファクトリークラス。

### メソッド

| メソッド | 戻り値 | 説明 |
|---------|--------|------|
| `get_available_engines()` | `Dict[str, Dict[str, str]]` | 利用可能なエンジン一覧を取得 |
| `get_engine_info(engine_type)` | `Optional[Dict[str, Any]]` | 特定エンジンの詳細情報を取得 |
| `get_engines_for_language(lang_code)` | `Dict[str, Dict[str, Any]]` | 指定言語に対応したエンジン一覧を取得 |
| `create_engine(engine_type, device, **options)` | `BaseEngine` | エンジンインスタンスを作成 |

### 使用例

```python
from livecap_cli import EngineFactory

# エンジン一覧を取得
engines = EngineFactory.get_available_engines()
for engine_id, info in engines.items():
    print(f"{engine_id}: {info['name']}")
    # 出力例: whispers2t: WhisperS2T

# 特定エンジンの詳細情報を取得
info = EngineFactory.get_engine_info("whispers2t")
print(info)
# {
#     'name': 'WhisperS2T',
#     'description': 'Multilingual ASR model with selectable model sizes...',
#     'supported_languages': ['en', 'ja', 'zh', ...],
#     'default_params': {'model_size': 'large-v3', ...},
#     'available_model_sizes': ['tiny', 'base', 'small', ...]
# }

# 日本語対応エンジンを取得
ja_engines = EngineFactory.get_engines_for_language("ja")
for engine_id in ja_engines:
    print(engine_id)  # reazonspeech, parakeet_ja, qwen3asr, whispers2t

# エンジンを作成
engine = EngineFactory.create_engine(
    "whispers2t",
    device="cuda",        # "cuda", "cpu", または None (自動検出)
    model_size="base",    # whispers2t 固有オプション
)
engine.load_model()       # モデルをロード（必須）
```

### `get_engine_info()` の戻り値

| キー | 型 | 説明 |
|-----|-----|------|
| `name` | `str` | エンジン表示名 |
| `description` | `str` | エンジンの説明 |
| `supported_languages` | `List[str]` | 対応言語コード一覧（呼び出しごとに独立した copy — 変更しても正本に影響しない。正本 `EngineInfo.supported_languages` は tuple で不変、Issue #230） |
| `default_params` | `Dict[str, Any]` | デフォルトパラメータ |
| `available_model_sizes` | `Optional[List[str]]` | 選択可能なモデルサイズ（whispers2t のみ） |

### 利用可能なエンジン

| ID | モデル | 言語 | 既定言語¹ | auto² | 備考 |
|----|--------|------|----------|------|------|
| `reazonspeech` | ReazonSpeech K2 v2 | ja | ja | ✗ | 日本語特化 |
| `parakeet` | Parakeet TDT 0.6B v2 | en | en | ✗ | 英語特化 |
| `parakeet_ja` | Parakeet TDT CTC 0.6B JA | ja | ja | ✗ | 日本語特化 |
| `canary` | Canary 1B Flash | en, de, fr, es | en | ✗ | 多言語 |
| `voxtral` | Voxtral Mini 3B | en, es, fr 等 | auto | ✓ | 多言語 |
| `qwen3asr` | Qwen3-ASR 0.6B | 30言語 | ja | ✓ | 多言語 |
| `qwen3asr_large` | Qwen3-ASR 1.7B | 30言語 | ja | ✓ | 多言語 (0.6B より高精度・重い) |
| `whispers2t` | WhisperS2T | 99言語 | ja | ✗ | モデルサイズ選択可 |

¹ `EngineInfo.cli_default_language` — 言語未指定時の実効値 (Issue #365)
² `EngineInfo.supports_language_auto` — native 自動言語検出 (`"auto"` 指定可)

`EngineInfo.accepts_language` (property) は engine の constructor が `language` 引数を持つか
(= 複数言語に対応する engine: 上表の canary / voxtral / qwen3asr / qwen3asr_large / whispers2t)。
CLI・VAD 最適化・ASR ベンチマークは、これが `True` の engine にだけ認識言語を渡す。

### 推論 dtype (`dtype`、#470)

torch で推論する engine (`qwen3asr` / `qwen3asr_large` / `parakeet` / `parakeet_ja` / `canary`) は `dtype` option を受けます。

| 値 | 意味 |
|----|------|
| `"auto"` (既定) | CUDA かつ bf16 をネイティブに計算できる GPU (compute capability 8.x 以降 = RTX 30 / A100 以降) なら `"bfloat16"`、CPU とそれより前の GPU は `"float32"` |
| `"bfloat16"` / `"float16"` / `"float32"` | そのまま使う |

bf16 では精度を保ったまま VRAM がおよそ半分になります (例: `qwen3asr_large` 9.1 GB → 4.6 GB、`canary` 3.5 GB → 1.8 GB)。測定は [docs/research/torch-engines-bf16-2026-11.md](../research/torch-engines-bf16-2026-11.md)。解決した値は初期化時のログ (`Using bfloat16 for Qwen3-ASR (auto: GPU compute capability 8.9).` 等) と `engine.dtype` で確認できます。

```python
# 以前と同じ fp32 で読み込む
engine = EngineFactory.create_engine("qwen3asr_large", device="cuda", dtype="float32")
```

## EngineMetadata.resolve_language() (Issue #365)

CLI `--language` の単一解決点。engine 別の既定値・対応言語・auto 対応を
`EngineInfo` metadata (上表) に基づいて解決する。

```python
EngineMetadata.resolve_language(engine_id: str, requested: Optional[str]) -> str
```

| 入力 | 挙動 |
|---|---|
| `None` / 空文字 (未指定) | `EngineInfo.cli_default_language` を返す |
| 具体言語 (`"en"`, `"ja-JP"`, `"EN"` 等) | BCP-47 → primary language subtag へ正規化 (`to_iso639_1`; `ja-JP`→`ja`、`yue-HK`→`yue`) 後、`supported_languages` を検証して返す |
| `"auto"` (case-insensitive) | `supports_language_auto=True` の engine のみ `"auto"` を返す |
| 非対応言語 / auto 非対応 engine への auto / 未知 engine ID | **`ValueError`** (モデルロード前の fail-fast 用) |
| 不正形式コード (`"notalang!!"` 等) | `langcodes.LanguageTagError` を **`ValueError` に変換**して送出 |

```python
from livecap_cli.engines import EngineMetadata

EngineMetadata.resolve_language("whispers2t", None)      # -> "ja"
EngineMetadata.resolve_language("whispers2t", "ja-JP")   # -> "ja"
EngineMetadata.resolve_language("voxtral", "auto")       # -> "auto"
EngineMetadata.resolve_language("whispers2t", "auto")    # ValueError
EngineMetadata.resolve_language("reazonspeech", "en")    # ValueError (ja のみ)
```

> **engine 追加時の注意**: 登録 engine は `cli_default_language` の明示が必須
> (値は `supported_languages` 内、または auto 対応 engine の `"auto"`)。
> `cli_default_language` は **CLI の未指定時ポリシー**であり engine constructor
> の default とは独立 (qwen3asr は意図的に constructor=auto / CLI=ja)。
> 言語データの正本規約 (hardcode 禁止・派生元) を含め、詳細は
> `docs/contributor/adding-an-engine.md` §3.1。

---

## EngineMetadata.recommend() (Issue #286)

言語 × ハードウェアに最適な ASR エンジンを **優先度順 (rank)** で推奨する。GUI の setup wizard 等が「どのエンジンを選ぶべきか」を提示する用途を想定した追加 API。

```python
@classmethod
def recommend(
    language: str,
    gpu_available: bool = False,
    vram_gb: Optional[float] = None,
) -> List[EngineRecommendation]
```

| 引数 | 型 | 説明 |
|-----|-----|------|
| `language` | `str` | 認識言語 (BCP-47 / ISO 639-1)。内部で ISO 639-1 に正規化 |
| `gpu_available` | `bool` | CUDA が利用可能か (`torch.cuda.is_available()` の結果を渡す) |
| `vram_gb` | `Optional[float]` | GPU VRAM (GB)。`None` なら VRAM 容量での絞り込みをしない |

戻り値は `EngineRecommendation` の `rank` 昇順リスト。

- **hard 除外は「言語非対応」のみ**。VRAM 超過は除外せず `ReasonCode.EXCEEDS_VRAM` + 低スコアで沈める (呼出側で gray-out 可能)。
- 同 quality 内の順序は **ハードウェア適合に依存** (GPU では VRAM 既知のエンジン、CPU では realtime 可能なエンジンが上位)。
- **GPU があるときだけ、GPU で実測した品質を重ねる** ([#488](https://github.com/Mega-Gorilla/livecap-cli/issues/488) B)。`EngineInfo.gpu_quality_tier` (whispers2t は推奨する大きさの品質) で、今は日本語だけ。#488 の長尺の評価の CER で、Whisper large-v3 (11.5%)・Qwen3-ASR 1.7B (12.6%) が best、Qwen3-ASR 0.6B (14.9%)・ReazonSpeech (20.4%)・Parakeet ja (20.7%) が good、Whisper base (38.3%) が fallback。**実測で下がった段階はいつも使い、上がった段階は VRAM に収まると分かるときだけ使う** (収まらない、または収まるか分からない engine を 1 位に推さないため)。`vram_gb=None` では、VRAM の要件を持つ engine (Qwen3-ASR 1.7B など) は上げない。VRAM の要件を持たない engine (軽量なもの、大きさを VRAM で選ぶ whispers2t) は収まるとみなす。CPU だけの環境では使わない (GPU 前提の重い engine を CPU で上位に出さないため)。
- whispers2t に推奨する大きさは `EngineMetadata.recommend_whisper_model_size(gpu_available, vram_gb)` でも取れる (CLI の `--model-size` の既定も同じ規則)。

### `EngineRecommendation` (NamedTuple)

| 属性 | 型 | 説明 |
|-----|-----|------|
| `engine_id` | `str` | エンジン ID |
| `params` | `Dict[str, Any]` | `create_engine(engine_id, device=..., **params)` にそのまま渡せる。whispers2t のみ `{"model_size": ...}`、他は空 dict |
| `rank` | `int` | 1 始まりの優先度 |
| `quality` | `str` | `"best"` / `"good"` / `"fallback"` |
| `reason_codes` | `List[ReasonCode]` | 推奨理由コード (i18n 用) |
| `scores` | `Dict[str, float]` | 分解スコア (`quality_score` / `hardware_fit_score` / `latency_score` / `streaming_score`) |

`ReasonCode` は `language_specialized` / `multilingual` / `fits_vram` / `exceeds_vram` / `streaming_supported` / `offline_only` / `realtime_on_cpu` / `only_candidate` / `fallback` 等の enum。自由文でなくコードを返すため GUI 側で `translate("engines.reason.{code}")` 等により localize できる。

### 使用例

```python
from livecap_cli import EngineMetadata, EngineFactory

# GPU 8GB の日本語ユーザー向けに推奨を取得
recs = EngineMetadata.recommend("ja", gpu_available=True, vram_gb=8.0)
for r in recs:
    print(r.rank, r.engine_id, r.quality, r.params, [c.value for c in r.reason_codes])
# 1 whispers2t     best {'model_size': 'large-v3'} ['multilingual', 'streaming_supported', 'low_compute', 'gpu_recommended']
# 2 parakeet_ja    good {} ['language_specialized', 'fits_vram', 'streaming_supported', 'gpu_recommended']
# 3 qwen3asr       good {} ['multilingual', 'fits_vram', 'offline_only', 'gpu_recommended']
# 4 reazonspeech   good {} ['language_specialized', 'streaming_supported', 'low_compute']
# 5 qwen3asr_large good {} ['multilingual', 'exceeds_vram', 'offline_only', 'gpu_recommended']
# (1.7B は 8 GB に収まらないので good のまま。24 GB では 1 位が qwen3asr_large、2 位が whispers2t)

# 推奨トップをそのまま起動 (params は create_engine にそのまま展開できる)
best = recs[0]
engine = EngineFactory.create_engine(best.engine_id, device="cuda", **best.params)
```

---

## MicrophoneSource

マイク入力からの音声キャプチャを行うクラス。

### コンストラクタ

```python
MicrophoneSource(
    device: Optional[int | str] = None,  # デバイスインデックスまたは名前（None=デフォルト）
    sample_rate: int = 16000,            # サンプリングレート
    chunk_ms: int = 100,                 # チャンクサイズ（ミリ秒）
)
```

### クラスメソッド

| メソッド | 戻り値 | 説明 |
|---------|--------|------|
| `list_devices()` | `List[DeviceInfo]` | 利用可能なマイクデバイス一覧を取得 |

### 使用例

```python
from livecap_cli import MicrophoneSource

# デバイス一覧を取得
devices = MicrophoneSource.list_devices()
for dev in devices:
    default_mark = " (default)" if dev.is_default else ""
    print(f"[{dev.index}] {dev.name} (ch:{dev.channels}){default_mark}")

# マイクから音声をキャプチャ
with MicrophoneSource(device=0) as mic:
    for chunk in mic:  # 同期イテレータ
        process(chunk)  # numpy.ndarray (float32)

# 非同期使用
async with MicrophoneSource() as mic:
    async for chunk in mic:
        await process(chunk)
```

> **Note**: MicrophoneSource は PortAudio に依存しています。`sudo apt-get install libportaudio2` (Ubuntu) または `brew install portaudio` (macOS) が必要です。

---

## DeviceInfo

オーディオデバイス情報を格納する dataclass。

### 属性

| 属性 | 型 | 説明 |
|-----|-----|------|
| `index` | `int` | デバイスインデックス |
| `name` | `str` | デバイス名 |
| `channels` | `int` | 入力チャンネル数 |
| `sample_rate` | `int` | デフォルトサンプリングレート |
| `is_default` | `bool` | デフォルトデバイスかどうか |

### 使用例

```python
from livecap_cli import MicrophoneSource

devices = MicrophoneSource.list_devices()
for dev in devices:
    print(f"Index: {dev.index}")
    print(f"Name: {dev.name}")
    print(f"Channels: {dev.channels}")
    print(f"Sample Rate: {dev.sample_rate}")
    print(f"Is Default: {dev.is_default}")
```

---

## StreamTranscriber

VAD + ASR を組み合わせたストリーミング文字起こしクラス。

### コンストラクタ

```python
StreamTranscriber(
    engine: TranscriptionEngine,              # ASR エンジン（必須）
    translator: Optional[BaseTranslator] = None,  # 翻訳エンジン
    source_lang: Optional[str] = None,        # ソース言語（translator 使用時必須）
    target_lang: Optional[str] = None,        # ターゲット言語（translator 使用時必須）
    vad_config: Optional[VADConfig] = None,   # VAD 設定
    vad_processor: Optional[VADProcessor] = None,  # VAD プロセッサ（テスト用）
    source_id: str = "default",               # ソース識別子
    max_workers: int = 1,                     # ワーカースレッド数
    result_coalescer: Optional[ResultCoalescer] = None,  # 短文結合
    noise_gate: Optional[NoiseGate] = None,   # NoiseGate (pre-VAD per-sample peak)
    # === EnergyGate (#292; engine-input low-energy guard) ===
    engine_min_rms_dbfs: float = -45.0,       # threshold (dBFS); float("-inf") で opt-out
    engine_energy_metric: str = "max_frame_rms",  # 4 metric から選択
    engine_energy_frame_ms: float = 32.0,     # frame size (ms)
    # === Confidence filter (PR-A.1 / Issue #308) ===
    filter_config: Optional[FilterConfig] = None,  # None → FilterConfig() (= mode="on" default)
)
```

### パラメータ詳細

| パラメータ | 必須 | デフォルト | 説明 |
|-----------|:---:|-----------|------|
| `engine` | ✅ | - | 文字起こしエンジン（`load_model()` 済みであること） |
| `translator` | - | `None` | 翻訳エンジン（設定時は source_lang/target_lang 必須） |
| `source_lang` | - | `None` | 翻訳元言語コード（例: `"ja"`） |
| `target_lang` | - | `None` | 翻訳先言語コード（例: `"en"`） |
| `vad_config` | - | `None` | VAD 設定（vad_processor 未指定時に使用） |
| `vad_processor` | - | `None` | カスタム VAD プロセッサ（テスト用） |
| `source_id` | - | `"default"` | 音声ソースの識別子 |
| `max_workers` | - | `1` | 文字起こし用スレッドプールのワーカー数 |
| `noise_gate` | - | `None` | NoiseGate (pre-VAD)。per-sample peak envelope。 |
| `engine_min_rms_dbfs` | - | `-45.0` | EnergyGate threshold (per-segment RMS dBFS)。`float("-inf")` で opt-out。 |
| `engine_energy_metric` | - | `"max_frame_rms"` | EnergyGate の energy 指標。後述「Energy metric の選択」参照。 |
| `engine_energy_frame_ms` | - | `32.0` | frame-based metrics の窓長 (ms)。`whole_rms` では無視。 |
| `filter_config` | - | `None` | Engine confidence filter 設定 (PR-A.1 [#308])。`None` 渡しで内部的に `FilterConfig()` (= `mode="on"`、default ON) を構築。`FilterConfig(mode="off")` で PR-A.0 相当の挙動 (filter 無効) に戻せる。`FilterConfig(mode="observe")` は judge を JSON log するが reject しない (PR-A.3 calibration 用)。詳細は後述「Confidence filter (PR-A.1)」参照。 |

> ⚠ **物理量の警告**: `engine_min_rms_dbfs` は **per-segment / per-frame RMS** unit。
> `NoiseGate.threshold_db` (per-sample peak envelope) とは物理量が異なるため、
> 同じ値を共有してはいけません。`levels` コマンドはそれぞれ別の suggested 値
> (`suggested_threshold_db` / `suggested_engine_min_rms_dbfs`) を出力します。

> 💡 **Calibration の推奨**: `engine_min_rms_dbfs=-45.0` (default) は whisper
> recording / 遠距離マイクを壊さないための保守値です。実音源プローブで
> hallucination が顕在化する環境では:
>
> 1. `livecap-cli levels --mic <id> --duration 5 --json` で calibration
> 2. `suggested_engine_min_rms_dbfs` フィールドを取得
> 3. `StreamTranscriber(engine_min_rms_dbfs=<calibrated>)` で渡す
>
> 実測ベースで default 26 % → calibrated 78 % の hallucination 削減差があります
> (詳細: `docs/reference/cli.md` 「EnergyGate の限界と推奨運用」)。

### Confidence filter (PR-A.1)

PR-A.0 ([#309](https://github.com/Mega-Gorilla/livecap-cli/pull/309)) で expose した `TranscriptionResult.engine_confidence` を読み、字幕に出る前に「非音声」判定 output を弾く post-ASR filter。直接 API 利用でも default で `mode="on"` が適用されます。

```python
from livecap_cli import StreamTranscriber
from livecap_cli.transcription.confidence_filter import FilterConfig

# default: filter on (production 推奨)
transcriber = StreamTranscriber(engine=engine)
#   ↑ 内部で FilterConfig() (= mode="on") を構築

# PR-A.0 相当 (filter なし) に戻す
transcriber = StreamTranscriber(
    engine=engine,
    filter_config=FilterConfig(mode="off"),
)

# observe (judge を JSON log するが reject しない; PR-A.3 calibration 用)
transcriber = StreamTranscriber(
    engine=engine,
    filter_config=FilterConfig(mode="observe"),
)

# threshold をプログラム的に override (sweep harness / 実験用)
transcriber = StreamTranscriber(
    engine=engine,
    filter_config=FilterConfig(
        mode="on",
        no_speech_threshold=0.85,       # WhisperS2T 用、default 0.71 (Phase 2)
        token_conf_threshold=0.0005,    # Parakeet_ja 用、default 0.001 (Phase 2)
    ),
)
```

| `FilterConfig` 引数 | デフォルト | 説明 |
|---|---|---|
| `mode` | `"on"` | `"off"` / `"observe"` / `"on"` のいずれか。 |
| `no_speech_threshold` | `0.71` | WhisperS2T の `no_speech_prob` がこれより上なら reject。 Phase 2 report ([#334] PR-4) §2.3 Pareto relaxed_B (clean 2.67%、 SNR≥5 全て ≤ 2%、 F1=0.901)、 Whisper 公式 0.6 近傍。 旧 default 0.5 は PR-A.0 実機 verify 値。 |
| `token_conf_threshold` | `0.001` | Parakeet (ja/en) / Canary の `token_confidence_mean` がこれより下なら reject。 Phase 2 report §2.4 Pareto strict pass (Parakeet_ja: F1=0.961、 false reject 39→11 で 72% 削減)。 Parakeet_en / Canary は Phase 2 未 calibrate だが speech mean 実測 (Parakeet_en 0.2452 / Canary 0.0724) から margin 十分。 旧 default 0.005 は PR-A.0 実機 verify 値。 |
| `avg_logprob_threshold` | `-1.0` | **global default** `avg_logprob` threshold (PR-A.4.1 [#311] Voxtral smoke verify 値、Whisper 慣習値とも一致)。`avg_logprob_thresholds` dict に entry がない engine で fallback。**strict-gated**: `no_speech_prob` と `token_confidence_mean` が両方 None の時のみ評価される (WhisperS2T 退行回避)。`None` を渡すと **global fallback のみ off**。engine-specific threshold (`avg_logprob_thresholds`) も含めて完全に off にする場合は `avg_logprob_threshold=None, avg_logprob_thresholds={}` を指定する (PR-A.5.1 [#317] codex-review Point 4 で仕様明示)。 |
| `avg_logprob_thresholds` | `{"reazonspeech": -0.40, "qwen3-asr": -0.42}` | **engine-specific** `avg_logprob` threshold dict。 Phase 2 report §2.1/§2.2 で 4 engine の Pareto gate 適用値。 ReazonSpeech (relaxed_B、 clean 2.9%、 int8/float32 完全同一、 Phase 2 の話し声 699 件で FRR 3.86%。 旧 default -0.20 は Phase 1 の clean 449 件で FRR 42.5% — corpus が違うので同じ条件の比較ではない)、 qwen3-asr (relaxed_C、 JA/EN 両方に適用、 SNR 10 borderline は Layer 4 で再確認)。 `engine_name` で lookup (display string → `_engine_id_from_name()` で normalize)、entry なし時は `avg_logprob_threshold` (global) fallback。 |
| `compression_ratio_threshold` | `None` | 予約 field、Finding 5 で継続検討中 (別 PR)。 |

Voxtral は PR-A.4.1 から `engine_confidence.avg_logprob` を populate するため filter 対象 (上記 strict-gated)。**Canary は PR-A.4.2 から `engine_confidence.token_confidence_mean` を populate するため filter 対象** (greedy decoding 経由、Parakeet_ja と同じ `token_conf_threshold` を共用)。**Parakeet 英語は PR-A.4.3 [#316] から同 `token_confidence_mean` を populate するため filter 対象** (TDT + `preserve_alignments` 経由)。**ReazonSpeech は PR-A.5.1 [#317] から `engine_confidence.avg_logprob` を populate するため filter 対象** (sherpa-onnx `OfflineRecognitionResult.ys_log_probs` mean を Voxtral と同 semantics で、Phase 2 report ([#334] PR-4) の engine-specific threshold `-0.40` で評価)。**qwen3asr は PR-A.5.2 [Issue #318] から wrapper bypass + `repetition_penalty=1.1 / no_repeat_ngram_size=3` で生成し、選ばれた token の log-prob から `avg_logprob` を populate するため filter 対象** (#503 から、全語彙のスコアを GPU に残す `output_scores=True` を使わず、同じ値を 1 ステップずつ計算する) (両言語 en/ja で confirmed、Phase 2 report §2.2 で engine-specific threshold `-0.42` に更新、**7 engine 対応で PR-A 系列完成**)。CLI の `--confidence-filter` / `LIVECAP_CONFIDENCE_FILTER` env var を経由せず、直接 `filter_config` を渡せばユーザー側が完全に制御できます。詳細は [`audio-filter-reference.md`](../audio-filter-reference.md) §5。

#### Qwen3-ASR auto-detect mode の fail-open caveat (Issue [#334] Finding 6)

`Qwen3ASREngine` を `language=None` (auto-detect mode) で初期化した場合、`_transcribe_via_wrapper_fallback` path に入り **`engine_confidence` が全 None** になります。confidence filter は `engine_confidence.is_available is False` を **fail-open 規約** で pass-through するため、`filter_config.mode="on"` を指定しても **実質的に filter は無効** になります (= reject は 1 件も起きない)。

**Programmatic API 利用者向けの動作変更 (PR #336)**: 上記の組合せが発生すると `StreamTranscriber.__init__` で 1 回 `logger.warning(...)` が出ます (filter / engine の交差点で notify、Issue #334 reviewer 指摘の architectural separation に従い engine init 層ではなく stream 層で実装)。

| filter mode | engine | language | warning |
|---|---|---|---|
| `"off"` | (任意) | (任意) | ❌ なし (filter 不要) |
| `"on"` / `"observe"` | Qwen3-ASR 以外 | (任意) | ❌ なし |
| `"on"` / `"observe"` | Qwen3-ASR (`qwen3asr` / `qwen3asr_large`) | `"Japanese"` / `"English"` 等 | ❌ なし (wrapper bypass で filter active) |
| **`"on"` / `"observe"`** | **Qwen3-ASR (`qwen3asr` / `qwen3asr_large`)** | **`None`** (auto-detect) | **✅ 1 回 warn** |

Qwen3-ASR family の判定は `EngineMetadata` で `Qwen3ASREngine` に登録された engine ID (0.6B / 1.7B とも、[#470](https://github.com/Mega-Gorilla/livecap-cli/issues/470))。

**警告メッセージ例**:
```
WARNING  livecap_cli.transcription.stream:stream.py:431 Qwen3-ASR auto-detect mode
(language=None): confidence filter is effectively disabled (engine_confidence
unavailable in this path). Specify language explicitly to enable filtering
(e.g., language='Japanese'). See Issue #334 Finding 6.
```

**filter を有効化する場合**: `Qwen3ASREngine(language="Japanese")` (or `"English"` 等の Qwen3-ASR が受け入れる言語名) を明示的に指定すると wrapper bypass path で `compute_transition_scores` 経由の `avg_logprob` が populate され、threshold `-0.42` ([#334] PR-4 で Phase 2 report §2.2 Pareto relaxed_C に更新、 旧 `-0.3`、 engine-specific) で reject 判定が機能します。

```python
from livecap_cli import StreamTranscriber, EngineFactory
from livecap_cli.transcription.confidence_filter import FilterConfig

# ❌ Anti-pattern: filter on にしても reject されない (warning が 1 回出る)
engine = EngineFactory.create_engine("qwen3asr", language=None)  # auto-detect
transcriber = StreamTranscriber(
    engine=engine,
    filter_config=FilterConfig(mode="on"),  # ← 効かない
)

# ✅ Recommended: language を明示して filter を有効化
engine = EngineFactory.create_engine("qwen3asr", language="Japanese")
transcriber = StreamTranscriber(
    engine=engine,
    filter_config=FilterConfig(mode="on"),  # ← active、threshold -0.42 で reject 判定 ([#334] PR-4 で Phase 2 report §2.2 に更新)
)
```

**CLI users への影響**: CLI default は `--language ja` のため `livecap-cli transcribe ... --engine qwen3asr ...` / `--engine qwen3asr_large` 形式の利用者は通常通り protected。`--language auto` を明示指定した場合のみ本警告に該当します。

### Energy metric の選択 (`engine_energy_metric`)

`_segment_energy_dbfs(audio, sample_rate, metric, frame_ms) -> float` (公開: `livecap_cli.audio._segment_energy_dbfs`) が per-segment energy を測定します。

| Metric | 説明 | Trade-off |
|---|---|---|
| `max_frame_rms` (default) | `frame_ms` 窓ごとの RMS の max | VAD padding 希釈に強い (短文発話/ささやきでも実 speech 部分を捕捉)。単発 transient で false-pass する可能性。 |
| `whole_rms` | segment 全体の RMS | Aggressive (最も多く drop)。padding 希釈リスクあり (短文発話で false-drop)。 |
| `p95_frame_rms` | `frame_ms` 窓ごとの RMS の 95%ile | max と whole の中庸。 |
| `top3_frame_rms` | `frame_ms` 窓ごとの RMS の top-3 の mean | 単発 transient false-pass に耐性。 |

`audio` が 1 frame に満たない、あるいは `frame_ms <= 0` の場合は `whole_rms` に fallback します。

### メソッド

| メソッド | 説明 |
|---------|------|
| `transcribe_sync(audio_source)` | 同期ストリーム処理（Iterator を返す） |
| `transcribe_async(audio_source)` | 非同期ストリーム処理（AsyncIterator を返す） |
| `feed_audio(audio, sample_rate)` | 音声チャンクを入力（低レベル API） |
| `get_result(timeout)` | 確定結果を取得 |
| `set_callbacks(on_result, on_interim, on_utterance_settled)` | コールバックを設定（後述の `set_callbacks` セクション参照） |
| `finalize()` | 残りのセグメントを文字起こし（`list[TranscriptionResult]` を返す） |
| `reset()` | 状態をリセット |
| `close()` | リソースを解放 |

### `set_callbacks`

```python
def set_callbacks(
    self,
    on_result: Optional[Callable[[TranscriptionResult], None]] = None,
    on_interim: Optional[Callable[[InterimResult], None]] = None,
    on_utterance_settled: Optional[Callable[[UtteranceSettledEvent], None]] = None,
    on_translation_status: Optional[Callable[[TranslationStatusEvent], None]] = None,
) -> None
```

`**kwargs` swallow なし、未知 kwarg は `TypeError` で即時 fail（policy「不要な後方互換は廃する」、Issue [#332]）。

| 引数 | 型 | 説明 |
|---|---|---|
| `on_result` | `Optional[Callable[[TranscriptionResult], None]]` | 確定結果のコールバック |
| `on_interim` | `Optional[Callable[[InterimResult], None]]` | 中間結果のコールバック。中間結果はこれでだけ受け取れる (`get_result()` の queue には積まない)。**登録したときだけ**中間結果の ASR を動かす (sync / async とも、Issue [#360]) |
| `on_translation_status` | `Optional[Callable[[TranslationStatusEvent], None]]` | 翻訳エンジンが壊れた / 直ったときに発火 (Issue [#402])。**segment ごとには呼ばれない** — 状態が変わったときだけ 1 回。個々の字幕が原文のままである理由は `TranscriptionResult.translation_state` を見ること。callback の例外は捕捉され、文字起こしは継続する。 |
| `on_utterance_settled` | `Optional[Callable[[UtteranceSettledEvent], None]]` | 1 論理 utterance の処理確定 (emit/drop どちらでも) を観測する hook (Issue [#332])。Interim 字幕を出した後の silent drop で consumer 側 state が残置する architectural gap の根治に使用。 |

`TranslationStatusEvent` (frozen dataclass、`livecap_cli` から re-export):

| 属性 | 型 | 説明 |
|---|---|---|
| `translator` | `str` | 翻訳エンジン識別子 (`"google"` 等) |
| `status` | `Literal["failed", "recovered"]` | 状態遷移。`healthy→failed` と `failed→healthy` でのみ発火し、`failed→failed` は沈黙する |
| `error_type` | `Optional[Literal["network", "timeout", "fatal"]]` | 失敗の種別。`recovered` では `None` |
| `message` | `Optional[str]` | **sanitize 済み**のメッセージ。翻訳対象テキストは含まれない (Issue [#402])。`recovered` では `None` |
| `recoverable` | `Optional[bool]` | 待てば直る見込みがあるか。`recovered` では `None` |

不正な組み合わせ (`status="recovered"` かつ `error_type` あり等) は `__post_init__` で `ValueError` になる。

`TranscriptionResult.translation_state` (`Literal`) — 個々の字幕が原文のままである理由:

| 値 | 意味 |
|---|---|
| `not_requested` | 翻訳を指定していない |
| `translated` | 正常に翻訳された |
| `failed` | 翻訳が失敗した (`on_translation_status` も参照) |
| `skipped_busy` | 前の翻訳が終わっておらず今回は飛ばした (輻輳時の方針であり障害ではない) |
| `empty` | 翻訳は成功したが空文字だった |

`UtteranceSettledEvent` (frozen dataclass、`livecap_cli` から re-export):

| 属性 | 型 | 説明 |
|---|---|---|
| `emitted` | `bool` | `True` = final result が producer 側 delivery boundary に到達確定 (consumer 受領は保証外、generator + break で未受領あり)、`False` = drop |
| `reason` | `Optional[str]` | drop 理由 (closed set、後述)。`emitted=True` 時は `None` |
| `source_id` | `str` | 1 source : N events |
| `utterance_start_time` | `float` | 発話開始時刻 (秒、stream timeline) |
| `utterance_end_time` | `float` | 発話終了時刻 (秒) |

#### `reason` 一覧

Public `Final[str]` 定数 (`from livecap_cli import REASON_FILTER_REJECT` 等で import 可)。

| 定数 | 値 | 発火条件 |
|---|---|---|
| `REASON_EMPTY_AUDIO` | `"segment:empty_audio"` | VAD final segment の audio が空 (edge case) |
| `REASON_ENERGY_GATE` | `"energy_gate:low_rms"` | per-segment EnergyGate (#292) が drop |
| `REASON_FILTER_REJECT` | `"confidence_filter:reject"` | confidence filter mode=on で reject (GUI #362 主因) |
| `REASON_ENGINE_EMPTY` | `"engine:empty_text"` | engine が空 text / whitespace のみを返却 |

**動的 reason**: `engine_error:<ExceptionType>` (例: `"engine_error:RuntimeError"`、`"engine_error:CudaOutOfMemoryError"`)。`raise EngineError(...) from e` で chain された場合は `__cause__` の型名、chain なし時は `EngineError` 自身の型名 (`"NoneType"` 出力を回避)。

#### Delivery ordering

API ごとに settled callback の発火タイミングが異なる:

| API | Settled 発火タイミング |
|---|---|
| `feed_audio()` (callback / polling path) | `_emit_result()` (queue + on_result) **完了直後**、同期実行 (consumer は result 受信 → settle 通知の順で観測) |
| `transcribe_sync()` (Iterator yield) | 内部で `feed_audio` を呼ぶため、上記同様 `on_result` 後に settled |
| `transcribe_async()` (AsyncIterator yield) | **`yield` の直前** (yield 後の code は caller が次の `__anext__()` を呼ぶまで実行されないため、caller break で永久未発火になるのを回避) |
| `finalize()` (list return) | 各 result を list append する **直前** (generator path と整合) |

drop 時は result delivery が発生せず、`on_utterance_settled(emitted=False, reason=...)` のみ発火。

### 使用例

```python
from livecap_cli import StreamTranscriber, MicrophoneSource, EngineFactory

# エンジンを準備
engine = EngineFactory.create_engine("whispers2t", device="cuda", model_size="base")
engine.load_model()

# 基本的な使い方（同期）
with StreamTranscriber(engine=engine) as transcriber:
    with MicrophoneSource() as mic:
        for result in transcriber.transcribe_sync(mic):
            print(f"[{result.start_time:.2f}s] {result.text}")

# 非同期使用
async with MicrophoneSource() as mic:
    async for result in transcriber.transcribe_async(mic):
        print(result.text)

# コールバック方式
transcriber = StreamTranscriber(engine=engine)
transcriber.set_callbacks(
    on_result=lambda r: print(f"[確定] {r.text}"),
    on_interim=lambda r: print(f"[途中] {r.text}"),
)

with MicrophoneSource() as mic:
    for chunk in mic:
        transcriber.feed_audio(chunk, mic.sample_rate)

# Utterance lifecycle observation hook (Issue #332)
# Interim を出した後 final が drop された時に consumer 側 state を clear する
from livecap_cli import UtteranceSettledEvent, REASON_FILTER_REJECT

def on_settled(event: UtteranceSettledEvent) -> None:
    if not event.emitted and event.reason == REASON_FILTER_REJECT:
        gui.clear_interim()  # consumer 側 state を即時 clear

transcriber.set_callbacks(
    on_result=on_result,
    on_interim=on_interim,
    on_utterance_settled=on_settled,
)
```

---

## TranscriptionResult

文字起こし結果を格納する dataclass。

### 属性

| 属性 | 型 | 説明 |
|-----|-----|------|
| `text` | `str` | 文字起こしテキスト |
| `start_time` | `float` | 開始時間（秒） |
| `end_time` | `float` | 終了時間（秒） |
| `is_final` | `bool` | 確定結果かどうか |
| `confidence` | `float` | 信頼度スコア |
| `language` | `str` | 検出された言語コード（= 翻訳元言語） |
| `source_id` | `str` | 音声ソース識別子 |
| `translated_text` | `Optional[str]` | 翻訳テキスト |
| `target_language` | `Optional[str]` | 翻訳先言語 |

### メソッド

| メソッド | 戻り値 | 説明 |
|---------|--------|------|
| `to_srt_entry(index)` | `str` | SRT 形式の字幕エントリに変換 |
| `duration` | `float` | 発話時間（秒）をプロパティとして取得 |

### 使用例

```python
for result in transcriber.transcribe_sync(mic):
    print(f"Text: {result.text}")
    print(f"Time: {result.start_time:.2f}s - {result.end_time:.2f}s")
    print(f"Duration: {result.duration:.2f}s")
    print(f"Confidence: {result.confidence:.2f}")

    if result.translated_text:
        print(f"Translation: {result.translated_text}")

    # SRT 出力
    print(result.to_srt_entry(index=1))
    # 1
    # 00:00:00,000 --> 00:00:02,500
    # こんにちは
```

---

## VADConfig

VAD（音声活動検出）の設定を格納する dataclass。

### コンストラクタ

```python
VADConfig(
    threshold: float = 0.5,              # 音声検出閾値
    neg_threshold: Optional[float] = None,  # ノイズ閾値（None=自動）
    min_speech_ms: int = 250,            # 最小音声継続時間
    min_silence_ms: int = 100,           # 音声終了判定の無音時間
    speech_pad_ms: int = 100,            # 発話前後のパディング
    max_speech_ms: int = 0,              # 最大発話時間（0=無制限）
    interim_min_duration_ms: int = 2000, # 中間結果の最小時間
    interim_interval_ms: int = 1000,     # 中間結果の送信間隔
)
```

### パラメータ詳細

| パラメータ | 型 | デフォルト | 説明 |
|-----------|-----|-----------|------|
| `threshold` | `float` | `0.5` | 音声検出閾値（0.0-1.0） |
| `neg_threshold` | `float` | `None` | ノイズ閾値（None = threshold - 0.15） |
| `min_speech_ms` | `int` | `250` | 音声判定に必要な最小継続時間（ミリ秒） |
| `min_silence_ms` | `int` | `100` | 音声終了判定に必要な無音継続時間（ミリ秒） |
| `speech_pad_ms` | `int` | `100` | 発話前後のパディング（ミリ秒） |
| `max_speech_ms` | `int` | `0` | 最大発話時間（0 = 無制限） |
| `interim_min_duration_ms` | `int` | `2000` | 中間結果送信の最小発話時間 |
| `interim_interval_ms` | `int` | `1000` | 中間結果の送信間隔 |

### 使用例

```python
from livecap_cli import VADConfig, StreamTranscriber, EngineFactory

# デフォルト設定
config = VADConfig()

# カスタム設定（より敏感な検出）
config = VADConfig(
    threshold=0.4,        # 低い閾値でより敏感に
    min_speech_ms=200,    # 短い発話も検出
    min_silence_ms=150,   # 少し長い無音で区切る
)

# 辞書から作成
config = VADConfig.from_dict({
    'threshold': 0.6,
    'min_speech_ms': 300,
})

# StreamTranscriber に設定
engine = EngineFactory.create_engine("whispers2t", model_size="base")
engine.load_model()

transcriber = StreamTranscriber(
    engine=engine,
    vad_config=config,
)
```

---

## NoiseGate

`livecap_cli.audio.NoiseGate` — サンプル単位のエンベロープフォロワーで環境ノイズを減衰させる音量ベースのノイズゲート。VAD の前段処理として使用すると、VAD 誤検出（ハルシネーションの原因）を抑制できます。numba JIT で高速化（< 0.1 ms / 100 ms chunk）。

### コンストラクタ

```python
NoiseGate(
    threshold_db: float = -35,              # 開放閾値 (dB)
    close_threshold_db: float | None = None,  # 閉鎖閾値 (dB), None = threshold_db - 6
    attack_ms: float = 0.5,                 # アタック時間 (ms)
    release_ms: float = 100,                # リリース時間 (ms)
    sample_rate: int = 16000,               # サンプリングレート (Hz)
    noise_floor_db: float = float("-inf"),  # ゲート閉鎖時の減衰 (dB), 既定 = hard-mute
)
```

### パラメータ詳細

| パラメータ | 型 | デフォルト | 有効範囲 | 説明 |
|-----------|-----|-----------|---------|------|
| `threshold_db` | `float` | `-35` | `-80` ～ `0` | 開放閾値。envelope がこれを超えるとゲートが開く |
| `close_threshold_db` | `float \| None` | `None` (= `threshold_db - 6`) | `-80` ～ `threshold_db` | 閉鎖閾値。ゲート開放中、envelope がこれを下回ると閉じ始める。`None` は自動ヒステリシス (6 dB 下) |
| `attack_ms` | `float` | `0.5` | `0.1` ～ `100` | エンベロープ上昇時定数 |
| `release_ms` | `float` | `100` | `1` ～ `1000` | エンベロープ減衰時定数。PR C ([#283](https://github.com/Mega-Gorilla/livecap-cli/issues/283)) で既定を `30 → 100` に変更し、aggressive 閾値での fragmentation ハルシネーションを抑制 |
| `sample_rate` | `int` | `16000` | - | 音声のサンプリングレート |
| `noise_floor_db` | `float` | `float("-inf")` (hard-mute) | `-120` ～ `0` または `-inf` | ゲート閉鎖時の減衰量。`-inf` で完全無音 (出力ゼロ)、有限値で `× 10^(dB/20)` 減衰 |

### メソッド

| メソッド | 戻り値 | 説明 |
|---------|--------|------|
| `process(audio_chunk)` | `np.ndarray` | `float32` 1 次元チャンクにゲートを適用 |
| `reset()` | `None` | 内部状態（envelope / gate_open / release_counter）をリセット |

### ヒステリシスと hard-mute (Issue #280 C-1 / C-2)

#### なぜヒステリシスが必要か

単一閾値 (open == close) の場合、envelope が threshold 付近で振動するとゲートが急速に開閉を繰り返します (flicker)。断片化された音声が ASR エンジンに渡り、特に whisper 系ではハルシネーションを誘発します。

**2 閾値方式** (open > close):
- 閉状態では `envelope > open_threshold` で開く
- 開状態では `envelope < close_threshold` で閉じ始める
- `close_threshold < envelope < open_threshold` の「死のゾーン」では現在の状態を維持

既定で `close_threshold_db = open_threshold - 6` を採用することで、6 dB 幅の hysteresis band を確保します。

#### なぜ hard-mute が既定か

従来 `-60 dB` の soft-mute (出力 × 0.001) は、ゲート閉鎖時にも残留信号が残ります。この残留が whisper の YouTube dataset バイアス (「ご視聴ありがとうございました」等) のトリガーになることが実測で確認されました ([PR #281 A/B 結果](https://github.com/Mega-Gorilla/livecap-cli/pull/281#issuecomment-4286562884))。

`noise_floor_db = float("-inf")` を既定とし、ゲート閉鎖時は出力を完全ゼロにします。従来の soft-mute 挙動を望む場合は `noise_floor_db=-60` を明示的に指定してください。

### 使用例

```python
from livecap_cli import StreamTranscriber, MicrophoneSource, EngineFactory
from livecap_cli.audio import NoiseGate

engine = EngineFactory.create_engine("whispers2t", device="cuda")
engine.load_model()

# 既定: 自動ヒステリシス + hard-mute (推奨)
gate = NoiseGate(threshold_db=-49)

# 単一閾値挙動を明示的に望む場合 (pre-PR-B 互換)
gate_legacy = NoiseGate(
    threshold_db=-49,
    close_threshold_db=-49,  # open == close で single-threshold
    noise_floor_db=-60,      # soft-mute
)

transcriber = StreamTranscriber(engine=engine, noise_gate=gate)
with MicrophoneSource() as mic:
    for result in transcriber.transcribe_sync(mic):
        print(result.text)
```

### 閾値決定のガイドライン

環境ノイズに近い閾値（±5 dB の「死のゾーン」）は、ヒステリシスを入れても避けるべきです。推奨値は `levels` コマンドまたは [`analyze_noise_samples()`](#noiseanalysis--analyze_noise_samples) で算出してください（`peak_p95 + peak_safety_margin_db` の保守的マージン、default `+6 dB`、issue [#291] / [#327]）。studio コンデンサーマイク (AT4040 等) では `--noise-gate-margin -5` 等の負値で更に下げられます ([#327])。

**攻撃的な閾値 (speech peak 付近) での tuning tips**:
- `close_threshold_db` を下げると hysteresis band が広がり、より安定 (例: open=-20, close=-30)
- `release_ms` は **既定 100 ms** で多くの状況をカバー済み ([Issue #283](https://github.com/Mega-Gorilla/livecap-cli/issues/283) で `30 → 100` に変更)。さらに緩める場合は 150-200 ms を試す

---

## NoiseAnalysis / analyze_noise_samples

`livecap_cli.audio.analysis` — 録音したノイズサンプル列から推奨閾値・危険ゾーンを算出する純関数。CLI `levels` コマンドと GUI キャリブレーション UI から共通 API として使用されます。

`NoiseGate` (`livecap_cli/audio/noise_gate.py`) は **per-sample envelope follower** で判定するため、calibration も **per-chunk peak (`|x|.max()`)** を入力にして単位を揃えます。`samples_db` (chunk RMS) は noise floor / RMS p95 の diagnostic としてのみ使用し、`suggested_threshold_db` は `peak_p95 + peak_safety_margin_db` で求めます (default `PEAK_SAFETY_MARGIN_DB = 6.0`、issue [#291] / [#327])。`peak_safety_margin_db` keyword 引数で user-tunable、負値も valid (高 SNR studio mic 向け、[#327])。

### `NoiseAnalysis` dataclass

```python
PEAK_SAFETY_MARGIN_DB = 6.0              # module-level 公開、peak-unit (NoiseGate)
ENGINE_MIN_RMS_SAFETY_MARGIN_DB = 6.0    # module-level 公開、RMS-unit (#292 EnergyGate)

@dataclass(frozen=True)
class NoiseAnalysis:
    noise_floor_db: float                # RMS p25 (RMS-unit, diagnostic)
    noise_rms_p95_db: float              # RMS p95 (RMS-unit, diagnostic)
    peak_p95_db: float                   # per-chunk |x|.max() の 95%ile (peak-unit)
    suggested_threshold_db: float        # = peak_p95_db + peak_safety_margin_db (default: PEAK_SAFETY_MARGIN_DB = 6.0)
    suggested_engine_min_rms_dbfs: float # = noise_rms_p95_db + engine_min_rms_margin_db (#292)
    danger_zone: tuple[float, float]     # floor ± 5 (RMS-unit diagnostic)
    sample_count: int
    duration_s: float
```

`danger_zone` は **RMS-unit の diagnostic**: 手動で閾値をこの RMS 範囲に設定すると floor の揺らぎで gate がフリッカーするため避けるべき領域です。`suggested_threshold_db` は peak-unit のため直接比較できません。

### `analyze_noise_samples()`

```python
def analyze_noise_samples(
    samples_db: Sequence[float] | np.ndarray,
    peak_samples_db: Sequence[float] | np.ndarray,
    sample_rate_hz: float = 10.0,
    *,
    engine_min_rms_margin_db: float = ENGINE_MIN_RMS_SAFETY_MARGIN_DB,
    peak_safety_margin_db: float = PEAK_SAFETY_MARGIN_DB,
) -> NoiseAnalysis:
```

| パラメータ | 型 | 説明 |
|-----------|-----|------|
| `samples_db` | `Sequence[float]` / `np.ndarray` | chunk RMS の dB 列 (`20*log10(rms(chunk))`) |
| `peak_samples_db` | `Sequence[float]` / `np.ndarray` | chunk peak の dB 列 (`20*log10(|chunk|.max())`)。`len(peak_samples_db) == len(samples_db)` でなければならない |
| `sample_rate_hz` | `float` | chunk 取得レート (`duration_s` の計算用) |
| `engine_min_rms_margin_db` | `float` (keyword-only) | `suggested_engine_min_rms_dbfs = noise_rms_p95_db + engine_min_rms_margin_db` (RMS-unit、[#292] EnergyGate)。default `6.0`、CLI `--engine-min-rms-margin` |
| `peak_safety_margin_db` | `float` (keyword-only) | `suggested_threshold_db = peak_p95_db + peak_safety_margin_db` (peak-unit、NoiseGate)。default `PEAK_SAFETY_MARGIN_DB = 6.0`、**負値も valid** (高 SNR studio mic 向け、AT4040 等)。CLI `--noise-gate-margin` ([#327]) |

**例外**:
- `ValueError` — `samples_db` / `peak_samples_db` が空、長さ不一致、または `sample_rate_hz <= 0`

### 使用例

```python
import numpy as np
from livecap_cli.audio import analyze_noise_samples

# マイクから 5 秒分のレベル（10 Hz で 50 chunk × RMS + peak）
rms_db_list  = [-72.3, -71.8, -70.5, ..., -58.2]   # 20*log10(rms(chunk))
peak_db_list = [-58.0, -57.5, -57.1, ..., -45.0]   # 20*log10(|chunk|.max())

analysis = analyze_noise_samples(rms_db_list, peak_db_list, sample_rate_hz=10.0)
print(f"Suggested threshold: {analysis.suggested_threshold_db:.1f} dB")
print(f"Peak p95: {analysis.peak_p95_db:.1f} dB")
print(f"Danger zone (RMS): {analysis.danger_zone}")

# NoiseGate に直接適用 (単位が揃っているため安全に渡せる)
from livecap_cli.audio import NoiseGate
gate = NoiseGate(threshold_db=analysis.suggested_threshold_db)
```

### `PEAK_SAFETY_MARGIN_DB` の根拠

`+6 dB` は NoiseGate 既定 (`attack_ms=0.5`, `release_ms=100`, `sample_rate=16000`) に対する実測ベースのマージン (livecap-gui [#331] root-cause 調査)。`attack_ms` を大幅に短くすると envelope の peak 追従が鋭くなるため margin の見直しが必要。

> **Note (issue [#291])**: 旧実装は `noise_peak (chunk RMS p95) + 10 dB` を推奨値としており、White noise の crest factor ≈ 11 dB が偶然 `+10` で吸収されていただけでした。impulsive noise (キーボード/呼吸/breath bursts) では crest factor が大きくなり threshold が peak の下に潜り、envelope follower が瞬間超え → 無音時 hallucination ("あ"/"うん"/"ピッ") を引き起こす根本原因となっていました。本 API は per-chunk peak を入力にすることで NoiseGate と単位を揃え、この root-cause を解消します。

**将来 follow-up** ([#283] と組): NoiseGate の envelope follower filter を calibration 入力に対して simulate し envelope の 95%ile を取れば margin を 1-2 dB に縮められる可能性があります。

---

## FileTranscriptionPipeline

ファイルからの一括文字起こしを行うパイプライン。

### 使用例

```python
from livecap_cli import FileTranscriptionPipeline, EngineFactory

engine = EngineFactory.create_engine("whispers2t", device="cuda", model_size="base")
engine.load_model()

pipeline = FileTranscriptionPipeline()
result = pipeline.process_file(
    file_path="audio.wav",
    segment_transcriber=lambda audio, sr: engine.transcribe(audio, sr).text,
)

if result.success:
    print(f"Output: {result.output_path}")
    print(f"Subtitles: {len(result.subtitles)}")
else:
    # 例: "All 3 ASR segment calls failed; first error: TypeError: ..."
    print(f"Failed: {result.error}")
```

> **注意**: `segment_transcriber` は文字列を返すこと。`engine.transcribe()` の戻り値は
> `TranscriptionResult` であり、tuple unpack / index アクセス (`[0]`) は不可 (#314 で
> `__iter__` 削除済み)。`.text` を取り出して返す。

### 失敗の意味論 (Issue #362)

- **全滅は `success=False`**: ASR 呼び出しが 1 件以上あり**全件が例外**の場合 (エンジン契約不整合・モデル破損など)、`success=False` / `error="All N ASR segment calls failed; first error: <Type>: <msg>"` / `output_path=None` を返す。この場合 **SRT は新規作成されず、既存 SRT が空で上書きされることもない**。
- **部分失敗・正常な空は `success=True`**: 一部 segment のみの例外 (segment 単位 fail-soft)、無音・全件正常空認識、ASR 呼び出し 0 件は従来どおり成功扱い。
- **`metadata` 件数内訳**:
  - `asr_calls` — transcriber を実際に呼んだ segment 数
  - `asr_errors` — transcriber が例外を投げた数
  - `empty_results` — 例外なしで空文字列を返した数 (正常な空認識)
  - 既存 key (`segment_count` / `duration_seconds` / `sample_rate`) と併存。部分失敗の警告表示などに利用できる。
  - **格納範囲**: `process_file()` が ASR 集計まで到達して返す結果 (正常完了または全 ASR 呼び出し失敗) には常時格納される。ただし音声読込・SRT 書込等の **pipeline-level 例外**を `process_files()` が failure result に変換した場合は `metadata={}` のため格納されない — caller は `result.metadata.get("asr_calls")` のように参照すること。
- **`process_files()` の `error_callback(message: str, exception: Exception | None)`**: `process_file` が例外を**送出**した場合は `(str(exc), exc)`、`success=False` を**返却**した場合 (全滅) は `(result.error, None)` で発火する。

### segmenter の意味論 (Issue #366 Phase 1)

- **`segmenter=None` (未注入)**: 音声全体を 1 segment として処理 (従来どおり)
- **注入 segmenter が `[]` を返す**: 「音声セグメントなし」= **ASR 呼び出しゼロ** (全音声への fallback はしない — VAD が正しく無音判定した場合に全音声が ASR へ流れる逆転を防ぐ)。結果は `success=True` / `subtitles=[]`
- **metadata 追加 key**: `detected_segment_count` (segmenter が検出した区間数 — 字幕数の `segment_count` とは別) / `segmentation_empty` (注入 segmenter がセグメントなしと判定した場合 `True`。VAD の false negative もあり得るため `no_speech` ではなくこの名前)

**`VADFileSegmenter`** (`livecap_cli.vad`): `VADProcessor` を offline 音声全体に適用して `Segmenter` 契約に適合させる adapter。呼び出し毎に `reset()` (ファイル間・例外後の状態非持越)、interim segment 除外、EOF で `finalize()` 回収。

### `SegmentOutcome` — SegmentTranscriber の structured 返り値 (Issue #366 Phase 2)

`SegmentTranscriber` は `str` (legacy、意味不変) に加えて **`SegmentOutcome`** を返せる。caller (CLI / GUI) 側の filter 判定結果を pipeline へ運び、reason 別統計が `metadata["drop_counts"]` に集計される:

```python
SegmentOutcome(text: str, drop_reason: Optional[str] = None, asr_called: bool = True)
SegmentOutcome.success(text)                                 # 字幕候補
SegmentOutcome.dropped(REASON_ENERGY_GATE, asr_called=False) # ASR 前 drop
SegmentOutcome.dropped(REASON_FILTER_REJECT)                 # ASR 後 reject
```

| 返り値 | `asr_calls` | 集計先 |
|---|---|---|
| legacy `str` (非空 / 空) | +1 | 字幕 / `empty_results` |
| `success(text)` | +1 | 字幕 (空なら `empty_results`) |
| `dropped(REASON_ENERGY_GATE, asr_called=False)` | +0 | `drop_counts["energy_gate:low_rms"]` |
| `dropped(REASON_FILTER_REJECT)` / `dropped(REASON_ENGINE_EMPTY)` | +1 | `drop_counts[reason]` |
| 例外送出 | +1 (+`asr_errors`) | 従来どおり (#362) |

不変条件 (`__post_init__` で fail-fast): `drop_reason` 付きは `text == ""` 必須 / `REASON_ENERGY_GATE` は `asr_called=False` / ASR 後 reason は `asr_called=True`。`drop_reason` の語彙は `REASON_*` 定数 (`livecap_cli` から import 可)。未知 reason は許容され `drop_counts` へ入る。全 segment が drop でも `success=True` (無音同様の正常系)。

**`should_drop_low_energy(audio, sample_rate, *, threshold_dbfs, metric, frame_ms)`** (`livecap_cli.audio`): EnergyGate の単一判定点 — realtime (`StreamTranscriber`) と CLI file mode が共有。`-inf` で energy 計算ごと skip、drop は strict `<` (equality は pass)。返り値 `(should_drop, energy_dbfs | None)`。

### `AudioPreprocessor` — 音声前処理の注入点 (Issue #366 Phase 3)

```python
AudioPreprocessor = Callable[[np.ndarray, int], np.ndarray]  # (audio, sample_rate) -> processed
FileTranscriptionPipeline(segmenter=..., audio_preprocessor=...)
```

- ロード直後・segmenter 前に**厳密 1 回**適用され、以降の VAD 判定・ASR slice・EnergyGate はすべて処理済み配列を見る (realtime の pre-VAD 処理と同一の意味論)
- **戻り値契約** (fail-fast): `np.ndarray` / **1 次元** / `shape`・`dtype` とも入力と同一 (入力は float32 に正規化済み)。sample rate は変更せず、返却音声は引数と同一 sample rate として解釈される (意味論的契約)
- **preprocessor の例外・契約違反は file-level failure** — `process_file()` から送出され、`process_files()` は failed result + `error_callback` へ変換 (#362 経路)
- 使用例 (CLI の `--noise-gate` 実装 — **per-file factory** で状態非共有を保証):

```python
def preprocessor(audio, sample_rate):
    gate = NoiseGate(threshold_db=-35, sample_rate=sample_rate)  # ファイル毎に新規生成
    return gate.process(audio)

pipeline = FileTranscriptionPipeline(audio_preprocessor=preprocessor)
```

```python
from livecap_cli.vad import VADFileSegmenter, VADProcessor

segmenter = VADFileSegmenter(VADProcessor.from_language("ja"))
pipeline = FileTranscriptionPipeline(segmenter=segmenter)
```

---

## build_srt / write_srt (SRT serializer, Issue #363)

`FileProcessingResult.subtitles` を任意の出力先へ serialize する公開関数。
pipeline の SRT 書き出し (`write_subtitles=True` の入力横 sidecar) と**バイト単位で同一**の出力を生成する。

```python
build_srt(subtitles: Sequence[FileSubtitleSegment], *, translated: bool = False) -> str
write_srt(path: str | Path, subtitles: Sequence[FileSubtitleSegment], *, translated: bool = False) -> Path
```

- `translated=False`: 全 segment の `text` を出力
- `translated=True`: `translated_text` が truthy の segment のみを対象に `translated_text` を出力 (翻訳失敗 segment は skip、`index` は元の値のまま **renumber しない**)
- `write_srt` は UTF-8 で書き込み `Path` を返す。親 directory は作成しない
- import: `from livecap_cli import build_srt, write_srt` または `from livecap_cli.transcription import ...`

### 使用例 — 出力先を caller が制御する

```python
from livecap_cli import FileTranscriptionPipeline, build_srt, write_srt

pipeline = FileTranscriptionPipeline()
result = pipeline.process_file(
    "audio.wav",
    segment_transcriber=lambda audio, sr: engine.transcribe(audio, sr).text,
    write_subtitles=False,             # 入力横への sidecar 生成を抑止
)
if result.success:
    write_srt("out/subtitles.srt", result.subtitles)   # 任意パスへ
    print(build_srt(result.subtitles))                  # または文字列として利用
```

CLI の `transcribe <file>` はこの流れで `-o` / stdout 出力を実装している (Issue #363)。

---

## Resource 設定と readback (`livecap_cli.resources`, Issue #375)

ホストが models / cache / 同梱リソース / ASCII staging の**置き場所を明示的に決め**、
実際に何が使われるかを**読み戻す**ための API。下の
[ASCII path 保証](#ascii-path-保証-livecap_clipaths-issue-375) の節はこれを前提にしている。

```python
from livecap_cli.resources import configure_resources, get_resource_configuration
```

### `configure_resources()`

```python
configure_resources(
    *,
    data_root: str | Path | None = None,
    models_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    resource_root: str | Path | None = None,
    extra_resource_roots: Sequence[str | Path] | None = None,
    staging_root: str | Path | None = None,
) -> ResourceConfiguration
```

すべてキーワード専用・省略可。**呼ぶなら import 直後・最初のモデルロード前**に 1 回。

| 引数 | 対応する環境変数 | 決めるもの |
|---|---|---|
| `data_root` | — | **models と cache だけ**を `<data_root>/models` / `<data_root>/cache` として派生させる近道 |
| `models_dir` | `LIVECAP_CORE_MODELS_DIR` | モデル配置先 |
| `cache_dir` | `LIVECAP_CORE_CACHE_DIR` | キャッシュ配置先 |
| `resource_root` | `LIVECAP_RESOURCE_ROOT` | 同梱リソースの探索 root |
| `extra_resource_roots` | — | 追加の探索 root (順序付き)。**探索順の末尾に付く — override ではない** (下記) |
| `staging_root` | `LIVECAP_CORE_ASCII_STAGING_DIR` | ASCII staging root |

- **優先順位は `API > env > default`。** 個別引数は `data_root` より優先される
- **`data_root` から staging root は派生しない** — 非 ASCII な `data_root` を渡された
  ときに ASCII 保証が壊れるため。staging root は独立に決める
- **path は `expanduser` + `abspath` + `normpath` で正規化する。`resolve()` は使わない**
  (symlink を追わない)
- `staging_root` は**この時点で** ASCII / 長さ / 書き込み可能を検証し、不正なら
  `AsciiStagingUnavailableError`。運用者の明示指示を黙って無視しない

### freeze — 一度確定したら動かない

| 操作 | freeze するか |
|---|---|
| `configure_resources()` が成功する | **する** |
| manager の getter が resource graph を初期化する | **する** |
| `get_resource_configuration()` | **しない** (副作用の無い preview) |

- freeze 後に**異なる**設定で `configure_resources()` を呼ぶと `ResourceConfigurationError`。
  **黙って無視しない** — 既に配った resolved 値と食い違う設定が受け入れられるのを防ぐため
- **同じ**設定での再呼び出しは冪等で、そのまま通る
- **環境変数は freeze 時点で固定**され、その後の変更は無視される

```python
configure_resources(data_root="D:/LiveCapData")
configure_resources(data_root="D:/Other")      # ResourceConfigurationError
```

### `get_resource_configuration()`

```python
get_resource_configuration() -> ResourceConfiguration
```

呼び出し時点の**新しい snapshot** を返す。**immutable** なので、取得後に設定や staging root が変わっても**そのインスタンスは更新されない** (最新が要るなら呼び直す)。**filesystem を触らない** — directory の作成も
書き込み probe も行わないので、`is_frozen=False` の preview では
「`resolved` が実際に使えるか」は未検証である。

| フィールド | 内容 |
|---|---|
| `models` / `cache` | `RootResolution` |
| `resource_search` | `ResourceSearchResolution` (下記) |
| `staging_policy` | `StagingPolicy` |
| `staging_roots` | `tuple[StagingRootStatus, ...]`。**root が選ばれるまで空**。staging root は遅延・複数決定され得るので単一の getter は設けない |
| `is_frozen` | freeze 済みか |
| `models_root` / `cache_root` | `models.resolved` / `cache.resolved` への property |

**`RootResolution`** — `configured` (**正規化前**の値) / `resolved` / `source`
(`api` / `env` / `default` / `fallback`) / `is_ascii` / `fallback_reason` (**root ごと**) /
`overridden_env` (API が env を上書きした記録)。

**`ResourceSearchResolution`** — `effective_roots` / `configured_root` / `source` /
`package_fallback_keys` / `overridden_env`。

| フィールド | 内容 |
|---|---|
| `effective_roots` | **順序付き** tuple。この順に filesystem を探す |
| `configured_root` | 明示指定された root (**正規化前**)。無ければ `None` |
| `source` | `api` / `env` / `default` |
| `package_fallback_keys` | filesystem で見つからなかったときに package resource として探す先頭要素 (`("src", "config", "languages", "html", "fonts")`) |
| `overridden_env` | API が `LIVECAP_RESOURCE_ROOT` を上書きした記録 |

**単一の `resource_root` は返さない** — 実際の解決は順序付きの複数 root で行われるため、
1 つだけ見せると嘘になる。

#### 探索順 — **`extra_resource_roots` は末尾。override にはならない**

```text
API resource_root あり:
  API root  →  project root  →  source root  →  extra roots  →  package fallback
  LIVECAP_RESOURCE_ROOT は検索対象から除外し、overridden_env へ記録する

API resource_root なし:
  LIVECAP_RESOURCE_ROOT  →  project root  →  source root  →  extra roots  →  package fallback
```

**`extra_resource_roots` は project / source root より後ろ**なので、既存リソースと同名の
ファイルを置いても**負ける**。上書きが目的なら `resource_root`
(または `LIVECAP_RESOURCE_ROOT`) を使うこと。

**API と env は混在しない。** API で `resource_root` を指定したのに env root も候補に残すと、
それは「上書き」ではなく「優先 fallback」になってしまうため、除外して `overridden_env` に記録する。

`package fallback` は `effective_roots` に含まれない別経路である — filesystem の全 root で
見つからなかったときに、`package_fallback_keys` に一致する先頭要素を
`importlib.resources` から解決する。

**`StagingPolicy`** — `configured_root` / `source` / `overridden_env`。**明示指定の有無だけ**を
持ち、候補 ladder の結果は持たない。

**`StagingRootStatus`** — `path` / `source_volume` / `root_source` / `fallbacks` / `selected_at`。

| フィールド | 内容 |
|---|---|
| `path` | 実際に採用された root |
| `source_volume` | **staging 元**のボリューム (呼び出し側の入力そのもの)。**採用先の drive ではない** — `D:` から staging して `C:\ProgramData\...` へ降りてもここは `"D:"` のまま残る。現行の 2 API は source を持たないので `None` |
| `root_source` | どの候補が採用されたか (`"%ProgramData%"` / `"cache root"` 等)。**`mechanism` ではない** |
| `fallbacks` | 拒否された候補と理由 `((候補の説明, 理由), ...)`。**後続候補が成功すると失われる**情報なので選定時に capture する |
| `selected_at` | 選定時刻 (epoch 秒) |

重複判定は **`(path, source_volume)`** 単位 — 同じ root でも staging 元が違えば別の関係である。

### `reset_resource_graph()`

```python
reset_resource_graph() -> None
```

manager の状態 (FFmpeg の解決キャッシュ等) を捨てたいときに使う。

- **shared manager graph 全体を破棄して作り直す**
- **frozen configuration と freeze 時の環境変数は維持する** — したがって
  **root 設定を変更する API ではない**。設定を変えるには新しいプロセスを起動すること
- **manager 単位の部分 reset は提供しない** — 一部だけ差し替えられると、graph の一部が
  古い configuration を参照する状態が作れてしまうため

### ホスト向けの入口

**`configure_resources()` / `get_resource_configuration()` / `reset_resource_graph()` の 3 つ**である。
`livecap_cli.resources` は他にも manager の getter や `freeze_and_snapshot()` を公開しているが、
前者は内部配線、後者は staging core が freeze と snapshot を不可分に行うための内部接続で、
ホストが直接呼ぶ必要はない。

### 使用例

```python
from livecap_cli.resources import configure_resources, get_resource_configuration
from livecap_cli.resources.errors import ResourceConfigurationError

try:
    configure_resources(
        data_root="D:/LiveCapData",              # models / cache
        staging_root="C:/LiveCapStaging",        # ASCII staging (独立に指定)
    )
except ResourceConfigurationError as error:
    ...   # 設定が不正、または既に別設定で確定済み

config = get_resource_configuration()
print(config.models_root, config.cache_root)
print(config.models.source, config.models.fallback_reason)
```

**`ResourceConfiguration` は immutable な snapshot** なので、後から staging が起きても
**既に取得したインスタンスは更新されない**。staging root を読むときは、境界を通した**後に
取り直す**こと。

```python
from livecap_cli.paths import ascii_safe_workspace

before = get_resource_configuration()
assert before.staging_roots == ()          # まだ root は選ばれていない

with ascii_safe_workspace(boundary="example.utterance_wav"):
    ...                                     # ここで初めて root が選ばれる

after = get_resource_configuration()        # 取り直す
for status in after.staging_roots:
    print(status.path, status.root_source, status.fallbacks)
```

### 例外

| 例外 | いつ |
|---|---|
| `ResourceConfigurationError` | 設定が不正 / freeze 後に**異なる**設定で再呼び出し |
| `AsciiStagingUnavailableError` | `staging_root` が ASCII / 長さ / 書き込み可能の検証を通らない (`ResourceConfigurationError` の派生でもある) |

```python
from livecap_cli.resources.errors import (
    ResourceConfigurationError, AsciiStagingUnavailableError,
)
```

### 起動時のログはホスト責務

CLI は**起動時に root を自発的にログしない**。必要なら
`get_resource_configuration()` を読んでホスト側で出すこと。
staging が実際に発生したときだけ、CLI が構造化ログを 1 行出す (下の節を参照)。

---

## ASCII path 保証 (`livecap_cli.paths`, Issue #375)

ネイティブライブラリが **narrow path** で path を扱う境界のために、**ASCII だけで
構成された場所**を用意する 2 つの context manager。Windows のユーザー名が日本語 /
中国語 / キリル文字だと `%TEMP%` も cache root もユーザー名を含むため、
そのまま渡すとネイティブ側が黙って壊れる。

```python
from livecap_cli.paths import (
    ascii_safe_temp_environment,   # ネイティブが自前で %TEMP% へ展開する境界
    ascii_safe_workspace,          # 我々がファイルを作る境界
    AsciiPathError,
    AsciiStagingUnavailableError,
    TempEnvironmentConflictError,
)
```

**これが公開面のすべて**である。root 選定 (`roots`) と孤児回収 (`reaper`) は内部実装で、
選ばれた root は `get_resource_configuration().staging_roots` から読む
(selector を直接呼ぶと configuration を freeze する副作用がある)。

### いつ使わないか

**② で足りる境界に ③staging を持ち込まないこと。** 次の場合は不要である。

- `*_buf` / `*_bytes` / serialized-proto / file-object 版の API がある (= 方式①)
- CPython 経由のみで到達する (`open` / `pathlib` / `shutil` / `json`)。
  `huggingface_hub` (`local_dir=` staging → `publish_dir()`) は**実測で非 ASCII でも通っている** (= 方式②)

### 使い分け

| 用途 | API |
|---|---|
| ネイティブが**自前で** `%TEMP%` へ展開する (NeMo の untar 等) | `ascii_safe_temp_environment()` |
| **我々が**ファイルを作る (発話ごとの wav 等) | `ascii_safe_workspace()` |

非対称が 1 つある。

| | env を変える | 退出時に自分の dir を消す |
|---|---|---|
| `ascii_safe_temp_environment()` | **する** | **しない** |
| `ascii_safe_workspace()` | **しない** | **する** |

理由は同じ 1 つの事実から出る — **プロセス全体の TEMP を向けている間は、無関係な
スレッドの `NamedTemporaryFile()` もそこへ落ちる**。向けていなければその directory には
自分が置いたファイルしか無いので、消して安全である (Issue #386 のデータ消失そのもの)。

前者が残した残骸は TTL (既定 14 日) の reaper が回収する。

### `ascii_safe_temp_environment()`

```python
ascii_safe_temp_environment(*, boundary: str, purpose: str = "runtime") -> ContextManager[Path]
```

`TEMP` / `TMP` / `TMPDIR` / `tempfile.tempdir` を ASCII 保証された directory へ向ける。
**渡す path ではなく展開先が壊れている**ケースに効く。

```python
with ascii_safe_temp_environment(boundary="parakeet.nemo.restore_from.untar"):
    model = ASRModel.restore_from(restore_path=str(model_path))
```

### `ascii_safe_workspace()`

```python
ascii_safe_workspace(*, boundary: str, purpose: str = "runtime") -> ContextManager[Path]
```

ASCII 保証された**空の** directory を作り、退出時に消す。env は触らないので
**自明にスレッド安全・ネスト可**である。

```python
with ascii_safe_workspace(boundary="parakeet.utterance_wav") as work:
    wav = work / "utterance.wav"          # 葉の名前も ASCII にすること
    soundfile.write(str(wav), audio, sample_rate)
    model.transcribe([str(wav)])
```

発話ごとの一時 wav の正解は**こちら**である。`ascii_safe_temp_environment()` を使うと
発話ごとにプロセスグローバル状態を書き換えることになる。

### 引数

| 引数 | 契約 |
|---|---|
| `boundary` | **必須キーワード引数。** どのネイティブ境界のためか (`"parakeet.nemo.restore_from.untar"` 等)。失敗メッセージの 1 番目に必ず出るので必須にしている |
| `purpose` | staging root 配下のサブ directory 名。**ASCII slug** (`[A-Za-z0-9_-]`、1..16 文字)。違反は `ValueError` |

### 失敗時 — fail-loud

**`logger.warning` を出して非 ASCII の path を返すことはしない。`strict=False` も無い。**

| 例外 | いつ |
|---|---|
| `AsciiStagingUnavailableError` | ASCII 保証された root を用意できない (候補が全滅、または明示指定が使えない) |
| `AsciiPathError` | 所有権マーカー兼 lease を確立できない |
| `TempEnvironmentConflictError` | 別 `purpose` のスコープが既に開いている (`ascii_safe_temp_environment()` のみ) |
| `ValueError` | `purpose` が slug 契約を満たさない |

`AsciiPathError` が階層の基底で、`AsciiStagingUnavailableError` はこれと
`ResourceConfigurationError` の**両方**から捕捉できる (configure 時は後者、境界呼び出し時に
候補が全滅したときは前者という、実際に両方である失敗のため)。

**`OSError` 派生ではない。** 呼び出し側が `except OSError` で握り潰すと
「ASCII を保証できなかった」が黙って消えるためである。

#### 診断に使える属性

| 例外 | `boundary` | `attempts` |
|---|---|---|
| `AsciiStagingUnavailableError` (境界呼び出し時に候補が全滅) | 呼び出しの `boundary` | `((候補の説明, 理由), ...)` |
| `AsciiStagingUnavailableError` (`configure_resources()` 時の検証) | **`None`** | **`()`** |
| `AsciiPathError` (lease 確立失敗) | 呼び出しの `boundary` | なし |
| `TempEnvironmentConflictError` | 呼び出しの `boundary` | なし |
| `ValueError` (`purpose` 契約違反) | メッセージ内 | なし |

**境界名 → 問題の path → 何を試して各々なぜ失敗したか → 対処 (env var 名)** という順序を
満たすのは、**候補 ladder が全滅したときの `AsciiStagingUnavailableError`** である。
他の例外はそれぞれ持てる情報だけを載せる — `configure_resources()` 時の検証はまだ境界を
知らず (`boundary=None`)、`TempEnvironmentConflictError` は候補一覧を持たない。

### staging root の決まり方

優先順位は **API `configure_resources(staging_root=...)` > env `LIVECAP_CORE_ASCII_STAGING_DIR`
> 既定 ladder** である。明示指定が無ければ `%ProgramData%` → `%SystemDrive%` → `%PUBLIC%` →
cache root → system temp の順に
**ASCII → 長さ → 作成 → 書き込み probe** の述語を当て、最初に通ったものを採る。

- **明示指定が実行時に使えなくなっても候補へ降りない** (運用者の明示指示を黙って無視しないため)
- **`%ProgramData%` 候補にユーザー名そのものを使わない** (`sha256(username)[:8]` で分離)
- 全滅時も**元の非 ASCII path へ黙って fallback しない**

選ばれた root と、拒否された候補の理由は readback から辿れる。

```python
from livecap_cli.resources import get_resource_configuration

for status in get_resource_configuration().staging_roots:
    print(status.path, status.root_source, status.fallbacks)
```

staging のたびに 1 行の構造化ログも出る (`(boundary, mechanism, root)` ごとに初回 INFO、以降 DEBUG)。

```text
ASCII staging: boundary=parakeet.nemo.restore_from.untar mechanism=temp-environment
  resolved_root='C:\LiveCap\staging' root_source=%SystemDrive%
  fallbacks=[%ProgramData%: 'C:\ProgramData\...' -> too long (139 > 120)]
```

### 明示的な非保証

- **支えるのはスコープ内で完了する同期境界だけ。** Python のハンドルは既定で非継承
  (PEP 446) なので、**親のスコープより長生きする子プロセスは保護されない**。
  context の中で spawn した子は、抜ける前に終了 / join させること
- **`fork()` は支えない。復旧手段も用意しない。** 子は壊れた状態を複数引き継ぐ
  (temp-environment の `RLock` — 別スレッドが保持したまま fork するとデッドロック、
  深度カウンタ、lease の file descriptor — 親子が同じ open file description を共有するので
  子が閉じると**親の lease が外れる**)。マルチプロセスが要るなら `spawn` を使うか、
  本 API を親でだけ使うこと
- **ブロッキングする。** event loop スレッドから呼ばないこと (下記)
- 消費側ライブラリのスレッド安全性については何も言わない

### 直列化 — `ascii_safe_temp_environment()` はプロセス内で 1 つずつ

`TEMP` / `TMP` / `TMPDIR` / `tempfile.tempdir` は**プロセス全体**の状態なので、
排他 (`threading.RLock`) を**スコープの全期間**保持する。結果として:

- **別スレッドの `ascii_safe_temp_environment()` は、`boundary` / `purpose` に関係なく
  すべて直列化される。** 待たされるのであって例外にはならない (実測: 別 boundary + 別 purpose の
  スレッドが、先行スコープの退出まで 0.60 秒待機してから入った)
- **`ascii_safe_workspace()` は直列化されない。** env を触らないので排他が要らない。
  temp-environment を保持している間も別スレッドで並行に動く (実測)
- スコープの**外**にあるモデルロードや推論も直列化しない

したがって**ウィンドウは最小に**すること — 境界呼び出しだけを包む。

`TempEnvironmentConflictError` が出るのは待機ではなく、**同一スレッドで別 `purpose` を
ネストした**場合である (`RLock` は同一スレッドでは再入できるため、そこまで到達する)。

```python
with ascii_safe_temp_environment(boundary="outer", purpose="runtime"):
    with ascii_safe_temp_environment(boundary="inner", purpose="downloads"):
        ...   # TempEnvironmentConflictError
```

同じ `purpose` のネストは問題なく、**外側のディレクトリを再利用して同じ path を返す**
(環境は外側を指したままなので、別 path を返すと呼び出し側に嘘をつくことになる)。

### async から使う

**enter / ネイティブ処理 / exit を 1 つの同期関数にまとめ、それごと
`asyncio.to_thread()` へ渡すこと。**

```python
def run_native_boundary():
    with ascii_safe_temp_environment(boundary="parakeet.nemo.restore_from.untar"):
        return ASRModel.restore_from(restore_path=str(model_path))

model = await asyncio.to_thread(run_native_boundary)
```

- **enter と exit を別々の `to_thread()` に分けてはいけない。** 別の worker スレッドで
  実行され得るが、`RLock` はスレッド所有権を持つので**取得したスレッド以外からは解放できない**
  (`RuntimeError: cannot release un-acquired lock`)。**たまたま同じ worker に載って動いて
  しまうこともある**ので、テストで気づけないまま本番で詰まる形になる
- **単一スレッド上の複数 async task から直接使わない** — `await` を跨いだ交差利用は
  字句的なネストと区別できず、内側の退出が外側の深度を下げて環境が早すぎるタイミングで復元され得る

### 置くファイル名も ASCII にすること

directory が ASCII でも、非 ASCII な葉の名前を付ければ完成した path は非 ASCII になり、
この API の目的が失われる。

---

## CUDA メモリの解放 (`livecap_cli.runtime`, Issue #462)

```python
from livecap_cli.runtime import release_idle_cuda_memory, CudaMemoryRelease

result: CudaMemoryRelease = release_idle_cuda_memory()
```

GPU モデル (Riva / Voxtral / NeMo 等) を解放した後でも、`torch.cuda.empty_cache()` だけでは
**PyTorch が確保した CUDA メモリがプロセスに残ります**。PyTorch は cuBLAS / cuBLASLt の
workspace を process 内の static map に持ち、一度確保したら解放しません。既定サイズは
非 Hopper GPU で **8,519,680 bytes (8.125 MiB)** で、この小さな生存 allocation が乗っている
allocator segment 全体が返せなくなります。実測 (RTX 4090 / PyTorch 2.9.1+cu128):

```text
Riva-Translate-4B を load → translate 1 回 → cleanup() → gc.collect() → empty_cache()
  allocated =     8,519,680 bytes      reserved = 8,359,247,872 bytes  (約 7.8 GiB)

release_idle_cuda_memory() の後
  allocated =             0 bytes      reserved =             0 bytes
```

### 呼び出しの契約 (重要)

cuBLAS workspace は **process 全体で 1 つ**なので、この API は「ある translator の分だけ」を
解放するものでは**ありません**。したがって:

- **呼ぶ前に、このプロセスが持つ CUDA の推論 / 翻訳をすべて停止し、worker を join / drain
  してください。** 実行中に呼ぶと、別スレッドの cuBLAS 呼び出しと競合します
- live な CUDA graph が workspace の address を握っていないこと
- `RivaInstructTranslator.cleanup()` などの **engine / translator の cleanup からは呼ばれません**
  (呼ぶかどうかを判断できるのは、全 CUDA worker の停止を知っている process owner だけです)
- 何度呼んでも安全 (**冪等**) で、2 回目以降の解放量は 0 になります
- `torch.cuda.synchronize()` に失敗した場合は **その場で中断します (fail closed)**。同期が成立して
  いない状態で process 全体の workspace を消さないためで、`reason='cuda-synchronize-failed'` /
  `cublas_cleared=False` が返ります
- CUDA が無い / まだ初期化されていない場合は **no-op** です (CUDA context を新たに作りません)
- 初期スコープは**単一 GPU** (現在の device) です

モデル切り替え時の推奨手順:

1. 新しい audio / ASR / translation の投入を止める
2. `StreamTranscriber.close()` などで全 pipeline / worker を join または drain する
3. engine / translator の `cleanup()` を呼ぶ
4. `release_idle_cuda_memory()` を呼ぶ
5. 結果が `cublas_cleared=False` なら「完全に解放できた」と表示せず、必要に応じてプロセス再起動を案内する

### `CudaMemoryRelease`

| 属性 | 型 | 説明 |
|---|---|---|
| `attempted` | `bool` | 解放手順を実行したか (CUDA が使えて初期化済みだったか) |
| `cublas_cleared` | `bool` | cuBLAS workspace を実際に解放できたか |
| `cublas_api` | `str \| None` | 使用した API 名 (現行の PyTorch 2.9.1 では `torch._C._cuda_clearCublasWorkspaces`) |
| `allocated_before` / `allocated_after` | `int` | `torch.cuda.memory_allocated()` の前後 (bytes) |
| `reserved_before` / `reserved_after` | `int` | `torch.cuda.memory_reserved()` の前後 (bytes) |
| `reason` | `str` | `released` / `torch-missing` / `cuda-unavailable` / `cuda-not-initialized` / **`cuda-synchronize-failed`** / `cublas-api-missing` / `cublas-api-failed` |
| `warnings` | `tuple[str, ...]` | private API が無い、synchronize に失敗した、などの補足 |
| `released_bytes` | `int` (property) | `reserved` の減少分 |
| `to_dict()` | `dict` | 診断ログ / JSON 出力向け (`released_bytes` を含む) |

### private API への依存

PyTorch 2.9.1 に公開 API はありません ([pytorch#184084](https://github.com/pytorch/pytorch/issues/184084)
で `torch.cuda.clear_cublas_workspaces()` / `empty_cache(include_cublas_workspaces=True)` が
提案されている段階です)。実在するのは `torch._C._cuda_clearCublasWorkspaces` だけで、
`torch.cuda._clear_cublas_workspaces` は**存在しません**。

本 API は名前を決め打ちで呼ばず **capability detection** しますが、候補には**実在が確認できた
ものだけ**を入れています。未確定の名前を先回りで入れると、上流が別名を採れば拾えず、同名の
private wrapper が現れたときに互換性未確認のまま優先してしまうためです。公開 API が出た版では
その semantics を確認した上で adapter を追加します。見つからない / 呼び出しに失敗した場合は
`empty_cache()` だけを実行し、**silent success にせず** `cublas_cleared=False` + `reason` +
warning ログで呼び出し側へ返します。

```python
result = release_idle_cuda_memory()
if result.cublas_cleared:
    print(f"{result.released_bytes / 1024**2:.0f} MiB 解放 ({result.cublas_api})")
else:
    print(f"完全には解放できません: {result.reason} / {result.warnings}")
```

---

## 関連ドキュメント

- [CLI リファレンス](cli.md) - コマンドライン操作
- [リアルタイム文字起こしガイド](../guides/realtime-transcription.md) - 詳細なガイド
- [サンプル README](../../examples/README.md) - 実行可能なサンプルコード
