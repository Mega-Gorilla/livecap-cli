# LiveCap Core テストガイド

リポジトリのテスト構成、必要な依存オプション、変更内容に応じた実行パターン、CI ワークフローとの対応関係をまとめています。

## ディレクトリ構成

| Path | Scope |
| --- | --- |
| `tests/core/cli` | CLI エントリーポイント、設定ダンプ、対話 I/O |
| `tests/core/config` | 設定ビルダーとデフォルト |
| `tests/core/engines` | EngineFactory 配線とアダプター登録 |
| `tests/core/i18n` | 翻訳テーブルとロケールフォールバック |
| `tests/core/resources` | FFmpeg・モデルキャッシュ・リソース管理 |
| `tests/vad` | VAD モジュールのユニットテスト（バックエンド、設定、プロセッサ、ステートマシン、プリセット） |
| `tests/audio_sources` | AudioSource のユニットテスト（FileSource、MicrophoneSource） |
| `tests/transcription` | 変換ヘルパーのユニットテスト（LiveCap-GUI 互換のため残置） |
| `tests/integration/transcription` | 音声・ディスク・モデル DL を含むエンドツーエンド |
| `tests/integration/engines` | 実音源を使ったエンジンスモーク（CPU/GPU 切替可） |
| `tests/integration/realtime` | FileSource + VAD + StreamTranscriber の統合テスト |
| `tests/integration/vad` | VAD の統合テスト（`from_language()` + StreamTranscriber） |
| `tests/benchmark_tests` | ベンチマーク機能のユニットテスト（ASR/VAD ランナー、最適化） |
| `tests/utils` | テスト用ユーティリティ（テキスト正規化など） |

実体のあるバイナリやモデルを使うシナリオは `tests/integration/` に置きます。これらも `pytest tests` で走るため、極力決定的に保ち、フラグで明示的に制御します。

## 依存プロファイル（`pyproject.toml` の extras）

| Extra | 説明 |
| --- | --- |
| `translation` | 翻訳機能依存（deep-translator） |
| `dev` | テストフレームワーク（pytest） |
| `engines-torch` | Whisper / ReazonSpeech など PyTorch 系エンジン |
| `engines-nemo` | Parakeet / Canary など NVIDIA NeMo 系 |

日常開発は `translation` + `dev` が基本。特定エンジンを動かすときに対応する extra を追加します。

## テスト実行の基本

依存インストール（uv 推奨）:

```bash
uv sync --extra translation --extra dev
```

CI と同じデフォルトスイート:

```bash
uv run python -m pytest tests
```

## 変更に応じたテスト実行ガイド

| 変更内容 | 手元での推奨コマンド | 推奨 CI ワークフロー / ジョブ | 備考 |
| --- | --- | --- | --- |
| CLI / 設定のみ | `uv run python -m pytest tests/core/cli tests/core/config` | `Core Tests`（Linux） / `Windows Core Tests` | FFmpeg 依存なし |
| パイプライン・リソース（FFmpeg 等） | `uv run --no-sync python -m pytest tests/integration -m "not engine_smoke and not realtime_e2e and not gpu and not slow and not network"` | `transcription-pipeline`（Linux / Windows） | 実 FFmpeg が必要 |
| エンジン（CPU） | `uv run --no-sync python .github/scripts/run_required_tests.py smoke-cpu` | `engine-smoke-cpu`（Linux） | WhisperS2T base の実音源スモーク |
| リアルタイム（CPU） | `uv run --no-sync python .github/scripts/run_required_tests.py realtime-cpu` | `transcription-pipeline`（Windows） | 下記の E2E 環境変数を両方 `1` にする |
| WhisperS2T の非 ASCII パス（CPU） | `uv run --no-sync python .github/scripts/run_required_tests.py nonascii-cpu` | `transcription-pipeline`（Windows・対象変更時） | E2E 後に `LIVECAP_NONASCII_REAL_MODELS=1` と `CUDA_VISIBLE_DEVICES=-1` を設定 |
| 実モデルの CPU 検証 | [下記の検証スイート](#実モデルの-cpu-検証) | `model-contracts-cpu`、`voxtral-load-cpu`（Windows） | 毎回 4 ジョブ、非 ASCII 検証時は重みロードを別ジョブで実行 |
| GPU / 非 ASCII 実モデル全体 | [別環境での検証手順](../development/self-hosted-runners.md) | 公開 CI では実行しない | 検証した SHA と結果を別に記録する |

統合テスト用の環境は `uv sync --locked --python 3.11 --extra translation --extra dev --extra engines-torch` で用意します。
`run_required_tests.py` は指定したケースの `PASSED` を要求します。通常の pytest が成功終了しても、必須ケースが skip・未収集なら失敗します。Step Summary にはこの判定後に最終結果と不足ケースを表示します。

## ターゲット別実行例

```bash
# CLI / 設定のみ
uv run python -m pytest tests/core/cli tests/core/config

# エンジンの配線（Torch 系依存込み）
uv sync --extra translation --extra dev --extra engines-torch
uv run python -m pytest tests/core/engines
```

## Integration Tests と FFmpeg セットアップ

`tests/integration/` はデフォルトの `pytest tests` に含まれます。多くはスタブ FFmpeg を使いますが、MKV 抽出テストは実 FFmpeg を要求します。

実 FFmpeg を使う場合:

1. [ffbinaries-prebuilt](https://github.com/ffbinaries/ffbinaries-prebuilt/releases) などから FFmpeg/FFprobe を取得
2. `./ffmpeg-bin/` に `ffmpeg` / `ffprobe` を配置
3. 環境変数 `LIVECAP_FFMPEG_BIN="$PWD/ffmpeg-bin"` を設定（PowerShell: `$env:LIVECAP_FFMPEG_BIN="$(Get-Location)\ffmpeg-bin"`）

`ffmpeg-bin/` は git 無視対象なので、各自のバイナリをコミットせずに置けます。

### エンジンスモーク（実音源）と GPU 切替

- すべての実音源スモークには `engine_smoke` マークが付き、GPU 必須ケースには追加で `gpu` マークが付きます。
- GPU ケースは `LIVECAP_ENABLE_GPU_SMOKE=1` かつ CUDA 利用可のときのみ実行し、それ以外は skip。
  - **例外**: ReazonSpeech は CPU 専用です。従来の GPU 環境用ケースとは別に、Windows の公開 CI で CPU ケースを実行します。
- 依存不足・モデル未キャッシュ・CUDA なしでも失敗扱いにしたい場合は `LIVECAP_REQUIRE_ENGINE_SMOKE=1` を指定します。
- GPU 用の変数は別環境でのテスト用です。公開 CI のリポジトリ変数を変更しても GPU ジョブは作られません。

## 環境変数

| 変数名 | 用途 | デフォルト |
| --- | --- | --- |
| `LIVECAP_FFMPEG_BIN` | FFmpeg/FFprobe バイナリのディレクトリパス | 自動検出 |
| `LIVECAP_ENABLE_GPU_SMOKE` | `1` で GPU スモークテストを有効化 | 未設定（skip） |
| `LIVECAP_REQUIRE_ENGINE_SMOKE` | `1` でエンジンスモーク失敗時に skip ではなく fail | 未設定（skip） |
| `LIVECAP_ENABLE_REALTIME_E2E` | `1` で SileroVAD + 実エンジン E2E テストを有効化 | 未設定（skip） |
| `LIVECAP_REQUIRE_REALTIME_E2E` | `1` で E2E テスト失敗時に skip ではなく fail | 未設定（skip） |
| `LIVECAP_CORE_MODELS_DIR` | モデルキャッシュの保存先 | `appdirs.user_cache_dir("LiveCap", "PineLab")/models`（Linux: `~/.cache/LiveCap/models`、Windows: `%LOCALAPPDATA%\PineLab\LiveCap\Cache\models`。 appauthor は `appdirs` 仕様上 Windows 専用） |
| `LIVECAP_CORE_CACHE_DIR` | 一時キャッシュの保存先 | `appdirs.user_cache_dir("LiveCap", "PineLab")/cache`（Linux: `~/.cache/LiveCap/cache`、Windows: `%LOCALAPPDATA%\PineLab\LiveCap\Cache\cache`。 appauthor は `appdirs` 仕様上 Windows 専用） |
| `LIVECAP_CALIBRATION_CORPUS_DIR` | Confidence filter calibration corpus dir (dev-only、 `benchmarks/confidence_calibration/`) | `appdirs.user_data_dir("LiveCap", "PineLab")/calibration_corpus`（Linux: `~/.local/share/LiveCap/calibration_corpus`、Windows: `%LOCALAPPDATA%\PineLab\LiveCap\calibration_corpus`、macOS: `~/Library/Application Support/LiveCap/calibration_corpus`。 appauthor は `appdirs` 仕様上 Windows 専用） |

## 公開 CI の構成

すべて GitHub ホストの CPU ランナーで実行します。統合テストと Windows Core Tests は `setup-livecap-ffmpeg` でピン留めしたバイナリを検証します。Ubuntu の Core Tests は apt で FFmpeg を用意します。

| ワークフロー | 実行環境 | 起動条件 |
| --- | --- | --- |
| `core-tests.yml` | Ubuntu | main への push、PR、手動。ドキュメントのみの変更などは除外 |
| `core-tests-windows.yml` | Windows | main への push、main 向け PR、手動。同上 |
| `integration-tests.yml` | Ubuntu / Windows | 対象パスの PR、毎週月曜 03:00 UTC、手動 |

同じ PR への新しい push は古い run を取り消します。main への push・週次・手動実行は互いに取り消しません。ランナーの許可リストと同時実行の方針は `tests/ci/test_workflow_concurrency.py` が検査します。

`Integration Tests` では両 OS で CPU の統合テストを実行します。Windows ではさらに SileroVAD と WhisperS2T を使った日本語・英語のリアルタイム処理、コールバック、非同期 API を検証します。Ubuntu では別ジョブで WhisperS2T のファイル文字起こしを検証します。

### 実モデルの CPU 検証

`model-contracts-cpu` と `voxtral-load-cpu` は Windows / Python 3.12、`uv.lock` の CPU 版 PyTorch を使用します。
`.github/scripts/warm_engine_caches.py --prepare-cpu <対象>` でモデルを用意し、取得失敗時は中断します。
検証時は `HF_HUB_OFFLINE=1`、`CUDA_VISIBLE_DEVICES=-1`、非 ASCII 検証はさらに `LIVECAP_NONASCII_REAL_MODELS=1` を設定します。CI は `LIVECAP_CORE_ASCII_STAGING_DIR` にジョブ専用の書き込み可能な ASCII パスを指定します。NeMo の上流側の直接呼び出しにはこの対策を適用しません。
以下は `.github/scripts/run_required_tests.py <スイート>` に渡す名前です。

| 準備対象 | 毎回必須 | 非 ASCII 検証を選択したときに追加 |
| --- | --- | --- |
| `reazonspeech reazonspeech-int8` | `reazonspeech-cache-identity`、`reazonspeech-cpu`（日本語の実音声と信頼度） | `nonascii-reazonspeech` |
| `voxtral-processor`（重みを含まない processor 専用ディレクトリ） | `voxtral-language` | `nonascii-voxtral`（AutoConfig・AutoProcessor）と、`qwen3asr` 取得後の `nonascii-qwen3asr` |
| `voxtral`（重みあり。専用ジョブ `voxtral-load-cpu`） | — | `nonascii-voxtral-load`（BF16 の重みを CPU に読み込み。転写なし） |
| `parakeet` | `nemo-temp-parakeet` | `nonascii-parakeet`（上流の展開先・モデルパスを同時または個別に変更、発話 WAV） |
| `canary` | `nemo-temp-canary` | `nonascii-canary`（上流の展開先・モデルパスを同時に変更、発話 WAV） |

`nonascii-scope` は PR のマージコミットと第 1 親の差分を判定します。対象変更時と週次・手動実行時には、上表の 11 件、Windows E2E の Whisper base を再利用する `nonascii-cpu` の 2 件（モデルパスと発話 WAV）、ハーネスのタイムアウト試験 `nonascii-timeout` の計 14 件が必須です。NeMo 上流の未対策経路では既知の失敗を再現し、本番経路は成功することを確認します。

NeMo の未対策経路 3 件は、ASCII 側の成功と、非 ASCII 側の既知の `ASRModel` の `TypeError` を要求します。過去の記録は `fail_silent` ですが、UTF-8 で標準エラーにパスが残る場合は同じ例外でも `fail_loud` と記録されます。記録は書き換えず、タイムアウトや別の例外は失敗とします。

Windows の `transcription-pipeline` では、上記の差分判定にかかわらず、非 ASCII のカーネルキャッシュ設定が CPU の FFT に影響しないことも毎回確認します（`windows-runtime-cpu`）。

**緑のチェックは GPU の合格を意味しません。** `nonascii-scope` の Step Summary には、CPU 検証の選択とは別に、GPU 未実施と非 ASCII 実モデル回帰全体（#377）の手動確認要否を表示します。

ワークフローや依存プロファイルを変更した場合は、本ドキュメントも併せて更新してください。

---

## VAD テストの詳細

VAD（Voice Activity Detection）関連のテストは以下の構成になっています。

### ユニットテスト (`tests/vad/`)

| ファイル | テスト対象 | 説明 |
| --- | --- | --- |
| `test_backends.py` | VADBackend 実装 | Silero、WebRTC、TenVAD バックエンドの動作確認 |
| `test_config.py` | VADConfig | 設定の作成、シリアライズ、デシリアライズ |
| `test_processor.py` | VADProcessor | チャンク処理、リサンプリング、`from_language()` ファクトリ |
| `test_state_machine.py` | VADStateMachine | 状態遷移（SILENCE → POTENTIAL_SPEECH → SPEECH → ENDING） |
| `test_presets.py` | presets モジュール | 最適化済みプリセットの取得、言語別ベスト VAD |

### 統合テスト (`tests/integration/vad/`)

| ファイル | テスト対象 | 説明 |
| --- | --- | --- |
| `test_from_language_integration.py` | `VADProcessor.from_language()` | StreamTranscriber との統合、実音声ファイルでの動作確認 |

### VAD テストの実行

```bash
# VAD ユニットテストのみ
uv run pytest tests/vad/ -v

# VAD 統合テストのみ
uv run pytest tests/integration/vad/ -v

# VAD 関連すべて
uv run pytest tests/vad/ tests/integration/vad/ -v
```

**注意**: Silero VAD テストは PyTorch/TorchAudio が必要です。環境によっては CUDA バージョンの不一致でスキップされる場合があります。

---

## ベンチマークテストの詳細

ベンチマーク機能（`benchmarks/`）のユニットテストは `tests/benchmark_tests/` に配置されています。

### 構成

| Path | テスト対象 |
| --- | --- |
| `tests/benchmark_tests/asr/` | ASR ベンチマークランナー |
| `tests/benchmark_tests/vad/` | VAD ベンチマークファクトリ、ランナー、プリセット統合 |
| `tests/benchmark_tests/common/` | 共通エンジン管理、プログレスレポーター |
| `tests/benchmark_tests/optimization/` | パラメータ最適化（Optuna 連携、可視化） |

### ベンチマークテストの実行

```bash
# ベンチマーク関連テストのみ
uv run pytest tests/benchmark_tests/ -v

# 最適化テストのみ（Optuna 依存）
uv run pytest tests/benchmark_tests/optimization/ -v
```

**注意**: ベンチマークテストは `benchmark` extra の依存が必要な場合があります。

```bash
uv sync --extra benchmark --extra dev
```

---

## 新規テスト追加ガイドライン

### テスト配置の原則

| テストの種類 | 配置先 | 基準 |
| --- | --- | --- |
| ユニットテスト | `tests/<module>/` | 単一モジュール/クラスのテスト、外部依存なし |
| 統合テスト | `tests/integration/<feature>/` | 複数モジュールの連携、実ファイル/モデル使用 |
| ベンチマークテスト | `tests/benchmark_tests/` | `benchmarks/` モジュールのテスト |

### ディレクトリ選択フローチャート

1. **複数コンポーネント（モジュール）の連携をテスト？**
   - Yes → `tests/integration/`
   - No → 次へ

2. **重量級リソース（ASRモデルDL、大規模コーパス）を使用？**
   - Yes → `tests/integration/`
   - No → 次へ

3. **`benchmarks/` モジュールのテスト？**
   - Yes → `tests/benchmark_tests/`
   - No → 次へ

4. **対象モジュールは？**
   - `livecap_cli/vad/` → `tests/vad/`
   - `livecap_cli/audio_sources/` → `tests/audio_sources/`
   - `livecap_cli/transcription/` → `tests/transcription/`
   - その他 `livecap_cli/` → `tests/core/<submodule>/`

> **軽量フィクスチャの扱い**: `tests/assets/audio/` 内の短い音声ファイル（数秒程度）や、VADバックエンドのモデル（Silero ONNX等）はユニットテストで使用可能です。

### テストマーカーの使用

テストに適切なマーカーを付与してください：

```python
import pytest

# GPU 必須テスト
@pytest.mark.gpu
def test_cuda_acceleration():
    ...

# エンジンスモークテスト（実音源使用）
@pytest.mark.engine_smoke
def test_whisper_transcription():
    ...

# リアルタイム E2E テスト
@pytest.mark.realtime_e2e
def test_streaming_transcription():
    ...
```

### pytest 設定ファイル（conftest.py）

共通の pytest 設定とフックは以下に定義されています：

| ファイル | 内容 |
| --- | --- |
| `tests/conftest.py` | `pytest_terminal_summary` フック（GitHub Actions 用サマリー出力） |
| `tests/benchmark_tests/conftest.py` | `clean_github_env` フィクスチャ（テスト時の環境変数クリア） |
| `tests/audio_sources/conftest.py` | `pytest_ignore_collect` フック（PortAudio 未インストール時のスキップ） |

### テストファイルの命名規則

- ファイル名: `test_<機能名>.py`
- クラス名: `Test<機能名><カテゴリ>`
- メソッド名: `test_<動作>_<条件>`

```python
# 例: tests/vad/test_processor.py
class TestVADProcessorFromLanguage:
    def test_from_language_ja_uses_tenvad(self):
        ...

    def test_from_language_unsupported_raises_valueerror(self):
        ...
```

### 依存のスキップ処理

オプショナルな依存がない場合は適切にスキップしてください：

```python
def test_silero_backend(self):
    try:
        from livecap_cli.vad.backends import SileroVAD
        vad = SileroVAD()
    except (ImportError, RuntimeError, AttributeError) as e:
        pytest.skip(f"Silero VAD not available: {e}")

    # テスト本体
    assert vad.name == "silero"
```
