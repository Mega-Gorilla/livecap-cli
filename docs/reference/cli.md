# LiveCap CLI リファレンス

LiveCap CLI は音声文字起こしのためのコマンドラインインターフェースです。

## インストール

```bash
# 推奨セット
pip install livecap-cli[recommended]

# フル機能
pip install livecap-cli[all]

# 開発用
pip install -e ".[engines-torch,dev]"
```

## コマンド一覧

| コマンド | 説明 |
|---------|------|
| `livecap-cli info` | インストール診断情報を表示 |
| `livecap-cli devices` | オーディオ入力デバイス一覧を表示 |
| `livecap-cli levels` | マイク入力レベルを監視しノイズゲート推奨閾値を算出 |
| `livecap-cli engines` | 利用可能な ASR エンジン一覧を表示 |
| `livecap-cli translators` | 利用可能な翻訳器一覧を表示 |
| `livecap-cli transcribe` | 音声を文字起こし |

---

## `livecap-cli info`

インストール状態の診断情報を表示します。

```bash
# テキスト形式
livecap-cli info

# JSON 形式
livecap-cli info --as-json
```

### オプション

| オプション | 説明 |
|-----------|------|
| `--ensure-ffmpeg` | FFmpeg バイナリの検出/ダウンロードを試行 |
| `--as-json` | JSON 形式で出力 |

### 出力例

```
livecap-cli diagnostics:
  FFmpeg: /usr/bin/ffmpeg
  Models root: /home/user/.cache/LiveCap/models
  Cache root: /home/user/.cache/LiveCap/cache
  HF cache: /home/user/.cache/LiveCap/cache/huggingface/hub
  Legacy model layouts: 1 (2.3 GB, not deleted)
    - /home/user/.cache/LiveCap/cache/huggingface/hub/models--nvidia--parakeet-tdt-0.6b-v3 (2.3 GB)
  External model caches: 2 (9.4 GB, outside the roots, never deleted)
    - /home/user/.cache/huggingface/hub/models--Qwen--Qwen3-ASR-0.6B-hf (1.6 GB, adopted by LiveCap: not required by LiveCap; check other applications before deleting)
    - /home/user/.cache/huggingface/hub/models--nvidia--Riva-Translate-4B-Instruct (7.8 GB, not adopted: reused on next cold load (missing: nvidia--Riva-Translate-4B-Instruct))
  CUDA available: yes (NVIDIA GeForce RTX 4090)
  VAD backends: silero, tenvad, webrtc
  ASR engines: reazonspeech, whispers2t, parakeet, parakeet_ja, canary, voxtral, qwen3asr, qwen3asr_large
  Translator: not registered (fallback only)
```

`Legacy model layouts` は root の中に残っている旧配置 (0.1.0 / 0.2.0 の HF cache 階層、engine subdir の重複、0.3.0 までの Qwen3-ASR の非 `-hf` 版の正本 `Qwen--Qwen3-ASR-{0.6B,1.7B}/`、隔離された `*.invalid-*`) の一覧と合計サイズで、残骸が無ければ表示されません。削除はしません (取り込めるものは初回ロードで自動的に取り込まれます。Qwen3-ASR の非 `-hf` 版は `-hf` の正本へ変換されます)。`--as-json` では `legacy_model_layouts: [{path, bytes}]` になります。

`External model caches` は root の**外** — 既定 HF cache (`~/.cache/huggingface/hub`、`HF_HOME` / `HF_HUB_CACHE` があればその解決先) と whisper_s2t の自前 cache (`%LOCALAPPDATA%\whisper_s2t\whisper_s2t\Cache\models` / `~/.cache/whisper_s2t/models`) — に残っている、**livecap-cli が使う repo だけ**の一覧です (他アプリのモデルは出しません)。0.1.0 以前の cli と 0.2.0 までの翻訳 (Riva / OPUS-MT の変換元) が落としていたもので、初回ロード時に copy (同一 volume なら hardlink) で `LIVECAP_CORE_MODELS_DIR` へ取り込みます。**外の cache は共用なので cli は削除しません**。

`adopted` は **その repo から作られる正本が全部 `LIVECAP_CORE_MODELS_DIR` にある** = **livecap-cli としては**外の copy が要らない、という意味です。**共有 cache 全体として削除して安全かは別問題です**: 既定 HF cache は他アプリ (他の HuggingFace 製ツール) も使い、同一 volume では取り込みが hardlink なので、外側を消しても表示サイズ分の容量が解放されるとは限りません (link が残っている間は解放されません)。削除は利用者の判断で行ってください。`adopted` が False の行には、まだ揃っていない正本が `missing:` に出ます (ReazonSpeech は 1 repo から float32 と int8 の 2 つの正本を作るので、片方だけでは adopted になりません)。判定は **engine / translator がロード時に使うものと同じ** (`repo_id` / `variant` / 必要ファイル込みの manifest 検証、`.nemo` は先頭 4 byte の形式チェック) なので、「取り込み済み」と出た正本はそのままロードできます。([#453](https://github.com/Mega-Gorilla/livecap-cli/issues/453))

`--as-json` では `external_model_caches: [{path, bytes, repo_id, label, adopted, missing}]` になります (`label` は `default HF cache` / `whisper_s2t cache`)。

---

## `livecap-cli devices`

利用可能なオーディオ入力デバイスを一覧表示します。

```bash
livecap-cli devices
```

### 出力例

```
[0] HDA Intel PCH: ALC892 Analog (hw:0,0)
[1] USB Audio Device: USB Audio (hw:1,0) (default)
```

---

## `livecap-cli levels`

マイク入力の dB レベルをリアルタイム表示し、環境ノイズから `--noise-gate-threshold` の推奨値を算出します（Issue #278, #280）。

推奨閾値アルゴリズム: `peak_p95 (per-chunk |x|.max() の 95%ile) + 6 dB`（Issue #291）。NoiseGate の envelope follower (per-sample peak 追跡) と単位を揃えています。`danger_zone` (`floor ± 5 dB`) は RMS-unit の diagnostic で、手動閾値設定時の「死のゾーン」回避指針です。

### 使用例

```bash
# 対話モード（Ctrl+C で停止、バーチャート表示）
livecap-cli levels --mic 0

# 指定秒数で自動停止
livecap-cli levels --mic 0 --duration 5

# JSON 出力（GUI / スクリプト連携向け）
livecap-cli levels --mic 0 --duration 5 --json
```

### オプション

| オプション | 説明 | デフォルト |
|-----------|------|----------|
| `--mic` | マイクデバイス ID | `0` |
| `--duration` | N 秒後に自動停止（未指定時は Ctrl+C まで） | `None` |
| `--json` | `NoiseAnalysis` を JSON で stdout に出力（バーチャート抑制） | `False` |
| `--engine-min-rms-margin` | `suggested_engine_min_rms_dbfs` の safety margin (dB)。`+6` で `noise_rms_p95 + 6` を suggest。 (#292) | `6.0` |
| `--noise-gate-margin` | `suggested_threshold_db` の peak-unit safety margin (dB)。`6.0` (default) は USB マイク / 一般環境向け、studio コンデンサーマイク (AT4040 等、self-noise <15 dBA) は `2` ~ `-5` 程度。**負値も valid** (peak_p95 が既に conservative な場合 threshold を更に下げる)。 (#327) | `6.0` |

### 出力例（対話モード）

```
Monitoring mic 0... Press Ctrl+C to stop.

  -60dB       -40dB       -20dB        0dB
    |           |           |           |
    ████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░   -42.3 dB

Noise floor:    ~-74.2 dB (RMS 25%ile)
Noise RMS p95:  ~-58.5 dB (RMS 95%ile)
Peak p95:       ~-47.0 dB (|x|.max() 95%ile, threshold の基準)
Suggested --noise-gate-threshold: -41 dB (= peak_p95 + 6; per-sample peak unit)
Suggested --engine-min-rms:       -52 dB (= noise_rms_p95 + 6; RMS-unit, calibrated from chunk RMS p95; #292 EnergyGate)
  (Danger zone: -79 ~ -69 dB — RMS-unit; avoid manually setting thresholds here)
```

### 出力例（`--json`）

```json
{
  "noise_floor_db": -74.2,
  "noise_rms_p95_db": -58.5,
  "peak_p95_db": -47.0,
  "suggested_threshold_db": -41.0,
  "suggested_engine_min_rms_dbfs": -52.5,
  "danger_zone": [-79.2, -69.2],
  "sample_count": 50,
  "duration_s": 5.0
}
```

### 推奨ワークフロー

```bash
# Step 1: 推奨閾値を取得
THRESHOLD=$(livecap-cli levels --mic 0 --duration 5 --json | jq -r .suggested_threshold_db)

# Step 2: その値で実運用
livecap-cli transcribe --realtime --mic 0 \
  --noise-gate --noise-gate-threshold "$THRESHOLD"
```

### `suggested_threshold_db` の位置づけ

`suggested_threshold_db` は **「キャリブレーション済み出発点」** です。現行 NoiseGate (自動ヒステリシス + hard-mute) に対してほぼそのまま使える値ですが、以下のケースでは追加チューニングが有効です:

- **稀に残る fragmentation が気になる場合**: 既定 `release_ms=100` で多くの状況をカバー済み ([PR C 検証](../benchmarks/noise-gate-ab.md#6-pr-c-結果-既定-release_ms100-の採用後))。さらに余裕が欲しい場合は `--noise-gate-release 150` や `200` を試す
- **非常に静かな発話 / 極端な低 SNR 環境**: 手動で閾値を下げる
- **whisper 系エンジンで残留ハルシネーションが気になる場合**: `reazonspeech` / `parakeet_ja` / `qwen3asr` に切り替えると whisper 固有のバイアス問題を回避できます

詳細な背景は [Issue #280](https://github.com/Mega-Gorilla/livecap-cli/issues/280) を参照。

---

## `livecap-cli engines`

利用可能な ASR エンジンを一覧表示します。

```bash
livecap-cli engines
```

### 出力例

```
reazonspeech: ReazonSpeech K2 v2 [cpu, cuda]
whispers2t: WhisperS2T [cpu, cuda]
parakeet: NVIDIA Parakeet TDT 0.6B v2 [cpu, cuda]
parakeet_ja: NVIDIA Parakeet TDT CTC 0.6B JA [cpu, cuda]
canary: NVIDIA Canary 1B Flash [cpu, cuda]
voxtral: MistralAI Voxtral Mini 3B [cpu, cuda]
qwen3asr: Qwen3-ASR 0.6B [cpu, cuda]
qwen3asr_large: Qwen3-ASR 1.7B [cpu, cuda]
```

---

## `livecap-cli translators`

利用可能な翻訳器を一覧表示します。

```bash
livecap-cli translators
```

### 出力例

```
google: Google Translate
opus_mt: Helsinki-NLP Opus-MT
riva_instruct: NVIDIA Riva Translate 4B Instruct (GPU)
```

---

## `livecap-cli transcribe`

音声ファイルまたはマイク入力を文字起こしします。

### ファイル文字起こし

```bash
# 基本（-o 省略時は SRT を stdout へ出力）
livecap-cli transcribe input.mp4 -o output.srt
livecap-cli transcribe input.wav > output.srt  # stdout は UTF-8。Windows PowerShell 5.1 では -o を使う（下記）

# エンジン指定（--device gpu は内部で cuda にマップ）
livecap-cli transcribe input.wav -o output.srt --engine whispers2t --device gpu

# 翻訳付き（出力は翻訳 SRT。-o 省略時は翻訳 SRT を stdout へ）
livecap-cli transcribe input.mp4 -o output.srt --translate google --target-lang en

# 言語指定
livecap-cli transcribe input.mp4 -o output.srt --language ja
```

**出力と失敗の意味論** (Issue [#363](https://github.com/Mega-Gorilla/livecap-cli/issues/363)):

| 条件 | 動作 |
|---|---|
| `-o` あり | 指定パスへ SRT（`--translate` 指定時は翻訳 SRT） |
| `-o` なし | SRT content を stdout へ（進捗・警告は stderr）。stdout は **常に UTF-8（BOM なし）**。バイト列をそのまま書くシェル（cmd.exe・POSIX シェル・PowerShell 7.4 以降）では `> output.srt` は `-o output.srt` と同じバイト列になる。Windows PowerShell 5.1 は例外（下記） |
| 全 ASR segment 失敗 | exit 1、出力ファイル非生成（Issue [#362](https://github.com/Mega-Gorilla/livecap-cli/issues/362) の `success=False` を反映） |
| `--translate` 指定で全 segment の翻訳失敗 | exit 1、出力ファイル非生成（**原文 SRT への silent fallback はしない**） |
| `--translate` 指定で一部 segment の翻訳失敗 | 翻訳成功 segment のみ出力 + 件数付き warning（segment index は元の値を維持） |

> **Note**: file mode は既定で VAD により音声区間を分割してから ASR エンジンへ
> 渡します（Issue [#366](https://github.com/Mega-Gorilla/livecap-cli/issues/366)
> Phase 1）。従来の「音声全体を 1 segment として処理」へ戻すには `--vad off` を
> 指定します。音声セグメントが検出されなかった場合は **exit 0・出力は空**
> （`-o` 指定時は空 SRT ファイル）となり、stderr に
> `No speech segments detected.` が表示されます。
>
> さらに **EnergyGate と confidence filter が file mode でも既定で有効**です
> （#366 Phase 2、realtime と同一の判定式を共有）:
> - **EnergyGate** (`--engine-min-rms`、既定 `-45.0` dBFS): VAD 分割された
>   **各 segment 単位**で評価し、threshold 未満の segment は
>   **ASR エンジンを呼ばずに** drop。`--engine-min-rms off` で無効化
> - **confidence filter** (`--confidence-filter`、既定 `on`): ASR 後に engine
>   信頼度で reject。`LIVECAP_CONFIDENCE_FILTER` 環境変数は **file mode でも
>   CLI flag より優先**
> - drop があった場合は stderr に `Dropped segments: <reason>=<count>, ...` を
>   表示（reason 別統計は `FileProcessingResult.metadata["drop_counts"]`）
> - **NoiseGate**（`--noise-gate`、opt-in）: VAD 前処理として**音声全体へ
>   1 回**適用され、VAD 判定・EnergyGate・ASR 入力のすべてが処理後音声を
>   見ます（realtime と同一の意味論、#366 Phase 3）。有効化時は resolved 値
>   （open/close threshold・floor・attack/release）を stderr に表示します

### リアルタイム文字起こし

```bash
# マイクから（デバイスID 0）
livecap-cli transcribe --realtime --mic 0

# エンジンとデバイス指定
livecap-cli transcribe --realtime --mic 0 --engine whispers2t --device gpu

# VAD バックエンド指定
livecap-cli transcribe --realtime --mic 0 --vad silero
```

### stdout の文字コード

転写結果（file モードで `-o` を付けないときの SRT、realtime の `[12.34s] text` の行）は、
stdout へ **UTF-8（BOM なし）** で書きます（Issue [#385](https://github.com/Mega-Gorilla/livecap-cli/issues/385)）。
パイプやファイルへリダイレクトした stdout は、Python の既定では locale の文字コード
（日本語 Windows では cp932）になり、韓国語や絵文字などを含む結果を書けません。そのため
livecap-cli が UTF-8 に揃えます。UTF-8 でも表せない孤立サロゲートは `\udXXX` の形でエスケープします
（`-o` は孤立サロゲートを含む結果を書けず exit 1 になる点だけ、stdout と異なります）。

- 進捗・警告の stderr は変えません。受け取る側は UTF-8 として読んでください。
- **Windows PowerShell 5.1**（日本語 Windows の既定のシェル）の `>` とパイプは、ネイティブコマンドの出力を
  `[Console]::OutputEncoding`（日本語環境の既定は shift_jis）で decode し、`>` はさらに UTF-16LE で書き直します。
  そのため既定のままでは **日本語が文字化けします**。ファイルへ保存するときは `-o` を使ってください。
  パイプで受けるときは、先に `[Console]::OutputEncoding = [Text.Encoding]::UTF8` を設定します。
  PowerShell 7.4 以降の `>` はバイト列をそのまま書くので、この問題はありません。
- POSIX で locale が UTF-8 でない端末（例: `ja_JP.eucJP`）では、コンソールへ直接出す場合も UTF-8 になります。
  UTF-8 の locale を使うか、`PYTHONIOENCODING` で文字コードを指定してください。
- 環境変数 `PYTHONIOENCODING` で文字コードを明示した場合は、その指定に従います（例: `cp932:replace`）。
  `:replace` のように error handler だけを指定した場合は、文字コードを選んでいないので UTF-8 のままです。

### オプション

| オプション | 説明 | デフォルト |
|-----------|------|----------|
| `input_file` | 入力ファイル（ファイルモード時必須） | - |
| `-o`, `--output` | 出力 SRT ファイル（ファイルモード時のみ有効。省略時は SRT を stdout へ出力） | - |
| `--realtime` | リアルタイムモードを有効化 | `False` |
| `--mic` | マイクデバイス ID（リアルタイム時必須） | - |
| `--engine` | ASR エンジン ID | `whispers2t` |
| `--device` | デバイス（`auto`/`gpu`/`cpu`） | `auto` |
| `--language` | 言語コード（例: `ja`, `en`。BCP-47 形式 `ja-JP` 等も可） | engine 別（下表参照） |
| `--model-size` | WhisperS2T モデルサイズ。指定しないときはハードウェアで決める: GPU で VRAM 6 GB 以上 (または不明) なら `large-v3`、2〜6 GB なら `small`、CPU だけなら `base` ([#488](https://github.com/Mega-Gorilla/livecap-cli/issues/488))。決めた値は起動時に `WhisperS2T model size: ...` と表示する。GPU 向けに自動で選んだ大きさは、cuDNN の問題で CPU に落ちたときは `base` に替える (明示した大きさは替えない) | ハードウェアで決める |
| `--vad` | VAD バックエンド（`auto`/`silero`/`tenvad`/`webrtc`/`off`）。file mode でも有効（Issue [#366](https://github.com/Mega-Gorilla/livecap-cli/issues/366) Phase 1）。`off` は **file mode 専用**で VAD 分割を無効化し音声全体を 1 segment として処理（realtime では VAD 必須のためエラー） | `auto` |
| `--translate` | 翻訳器 ID（例: `google`）。**file mode 専用** — realtime ではモデルロード前に exit 1 で拒否されます（Issue [#403](https://github.com/Mega-Gorilla/livecap-cli/issues/403)） | - |
| `--target-lang` | 翻訳先言語。**`--translate` 指定時のみ意味を持ちます** | `en` |
| `--noise-gate` | ノイズゲートを有効化（VAD 前段で環境ノイズを減衰） | `False` |
| `--noise-gate-threshold` | ゲート開放閾値 (dB)。`levels` コマンドで推奨値を算出可能 | `-35` |
| `--noise-gate-close-threshold` | ゲート閉鎖閾値 (dB)、ヒステリシス用。未指定なら open − 6 dB に自動解決 | `None` (auto) |
| `--noise-gate-attack` | アタック時間 (ms) | `0.5` |
| `--noise-gate-release` | リリース時間 (ms)。既定は PR C ([#283](https://github.com/Mega-Gorilla/livecap-cli/issues/283)) で `30 → 100` に変更 | `100` |
| `--noise-gate-floor` | ゲート閉鎖時の出力減衰 (dB)。未指定で hard-mute。`-60` を渡せば旧 soft-mute | `None` (hard-mute) |
| `--engine-min-rms` | EnergyGate threshold (per-segment RMS dBFS, #292)。`off` / `disabled` / `none` / `=-inf` で opt-out。**NoiseGate threshold とは物理量が異なる** | `-45.0` |
| `--engine-energy-metric` | EnergyGate の per-segment energy 指標。`max_frame_rms` (default、padding 希釈耐性) / `whole_rms` (aggressive) / `p95_frame_rms` (中庸) / `top3_frame_rms` (transient resistance) | `max_frame_rms` |
| `--engine-energy-frame-ms` | frame-based metric の窓長 (ms)。`whole_rms` では無視 | `32.0` |
| `--confidence-filter` | Engine confidence filter mode ([#308] PR-A.1)。`off` は post-ASR filter/reject を無効化する (各 engine の generation parameter — Canary greedy / Voxtral greedy / qwen3asr `repetition_penalty=1.1 + no_repeat_ngram_size=3` 等 — は filter mode と独立で固定)。`observe` は判定を JSON log するが reject しない (PR-A.3 calibration 用)。`on` は WhisperS2T `no_speech_prob > 0.71` / Parakeet (ja/en) / Canary `token_confidence_mean < 0.001` (ja: PR-A.0 CTC、en: PR-A.4.3 [#316] TDT + preserve_alignments、Canary: PR-A.4.2 [#311] greedy decoding 経由) / Voxtral `avg_logprob < -1.0` (PR-A.4.1 [#311]、strict-gated: 他 signal 不在時のみ) / ReazonSpeech `avg_logprob < -0.40` (PR-A.5.1 [#317]、engine-specific threshold、Phase 2 report [#334] PR-4 で更新) / **qwen3-asr `avg_logprob < -0.42`** (PR-A.5.2 [Issue #318]、wrapper bypass + `repetition_penalty=1.1 + no_repeat_ngram_size=3` 経由、両言語 en/ja で confirmed、Phase 2 report で更新) で reject (silent drop)。**7 engine 対応で PR-A 系列完成、 [#334] PR-4 で Phase 2 report ([`calibration-japan-engines-phase2-2026-07.md`](../research/calibration-japan-engines-phase2-2026-07.md)) の Pareto gate 適用値に更新**。env var `LIVECAP_CONFIDENCE_FILTER` が **CLI flag より優先**。詳細は [`audio-filter-reference.md`](../audio-filter-reference.md) §5。 | `on` |

> **file mode only**: `--translate` は **file mode 専用**です。realtime で指定すると
> **モデルロード前に exit 1** で拒否されます (warning ではありません)。
>
> realtime に翻訳を配線すると、**翻訳の待ち時間が音声読み取りループそのものを
> ブロックします** — 翻訳の完了を待つ間 `MicrophoneSource` のキューへマイク音声が
> 溜まり続け (キューは上限なし・drop なし)、**遅れは戻らず単調に増えます**。
> 黙って無視するのでも warning で流すのでもなく、**求めた出力が得られないことを
> 起動時に明示する**方針です
> (Issue [#403](https://github.com/Mega-Gorilla/livecap-cli/issues/403))。
> realtime で翻訳が必要な場合は file mode か livecap-gui を使ってください。

> **realtime only**: `--mic` / `--transient-filter` 系は **realtime モード専用**
> です。file mode では適用されず、既定値から変更して指定した場合は stderr に
> warning を出力します
> (Issue [#363](https://github.com/Mega-Gorilla/livecap-cli/issues/363))。
> `--vad` (Phase 1)・EnergyGate / `--confidence-filter` (Phase 2)・
> `--noise-gate` 系 (Phase 3) は **file mode でも有効**です
> (Issue [#366](https://github.com/Mega-Gorilla/livecap-cli/issues/366))。

### `--language` の engine 別既定値と auto 対応 (Issue [#365](https://github.com/Mega-Gorilla/livecap-cli/issues/365))

`--language` は起動時に engine 別へ一度だけ解決され、解決値が ASR engine・VAD preset・翻訳 (`source_lang`)・起動ログに一貫して使われます (`Language: requested=..., resolved=...` が stderr に表示されます)。

| engine | 未指定時 | `auto` 指定 |
|---|---|---|
| `whispers2t` | `ja` | エラー（自動検出非対応） |
| `canary` | `en` | エラー |
| `voxtral` | `auto`（自動検出） | native 自動検出 |
| `qwen3asr` / `qwen3asr_large` | `ja` | native 自動検出 |
| `reazonspeech` | `ja`（ja のみ対応） | エラー |
| `parakeet` | `en`（en のみ対応） | エラー |
| `parakeet_ja` | `ja`（ja のみ対応） | エラー |

- 指定コードは BCP-47 の primary language subtag に正規化されます（`ja-JP` → `ja`。`yue-HK` → `yue` のような 3 文字 code も対象）
- engine の非対応言語・不正なコード・auto 非対応 engine への `auto` は、**モデルロード前に** exit 1 で失敗します（silent fallback しません）
- `--translate` 併用時は解決後の言語が具体言語である必要があります（voxtral の未指定/`auto` は拒否 → `--language en` 等を明示してください）

### 環境変数 (CLI flag 上書き)

| 環境変数 | 用途 | 詳細 |
|---|---|---|
| `LIVECAP_CONFIDENCE_FILTER` | confidence filter mode を CLI flag より優先で設定 (PR-A.1 [#308])。**realtime / file 両 mode で有効** (Issue #366 Phase 2)。`off` / `observe` / `on` (case-insensitive) を受理、無効値は warning 出力 + CLI flag に fallback。script / docker `.env` で全 session に統一適用したいときに使う。 | 例: `LIVECAP_CONFIDENCE_FILTER=off livecap-cli transcribe ...` |
| `LIVECAP_TRANSLATION_TIMEOUT` | 1 segment の翻訳を待つ秒数。未設定時は **`5.0` 秒** (Issue [#402] で `10.0` から変更 — リアルタイム字幕では遅れて届いた翻訳は今話している内容と重なるだけで価値が無い)。超過した segment は原文のまま出て `translation_state="failed"` になり、次の segment は前の翻訳が終わるまで `skipped_busy` になる。回線が遅い環境では上げる。 | 例: `LIVECAP_TRANSLATION_TIMEOUT=10` |

### モデルサイズ（WhisperS2T）

| サイズ | VRAM | 説明 |
|--------|------|------|
| `tiny` | ~1GB | 高速、低精度 |
| `base` | ~1GB | バランス型（デフォルト） |
| `small` | ~2GB | 中精度 |
| `medium` | ~5GB | 高精度 |
| `large-v3` | ~10GB | 最高精度 |
| `large-v3-turbo` | ~6GB | 高速・高精度 |

---

## 使用例

### 基本的な文字起こし

```bash
# 動画ファイルを日本語で文字起こし
livecap-cli transcribe meeting.mp4 -o meeting.srt --language ja

# 英語音声を GPU で処理
livecap-cli transcribe podcast.wav -o podcast.srt --language en --device gpu
```

### 高精度モデルの使用

```bash
# Whisper Large-v3 を使用
livecap-cli transcribe interview.mp4 -o interview.srt \
  --engine whispers2t --model-size large-v3 --device gpu
```

### 翻訳付き文字起こし

```bash
# 日本語音声を英語字幕に
livecap-cli transcribe japanese_video.mp4 -o english_subtitles.srt \
  --language ja --translate google --target-lang en
```

### リアルタイム会議録

```bash
# マイク 0 から日本語でリアルタイム文字起こし
livecap-cli transcribe --realtime --mic 0 --language ja --engine whispers2t

# Ctrl+C で停止
```

### ノイズゲート併用（環境ノイズ対策）

```bash
# Step 1: 環境ノイズを計測して推奨閾値を取得
livecap-cli levels --mic 0 --duration 5

# Step 2: 推奨値をそのまま適用してリアルタイム文字起こし
livecap-cli transcribe --realtime --mic 0 \
  --noise-gate --noise-gate-threshold -49
```

ノイズゲートは VAD の前段で音量ベースのゲーティングを行い、環境ノイズによる VAD 誤検出（ハルシネーションの原因）を抑制します。既定で自動ヒステリシス (`threshold_db - 6 dB`) + hard-mute が有効化されており、flicker による擬似パルス生成を抑制します。numba JIT で高速化されており、実時間比で無視できるオーバーヘッドで動作します。

> **💡 アドバンスドチューニング**
>
> - **攻撃的な閾値 (speech peak 付近) を試す場合**: 既定 `--noise-gate-release 100` (PR C で `30 → 100` に変更済み) がほぼすべての状況をカバーします。さらに緩める場合は `150` や `200` を試す。旧挙動 `30` を明示する場合は `--noise-gate-release 30` を指定 ([PR C 検証データ](../benchmarks/noise-gate-ab.md))。
> - **旧挙動 (PR #281 までの単一閾値 + `-60 dB` soft-mute) を再現したい場合**: `--noise-gate-close-threshold` に `--noise-gate-threshold` と同じ値を渡し、`--noise-gate-floor -60` を指定します。併せて `--noise-gate-release 30` で短い release も再現。
> - **死のゾーン回避**: `levels` コマンドの `danger_zone` は **RMS-unit diagnostic**（chunk RMS の `noise_floor ± 5 dB`）で、手動で閾値をこの RMS 範囲に設定すると floor の揺らぎで gate がフリッカーします。`suggested_threshold_db` (peak-unit) はこのゾーンと単位が異なるため直接比較できませんが、出発点として安全に使えます。

### EnergyGate の限界と推奨運用 (#292)

`--engine-min-rms` (EnergyGate) は VAD を通過した segment のうち energy が低いものを engine に渡さず短絡することで、低 RMS / 純ノイズ segment に対する hallucination ("うん"/"ピッ"/"え?"/"どうぞ" 等) を削減します。ただし以下の **限界** があります:

- **Silver bullet ではない**。実音源プローブ (#292) では parakeet_ja が silent audio に対して 100% hallucinate し、`-45 dBFS` threshold (max_frame_rms) で削減できるのは 26% のみ (stress test, VAD bypass)。残りは noisy silence で max frame が threshold を上回る。
- **Engine 別 hallucination 傾向**: ReazonSpeech は同条件で hallucination が顕著に少なく、whispers2t / parakeet 系は出やすい。engine 選択も重要な判断材料。
- **物理量に注意**: `--engine-min-rms` は **per-segment / per-frame RMS** unit、`--noise-gate-threshold` は **per-sample peak envelope** unit。同じ値を共有してはいけません。`levels` コマンドが両方の suggested 値を別個に出力します。
- **`levels` の calibration 窓と EnergyGate の判定窓は異なる**: `levels` は `MicrophoneSource` chunk (典型 100 ms) の RMS p95 を計測しますが、EnergyGate default は per-segment max **32 ms frame** RMS を判定します。両者とも RMS unit (peak unit ではない) であり、観測対象の noise (ファン定常音等) では概ね近い値になりますが、impulsive noise が混入する環境では `suggested_engine_min_rms_dbfs` は若干 conservative 寄りの目安として扱ってください。実 EnergyGate と完全に同じ統計を取りたい場合は `--engine-energy-frame-ms 100` で window を揃える、あるいは production で微調整する運用が現実的です。

**推奨運用**:

1. `livecap-cli levels --mic 0 --duration 5 --json` で calibration し `suggested_threshold_db` (NoiseGate) と `suggested_engine_min_rms_dbfs` (EnergyGate) を取得
2. `--noise-gate --noise-gate-threshold <val1> --engine-min-rms <val2>` を併用 (NoiseGate = pre-VAD per-sample peak / EnergyGate = pre-engine per-segment RMS の相補的 2 層防御)
3. hallucination が依然残る場合は engine を ReazonSpeech 等の hallucination 耐性の高いものに切替

**実測ベースの削減率** (テスト結果.mov / 73 windows × 1s / parakeet_ja での 3 条件評価、#292 PR コメント参照):

| 条件 | Hallucination 残存 | 削減率 |
|---|---:|---:|
| なにもなし (baseline) | 73/73 (100 %) | — |
| EG `--engine-min-rms -45` (default) | 54/73 | **26 %** |
| EG `--engine-min-rms <calibrated>` (= -34.5 in this env) | 16/73 | **78 %** |
| NoiseGate + EG (両方 calibrated) | 0/73 | **100 %** |

→ **default は保守的設定** で、whisper recording / 遠距離マイク / 低 gain 環境を壊さない安全寄りの値です。**Hallucination が顕在化する環境では `levels` calibration が 2-3 倍の効果**を発揮します。最強防御は **NoiseGate + EnergyGate 両方を calibration 値で併用**。

**なぜ default は -45 dBFS のままか**:
- ささやき声 (max_frame_rms ≈ -40 dBFS) を false-drop しない境界
- 環境 (noise floor) は user ごとに大きく異なるため、universal な値は存在しない
- 「**conservative default + `levels` で aggressive 化**」のアーキテクチャ (silent failure を作らない)

**Metric の選択** (`--engine-energy-metric`):

| 用途 | 推奨 metric |
|---|---|
| 通常 production (VAD default threshold) | `max_frame_rms` (default、padding 希釈耐性) |
| Stress test / VAD threshold を下げて使用 | `whole_rms` (aggressive、実測で 75 % 削減 @ -45 dBFS) |
| 単発 transient false-pass を抑えたい | `top3_frame_rms` |

`--engine-min-rms off` で完全 opt-out できます (whisper 録音などで小さい音を確実に拾いたい場合)。

---

## 環境変数

| 変数 | 説明 | デフォルト |
|------|------|----------|
| `LIVECAP_CORE_MODELS_DIR` | モデルキャッシュディレクトリ | `appdirs.user_cache_dir("LiveCap", "PineLab")/models` |
| `LIVECAP_CORE_CACHE_DIR` | 一般キャッシュディレクトリ | `appdirs.user_cache_dir("LiveCap", "PineLab")/cache` |
| `LIVECAP_RESOURCE_ROOT` | 静的リソースの検索 root (最優先) | 未設定 |
| `LIVECAP_CORE_ASCII_STAGING_DIR` | ネイティブ境界向け ASCII staging root | 未設定 |
| `LIVECAP_FFMPEG_BIN` | FFmpeg バイナリディレクトリ | システム PATH |
| `LIVECAP_CALIBRATION_CORPUS_DIR` | Confidence filter calibration corpus (`benchmarks/confidence_calibration/`) dir。 dev-only、 production では未使用 | `appdirs.user_data_dir("LiveCap", "PineLab")/calibration_corpus` |

> **モデルの正本は `LIVECAP_CORE_MODELS_DIR` です** (`docs/architecture/model-store-contract.md`、[#456](https://github.com/Mega-Gorilla/livecap-cli/issues/456))。`LIVECAP_CORE_CACHE_DIR` は staging (`downloads/<name>/`) / lock / 一時ファイルだけで、消してもモデルは失われません。HuggingFace 由来のモデル (Qwen3-ASR / WhisperS2T の CTranslate2 / Voxtral / ReazonSpeech) は `LIVECAP_CORE_MODELS_DIR/<org>--<name>/` に **flattened dir + `livecap-manifest.json`** として 1 部だけ置かれ、NeMo (canary / parakeet) の `.nemo` は `LIVECAP_CORE_MODELS_DIR/<org>--<name>.nemo` に置かれます ([#447](https://github.com/Mega-Gorilla/livecap-cli/issues/447))。翻訳モデルも同じです: OPUS-MT は `LIVECAP_CORE_MODELS_DIR/opus-mt/<org>--<name>/` (CTranslate2 model + tokenizer)、Riva は `LIVECAP_CORE_MODELS_DIR/nvidia--Riva-Translate-4B-Instruct/`。0.2.0 までは変換元 (582 MB) と Riva (7.9 GB) が既定 HF cache (`~/.cache/huggingface/hub`) に落ちていました ([#455](https://github.com/Mega-Gorilla/livecap-cli/issues/455))。`livecap-cli info` の `HF cache` 行は `huggingface_hub` の `cache_dir=` に渡す一時的な lookup 先で、正本はここにはありません (Issue [#428](https://github.com/Mega-Gorilla/livecap-cli/issues/428) / [#430](https://github.com/Mega-Gorilla/livecap-cli/issues/430))。0.2.0 以前の配置 (`LIVECAP_CORE_CACHE_DIR/huggingface/hub` の snapshot + `*.marker`、`models/<engine>/` の重複) は初回ロード時に自動で取り込まれ、取り込み後に削除されます。取り込めなかった残骸は `livecap-cli info` の `Legacy model layouts` 行に一覧されます (削除はしません)。root の**外**にある 0.1.0 以前の cache (既定 HF cache `~/.cache/huggingface/hub` の `models--*`、whisper_s2t の自前 cache) と 0.2.0 までの Riva / OPUS-MT 変換元の snapshot も初回ロード時に **copy で**取り込みます (外は削除しません、`External model caches` 行に一覧、[#453](https://github.com/Mega-Gorilla/livecap-cli/issues/453))。`HF_HOME` / `HF_HUB_CACHE` は保存先としては参照しません (root の外の旧 cache を読む位置の解決にだけ使います)。

> **API が env より優先されます** (Issue [#375](https://github.com/Mega-Gorilla/livecap-cli/issues/375))。
> ホストアプリが `configure_resources()` で root を渡した場合、上表の env は
> **無視され**、その旨が `WARNING` として出力されます。CLI 単体では env が効きます。
>
> 明示された root (API / env) が使えないときは、**別の候補へ黙って落ちずエラーになります**。
> `LIVECAP_CORE_ASCII_STAGING_DIR` は ASCII・長さ・書き込み可能の 3 条件を満たす必要があり、
> 満たさない場合は `AsciiStagingUnavailableError` になります。

> **Note**: appdirs がない場合は `~/.livecap/{models,cache,calibration_corpus}` にフォールバック。
> Linux: `~/.cache/LiveCap/...` (models/cache)、 `~/.local/share/LiveCap/...` (calibration_corpus)、 macOS: `~/Library/Caches/LiveCap/...` (models/cache)、 `~/Library/Application Support/LiveCap/...` (calibration_corpus)、 Windows: `%LOCALAPPDATA%\PineLab\LiveCap\Cache\...` (models/cache) / `%LOCALAPPDATA%\PineLab\LiveCap\calibration_corpus` (appauthor は `appdirs` 仕様上 Windows 専用、 Linux/macOS では `<AppName>` 直下)

---

## 終了コード

| コード | 説明 |
|--------|------|
| `0` | 成功（翻訳の一部 segment 失敗は warning 付きで `0`） |
| `1` | エラー（依存関係不足、ファイル未発見、全 ASR segment 失敗、`--translate` 指定時の全 segment 翻訳失敗など） |

---

## 関連ドキュメント

- [リアルタイム文字起こしガイド](../guides/realtime-transcription.md)
- [API 仕様書](../architecture/core-api-spec.md)
- [機能一覧](feature-inventory.md)
