# ASR Benchmark Guide

ASRエンジンの精度・性能を評価するためのベンチマークツールです。

## クイックスタート

```bash
# 依存関係のインストール
uv sync --extra benchmark --extra engines-torch

# クイックベンチマーク実行（約2分）
uv run python -m benchmarks.asr --mode quick

# 結果確認
ls benchmark_results/
```

## データセット準備

### 実行モードとデータソース

| モード | データソース | ファイル数 | 用途 |
|--------|-------------|-----------|------|
| `debug` | `tests/assets/audio/` | 1/言語 | CIスモークテスト |
| `quick` | `tests/assets/prepared/` | 30/言語 | 高速ベンチマーク |
| `standard` | `tests/assets/prepared/` | 100/言語 | 標準評価 |
| `full` | `tests/assets/prepared/` | 全ファイル | 本格ベンチマーク |

### データセット構造

```
tests/assets/
├── audio/          # git追跡（debug用）
│   ├── ja/         # 日本語サンプル
│   └── en/         # 英語サンプル
├── prepared/       # git無視（standard/full用）
│   ├── ja/         # JSUT変換データ
│   └── en/         # LibriSpeech変換データ
└── source/         # git無視（元コーパス）
    ├── jsut/       # JSUT corpus
    └── librispeech/ # LibriSpeech test-clean
```

### データセット生成

`quick`/`standard`/`full`モードでは、事前にベンチマークデータを準備する必要があります。

#### 1. ソースコーパスのダウンロード

```bash
# 自動ダウンロード（推奨）
uv run python scripts/download_benchmark_assets.py

# 手動ダウンロードの場合
# - JSUT: https://sites.google.com/site/shinnosuketakamichi/publication/jsut
# - LibriSpeech: https://www.openslr.org/12 (test-clean)
```

#### 2. データ変換

```bash
# standardモード用（100ファイル/言語）
uv run python scripts/prepare_benchmark_data.py --mode standard

# fullモード用（全ファイル）
uv run python scripts/prepare_benchmark_data.py --mode full

# カスタム制限
uv run python scripts/prepare_benchmark_data.py --ja-limit 500 --en-limit 200
```

**出力形式**: WAV, 16kHz, mono, 16bit, -1dBFS peak normalized

## CLI オプション

```bash
python -m benchmarks.asr [OPTIONS]
```

### 基本オプション

| オプション | 説明 | デフォルト |
|-----------|------|-----------|
| `--mode` | 実行モード（debug/quick/standard/full） | `quick` |
| `--language`, `-l` | 評価言語（複数指定可） | `ja en` |
| `--engine`, `-e` | 評価エンジン（複数指定可） | モード依存 |
| `--runs`, `-r` | RTF測定の繰り返し回数 | `1` |
| `--device` | 使用デバイス（cuda/cpu） | `cuda` |
| `--output-dir`, `-o` | 結果出力ディレクトリ | `benchmark_results/` |
| `--verbose`, `-v` | 詳細ログ出力 | `false` |

### 使用例

```bash
# 日本語のみ、特定エンジン
uv run python -m benchmarks.asr --language ja --engine parakeet_ja whispers2t_large_v3

# 標準モード、3回測定（RTF精度向上）
uv run python -m benchmarks.asr --mode standard --runs 3

# CPUで実行
uv run python -m benchmarks.asr --mode quick --device cpu

# カスタム出力先
uv run python -m benchmarks.asr --mode standard --output-dir ./my_results
```

## 評価指標

### 精度指標

| 指標 | 説明 | 対象言語 |
|------|------|---------|
| **WER** | Word Error Rate（単語誤り率） | 英語など |
| **CER** | Character Error Rate（文字誤り率） | 日本語など |

- 値が小さいほど高精度
- 0% = 完全一致、100% = 全エラー
- 日本語はCER、英語はWERを主指標として使用

#### 採点の前の正規化

正解と ASR の出力の両方に同じ規則をかけてから比べる ([`benchmarks/common/text_normalization.py`](../../../benchmarks/common/text_normalization.py)、[#488](https://github.com/Mega-Gorilla/livecap-cli/issues/488))。

| 対象 | 規則 |
|------|------|
| 共通 | HTML 実体参照を戻す、NFKC で文字幅をそろえる、音の表記 (`[...]` `♪`、括弧は中身が既知の語だけの `(笑)` `(laughs)` `(male)`)・CSJ 形式のフィラー `(F えー)`・話者交代の印 (`>>`、行頭の `-`) を除く。話者名 (`トミー：`) は、`speaker_labels` で名前を渡したときだけ除く (印の直後でも推定では消さない。`午前10:30` や `>> Answer: ...` のような発話まで消えるため) |
| 日本語 (CER) | 句読点・記号・空白を消し、英字を小文字にする。**数字は変換しない** (漢数字と算用数字の揺れは誤りに数える) |
| 英語 (WER) | Whisper 標準の英語の正規化 (transformers 5.22 の `EnglishTextNormalizer`)。小文字化、括弧の中身とフィラー (um / uh) の除去、縮約・数字・英米の綴りの統一 |
| その他の言語 | 小文字にし、句読点と記号を消す |

#### 誤りの内訳と、並べて出す値

長尺の字幕 (YODAS2) の採点では、割合 1 つでは見えないものを、[`benchmarks/common/error_breakdown.py`](../../../benchmarks/common/error_breakdown.py) で並べて出す ([#488](https://github.com/Mega-Gorilla/livecap-cli/issues/488))。`count_errors()` が置換・脱落・挿入の件数を返し、`variant` で比べ方を選ぶ。単位は、日本語が文字、それ以外が語。

| `variant` | そろえること | 何が分かるか |
|------|------|------|
| `plain` | 上の正規化だけ (`calculate_cer()` / `calculate_wer()` と同じ割合) | 主の値 (短文の読み上げ) |
| `fillers` | 片方にしか無い口ぐせ (えー、えっと、あのー、まあ、なんか) を数えない | 口ぐせを書くか省くかの流儀を除いた精度。**長尺の字幕では主の値** |
| `digits` | 日本語の中の算用数字を漢数字に直す (`3つ` と `三つ`) | 数字の書き方を除いた精度 |
| `kana` | `digits` に加えて読みに直す (`出来る` と `できる`) | 漢字とかなの書き分けを除いた精度 |

- `fillers` は、口ぐせの語を文から消さない。字幕と ASR を突き合わせたあとで、**片方にしか無い部分が口ぐせだけ**のときに外す。「あの人」の「あの」のように両方にある語は、一致として残る。字幕にしか無い口ぐせは、正解の長さからも外す
- 限界: 片方にしか無い「あの」「まあ」「なんか」は、口ぐせでなくても外れる (ASR が「あの人」の「あの」を落とした場合など)。1 文字の「え」「あ」と、「その」「こう」「ちょっと」は口ぐせに入れていない
- `fillers` `digits` `kana` は日本語だけの区別。英語の口ぐせと数字は、上の正規化が先にそろえている
- 内訳の読み方: 字幕が言葉を省いたり要約したりしていると**挿入**が増え、ASR が言葉を落とすと**脱落**が増える
- 複数の動画は `aggregate()` で件数を足し、全体を合わせた値 (誤りの総数 ÷ 正解の総数) にする。量の多い話者に引きずられていないかは、`macro_average()` (話者ごとの割合の平均) を並べて見る
- `digits` と `kana` は dev の依存 (`kanjize`、`pykakasi`) を使う

### 性能指標

| 指標 | 説明 | 目安 |
|------|------|------|
| **RTF** | Real-Time Factor（処理時間/音声長） | < 1.0 = リアルタイム超 |
| **VRAM** | ピークGPUメモリ使用量 | 低いほど軽量 |

### RTF の解釈

- RTF = 0.1: 10秒の音声を1秒で処理（10倍速）
- RTF = 1.0: リアルタイム処理
- RTF = 2.0: 10秒の音声を20秒で処理（半分速）

## デフォルトエンジン

モードごとのデフォルトエンジン:

| 言語 | debug/quick/standard | full |
|------|---------------------|------|
| 日本語 | parakeet_ja, whispers2t_large_v3 | 全対応エンジン |
| 英語 | parakeet, whispers2t_large_v3 | 全対応エンジン |

利用可能なエンジン一覧:
```bash
uv run python -c "from livecap_cli import EngineMetadata; print('\n'.join(EngineMetadata.get_all().keys()))"
```

## 結果の解釈

### 出力ファイル

```
benchmark_results/YYYYMMDD_HHMMSS_MODE/
├── summary.md          # Markdown形式のサマリー
└── raw/
    ├── engine1_ja.csv  # 個別結果（エンジン×言語）
    └── engine1_en.csv
```

### summary.md の読み方

```markdown
## Results by Language

### JA
| Engine              | CER   | WER    | RTF   | VRAM    | Files |
|---------------------|-------|--------|-------|---------|-------|
| parakeet_ja         | 5.2%  | 12.3%  | 0.089 | 2048MB  | 100   |
| whispers2t_large_v3 | 3.8%  | 9.1%   | 0.156 | 4096MB  | 100   |

**Best CER:** whispers2t_large_v3 (3.8%)
```

- **CER/WER**: 低いほど高精度
- **RTF**: 低いほど高速
- **VRAM**: 低いほど省メモリ
- **Files**: 評価ファイル数

### CSVファイルの構造

```csv
file_id,reference,transcript,cer,wer,rtf,duration_sec
jsut_basic5000_0001,水をマレーシアから買わなくてはならない,水をマレーシアから買わなくてはならない,0.0000,0.0000,0.0890,3.52
```

## CI/GitHub Actions での実行

### ワークフローディスパッチ

GitHub Actions から手動実行できます:

1. Actions タブ → "ASR Benchmark" 選択
2. "Run workflow" クリック
3. パラメータを設定:
   - **mode**: debug/quick/standard/full
   - **languages**: ja,en（カンマ区切り）
   - **engine_preset**: default/all/custom
   - **engines**: custom選択時のエンジン一覧
   - **runs**: RTF測定回数

### 入力パラメータ

| パラメータ | 説明 | デフォルト |
|-----------|------|-----------|
| `mode` | 実行モード | `quick` |
| `languages` | 評価言語（カンマ区切り） | `ja,en` |
| `engine_preset` | エンジン選択方式 | `default` |
| `engines` | カスタムエンジン（preset=custom時） | - |
| `runs` | RTF測定回数 | `1` |

### 結果の確認

- **Step Summary**: ワークフロー実行結果に summary.md が表示
- **Artifacts**: `benchmark-results-*` としてダウンロード可能（90日間保持）

## 長尺の評価 (YODAS2 日本語)

配信に近い長い音声 (1 本 5〜30 分) で測る評価 ([`benchmarks/longform/`](../../../benchmarks/longform/)、[#488](https://github.com/Mega-Gorilla/livecap-cli/issues/488))。データの作り方と限界は [YODAS2 長尺評価データ](./yodas2-longform-dataset.md) を参照。

データは `--dataset` で選ぶ (既定 `yodas2-ja`)。英語 (`dipco`、`earnings22`) は [「長尺の評価 (英語)」](#長尺の評価-英語-dipco--earnings-22) を参照。書き起こしと採点の仕組みは、どのデータでも同じ。

```bash
# 1. 音声を用意する (最終評価用 31 本、16 束)
python scripts/prepare_yodas2_audio.py --split test

# 2. 書き起こす (ASR ごとに別の process で回すとよい。同じ設定なら、書き起こし済みの動画は飛ばす)
python -m benchmarks.longform transcribe --split test --engine qwen3asr_large --device gpu
python -m benchmarks.longform transcribe --split test --engine whispers2t:large-v3 --device gpu

# 3. 採点して benchmark_results/longform/test/summary.{json,md} を書く
python -m benchmarks.longform score --split test
```

| 項目 | 内容 |
|------|------|
| 書き起こし | **CLI の `livecap-cli transcribe <file>` と同じ部品・同じ既定値**: VAD で区切る (engine 別の preset、1 秒ずつ流す) → EnergyGate → 認識 → confidence filter。既定値は `livecap_cli.cli.build_parser()` から得るので、CLI の既定が変われば評価も追従する。違いは、モデルを 1 回だけ読み込んで動画を続けて処理することだけ |
| 再開 | 今回と同じ設定・同じ音声で書き起こしに成功した動画は飛ばす。動画ごとの記録に設定の識別子 (`settings_id`) と音声の SHA-256 を残して確かめるので、`--force` を途中で止めた残りや、中身の違う音声の記録は使い回さず、やり直す。`run.json` (その出力先で最後に始めた設定) が今回と違えば、engine を読み込む前に止まる (`--force` で全部やり直すか、`--out-dir` を分ける)。設定には、engine の書き起こし方の世代 (`engine_revision`、`EngineInfo.transcribe_revision`) も入る。引数が同じでも、書き起こし方を変える修正の前と後の記録 (#518 の WhisperS2T など) は、同じ結果として再開にも `drops --verify-dir` の照合にも使わない。世代を記録する前の `run.json` は世代 1 とみなすので、書き起こし方が変わっていない engine の記録はそのまま再開できる。修正の前と後を比べるときは、`--out-dir` を分けて両方を残す。失敗した記録 (区間の一部で ASR が落ちた動画、VAD の区間と区間ごとの結果の対応が取れなかった動画も含む)、読めない記録、採点に要る項目・型・値の範囲 (長さは正、処理時間は 0 以上など) がそろわない記録、区間ごとの記録 (下の `segment_details`) が無い記録 (記録を足す前の結果) もやり直し、終わったあとに失敗が残ればエラーで終える。confidence filter の mode は、CLI と同じく環境変数 `LIVECAP_CONFIDENCE_FILTER` が `--confidence-filter` より優先するので、実際に効く mode を設定として残す (環境変数で mode を変えた結果を混ぜない)。CLI と違い、WhisperS2T が GPU (cuDNN) で動かせないときに CPU へ切り替えることはさせない (記録する条件と違うモデル・装置の結果が混ざるため。その動画は失敗として残る)。`run.json` には動画ごとに、いま正とする音声の SHA-256 も残す。採点は、`run.json` と違う設定・違う音声の記録や、項目の欠けた記録があれば止まる (途中で止めた実行の残りを混ぜない) |
| `whispers2t` のサイズ | `--engine whispers2t:large-v3` のようにサイズを指定できる。サイズを付けないと、CLI の `--model-size` の既定と同じくハードウェアで決める (GPU で VRAM 6 GB 以上なら `large-v3`、CPU なら `base`、[#512](https://github.com/Mega-Gorilla/livecap-cli/pull/512))。決めた値は `run.json` に残る。**結果を比べたり再現したりするときは、`whispers2t:base` のようにサイズを付ける** (マシンで値が変わらないように) |
| 主の値 | **口ぐせを除き (`fillers`)、表記だけ違う区間 (コードや URL の読み上げなど) を除いた CER**。全体の値は誤りの総数 ÷ 正解の総文字数。話者ごとの CER の平均も並べる |
| 採点から外す区間 | 字幕の側で外す区間 (`excluded`、主の値では `notation` も) は、ASR の出力を時刻で切らずに字幕の全体と突き合わせ、外す区間の文字に当たった誤り (置換・脱落と、外す区間に接する挿入) を数えない (`count_errors_in_parts()`)。ASR の区間の切り方 (VAD の区間の長さ) に結果が依らない。外す区間に接する挿入を数えない分だけ近似 |
| 並べて出す値 | 置換・脱落・挿入の内訳、そのままの CER、数字をそろえた CER、読みで比べた CER、RTF、読み込み時間、GPU の使用量 (torch の分だけ)、区間の長さ、EnergyGate / filter で落ちた区間の数と長さの合計。区間の長さは、全部の動画に下の `vad_segments` があれば VAD の区間 (落ちたものを含む)、無ければ ASR の出力の区間で、表に基準を書く。落ちた長さの合計は、全部の動画に `vad_segments` があるときだけ出す (一部なら「未集計」と本数) |
| 動画ごとの記録 | `<出力先>/<ASR>/<audio_id>.json`。出力の区間に加えて、VAD が切った区間ごとの時刻と結果 (`vad_segments`: `asr` / `empty` / `energy_gate:*` / `confidence_filter:*`) と、同じ順で区間ごとの EnergyGate が見る音量・ASR の生の出力 (`segment_details`: `energy_dbfs`、confidence filter にかける前の `text` と `confidence` の値。EnergyGate で落ちた区間は ASR を呼ばないので `text` と `confidence` が `null`。engine が区間を 2 つ以上の部分に分けて書き起こした区間 (WhisperS2T の 29 秒を超える区間など、#518) には、部分ごとの文・時刻・値の `parts` と、つなぎ目の `part_separator` もある。filter は部分ごとに判定する。`process_sec` は、CLI の後段 (EnergyGate・ASR・filter) がその区間にかけた時間で、下の ASR の結果が出るまでの待ちの推定に使う) と、その時間を測った環境 (`timing_env`: OS (`platform`)、Python・livecap-cli・torch・ASR の実行のライブラリの版、CUDA から見えている 1 台目の GPU (`gpu`)、ASR を動かした装置 (`device`: engine が選んだ `cuda` か `cpu`、engine から分からなければ `unknown`)。`gpu` は見えているだけで、ASR が使ったとは限らない。`run.json` の `versions` と同じ値) を残す。filter が捨てた区間の文と値も残るので、EnergyGate や filter の閾値を変えた結果を、書き起こし直さずに計算で出せる。記録は厳密な JSON で書き、有限でない数 (`avg_logprob` の `-inf` など) は `"-inf"` のような文字列にする。`load_segment_details()` で読むと元の数に戻り (filter の判定が書き起こしたときと同じになる)、区間ごとの記録が無い動画があれば名指しして止まる。書き起こしの本文を含むので commit しない (`.gitignore` で除く) |
| VAD の区間の長さの上限 (実験) | `transcribe --max-speech-ms 20000` のように渡すと、CLI と同じ preset の VAD の `max_speech_ms` だけを置き換える。結果は `<engine>-max<N>ms` (例: `qwen3asr-max20000ms`) に分けて保存し、実際に使った VAD の設定と backend を `run.json` に残す。CLI にこの選択肢は無い |
| 区間を閉じるまでの無音の長さ (実験) | `transcribe --min-silence-ms 1000` のように渡すと、CLI と同じ preset の VAD の `min_silence_ms` だけを置き換える。長くすると、短い間で区間が切れず、まとまる。結果は `<engine>-sil<N>ms` (上限と一緒なら `qwen3asr-max15000ms-sil1000ms`) に分けて保存する。CLI にこの選択肢は無い |
| ASR の結果が出るまでの待ち (推定) | 全部の動画の全部の区間に `process_sec` があり、全部の動画を同じ環境 (`timing_env`) で測ったときだけ、`summary.md` に「ASR の結果が出るまでの待ち (ファイルでの処理の時間からの推定、秒)」の節を、`summary.json` の `speed` に次の値を出す。区間は VAD が閉じた時刻に処理を始め、前の区間の処理が終わっていなければ待つ (1 つずつ順に処理する) として、字幕を出した区間の ASR の結果が出る時刻を出す。`asr_wait_from_points_sec` (区間内の各時点から): VAD の区間 (前後の余白と、区間の中の短い無音を含む) の各時点から結果が出るまでを、区間の長さで重み付けした P50・P95・最長。区間が長いほど大きくなる。`asr_wait_from_segment_end_sec` (区間を閉じてから): VAD が区間を閉じてから結果が出るまで (前の区間を待つ時間と処理の時間) の、区間ごとの P50・P95・最長。`asr_wait_env` は測った環境で、表の「測った環境」の列には、ASR を動かした装置 (GPU の名前か CPU。分からなければ未確認) と OS を出す。**どちらも、実際の発話の終わりから字幕が出るまでの遅れではない。** 発話の終わりから VAD が区間を閉じるまでの無音の待ち (`min_silence_ms`)、短い結果を後ろとまとめる保留 (`ResultCoalescer`)、途中結果の書き起こし直し (CLI の realtime は [#360](https://github.com/Mega-Gorilla/livecap-cli/issues/360) から動かさない。GUI など途中結果を出す使い方では動く。その負荷は下の `replay --interim` で測る) は入らない。この推定だけで設定を落とさず、発話の終わりからの遅れは、実時間で流して測る (下の英語の長尺の `replay`)。一部の動画・区間に時間が無い、環境の記録が無い、別の環境 (OS・ASR を動かした装置・GPU・版のどれかが違う) で測った動画が混ざっている (別の環境で再開した) ときは、値を出さず、理由を `asr_wait_unavailable` と表の「測った環境」の列に出す。時間を比べる設定は、対照の上限なしも含めて、同じ環境で、新しい出力先か `--force` で書き起こす。`process_sec` の無い記録 (記録を足す前の結果) だけなら、節も項目も出さない |
| VAD の backend と EnergyGate (実験) | `transcribe --vad silero` は CLI の `--vad` と同じで、その backend の、その engine 用の preset を使う。`transcribe --engine-min-rms off` (または `-50` などの dBFS) は CLI の `--engine-min-rms` と同じ。結果は `<engine>-vadsilero`・`<engine>-gateoff`・`<engine>-gate-50db` のように分けて保存する。EnergyGate を外しても `segment_details` の音量は測るので、外した 1 回の書き起こしから、どの閾値の結果も計算できる |
| EnergyGate と filter の閾値の計算 (`drops`) | `python -m benchmarks.longform drops --split dev [--verify-dir <既定で書き起こした出力先>] [--reference-label <label>]` は、EnergyGate を外した記録から、閾値を変えたときの出力を CLI と同じ判定 (EnergyGate は `音量 < 閾値`、filter は `should_reject()`) で計算して採点し、`drops.json` / `drops.md` を書く。区間ごとの認識は前の区間に左右されないので (pipeline は区間をまたぐ文脈を ASR に渡さない)、捨てる区間を変えても残る区間の文は変わらない。出すもの: 自己照合 (記録の設定で計算すると記録と同じか)、`--verify-dir` の既定の実測との区間ごとの照合 (判定と文。CER が合うだけでは違う誤りが打ち消し合っているかもしれない。実測側が既定の EnergyGate と filter で、ほかの設定・engine・VAD の設定・動画ごとの音声の SHA-256 が分析元と同じときだけ照らす。分析元の EnergyGate と filter の mode はそろわなくてよい。そろわなければ「比べられない」と理由を、同じ動画が無ければ「照合できなかった」と、どの動画も VAD の区間が違えば「照らせた区間が無い」と出す。照らした本数と、区間が違って照らさなかった本数も出す)、filter の閾値 (engine が使う値ごと) と EnergyGate の閾値を振った CER と内訳、既定で filter が捨てた区間の分類 (字幕と重なるか、ASR の文が字幕と合うか、字幕が無ければ `--reference-label` の ASR がその時間に文を出したか。照らさなければ「不明」で、ほかの ASR が文を出さないことも話し声が無いこととは区別する)、VAD のどの区間にも入らない字幕の文字数 (採点する字幕)、字幕の無い時間に出た文の量 (採点から外す字幕の時間も「字幕あり」とする)。字幕の時刻は人が確かめたものではないので、字幕との重なりで数える値は目安。判定が割れた区間 (字幕はあるが文が合わない、字幕は無いがほかの ASR が文を出す) と不明の区間は、聞いて確かめる候補として `<出力先>/drops-candidates/candidates.json` に書く (ASR の文を含むので commit しない。フォルダに `*` だけの `.gitignore` を置き、出力先がどこでも `git add` で入らない) |

### 結果 (2026-11-19、最終評価用 31 本・8 人・5.7 時間)

[`benchmark_results/longform/test/summary.md`](../../../benchmark_results/longform/test/summary.md) (動画ごと・話者ごとの件数は `summary.json`)。main `bc33fc0` (日本語の VAD の区間は最長 15 秒、[#508](https://github.com/Mega-Gorilla/livecap-cli/pull/508)) の CLI の既定値 (`--vad auto`、confidence filter `on`)。Ubuntu・RTX 4070 Ti。

| ASR | CER (主) | 置換 | 脱落 | 挿入 | 話者平均 | RTF | VAD の区間の長さ (中央 / 最長, 秒) | 上限なしの CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `whispers2t` large-v3 | **11.52** | 4.86 | 3.88 | 2.78 | 11.09 | 0.065 | 2.0 / 15 | 12.17 |
| `qwen3asr_large` (1.7B) | **12.60** | 6.65 | 2.55 | 3.40 | 11.91 | 0.101 | 2.1 / 15 | 12.50 |
| `qwen3asr` (0.6B) | 14.90 | 8.13 | 3.02 | 3.75 | 14.18 | 0.094 | 3.6 / 15 | 18.05 |
| `reazonspeech` | 20.40 | 5.51 | 12.82 | 2.07 | 20.78 | 0.072 (CPU) | 1.7 / 15 | 19.81 |
| `parakeet_ja` | 20.72 | 4.17 | 13.98 | 2.57 | 20.58 | 0.010 | 15.0 / 15 | 31.83 |
| `whispers2t` base (**測定した時点の CLI の既定のサイズ**) | 38.30 | 19.95 | 4.74 | 13.61 | 35.83 | 0.015 | 2.0 / 15 | 37.69 |

「上限なしの CER」は、日本語の VAD preset に区間の長さの上限が無かったとき ([#502](https://github.com/Mega-Gorilla/livecap-cli/pull/502) の時点、同じ採点) の値。

読むときの注意:

- **データの候補選びと一部の字幕の直しに、Whisper large-v3・Qwen3-ASR 1.7B・ReazonSpeech の出力を使っている** ([YODAS2 長尺評価データ](./yodas2-longform-dataset.md) の 5 章・6 章)。この 3 つに有利な方向の偏りがありうる
- **VAD の区間の長さの上限 (15 秒) は、区間が長く伸びていた ASR に効いた。** 上限が無いと、1 本 4 秒前後の短い読み上げ (JSUT) で調整した preset のままでは、長い音声で区間が数分に伸び (`parakeet_ja` で最長 540 秒、`qwen3asr` で 193 秒)、脱落が多かった。上限を入れて、`parakeet_ja` は 31.83 → 20.72 (脱落 26.48 → 13.98)、`qwen3asr` は 18.05 → 14.90 (脱落 6.83 → 3.02) になった。もともと区間の短かった ASR では、ほとんど変わらないか、0.6 ポイントほど悪くなった (`reazonspeech`・Whisper base)。上限を比べた結果は [#488](https://github.com/Mega-Gorilla/livecap-cli/issues/488#issuecomment-6986278337)、最終の値の比べは [#488 の訂正](https://github.com/Mega-Gorilla/livecap-cli/issues/488#issuecomment-7125460503)
- **EnergyGate と confidence filter で捨てた区間が、脱落の一部になっている。** 捨てた音声の長さは `summary.md` の「drop の内訳」(`reazonspeech` 4.3%、`parakeet_ja` 3.2%、`qwen3asr` 2.9%)。この割合は、評価の音声の長さの合計 (20,419.6 秒) に対する、捨てた VAD の区間の長さで、**失った発話の割合ではない** (捨てた区間には、無音や雑音だけの区間も入る)。区間の境界が 1 フレームずれるだけで、Whisper の filter が話し声の入った 15 秒の区間を捨てたり捨てなかったりする例もあった。どれだけ話し声を捨てているかは、#488 の段階 2 で調べる
- 測定した時点の CLI の `whispers2t` の既定のサイズは `base` で、large-v3 との差は 27 ポイント。今の CLI は、GPU (VRAM 6 GB 以上) では `large-v3` を選ぶ ([#512](https://github.com/Mega-Gorilla/livecap-cli/pull/512))。この表の base を再現するときは `--engine whispers2t:base` を付ける
- RTF は VAD と後段を含む処理時間 ÷ 音声の長さ。`reazonspeech` は sherpa-onnx の CPU 推論で、CPU の温度のために論理 CPU を 4 つに限って測った (`taskset`)。上限なしのときの RTF (0.049、CPU を限らず) とは比べられない。CPU の数を限っても、認識の結果は変わらない
- **この表は `bc33fc0` のコードで測った値で、今のコードで測り直してはいない。** 採点と集計のコードはそのあと変わっていないので、この集計は今のコードでもそのまま読める (新しく測った値と比べられる)。ただ、今の engine で同じ CER が出ることは確かめていない。そのあとの変更のうち、認識に関わるのは次のとおり
  - Qwen3-ASR の confidence の計算の仕方 ([#509](https://github.com/Mega-Gorilla/livecap-cli/pull/509)): 値は同じで、新旧の差は実機の確認で 2e-4 以下。閾値ぎりぎりの区間でだけ、filter の判断が変わりうる。生成の上限 (同じ #509) は 16 秒までの区間では変わらないので、区間が最長 15 秒のこの評価には効かない
  - WhisperS2T の既定の大きさ ([#512](https://github.com/Mega-Gorilla/livecap-cli/pull/512)): この表は `whispers2t:large-v3` / `whispers2t:base` と大きさを付けて測ったので、影響しない

### EnergyGate と confidence filter が捨てる音声 (2026-11-25、調整用 25 本・4 人・5.9 時間)

[`benchmark_results/longform/dev-stage2/`](../../../benchmark_results/longform/dev-stage2/) の `summary.md` (書き起こしの CER) と `drops.md` (閾値を変えた計算)。main `328487c` で、5 つの ASR と Silero の `qwen3asr` を、EnergyGate を外して (`--engine-min-rms off`) 書き起こし、閾値を変えた出力を `drops` で計算した ([#488 の報告](https://github.com/Mega-Gorilla/livecap-cli/issues/488#issuecomment-7159580918))。`drops` は [#515](https://github.com/Mega-Gorilla/livecap-cli/pull/515) の `10c133b` で動かした (main の `d8b389c` と `benchmarks/`・`livecap_cli/` が同じ)。計算した既定の結果は、CLI の既定で実際に書き起こした 4 本と、区間ごとの判定と文まで一致した (5 つの ASR で計 3,619 区間、違い 0)。

「振った中で最良」は、`drops.md` で振った閾値の中で CER が一番低いもの (同じ CER なら既定に近い方)。`whispers2t` の 0.5 は振った範囲 (0.5〜0.99) の一番下で、それより下は試していない。

| ASR (VAD) | 既定の CER | filter なし | 振った中で最良の CER | filter で捨てた長さ (既定) |
|---|---:|---:|---:|---:|
| `whispers2t` large-v3 (Silero) | 17.03 | 17.55 | 16.81 (`no_speech_prob` 0.5) | 46 秒 |
| `qwen3asr_large` (Silero) | 17.75 | 17.85 | 17.73 (`avg_logprob` -0.47) | 91 秒 |
| `qwen3asr` (TenVAD) | 19.76 | 20.29 | 19.72 (`avg_logprob` -0.47) | 1,333 秒 |
| `qwen3asr` (Silero、実験) | 20.27 | 19.97 | 19.90 (`avg_logprob` -0.62) | 287 秒 |
| `parakeet_ja` (TenVAD) | 25.24 | 25.44 | 25.04 (`token_confidence_mean` 0.0001) | 1,858 秒 |
| `reazonspeech` (TenVAD) | 28.31 | 30.39 | 28.23 (`avg_logprob` -0.5) | 1,780 秒 |

- **EnergyGate の閾値を変えても、表示の CER (小数第 2 位) は変わらない。** filter は既定のまま、EnergyGate なしと -60〜-35 dBFS を比べた。既定 (-45 dBFS) で EnergyGate が落とす区間のうち、EnergyGate を外すと filter で捨てられるのは、`parakeet_ja` で 40 区間のうち 35、`qwen3asr` で 22 のうち 20、`reazonspeech` で 143 のうち 55 (ほかの 3 通りは、既定で EnergyGate が落とす区間が無い)。残りは filter では捨てられない。空の出力になる数は、集計で分けていない。`qwen3asr` では置換が 10.31% → 10.32% に変わるので、少なくとも一部は出力を変える。-35 dBFS では、`qwen3asr_large` と `reazonspeech` の脱落が 0.01 ポイント増える。落ちる音声は聞いていないので、話し声が無いと確かめたわけではない
- **confidence filter の既定の閾値と、振った中で最良の閾値との差は 0.02〜0.37 ポイント。** `whispers2t` の最良 (0.5) は振った範囲の端なので、それより下にもっと良い値があるかもしれない。filter を外すと、6 通りのうち 5 通り (Silero の `qwen3asr` 以外) で CER が上がり (`reazonspeech` は +2.08)、字幕の無い時間に出る文も増える。`dev` は話者が 4 人だけなので、閾値は変えていない
- **TenVAD の 3 つ (`parakeet_ja`・`qwen3asr`・`reazonspeech`) では、filter が捨てる時間の 71〜76% は、字幕が重ならず、Whisper large-v3 も文を出さない時間。** 字幕と Whisper の文に照らして分けた結果で、音声は聞いていないので、話し声が無いとは言い切れない。Silero の Qwen3-ASR の 2 通り (`qwen3asr_large` と Silero の `qwen3asr`) では、この分類は捨てる時間の 0.66%・0.63%。`whispers2t` は自分が照らす相手なので、字幕の無い 11.4 秒は照らしておらず、この分類の割合は出ない。Silero の 3 通りとも、捨てる時間の 75〜90% は字幕と重なる (捨てる量は 46〜287 秒と少ない)
- 「字幕あり・ASR の文が字幕と合う」に分けた区間に重なる字幕は、どの ASR でも 787 文字以下で、採点する字幕 93,119 文字の 0.85% 以下 (参考値)。分子は採点から外す字幕も含めて時間で按分した数で、分母 (採点する字幕だけ) とは数え方が違う。捨てた話し声の量の上限ではない
- `parakeet_ja`・`reazonspeech` の大きな脱落 (14.58%・16.54%) は、filter を外しても大半が残る (14.01%・15.47%)。既定 (-45 dBFS) と EnergyGate なしで、表示の脱落率 (小数第 2 位) は同じ。残りは、VAD が区間に入れなかった話し声の分と、ASR が書き起こした区間の中の分で、この集計では分けられない
- Qwen3-ASR 0.6B が 1.7B より多く捨てていたのは、多くが VAD の設定全体 (TenVAD とその preset) のため。Silero にすると捨てる量は減るが、脱落が増えて CER は悪くなる (19.76 → 20.27)。既定 (`--vad auto` = TenVAD) のままでよい
- 字幕との重なりで数える値 (捨てた区間の分類、VAD の区間に入らない字幕) は、字幕の時刻が人の確かめたものではないので目安。判定が割れた区間も、聞いて確かめてはいない

## 長尺の評価 (英語: DiPCo / Earnings-22)

英語は、性質の違う 2 つのデータを**別々に**測る。データの決まりと限界は [英語の長尺評価データ](./english-longform-dataset.md) を参照。

| `--dataset` | 中身 | `dev` (調整用) | `test` (最終評価用) | まとまり |
|---|---|---|---|---|
| `dipco` | 4 人の食事会の会話。参加者 4 人の近くのマイクの音を足した 1 本 | 5 回・2.73 時間 | 5 回・2.60 時間 | 参加者の組 |
| `earnings22` | 5 か国の決算説明会 (Earnings-22 subset10) | 5 本・5.72 時間 | 5 本・5.41 時間 | 国 |

```bash
# 1. 音声と書き起こしを用意する (調整用だけなら --split dev)
python scripts/prepare_dipco_audio.py --download          # DipCo.tgz (13.4 GB) を落とす。落とし済みなら --tgz <DipCo.tgz>
python scripts/prepare_earnings22_audio.py                # mp3 10 本 (186 MB) と正解

# 2. 書き起こす (CLI の --language en と同じ。VAD の preset も英語のもの)
python -m benchmarks.longform transcribe --dataset dipco --split dev --engine whispers2t:large-v3 --device gpu
python -m benchmarks.longform transcribe --dataset earnings22 --split dev --engine whispers2t:large-v3 --device gpu

# 3. 採点して benchmark_results/longform/<dataset>/<split>/summary.{json,md} を書く
python -m benchmarks.longform score --dataset dipco --split dev
python -m benchmarks.longform score --dataset earnings22 --split dev

# 4. 実時間で流して、参照発話区間の終わりから確定字幕が出るまでを測る (DiPCo)
python -m benchmarks.longform replay --dataset dipco --split dev --engine whispers2t:large-v3 --device gpu \
    --audio-id S02 --audio-id S09
# 同じ音声を、GUI と同じく途中結果を受け取って流す (replay-interim/。上の replay/ と確定の区間を照らす)
python -m benchmarks.longform replay --dataset dipco --split dev --engine whispers2t:large-v3 --device gpu \
    --audio-id S02 --audio-id S09 --interim
```

| 項目 | 内容 |
|---|---|
| 主の値 | Whisper の英語の正規化をかけた **WER** (`plain-strict`、誤りの総数 ÷ 正解の総語数)。まとまり (組・国) ごとの WER の平均も並べる。口ぐせ・数字・読みの比べ方の違いは、英語では正規化が先にそろえるので並べない |
| 採点しない区間 | 書き起こしに無い話し声の印 (`[unintelligible]`、`<inaudible>` `<unk>` `<crosstalk>`) の場所。日本語の採点から外す区間と同じく、ASR の出力を時刻で切らずに正解の全体と突き合わせ、印 (1 語として扱う) に当たった ASR の 1 語を数えない。印に当たったかは文の上の並びで決まり、時刻では決まらない |
| 印に接する挿入 | 主の値は、印のところで ASR が余分に出した語を挿入として数える (印の話し声を書き起こすと多めに出る)。表には、印に接する挿入を数えない値 (「印の隣の挿入を数えない」、`plain`) も並べる (別の時刻に出た余分な語も数えないので少なめに出る)。2 つの差が、印の扱いで値が動きうる幅。詳しくは [英語の長尺評価データ](./english-longform-dataset.md) の 5 章 |
| 用意した音声 | `transcribe` は、始める前に音声が 16 kHz・モノラル・16 bit の WAV で、長さが一覧と合うか (DiPCo はサンプル数まで、Earnings-22 は 0.5 秒まで) を確かめ、合わなければ止まる。取り出しの script を実行し直すと作り直す |
| 出力先 | `benchmark_results/longform/<dataset>/<split>/` (YODAS2 日本語は今までどおり `benchmark_results/longform/<split>/`)。`run.json` と `summary.json` に `dataset` を残す |
| 書き起こしの設定 | データの言語を CLI の `--language` として渡す。言語は設定 (`settings_id`) に入るので、同じ出力先に日本語と英語の書き起こしは混ざらない |
| `drops` | YODAS2 日本語だけ (字幕の時刻と区間の印を使う)。英語のデータを指定すると止まる |
| 実時間で流す (`replay`) | `replay --audio-id <id> [--audio-id ...]` は、CLI の `transcribe --realtime --mic` と同じ部品 (`StreamTranscriber`、preset の VAD、EnergyGate、confidence filter、短い結果の結合) に、マイクの代わりに音声を時計に合わせて 100 ms ずつ渡す。処理が遅れたら、マイクの待ち行列と同じく溜まった分をすぐ渡す。音声のあとに 10 秒の無音を流す (VAD が最後の区間を閉じ、短い結果の保留が明けるため)。`--max-speech-ms` / `--min-silence-ms` は `transcribe` と同じで、結果は同じ label の `replay/` に書く。**既定では途中結果を作らない**: CLI の realtime は途中結果を受け取らない (`on_interim` を登録しない) ので、[#360](https://github.com/Mega-Gorilla/livecap-cli/issues/360) から途中結果の ASR は動かず、ASR は確定の区間の分だけになる。**`--interim` を付けると、GUI と同じく途中結果を受け取って流し** (`on_interim` を登録する)、結果を同じ label の `replay-interim/` に書く ([#528](https://github.com/Mega-Gorilla/livecap-cli/issues/528))。ASR の回数と時間を確定 (`engine_calls`) と途中結果 (`interim_engine_calls`) に分けて残し、受け取った途中結果は、受け取った時刻と区間の時刻だけを残す (`interims`。文は残さない)。確定か途中結果かは、engine に渡された音声が VAD の返したどの区間の配列かで決め、照らせない音声が渡されたら記録を書かずに止める。`summary.md` の「途中結果」の節に、確定と途中結果の ASR の回数・合計秒・1 回の時間 (P50・P95・最長)、ASR の時間のうち途中結果の割合、受け取った途中結果の数、途中結果の遅れ (途中結果の区間の終わりから受け取るまで。前の処理を待つ時間と ASR の時間が入る) を出す。途中結果は確定の区切りに影響しないはずなので、同じ設定・同じ音声・同じコード・同じ環境で途中結果なしで流した記録 (`replay/`) があれば、確定した区間 (ASR と filter が終わった区間と、受け取った字幕) の時刻が一致するかを出す (受け取った時刻は処理の速さで変わるので照らさない)。#360 より前のコード ([#525](https://github.com/Mega-Gorilla/livecap-cli/pull/525)) で流した記録は途中結果の ASR を含むので、測ったコードの違う記録とは比べない。**主の値は「参照発話区間の終わり → 確定字幕の出力」** (DiPCo だけ): 正解の発話ごとに、最後の語 (正規化して最大 3 語) の並びを、区間が発話の終わりの 2 秒前から 1 秒後にかかる確定字幕から探し、並びがちょうど 1 回だけ見つかれば、その字幕を受け取った時刻から発話の終わりを引く。時刻が重なるだけでは数えない (重なった発話では、ほかの人の言葉だけの字幕も区間が終わりにかかる)。字幕は受け取った時刻と文をメモリに置くだけにし、正規化と照合は流し終えてから行う (評価の処理の時間を字幕の遅れに足さない)。字幕の文は残さない。照合できた発話だけの P50・P95・最長と、対象・照合できた・見つからない数、**対象のうち 1・2・3・5 秒以内に出た割合**を、重ならない発話と重なる発話 (終わりの前後 1 秒にほかの発話がかかる) に分けて出す (字幕を出せない発話の多い設定ほど、照合できたものだけの P95 は速く見えるため)。対象から外す発話 (最後が `[unintelligible]`、最後の語が 2 語未満、最後の語の並びが同じ発話の中に 2 回以上あるか、前後 10 秒のほかの発話にある) は数だけ出す。同じ発話の中の並びも外すのは、発話の前半だけの字幕を終わりの字幕と取り違えないため (区間を細かく切って後ろを落とす設定が速く見えないように)。照合できたとしないもの: 発話の終わりより前に受け取った字幕でだけ見つかった発話 (「終わりより前」。VAD は無音を待ってから区間を閉じるので、終わりの語を含む確定字幕は終わりより後に出る)、音声が尽きてから強制的に出た字幕 (`finalize`) でだけ見つかった発話、並びが窓の中に 2 回以上見つかった発話 (同じ字幕の中でも、別の字幕にまたがっても)。発話の終わりは DiPCo の人が付けた区切り (近くのマイクの時刻) で、すべてが話し声の止まった時刻ではない。マイクの取り込みと画面に出すまでの遅れは入らない。主の値には、発話の終わりから VAD が区間を閉じるまでの無音の待ち (`min_silence_ms`) が入る。診断の値 (VAD の区間の終わり = VAD が区間を閉じた時刻から ASR の結果・字幕を受け取るまで) と、ファイルからの推定には入らないので、無音の待ちを変える設定は主の値で比べる。Earnings-22 (正解に発話ごとの時刻が無い) は照合せず、診断の値だけを出す。ファイルで書き起こした記録 (`<出力先>/<label>/<audio_id>.json`) からの推定は、その記録が同じ設定 (`settings_id`)・同じ音声 (SHA-256)・同じ環境 (`timing_env`) で成功していて、`process_sec` があるときだけ並べる。照らせなければ (それらの記録が無い古い記録を含む) 出さず、理由を出す。`<出力先>/<label>/replay/<audio_id>.json` と `summary.{json,md}` に、時刻と照合の結果、測ったコード (commit と、commit していない変更があるか)、音声の SHA-256、engine、結果に効く設定 (ファイルの書き起こしと同じ形と `settings_id`。使った VAD の設定を含む)、`timing_env`、途中結果の有無 (`interim`) を残す。音声ごとに環境・コード・設定・途中結果の有無のどれかが違えば、全体の値は出さず、音声ごとの行だけを出す。**設定を比べるときは、対照と候補を同じ環境・同じコードで流す** |

## トラブルシューティング

### よくあるエラー

#### データセットが見つからない

```
DatasetError: Prepared directory not found: tests/assets/prepared/ja
```

**解決策**: データセットを準備してください
```bash
uv run python scripts/download_benchmark_assets.py
uv run python scripts/prepare_benchmark_data.py --mode standard
```

#### CUDAが利用できない

```
RuntimeError: CUDA not available
```

**解決策**: CPUモードで実行するか、CUDA環境を確認
```bash
# CPUで実行
uv run python -m benchmarks.asr --device cpu

# CUDA確認
python -c "import torch; print(torch.cuda.is_available())"
```

#### メモリ不足（OOM）

```
torch.cuda.OutOfMemoryError: CUDA out of memory
```

**解決策**:
- より小さいエンジンを使用
- バッチサイズを減らす（エンジン依存）
- `--device cpu` で実行

#### エンジンのロードエラー

```
ImportError: No module named 'torch'
```

**解決策**: 必要な依存関係をインストール
```bash
uv sync --extra engines-torch --extra engines-nemo
```

### 環境変数

| 変数 | 説明 | デフォルト |
|------|------|-----------|
| `LIVECAP_JSUT_DIR` | JSUTコーパスのパス | `tests/assets/source/jsut/jsut_ver1.1` |
| `LIVECAP_LIBRISPEECH_DIR` | LibriSpeechのパス | `tests/assets/source/librispeech/test-clean` |
| `LIVECAP_CORE_MODELS_DIR` | モデルキャッシュ | OS依存 |

## 関連ドキュメント

### VAD リファレンス

- [VAD バックエンドリファレンス](../../reference/vad/backends.md) - 各バックエンドの詳細仕様
- [VADConfig リファレンス](../../reference/vad/config.md) - 共通パラメータの詳細
- [VAD バックエンド比較](../../reference/vad/comparison.md) - ベンチマーク結果

### ガイド

- [VAD Benchmark Guide](./vad-benchmark.md) - VADベンチマークガイド
- [VAD Optimization Guide](./vad-optimization.md) - VADパラメータ最適化ガイド
