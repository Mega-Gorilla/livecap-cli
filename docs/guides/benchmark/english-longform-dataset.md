# 英語の長尺評価データ: DiPCo と Earnings-22

> **状態: 英語のデータを追加済み (2026-12-03)。** DiPCo (会話、10 回・5.3 時間) と Earnings-22 subset10 (決算説明会、10 本・11.1 時間)。
> 選んだ経緯と議論は [#488](https://github.com/Mega-Gorilla/livecap-cli/issues/488) にあります。日本語は [YODAS2 長尺評価データ](./yodas2-longform-dataset.md) です。
> 使い方は [7 章](#7-データの場所と使い方)です。

## 1. まとめ

- 配信に近い長い英語の音声で、LiveCap の字幕の精度を測るためのデータです。性質の違う 2 つを使います。
  - **DiPCo**: 4 人の食事会の会話。話者が入れ替わり、声が重なる。
  - **Earnings-22 subset10**: 5 か国の企業の決算説明会。1 本 1 時間前後の長い説明と質疑応答で、なまりがある。
- **2 つは別々に採点します。** 測るものが違ううえ、合わせると、語数の多い Earnings-22 の値に引っ張られるためです。
- どちらも、**このリポジトリには一覧と、元のファイルの SHA-256 だけを置きます。** 音声と書き起こしは、script で元の配布元から取ります。
- 決まり (音声の作り方、正解の作り方、split、採点) は、**評価の結果を見る前に決めて固定しました。** 調整 (VAD の設定など) は `dev` で行い、`test` は最終評価にだけ使います。
- 主の値は、Whisper の英語の正規化をかけた WER です。書き起こしに無い話し声の印 (聞き取れない部分など) は採点しません (5 章)。
- 日本語の評価 (YODAS2) の採点と集計は、このデータを足す前と同じです。

| データ | split | 本数 | 時間 | まとまり | 正解の語数 (正規化のあと) | 採点しない区間 |
|---|---|---:|---:|---|---:|---:|
| DiPCo | `dev` (調整用) | 5 回 | 2.73 | 4 組 | 31,526 | 802 |
| DiPCo | `test` (最終評価用) | 5 回 | 2.60 | 4 組 | 30,092 | 584 |
| Earnings-22 | `dev` (調整用) | 5 本 | 5.72 | 5 か国 | 54,341 | 114 |
| Earnings-22 | `test` (最終評価用) | 5 本 | 5.41 | 5 か国 | 48,872 | 45 |

正解の語数は、Whisper の英語の正規化のあとの数です (正規化の版で少し変わりえます)。

## 2. なぜこの 2 つか

- 日本語には YODAS2 を使いましたが、英語には使いません (YODAS2 の文書の 3 章)。
- 長い英語の評価データの候補には、AMI と AppTek も挙げましたが、使いません。
- LiveCap が字幕にするのは、配信のように何十分も続く音声です。そこで次の 2 つを選びました。
  - **話者が入れ替わる会話**の代表として DiPCo。
  - **1 人が長く話す説明**の代表として Earnings-22。
- どちらも、人が書いた逐語の書き起こしがあります。また、公開の場所から誰でも同じ版を取れます。

## 3. DiPCo (Dinner Party Corpus)

### 3.1 元のデータ

- Amazon が公開した、4 人の食事会の会話の録音です。全部で 10 回 (session) あり、参加者は 32 人です。
- 1 回ごとに、参加者 4 人それぞれの近くのマイク (close-talk、ヘッドセット) と、部屋に置いた離れたマイク (far-field) の音があります。
- 書き起こしは、発話ごとの文と、近くのマイクでの開始・終了の時刻です。
- 配布物は 1 つのファイル `DipCo.tgz` (13.4 GB、Zenodo 8122551) です。

### 3.2 決めたこと

| 項目 | 決まり |
|---|---|
| 音声 | 1 回ごとに、**参加者 4 人の近くのマイクの音を足して 1 本にする** (16 bit の整数のまま足し、範囲を超えたサンプルだけを切る。ffmpeg の `amix=normalize=0` と同じ値)。音量は変えない。離れたマイクは使わない |
| 正解 | その回の全部の発話 (4 人とも)。近くのマイクでの開始時刻の順に並べる (同じなら終了時刻、話者 ID の順)。重なった発話も切らずに、1 つずつ並べる |
| 印 | `[unintelligible]` (聞き取れない話し声) は採点しない区間にする。`[noise]` `[laugh]` (話し声でない) は消す。ほかの印があれば、読み込みで止まる |
| split | `dev` = 公式の dev (S02 S04 S05 S09 S10)、`test` = 公式の eval (S01 S03 S06 S07 S08) |
| まとまり | 参加者の組 (`P05-P08` のように書く)。S06 と S07、S09 と S10 は同じ組なので、どちらの split も 4 組 |

足すと 16 bit の範囲を超えて切ったサンプルは、10 回で 0〜657 個でした。1 回の長さは 1,500 万〜4,600 万サンプルです。

離れたマイクを使わないのは、測りたいものが違うためです。配信では、話す人の近くのマイクの音を混ぜて流すのが普通です。部屋の響きと距離で音が崩れる問題は、別の評価の対象です。

### 3.3 このデータで測れないこと

- 1 本の音声から 1 つの文を出す ASR は、重なった発話を正解と違う順に出すことがあります。この並べ替えも誤りに数えます。話者ごとに分けて測る WER (cpWER など) は出しません (LiveCap の字幕は、話者を分けずに 1 列で出すため)。
- 4 人のマイクを足すので、ある人の声は、ほかの人のマイクにも小さく入ります。足した音では、少しずれて重なります。

## 4. Earnings-22 subset10

### 4.1 元のデータ

- Rev が公開した、英語の決算説明会の録音と書き起こしです (全部で 125 本、119 時間)。subset10 は、手早く評価するために Rev が選んだ 10 本 (5 か国から 2 本ずつ) です。
- 音声は mp3 です (Git LFS)。書き起こしは token ごとの表 (`.nlp`) で、聞き取れない部分などには `<inaudible>` のような印が付いています。
- 取る元は GitHub の `revdotcom/speech-datasets` で、commit `c05ab6fd8b4b627d123c922a22a39e993dd37635` に固定します。

### 4.2 決めたこと

| 項目 | 決まり |
|---|---|
| 音声 | mp3 (16〜44.1 kHz、モノラルとステレオが混ざる) を 16 kHz・モノラル・16 bit にする (ステレオは 2 つのチャンネルを平均)。音量は変えない。mp3 の復号は soundfile (libsndfile) に任せる |
| 正解 | 元の Earnings-22 の書き起こし (`earnings22/transcripts/nlp_references/<id>.nlp`。subset10 の逐語の書き起こしは、このファイルへの link)。token を順に空白でつなぐ。読みやすく整えた版 (non-verbatim) は使わない |
| 印 | `<inaudible>` `<unk>` `<crosstalk>` (書かれていない話し声) は採点しない区間にする。`<laugh>` `<silence>` と、前の語 (`mm-hmm` など) に付けた注記 `<affirmative>` は消す。ほかの印があれば、読み込みで止まる |
| split | 国ごとに、ID の小さい方を `dev`、大きい方を `test` にする。前に試した 1 本 (4474506、米国) は `dev` に入る |
| まとまり | 国 (オーストラリア・インド・南アフリカ・英国・米国)。どちらの split も 1 か国 1 本 |

### 4.3 このデータで測れないこと

- 1 か国 1 本なので、国ごとの値は、その 1 本の話し手と録音の値です。国 (なまり) の差としては読めません。
- 決算説明会は、原稿を読む部分が多い話し方です。配信の雑談とは違います。

## 5. 採点

| 項目 | 内容 |
|---|---|
| 主の値 | **WER** (語の誤り率)。誤りの総数 ÷ 正解の総語数。まとまり (DiPCo は組、Earnings-22 は国) ごとの WER の平均も並べる |
| 正規化 | Whisper の英語の正規化 (`EnglishTextNormalizer`) を、正解と ASR の出力の両方にかける。大文字と小文字、句読点、数の書き方 (`twenty-five percent` と `25%`)、英米のつづり、口ぐせ (`uh` `um` など) をそろえる |
| 採点しない区間 | 印の場所に、正規化で消えない 1 語 (`unscoredspeech`) を置く。ASR の出力を時刻で切らずに正解の全体と突き合わせ、この語に当たった置換と、この語に接する挿入を数えない (日本語の採点から外す区間と同じ `count_errors_in_parts()`)。ASR の区間の切り方 (VAD の区間の長さ) に結果が依らない |
| 正解の区切り | 正規化は区切りごとにかかる。ASR の出力は全体をつないで正規化するので、正解も採点しない区間でだけ区切る (消す印や発話の境目では区切らない)。区切ると、境目をまたぐ正規化 (`five` `percent` → `5%`) が正解の側だけ効かず、正しい書き起こしでも誤りが出る |
| 日本語の値との違い | 口ぐせ・数字・読みの比べ方の違い (日本語の `fillers` `digits` `kana`) は、英語では正規化が先にそろえるので並べない |

正解そのものを書き起こしとして採点すると、誤りは 0 になります (4 つの split すべてで確かめました)。採点しない区間にほかの語を入れても 0 です。

採点しない区間に ASR が何も出さないと、その前後の語が正規化でつながることがあります (`five` と `hundred` で `500`)。正解の側は区間で切れているので、誤りになります。正解から採点しない区間の語を除いた文を書き起こしとすると、誤りは DiPCo で 2〜6 語、Earnings-22 で 0〜1 語でした (正解の 3 万〜5 万語に対して)。採点しない区間に接する挿入を数えないことと合わせて、この分は近似です。

## 6. 限界

| 限界 | 内容 |
|---|---|
| **本数が少ない** | どちらも 1 split に 5 本。まとまりごとの平均は 4〜5 個の値の平均 |
| **重なった発話の順序** | DiPCo では、重なった発話を ASR が違う順に出すと誤りに数える (3.3) |
| **Earnings-22 の国の値は 1 本の値** | 国の差としては読めない (4.3) |
| **採点しない区間の扱いは近似** | 5 章 |
| **mp3 の復号** | 復号は libsndfile (mpg123) の版で、わずかに変わりうる。4474506 では、復号のときに mpg123 が壊れたフレームを 1 つ報告する (復号は続く) |
| **書き起こしの誤り** | 元の書き起こしは人が書いたものだが、確かめ直してはいない |
| **ほかの研究と数字を比べられない** | 音声の作り方 (DiPCo は近くのマイクを足した音)、正解の並べ方、採点の正規化が、元の論文の評価と違う |

## 7. データの場所と使い方

| 場所 | 中身 |
|---|---|
| [`benchmarks/data/dipco/manifest.tsv`](../../../benchmarks/data/dipco/manifest.tsv) | DiPCo の一覧。回、`split`、公式の split、参加者、長さ (足した音声の長さ) |
| [`benchmarks/data/dipco/sources.tsv`](../../../benchmarks/data/dipco/sources.tsv) | `DipCo.tgz` の中の、取り出すファイル (近くのマイクの WAV と書き起こし) の SHA-256 と大きさ |
| [`benchmarks/data/earnings22/manifest.tsv`](../../../benchmarks/data/earnings22/manifest.tsv) | Earnings-22 の一覧。ID、`split`、国、長さ (16 kHz にした音声の長さ)、mp3 の SHA-256 と大きさ、正解の SHA-256 |

音声と書き起こしは、次の script で用意します。出力先は `tests/assets/prepared/dipco/` と `tests/assets/prepared/earnings22/` で、Git には入りません。取ったファイルは一覧の SHA-256 と照らし、違えば止まります。

```bash
# DiPCo: DipCo.tgz (13.4 GB) を Zenodo から落とすか、落とし済みのものを渡す
python scripts/prepare_dipco_audio.py --download            # 全部 (10 回)
python scripts/prepare_dipco_audio.py --tgz <DipCo.tgz> --split dev

# Earnings-22: mp3 (10 本で 186 MB) と正解を、固定した commit から取る
python scripts/prepare_earnings22_audio.py                  # 全部 (10 本)
python scripts/prepare_earnings22_audio.py --split dev
```

書き起こしと採点は、日本語と同じ `python -m benchmarks.longform` に `--dataset` を付けます。結果は `benchmark_results/longform/<dataset>/<split>/` に書きます。手順は [ASR ベンチマークガイドの「長尺の評価 (英語)」](./asr-benchmark.md#長尺の評価-英語-dipco--earnings-22) にあります。

```bash
python -m benchmarks.longform transcribe --dataset dipco --split dev --engine whispers2t:large-v3
python -m benchmarks.longform score --dataset dipco --split dev
```

読み込みは [`benchmarks/common/dipco.py`](../../../benchmarks/common/dipco.py) の `load_sessions()` と、[`benchmarks/common/earnings22.py`](../../../benchmarks/common/earnings22.py) の `load_calls()` です。どちらも `reference_parts()` で、採点する文と採点しない区間の並びを返します。

## 8. 出典とライセンス

### DiPCo

- Maarten Van Segbroeck ほか, "DiPCo — Dinner Party Corpus", Interspeech 2020 (arXiv 1909.13447)。
- 配布: Zenodo record 8122551 (`DipCo.tgz`)。ライセンス: [Community Data License Agreement – Permissive 1.0 (CDLA-Permissive-1.0)](https://cdla.dev/permissive-1-0/)。
- このリポジトリに置くのは、一覧 (回・参加者の ID・長さ) と、元のファイルの名前・SHA-256・大きさだけです。音声と書き起こしは置きません。出典の表示は [`benchmarks/data/dipco/README.md`](../../../benchmarks/data/dipco/README.md) にあります。

### Earnings-22

- Miguel Del Rio ほか, "Earnings-22: A Practical Benchmark for Accents in the Wild" (arXiv 2203.15591)。
- 配布: GitHub の `revdotcom/speech-datasets` (`earnings22/`)。書き起こしと関連する文のファイルは [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) です。
- **音声 (mp3) の利用条件は、元のリポジトリに書かれていません。** このプロジェクトは音声を配りません。各自が元のリポジトリから取り、評価の結果は集計の数字だけを載せます。
- 正解の書き起こしは CC BY-SA 4.0 なので、このリポジトリには入れません (取り出しの script が取ります)。一覧の国は、Earnings-22 の `metadata.csv` によります。出典の表示は [`benchmarks/data/earnings22/README.md`](../../../benchmarks/data/earnings22/README.md) にあります。

どちらも、元のデータの作者が、このプロジェクトを推奨・支持しているわけではありません。
