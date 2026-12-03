# Earnings-22 subset10 から作った英語の長尺評価データ: 一覧と出典

このディレクトリにあるのは、評価に使う 10 本の一覧だけです。**音声と正解の書き起こしはありません。**
`scripts/prepare_earnings22_audio.py` が、元のリポジトリの固定した commit から取り、`tests/assets/prepared/earnings22/` に置きます
(Git には入りません)。データの決まりと限界は
[`docs/guides/benchmark/english-longform-dataset.md`](../../../docs/guides/benchmark/english-longform-dataset.md) にあります。

| 列 | 中身 |
|---|---|
| `file_id` | Earnings-22 の File ID |
| `split` | `dev` (調整用) / `test` (最終評価用)。国ごとに ID の小さい方が `dev` |
| `country` | 国 (Earnings-22 の `metadata.csv` の `Country by Ticker`) |
| `duration_sec` | 16 kHz にした音声の長さ (秒) |
| `media_sha256`, `media_bytes` | 元の mp3 (Git LFS) の SHA-256 と大きさ |
| `reference_sha256` | 元の正解 (`earnings22/transcripts/nlp_references/<id>.nlp`) の SHA-256 |

## 出典

| 項目 | 内容 |
|---|---|
| 元のデータ | Earnings-22 ([`revdotcom/speech-datasets`](https://github.com/revdotcom/speech-datasets) の `earnings22/`)。commit `c05ab6fd8b4b627d123c922a22a39e993dd37635` |
| 論文 | Miguel Del Rio ほか, "Earnings-22: A Practical Benchmark for Accents in the Wild" (arXiv 2203.15591) |
| ライセンス | 書き起こしと関連する文のファイルは [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。音声 (mp3) の利用条件は、元のリポジトリに書かれていない |

- 国の列は Earnings-22 の文のファイルによるので、この一覧も CC BY-SA 4.0 で提供します (このリポジトリのコードのライセンスとは別です)。
- 正解の書き起こし (CC BY-SA 4.0) と音声は、このリポジトリに入れません。評価の結果は、集計の数字だけを載せます。
- 元のデータの作者が、このプロジェクトを推奨・支持しているわけではありません。

## 手を加えた内容

- 正解の文は変えません。採点のときに、token を順に空白でつなぎ、印 (`<inaudible>` `<unk>` `<crosstalk>` は採点しない区間、`<laugh>` `<silence>` `<affirmative>` は消す) を扱います。
- 音声は 16 kHz・モノラル・16 bit にします (音量は変えません)。
