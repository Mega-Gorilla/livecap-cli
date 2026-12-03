# DiPCo から作った英語の長尺評価データ: 一覧と出典

このディレクトリにあるのは、評価に使う回の一覧と、元のファイルの SHA-256 だけです。**音声と書き起こしはありません。**
`scripts/prepare_dipco_audio.py` が `DipCo.tgz` から取り出し、`tests/assets/prepared/dipco/` に置きます (Git には入りません)。
データの決まりと限界は [`docs/guides/benchmark/english-longform-dataset.md`](../../../docs/guides/benchmark/english-longform-dataset.md) にあります。

| ファイル | 中身 |
|---|---|
| `manifest.tsv` | 回 (`session`)、この評価の `split` (`dev` 調整用 / `test` 最終評価用)、公式の split (`dipco_split`)、参加者 4 人の ID、長さ (秒。近くのマイクを足した音声の長さ) |
| `sources.tsv` | `DipCo.tgz` の中の、取り出すファイル (近くのマイクの WAV 40 本と書き起こしの JSON 10 本) の名前・SHA-256・大きさ |

## 出典

| 項目 | 内容 |
|---|---|
| 元のデータ | DiPCo (Dinner Party Corpus)。Zenodo record [8122551](https://zenodo.org/records/8122551) の `DipCo.tgz` |
| 論文 | Maarten Van Segbroeck ほか, "DiPCo — Dinner Party Corpus", Interspeech 2020 (arXiv 1909.13447) |
| ライセンス | [Community Data License Agreement – Permissive, Version 1.0 (CDLA-Permissive-1.0)](https://cdla.dev/permissive-1-0/) |

このディレクトリの一覧も、CDLA-Permissive-1.0 で提供します (このリポジトリのコードのライセンスとは別です)。
参加者の ID (`P01` など) は DiPCo が付けたもので、実在の人物を示す情報はありません。
元のデータの作者が、このプロジェクトを推奨・支持しているわけではありません。

## 手を加えた内容

- 書き起こしの文は変えません。採点のときに、印 (`[unintelligible]` は採点しない区間、`[noise]` `[laugh]` は消す) を扱います。
- 音声は、1 回ごとに参加者 4 人の近くのマイクの音を足して 1 本にします。16 bit の範囲を超えたサンプルだけを切ります。
