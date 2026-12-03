# 長尺の評価: YODAS2 日本語 `dev` (2 本、2 人、0.1 時間)

主の値は `fillers-notation_excluded` (片方にしか無い口ぐせを数えない、表記だけ違う区間を除く) の CER (%)。全体は誤りの総数 ÷ 正解の総文字数、話者平均は話者ごとの CER の平均。

| ASR | CER | 置換 | 脱落 | 挿入 | 話者平均 | そのまま | 数字をそろえる | 読みで比べる | RTF | 読み込み (秒) | GPU (torch, MB) | 区間の長さ (中央 / 最長, 秒) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fake-asr` | **21.62** | 21.62 | 0.00 | 0.00 | 20.54 | 35.56 | 33.33 | 20.00 | 0.067 | 1.5 | 100 | 2.0 / 3 (VAD) |

「そのまま」「数字をそろえる」「読みで比べる」は、表記だけ違う区間も含めた値。GPU は torch が確保した量の最大で、CTranslate2 (whispers2t) や ONNX Runtime の分は数えない。区間の長さは、全部の動画に VAD の区間ごとの記録 (`vad_segments`) があれば落ちた区間も含めた VAD の区間 (VAD)、1 本でも無ければ ASR の出力の残った区間 (出力) の長さ。

## 話者ごとの CER (`fillers-notation_excluded`、%)

| ASR | 1 | 2 |
|---|---:|---:|
| `fake-asr` | 12.50 | 28.57 |

## drop の内訳 (EnergyGate / confidence filter で落ちた区間の数と、その長さの合計)

| ASR | 区間の数 | 長さの合計 (秒) |
|---|---|---|
| `fake-asr` | confidence_filter:reject=2 | confidence_filter:reject=1.0 |
