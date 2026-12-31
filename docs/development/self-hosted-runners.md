# 公開 CI と GPU 検証の分離

公開リポジトリには self-hosted runner を登録しません。PR、週次、手動のいずれも
[GitHub ホストの CPU テスト](../testing/README.md)だけを実行します。
GPU が必要な変更は、コードと依存を確認して承認したコミットを、公開 PR から
直接起動できない専用の検証環境で別途テストしてください。PR のブランチ名ではなく
確認した完全なコミット SHA を使い、変更があれば再確認します。

## 実行環境

- CUDA 対応のドライバ、Python 3.12、uv、FFmpeg / FFprobe、テスト用のモデル領域を用意します。
  `LIVECAP_FFMPEG_BIN` は両バイナリを含むディレクトリです。必要に応じて
  `LIVECAP_CORE_MODELS_DIR` と `LIVECAP_CORE_CACHE_DIR` も設定します。
- **使い捨ての作業ディレクトリ専用です。** 以下のセットアップは既存の `.venv` を削除し、
  `.python-version` を変更します。普段の開発環境や公開 PR とキャッシュを共有しないでください。
- `PYTHON_EXE` を Python 3.12 の絶対パスに設定し、リポジトリ直下で実行します。
  `uv.lock` から同期したあと同じバージョンの CUDA ビルドに差し替え、CUDA が使えなければ失敗します。

```text
python .github/actions/setup-livecap-cuda-venv/setup_cuda_venv.py "translation dev engines-torch engines-nemo engines-voxtral engines-qwen3asr benchmark optimization" https://download.pytorch.org/whl/cu128
```

成功後にその `.venv` を有効化し、以降はその環境の `python` を使います。
`uv run` で再同期すると CPU ビルドへ戻る場合があります。
`PYTHONUTF8=1`、`LIVECAP_ENABLE_GPU_SMOKE=1` と `LIVECAP_REQUIRE_ENGINE_SMOKE=1` を設定します。
Windows の非 ASCII 回帰ではさらに `LIVECAP_NONASCII_REAL_MODELS=1` を設定し、モデルの保存先には ASCII パスを使います。

## 必須テストの実行

準備用の `warm_engine_caches.py` は読み込み失敗を報告して続行するため、成功判定には使えません。
各 `run_required_tests.py` コマンドの終了コードを個別に確認してください。
指定ケースの skip・未収集・改名は失敗です。
WhisperS2T の GPU スモークと Windows の非 ASCII TEMP 検証では、CUDA の選択を確認し、CPU への再試行を禁止しています。ロード時・推論時の cuDNN エラーは失敗として扱います。

### Linux

Voxtral を除くエンジンと confidence を検証します。Windows 固有テストの代替にはなりません。

```text
python .github/scripts/warm_engine_caches.py reazonspeech reazonspeech-int8 whispers2t parakeet parakeet_ja canary qwen3asr
python .github/scripts/run_required_tests.py smoke-linux-gpu
python .github/scripts/run_required_tests.py reazonspeech-cache-identity
```

### Windows

Voxtral の既定言語は `smoke-windows-gpu`、言語トークンは `voxtral-language` で確認します。
`nonascii` は公開 CI の判定が要求した場合、または対象変更を実測したい場合に実行します。
公開 CI は [Windows CPU で 14 件](../testing/README.md#実モデルの-cpu-検証)を検証します。全体検証 `nonascii` の必須 16 件には、この 14 件に加えて CUDA Jiterator と Voxtral の実推論（発話 WAV）が含まれます。
Voxtral の重みロードは専用の Windows ジョブで検証します。約 9.4 GB の重みはモデル・一時領域・検証先を同一ボリュームに置き、ハードリンクで再利用して BF16 でロードします。一方、本番の CPU 推論は FP32 に展開するため、[公開 Windows ホスト](https://docs.github.com/en/actions/reference/runners/github-hosted-runners#standard-github-hosted-runners-for-public-repositories)の 16 GB RAM を超えます。公開 CI での言語判定や重みロードの成功は、転写の成功を保証しません。

```text
python .github/scripts/warm_engine_caches.py all
python .github/scripts/run_required_tests.py smoke-windows-gpu
python .github/scripts/run_required_tests.py reazonspeech-cache-identity
python .github/scripts/run_required_tests.py windows-runtime
python .github/scripts/run_required_tests.py voxtral-language
python .github/scripts/run_required_tests.py nemo-temp
python .github/scripts/run_required_tests.py nonascii
```

検証結果には対象 SHA、OS、GPU、実行したスイートと合否、未実施の項目と理由を記録します。
**未実施は `NOT RUN` であり、公開 CI の成功で代用しません。**

## ベンチマークと VAD 最適化

公開 Actions の手動実行、成果物のアップロード、プリセットの自動 PR 作成は廃止しました。
必要な評価データを用意し、同じ専用環境で実行します。以下はデータの準備と引数の確認例です。

```text
python scripts/download_benchmark_assets.py
python scripts/prepare_benchmark_data.py --mode standard
python -m benchmarks.asr --help
python -m benchmarks.vad --help
python -m benchmarks.optimization --help
```

出力を確認し、採用するプリセットだけを通常の PR で提案してください。
