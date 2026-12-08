"""較正の script の ``--help`` が、どの端末でも表示できることを確かめる。

2 つの壊れ方があった:

- argparse は help を ``%`` 書式で展開する。``%LOCALAPPDATA%`` をそのまま書くと
  ``ValueError`` で落ちる (``sweep``)。
- 日本語 Windows で出力をリダイレクトすると、stdout は cp932 になる。help に cp932 に無い
  文字があると ``UnicodeEncodeError`` で落ちる (``gen_mixed_noisy_speech``)。
"""
from __future__ import annotations

import importlib

import pytest

CLI_MODULES = (
    "build_corpus",
    "decoder_ab",
    "energygate_ablation",
    "gen_esc50_non_speech",
    "gen_mixed_noisy_speech",
    "gen_musan_noise",
    "parse_observe",
    "recompute_alignment",
    "sweep",
)


@pytest.mark.parametrize("name", CLI_MODULES)
def test_help_renders_and_fits_cp932(name, capsys):
    module = importlib.import_module(f"benchmarks.confidence_calibration.{name}")

    with pytest.raises(SystemExit) as exc:
        module.main(["--help"])

    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--help" in out
    out.encode("cp932")  # 表せない文字があれば UnicodeEncodeError
