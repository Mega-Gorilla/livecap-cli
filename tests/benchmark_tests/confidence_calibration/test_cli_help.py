"""較正の script の ``--help`` が、どの端末でも表示できることを確かめる。

2 つの壊れ方があった:

- argparse は help を ``%`` 書式で展開する。``%LOCALAPPDATA%`` をそのまま書くと
  ``ValueError`` で落ちる (``sweep``)。
- 日本語 Windows で出力をリダイレクトすると、stdout は cp932 になる。help に cp932 に無い
  文字があると ``UnicodeEncodeError`` で落ちる (``gen_mixed_noisy_speech``)。
"""
from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

import benchmarks.confidence_calibration as package

#: ``main()`` を持つ module (= ``python -m`` で起動する CLI)。新しい script を足したときに
#: 一覧の更新を忘れても対象から漏れないよう、手書きせずに source から集める
CLI_MODULES = tuple(
    sorted(
        path.stem
        for path in Path(package.__file__).parent.glob("*.py")
        if re.search(r"^def main\(", path.read_text(encoding="utf-8"), re.MULTILINE)
    )
)


def test_cli_modules_are_discovered():
    assert {"sweep", "gen_mixed_noisy_speech"} <= set(CLI_MODULES)


@pytest.mark.parametrize("name", CLI_MODULES)
def test_help_renders_and_fits_cp932(name, capsys):
    module = importlib.import_module(f"benchmarks.confidence_calibration.{name}")

    with pytest.raises(SystemExit) as exc:
        module.main(["--help"])

    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--help" in out
    out.encode("cp932")  # 表せない文字があれば UnicodeEncodeError
