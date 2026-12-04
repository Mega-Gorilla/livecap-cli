"""``livecap_cli.engines.qwen3asr_checkpoint`` — 非 ``-hf`` の Qwen3-ASR の重みを ``-hf`` の形式へ (#471)。

固定する契約:

* 名前の付け替え (``proj1`` / ``proj2`` は ``audio_tower`` より先に、``multi_modal_projector`` へ)。
  知らない名前は変換しない
* ``lm_head`` は埋め込みと byte 単位で同じときだけ外す (``-hf`` は共有)。違えば変換しない
* 重みの byte 列は 1 byte も変えない。出力は本物の safetensors (独立した ``safetensors`` で読める)
* 分割形式は同じ shard 名で書き、index も付け替える。``lm_head`` だけの shard は消える
* config 類は ``-hf`` の repo から取ったものを写す (:data:`CONFIG_FILES` は engine の必要ファイル − 重み)

実モデルでの照合 (0.6B の 611 tensor が ``-hf`` 版と byte 単位で一致、1.7B は 707 tensor) は PR に書いた。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from livecap_cli.engines import qwen3asr_checkpoint as ck
from tests.core.model_root_fixtures import (
    NON_HF_QWEN3ASR_CONFIG,
    non_hf_qwen3asr_files,
    safetensors_bytes,
    struct_floats,
)

safetensors_numpy = pytest.importorskip("safetensors.numpy")

#: :func:`non_hf_qwen3asr_files` の重みを変換したときの名前
EXPECTED_NAMES = {
    "model.audio_tower.conv2d1.weight",
    "model.audio_tower.layers.0.fc1.bias",
    "model.multi_modal_projector.linear_1.weight",
    "model.multi_modal_projector.linear_2.bias",
    "model.language_model.embed_tokens.weight",
    "model.language_model.layers.0.self_attn.q_proj.weight",
    "model.language_model.norm.weight",
}


def _write(directory: Path, files: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (directory / name).write_bytes(body)
    return directory


class TestNames:
    @pytest.mark.parametrize(
        ("old", "new"),
        [
            ("thinker.audio_tower.proj1.weight", "model.multi_modal_projector.linear_1.weight"),
            ("thinker.audio_tower.proj2.bias", "model.multi_modal_projector.linear_2.bias"),
            ("thinker.audio_tower.layers.17.fc1.weight", "model.audio_tower.layers.17.fc1.weight"),
            ("thinker.audio_tower.conv_out.weight", "model.audio_tower.conv_out.weight"),
            ("thinker.model.layers.3.mlp.up_proj.weight", "model.language_model.layers.3.mlp.up_proj.weight"),
            ("thinker.model.embed_tokens.weight", "model.language_model.embed_tokens.weight"),
        ],
    )
    def test_renames(self, old, new):
        assert ck.hf_weight_name(old) == new

    @pytest.mark.parametrize("name", ["talker.model.norm.weight", "model.language_model.norm.weight", "lm_head.weight"])
    def test_unknown_name_is_refused(self, name):
        with pytest.raises(ck.CheckpointConversionError):
            ck.hf_weight_name(name)

    @pytest.mark.parametrize(
        ("hf", "non_hf"),
        [
            ("Qwen/Qwen3-ASR-0.6B-hf", "Qwen/Qwen3-ASR-0.6B"),
            ("Qwen/Qwen3-ASR-1.7B-hf", "Qwen/Qwen3-ASR-1.7B"),
            ("Qwen/Qwen3-ASR-0.6B", None),
            ("someone/Qwen3-ASR-0.6B-hf", None),
        ],
    )
    def test_non_hf_repo_id(self, hf, non_hf):
        assert ck.non_hf_repo_id(hf) == non_hf


class TestIsNonHfCheckpoint:
    def test_non_hf_dir(self, tmp_path):
        assert ck.is_non_hf_checkpoint(_write(tmp_path / "old", non_hf_qwen3asr_files()))

    def test_hf_config_is_not_non_hf(self, tmp_path):
        files = {**non_hf_qwen3asr_files(), "config.json": b'{"model_type": "qwen3_asr", "audio_config": {}}'}
        assert not ck.is_non_hf_checkpoint(_write(tmp_path / "new", files))

    def test_without_weights(self, tmp_path):
        assert not ck.is_non_hf_checkpoint(_write(tmp_path / "x", {"config.json": NON_HF_QWEN3ASR_CONFIG}))

    def test_broken_config(self, tmp_path):
        files = {**non_hf_qwen3asr_files(), "config.json": b"{not json"}
        assert not ck.is_non_hf_checkpoint(_write(tmp_path / "x", files))


class TestConvertWeights:
    def test_renames_drops_tied_lm_head_and_keeps_every_byte(self, tmp_path):
        source = _write(tmp_path / "old", non_hf_qwen3asr_files())
        before = safetensors_numpy.load_file(source / "model.safetensors")

        written = ck.convert_weights(source, tmp_path / "out")

        assert written == ["model.safetensors"]
        after = safetensors_numpy.load_file(tmp_path / "out" / "model.safetensors")  # 独立した reader で読める
        assert set(after) == EXPECTED_NAMES
        for old, array in before.items():
            if old == "thinker.lm_head.weight":
                continue
            new = after[ck.hf_weight_name(old)]
            assert new.dtype == array.dtype and new.shape == array.shape
            assert new.tobytes() == array.tobytes()

    def test_header_is_8_byte_aligned(self, tmp_path):
        import struct

        source = _write(tmp_path / "old", non_hf_qwen3asr_files())
        ck.convert_weights(source, tmp_path / "out")

        with (tmp_path / "out" / "model.safetensors").open("rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
        assert length % 8 == 0

    def test_untied_lm_head_is_refused(self, tmp_path):
        source = _write(tmp_path / "old", non_hf_qwen3asr_files(lm_head=struct_floats(1.0, 2.0, 3.0, 5.0)))

        with pytest.raises(ck.CheckpointConversionError, match="lm_head"):
            ck.convert_weights(source, tmp_path / "out")

    def test_unknown_weight_is_refused(self, tmp_path):
        files = non_hf_qwen3asr_files()
        files["model.safetensors"] = safetensors_bytes({"talker.x.weight": ("F32", (1,), struct_floats(1.0))})
        source = _write(tmp_path / "old", files)

        with pytest.raises(ck.CheckpointConversionError, match="talker"):
            ck.convert_weights(source, tmp_path / "out")

    def test_sharded_keeps_shard_names_and_rewrites_the_index(self, tmp_path):
        embed = struct_floats(1.0, 2.0)
        shard1 = {
            "thinker.audio_tower.proj1.weight": ("F32", (1,), struct_floats(4.0)),
            "thinker.model.embed_tokens.weight": ("F32", (2,), embed),
        }
        shard2 = {"thinker.lm_head.weight": ("F32", (2,), embed)}  # lm_head だけの shard
        shard3 = {"thinker.model.norm.weight": ("F32", (1,), struct_floats(8.0))}
        names = ["model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"]
        weight_map = {k: names[i] for i, shard in enumerate((shard1, shard2, shard3)) for k in shard}
        source = _write(
            tmp_path / "old",
            {
                "config.json": NON_HF_QWEN3ASR_CONFIG,
                names[0]: safetensors_bytes(shard1),
                names[1]: safetensors_bytes(shard2),
                names[2]: safetensors_bytes(shard3),
                "model.safetensors.index.json": json.dumps({"metadata": {}, "weight_map": weight_map}).encode(),
            },
        )

        written = ck.convert_weights(source, tmp_path / "out")

        assert written == [names[0], names[2], "model.safetensors.index.json"], "lm_head だけの shard は書かない"
        index = json.loads((tmp_path / "out" / "model.safetensors.index.json").read_text(encoding="utf-8"))
        assert index["weight_map"] == {
            "model.multi_modal_projector.linear_1.weight": names[0],
            "model.language_model.embed_tokens.weight": names[0],
            "model.language_model.norm.weight": names[2],
        }
        assert index["metadata"]["total_size"] == 4 + 8 + 4
        first = safetensors_numpy.load_file(tmp_path / "out" / names[0])
        assert first["model.language_model.embed_tokens.weight"].tobytes() == embed


class TestConvertCheckpoint:
    def test_writes_weights_and_copies_the_hf_config_files(self, tmp_path):
        source = _write(tmp_path / "old", non_hf_qwen3asr_files())
        config_dir = _write(tmp_path / "hf-config", {name: f"hf:{name}".encode() for name in ck.CONFIG_FILES})

        ck.convert_checkpoint(source, tmp_path / "out", config_dir=config_dir)

        assert sorted(p.name for p in (tmp_path / "out").iterdir()) == sorted((*ck.CONFIG_FILES, "model.safetensors"))
        for name in ck.CONFIG_FILES:
            assert (tmp_path / "out" / name).read_bytes() == f"hf:{name}".encode(), "config 類は -hf のもの"

    def test_refuses_a_dir_that_is_not_non_hf(self, tmp_path):
        source = _write(tmp_path / "x", {"config.json": b"{}", "model.safetensors": b"w"})

        with pytest.raises(ck.CheckpointConversionError):
            ck.convert_checkpoint(source, tmp_path / "out", config_dir=tmp_path)


def test_config_files_are_the_engine_required_files_without_the_weights():
    from livecap_cli.engines.qwen3asr_engine import Qwen3ASREngine

    assert ck.CONFIG_FILES == tuple(f for f in Qwen3ASREngine.REQUIRED_FILES if f != "model.safetensors")
