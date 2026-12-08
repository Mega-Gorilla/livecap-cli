"""``livecap_cli.engines.qwen3asr_checkpoint`` — 非 ``-hf`` の Qwen3-ASR の重みを ``-hf`` の形式へ (#471)。

固定する契約:

* 名前の付け替え (``proj1`` / ``proj2`` は ``audio_tower`` より先に、``multi_modal_projector`` へ)。
  知らない名前は変換しない
* ``lm_head`` は埋め込みと byte 単位で同じときだけ外す (``-hf`` は共有)。違えば変換しない
* 重みの byte 列は 1 byte も変えない。出力は本物の safetensors (独立した ``safetensors`` で読める)
* 分割形式は同じ shard 名で書き、index も付け替える。``lm_head`` だけの shard は消える
* config 類は ``-hf`` の repo から取ったものを写す (:data:`CONFIG_FILES` は engine の必要ファイル − 重み)
* 元の重みは読む前に確かめる (PR #527 レビュー): header 長・offset・dtype × shape がファイルの大きさと
  合うこと (独立した ``safetensors`` が拒否する形は、こちらも拒否する)、index の shard 名が dir の外を
  指さないこと、実体が dir の中 (hub の snapshot なら同じ repo の ``blobs/``) にあること、index の
  ``weight_map`` が shard の中身と合うこと
* 重みの一覧 (tensor の名前・dtype・shape) が ``-hf`` の repo の既知の一覧と一致するものだけを「使える」
  とみなす (:func:`verify_hf_weights`)。tensor が欠けた重み、別の大きさのモデルの重みは通さない

実モデルでの照合 (0.6B の 611 tensor が ``-hf`` 版と byte 単位で一致、1.7B は 707 tensor) は PR に書いた。
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from livecap_cli.engines import qwen3asr_checkpoint as ck
from tests.core.model_root_fixtures import (
    NON_HF_QWEN3ASR_CONFIG,
    hf_qwen3asr_weights,
    non_hf_qwen3asr_files,
    non_hf_qwen3asr_weights,
    safetensors_bytes,
    struct_floats,
    symlink_or_skip,
    use_fixture_qwen3asr_weights,
    write_hub_snapshot,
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


def _raw_safetensors(header: dict, data: bytes = b"", *, length: int | None = None) -> bytes:
    """header をそのまま書いた safetensors (壊れた形を作るため)。``length`` で header 長の欄だけを偽れる。"""
    encoded = json.dumps(header).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded) if length is None else length) + encoded + data


def _f32(shape, start, end):
    return {"dtype": "F32", "shape": list(shape), "data_offsets": [start, end]}


#: 壊れた safetensors。どれも独立した ``safetensors`` (Rust の実装) が読むのを拒否する
BROKEN_SAFETENSORS = {
    "shorter than the length field": b"\x00\x00\x00",
    "header length beyond the file": _raw_safetensors({"a": _f32((1,), 0, 4)}, b"\x00" * 4, length=1 << 40),
    "header is not json": struct.pack("<Q", 8) + b"{not js}" + b"\x00" * 4,
    "data shorter than the offsets": _raw_safetensors({"a": _f32((2,), 0, 8)}, b"\x00" * 4),
    "data longer than the offsets": _raw_safetensors({"a": _f32((1,), 0, 4)}, b"\x00" * 8),
    "gap between tensors": _raw_safetensors({"a": _f32((1,), 0, 4), "b": _f32((1,), 8, 12)}, b"\x00" * 12),
    "overlapping tensors": _raw_safetensors({"a": _f32((2,), 0, 8), "b": _f32((1,), 4, 8)}, b"\x00" * 8),
    "size differs from dtype x shape": _raw_safetensors({"a": _f32((3,), 0, 4)}, b"\x00" * 4),
    "unknown dtype": _raw_safetensors({"a": {"dtype": "F128", "shape": [1], "data_offsets": [0, 4]}}, b"\x00" * 4),
    "negative shape": _raw_safetensors({"a": _f32((-1,), 0, 4)}, b"\x00" * 4),
    "offsets are not a pair": _raw_safetensors({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0]}}, b"\x00" * 4),
}


class TestSourceIsCheckedBeforeReading:
    """壊れた cache / 作為のある index を変換の対象にしない (PR #527 レビュー)。"""

    def _source(self, tmp_path: Path, weights: bytes) -> Path:
        return _write(tmp_path / "old", {"config.json": NON_HF_QWEN3ASR_CONFIG, "model.safetensors": weights})

    @pytest.mark.parametrize("label", sorted(BROKEN_SAFETENSORS))
    def test_broken_safetensors_is_refused_like_the_independent_reader(self, tmp_path, label):
        source = self._source(tmp_path, BROKEN_SAFETENSORS[label])

        with pytest.raises(Exception):  # noqa: B017, PT011 - safetensors の例外型は版で変わる
            safetensors_numpy.load_file(source / "model.safetensors")
        with pytest.raises(ck.CheckpointConversionError):
            ck.convert_weights(source, tmp_path / "out")
        assert not (tmp_path / "out").exists(), "何も書かない"

    def test_duplicate_tensor_name_in_the_header_is_refused(self, tmp_path):
        """``json`` は同じ key を黙って後の値で上書きする。上書きされた tensor の byte 列を写さない。"""
        header = '{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}'
        encoded = header.encode("utf-8") + b" " * (-len(header) % 8)
        source = self._source(tmp_path, struct.pack("<Q", len(encoded)) + encoded + b"\x00" * 8)

        with pytest.raises(ck.CheckpointConversionError):
            ck.convert_weights(source, tmp_path / "out")

    def test_valid_file_reads_the_same_as_the_independent_reader(self, tmp_path):
        directory = _write(tmp_path / "hf", {"model.safetensors": hf_qwen3asr_weights()})

        _, located, sharded = ck._read_weights(directory)

        arrays = safetensors_numpy.load_file(directory / "model.safetensors")
        assert not sharded and set(located) == set(arrays) == EXPECTED_NAMES
        for name, (_, tensor) in located.items():
            assert tensor.shape == arrays[name].shape and tensor.end - tensor.start == arrays[name].nbytes

    def _sharded(self, tmp_path: Path, weight_map: dict, shards: dict) -> Path:
        return _write(
            tmp_path / "old",
            {
                "config.json": NON_HF_QWEN3ASR_CONFIG,
                "model.safetensors.index.json": json.dumps({"metadata": {}, "weight_map": weight_map}).encode(),
                **shards,
            },
        )

    @pytest.mark.parametrize("shard_name", ["../outside/secret.safetensors", "/abs/secret.safetensors", "C:/abs/x.safetensors", "a\\b.safetensors"])
    def test_index_pointing_outside_the_dir_is_refused(self, tmp_path, shard_name):
        """index の値を path に組み立てる前に、通常の取得経路 (``model_store.shards_of_index``) と同じ規則で弾く。"""
        outside = _write(tmp_path / "outside", {"secret.safetensors": safetensors_bytes({"thinker.model.norm.weight": ("F32", (1,), struct_floats(1.0))})})
        source = self._sharded(tmp_path, {"thinker.model.norm.weight": shard_name}, {})

        with pytest.raises(ck.CheckpointConversionError, match="index"):
            ck.convert_weights(source, tmp_path / "out")
        assert outside.is_dir() and not (tmp_path / "out").exists()

    def test_shard_symlinked_outside_the_dir_is_refused(self, tmp_path):
        """名前は dir の中でも、実体 (symlink の先) が dir の外なら読まない。"""
        outside = _write(tmp_path / "outside", {"x.safetensors": safetensors_bytes({"thinker.model.norm.weight": ("F32", (1,), struct_floats(1.0))})})
        source = self._sharded(tmp_path, {"thinker.model.norm.weight": "model-00001-of-00001.safetensors"}, {})
        symlink_or_skip(outside / "x.safetensors", source / "model-00001-of-00001.safetensors")

        with pytest.raises(ck.CheckpointConversionError, match="dir の外"):
            ck.convert_weights(source, tmp_path / "out")

    def test_real_file_must_be_inside_the_allowed_roots(self, tmp_path):
        """symlink を作れない環境でも、実体の場所の判定そのものを確かめる (上と下の symlink のテストの中身)。"""
        inside = _write(tmp_path / "old", {"model.safetensors": b"w"})
        outside = _write(tmp_path / "outside", {"model.safetensors": b"w"})

        assert ck._weight_path(inside, "model.safetensors", (inside.resolve(),)) == (inside / "model.safetensors").resolve()
        with pytest.raises(ck.CheckpointConversionError, match="dir の外"):
            ck._weight_path(outside, "model.safetensors", (inside.resolve(),))
        with pytest.raises(ck.CheckpointConversionError, match="重みが無い"):
            ck._weight_path(inside, "missing.safetensors", (inside.resolve(),))

    def test_hub_snapshot_symlinked_to_its_blobs_is_converted(self, tmp_path):
        """symlink を使える環境の本物の hub (``snapshots/<sha>/model.safetensors -> ../../blobs/<hash>``) は読める。"""
        snapshot = write_hub_snapshot(tmp_path / "hub", "Qwen/Qwen3-ASR-0.6B", non_hf_qwen3asr_files(), symlink_blobs=True)

        written = ck.convert_weights(snapshot, tmp_path / "out")

        assert written == ["model.safetensors"], "書き出す名前は snapshot の中の名前 (blob の hash ではない)"
        assert set(safetensors_numpy.load_file(tmp_path / "out" / "model.safetensors")) == EXPECTED_NAMES

    def _sharded_non_hf_files(self) -> dict:
        tensors = list(non_hf_qwen3asr_weights().items())
        shards = {"model-00001-of-00002.safetensors": dict(tensors[:4]), "model-00002-of-00002.safetensors": dict(tensors[4:])}
        weight_map = {name: shard for shard, part in shards.items() for name in part}
        return {
            "config.json": NON_HF_QWEN3ASR_CONFIG,
            "model.safetensors.index.json": json.dumps({"metadata": {}, "weight_map": weight_map}).encode(),
            **{name: safetensors_bytes(part) for name, part in shards.items()},
        }

    def test_sharded_hub_snapshot_symlinked_to_its_blobs_is_converted(self, tmp_path):
        """index も shard も ``blobs/`` への symlink (本物の hub の 1.7B の形)。"""
        snapshot = write_hub_snapshot(tmp_path / "hub", "Qwen/Qwen3-ASR-1.7B", self._sharded_non_hf_files(), symlink_blobs=True)

        written = ck.convert_weights(snapshot, tmp_path / "out")

        assert written == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json"]
        assert ck.weight_inventory(tmp_path / "out").tensors == len(EXPECTED_NAMES)

    def test_index_symlinked_outside_the_dir_is_refused(self, tmp_path):
        """index 自身も、shard と同じ「実体は dir の中」の規則を通す。"""
        files = self._sharded_non_hf_files()
        index = files.pop("model.safetensors.index.json")
        source = _write(tmp_path / "old", files)
        outside = _write(tmp_path / "outside", {"index.json": index})
        symlink_or_skip(outside / "index.json", source / "model.safetensors.index.json")

        with pytest.raises(ck.CheckpointConversionError, match="dir の外"):
            ck.convert_weights(source, tmp_path / "out")

    def test_hub_snapshot_symlinked_outside_its_repo_is_refused(self, tmp_path):
        outside = _write(tmp_path / "outside", {"x.safetensors": safetensors_bytes(non_hf_qwen3asr_weights())})
        snapshot = write_hub_snapshot(tmp_path / "hub", "Qwen/Qwen3-ASR-0.6B", {"config.json": NON_HF_QWEN3ASR_CONFIG})
        symlink_or_skip(outside / "x.safetensors", snapshot / "model.safetensors")

        with pytest.raises(ck.CheckpointConversionError, match="dir の外"):
            ck.convert_weights(snapshot, tmp_path / "out")

    @pytest.mark.parametrize(
        ("label", "weight_map"),
        [
            ("index names a tensor the shard does not hold", {"thinker.model.norm.weight": "s1.safetensors", "thinker.model.embed_tokens.weight": "s1.safetensors"}),
            ("shard holds a tensor the index does not name", {}),
            ("index maps the tensor to another shard", {"thinker.model.norm.weight": "s2.safetensors", "thinker.audio_tower.proj1.weight": "s1.safetensors"}),
        ],
    )
    def test_index_that_disagrees_with_the_shards_is_refused(self, tmp_path, label, weight_map):
        shards = {
            "s1.safetensors": safetensors_bytes({"thinker.model.norm.weight": ("F32", (1,), struct_floats(8.0))}),
            "s2.safetensors": safetensors_bytes({"thinker.audio_tower.proj1.weight": ("F32", (1,), struct_floats(4.0))}),
        }
        weight_map = weight_map or {"thinker.model.norm.weight": "s1.safetensors"}  # s2 を指すが、s2 の tensor は載せない
        if label.startswith("shard holds"):
            weight_map["thinker.model.layers.0.mlp.weight"] = "s2.safetensors"
        source = self._sharded(tmp_path, weight_map, shards)

        with pytest.raises(ck.CheckpointConversionError, match="weight_map"):
            ck.convert_weights(source, tmp_path / "out")
        assert not (tmp_path / "out").exists()


class TestWeightInventory:
    """「ファイルが揃っている」ではなく「model が要る tensor が、要る形で全部ある」を確かめる (PR #527 レビュー)。"""

    REPO = "Qwen/Qwen3-ASR-0.6B-hf"

    @pytest.fixture(autouse=True)
    def _known(self, monkeypatch, tmp_path):
        use_fixture_qwen3asr_weights(monkeypatch, tmp_path, self.REPO)

    def _hf_dir(self, tmp_path: Path, tensors: dict) -> Path:
        return _write(tmp_path / "hf", {"model.safetensors": safetensors_bytes(tensors)})

    def _hf_tensors(self) -> dict:
        return {ck.hf_weight_name(n): spec for n, spec in non_hf_qwen3asr_weights().items() if n != "thinker.lm_head.weight"}

    def test_converted_weights_pass(self, tmp_path):
        source = _write(tmp_path / "old", non_hf_qwen3asr_files())
        ck.convert_weights(source, tmp_path / "out")

        ck.verify_hf_weights(tmp_path / "out", self.REPO)

    def test_inventory_does_not_depend_on_how_the_weights_are_split(self, tmp_path):
        """公式の 1.7B の ``-hf`` は 1 ファイル、非 ``-hf`` を変換した 1.7B は 2 分割。同じ一覧なら同じ指紋。"""
        tensors = list(self._hf_tensors().items())
        shards = {"s1.safetensors": dict(tensors[:3]), "s2.safetensors": dict(tensors[3:])}
        weight_map = {name: shard for shard, part in shards.items() for name in part}
        sharded = _write(
            tmp_path / "sharded",
            {
                "model.safetensors.index.json": json.dumps({"metadata": {}, "weight_map": weight_map}).encode(),
                **{name: safetensors_bytes(part) for name, part in shards.items()},
            },
        )

        assert ck.weight_inventory(sharded) == ck.weight_inventory(self._hf_dir(tmp_path, dict(tensors)))
        ck.verify_hf_weights(sharded, self.REPO)

    def test_missing_tensor_is_refused(self, tmp_path):
        """レビューの再現: 埋め込みだけを持つ、形式上は正しい safetensors。"""
        embed = {"model.language_model.embed_tokens.weight": self._hf_tensors()["model.language_model.embed_tokens.weight"]}

        with pytest.raises(ck.CheckpointConversionError, match="一致しない"):
            ck.verify_hf_weights(self._hf_dir(tmp_path, embed), self.REPO)

    def test_extra_tensor_is_refused(self, tmp_path):
        tensors = {**self._hf_tensors(), "model.language_model.layers.1.extra.weight": ("F32", (1,), struct_floats(1.0))}

        with pytest.raises(ck.CheckpointConversionError, match="一致しない"):
            ck.verify_hf_weights(self._hf_dir(tmp_path, tensors), self.REPO)

    def test_another_model_size_is_refused(self, tmp_path):
        """名前が同じでも shape が違う (0.6B の dir に 1.7B の重み、など)。"""
        tensors = {**self._hf_tensors(), "model.language_model.norm.weight": ("F32", (2,), struct_floats(9.0, 9.0))}

        with pytest.raises(ck.CheckpointConversionError, match="一致しない"):
            ck.verify_hf_weights(self._hf_dir(tmp_path, tensors), self.REPO)

    def test_another_dtype_is_refused(self, tmp_path):
        tensors = {**self._hf_tensors(), "model.language_model.norm.weight": ("I32", (1,), b"\x00" * 4)}

        with pytest.raises(ck.CheckpointConversionError, match="一致しない"):
            ck.verify_hf_weights(self._hf_dir(tmp_path, tensors), self.REPO)

    def test_weights_that_are_not_safetensors_are_refused(self, tmp_path):
        with pytest.raises(ck.CheckpointConversionError):
            ck.verify_hf_weights(_write(tmp_path / "hf", {"model.safetensors": b"w" * 512}), self.REPO)

    def test_unknown_repo_is_refused(self, tmp_path):
        with pytest.raises(ck.CheckpointConversionError, match="知らない"):
            ck.verify_hf_weights(self._hf_dir(tmp_path, self._hf_tensors()), "Qwen/Qwen3-ASR-9B-hf")


class TestKnownWeights:
    def test_every_qwen3asr_engine_repo_has_an_inventory(self):
        """engine が使う ``-hf`` の repo は全部、既知の一覧を持つ (無い repo は変換せず、旧側も消さない)。"""
        from livecap_cli.engines.metadata import EngineMetadata

        repos = {
            info.default_params["model_name"]
            for info in EngineMetadata.get_all().values()
            if str(info.default_params.get("model_name", "")).startswith("Qwen/Qwen3-ASR-")
        }
        assert repos == set(ck.KNOWN_WEIGHTS) == {"Qwen/Qwen3-ASR-0.6B-hf", "Qwen/Qwen3-ASR-1.7B-hf"}

    def test_inventories_are_the_official_hf_weights(self):
        """公式の ``-hf`` repo の header から取った値 (0.6B: commit 7f1569a、1.7B: commit bcd2b5b)。"""
        assert ck.KNOWN_WEIGHTS["Qwen/Qwen3-ASR-0.6B-hf"] == ck.WeightInventory(
            611, "b39ae78a1305c3a07ccdaec886ac85adf3f59e7642f93c87f89aa615ee9dab63"
        )
        assert ck.KNOWN_WEIGHTS["Qwen/Qwen3-ASR-1.7B-hf"] == ck.WeightInventory(
            707, "6cf010d0aa3a50393fbedd77dab6bef0dfd8ed8994a4a27bd1d8d445f7781659"
        )

    def test_fixture_weights_do_not_pass_as_the_real_model(self, tmp_path):
        directory = _write(tmp_path / "hf", {"model.safetensors": hf_qwen3asr_weights()})

        with pytest.raises(ck.CheckpointConversionError, match="611"):
            ck.verify_hf_weights(directory, "Qwen/Qwen3-ASR-0.6B-hf")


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
