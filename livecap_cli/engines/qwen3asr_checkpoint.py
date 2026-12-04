"""非 ``-hf`` の Qwen3-ASR の正本を、重みを再ダウンロードせずに ``-hf`` の形式へ変換する (#471)。

0.3.0 までの Qwen3-ASR は ``qwen-asr`` package と非 ``-hf`` の repo (``Qwen/Qwen3-ASR-{0.6B,1.7B}``) を
使っていた。#471 で transformers 本体の実装と ``-hf`` の repo (``Qwen/Qwen3-ASR-{0.6B,1.7B}-hf``) に
移したが、**重みは同じ**で、違うのは名前と、``-hf`` が出力層 (``lm_head``) を入力の埋め込みと共有
(tied) して持たないことだけ (#471 の調査で全 tensor を照合した)。そこで:

* 重み: 名前を付け替え、``thinker.lm_head.weight`` を外して書き直す。**中身は 1 byte も変えない**
  (safetensors の header を作り直し、各 tensor の byte 列をそのまま写す)。外す ``lm_head`` は、
  埋め込みと byte 単位で同じことを確かめてから外す (違えば変換しない)
* config / tokenizer / chat template / processor の設定: 形式が違うので、``-hf`` の repo から小さい
  ファイル (:data:`CONFIG_FILES`、十数 MB) だけを取る (呼び出し側、:func:`convert_checkpoint` の
  ``config_dir``)

候補の探索・lock・manifest・publish・旧側の削除は :func:`legacy_model_layouts.convert_legacy_dir`
(旧配置の取り込みと同じ枠組み)。
"""

from __future__ import annotations

import json
import logging
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

__all__ = [
    "CONFIG_FILES",
    "CheckpointConversionError",
    "convert_checkpoint",
    "convert_weights",
    "hf_weight_name",
    "is_non_hf_checkpoint",
    "non_hf_repo_id",
]

#: ``-hf`` の repo から取る、重み以外のファイル。engine の ``Qwen3ASREngine.REQUIRED_FILES`` から
#: 重み (``model.safetensors``) を除いたもの (``tests/core/engines/test_qwen3asr_checkpoint.py`` が一致を固定する)
CONFIG_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "chat_template.jinja",
)

#: 非 ``-hf`` の名前の先頭 → ``-hf`` の名前の先頭。**上から順に**最初に一致したものを使う
#: (``proj1`` / ``proj2`` は ``audio_tower`` の中にあるが、``-hf`` では別の module)
_PREFIX_RENAMES: Tuple[Tuple[str, str], ...] = (
    ("thinker.audio_tower.proj1.", "model.multi_modal_projector.linear_1."),
    ("thinker.audio_tower.proj2.", "model.multi_modal_projector.linear_2."),
    ("thinker.audio_tower.", "model.audio_tower."),
    ("thinker.model.", "model.language_model."),
)
#: ``-hf`` では入力の埋め込みと共有 (tied) するので持たない
_TIED_LM_HEAD = "thinker.lm_head.weight"
_EMBED_TOKENS = "thinker.model.embed_tokens.weight"

_INDEX_NAME = "model.safetensors.index.json"
_SINGLE_NAME = "model.safetensors"
_COPY_CHUNK = 16 * 1024 * 1024


class CheckpointConversionError(RuntimeError):
    """変換できない (形式が違う、知らない重みがある、``lm_head`` が共有でない、など)。"""


def non_hf_repo_id(hf_repo_id: str) -> Optional[str]:
    """``Qwen/Qwen3-ASR-0.6B-hf`` → ``Qwen/Qwen3-ASR-0.6B``。Qwen3-ASR の ``-hf`` repo でなければ ``None``。"""
    if hf_repo_id.startswith("Qwen/Qwen3-ASR-") and hf_repo_id.endswith("-hf"):
        return hf_repo_id[: -len("-hf")]
    return None


def hf_weight_name(name: str) -> str:
    """非 ``-hf`` の重みの名前 → ``-hf`` の名前。知らない名前は :class:`CheckpointConversionError`。"""
    for old, new in _PREFIX_RENAMES:
        if name.startswith(old):
            return new + name[len(old):]
    raise CheckpointConversionError(f"知らない重みの名前: {name}")


def is_non_hf_checkpoint(directory: Path) -> bool:
    """非 ``-hf`` の正本らしい dir か (config が ``thinker_config`` を持ち、重みがある)。

    ``-hf`` の config は ``audio_config`` / ``text_config`` を平らに持ち、``thinker_config`` を持たない。
    中身の検査 (重みの名前・``lm_head``) は変換のときに行う。
    """
    directory = Path(directory)
    try:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict) or not isinstance(config.get("thinker_config"), dict):
        return False
    return (directory / _SINGLE_NAME).is_file() or (directory / _INDEX_NAME).is_file()


@dataclass(frozen=True)
class _Tensor:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    start: int  # data 領域の先頭からの byte offset
    end: int


@dataclass(frozen=True)
class _Shard:
    path: Path
    data_offset: int  # ファイルの先頭から data 領域まで (8 + header 長)
    tensors: Tuple[_Tensor, ...]


def _read_shard(path: Path) -> _Shard:
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise CheckpointConversionError(f"safetensors の header が読めない: {path}")
        (length,) = struct.unpack("<Q", raw)
        try:
            header = json.loads(f.read(length))
        except ValueError as exc:
            raise CheckpointConversionError(f"safetensors の header が壊れている: {path}") from exc
    tensors = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        tensors.append(_Tensor(name, info["dtype"], tuple(info["shape"]), int(start), int(end)))
    tensors.sort(key=lambda t: t.start)
    return _Shard(path, 8 + length, tuple(tensors))


def _source_shards(directory: Path) -> List[Path]:
    index = directory / _INDEX_NAME
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise CheckpointConversionError(f"index に weight_map が無い: {index}")
        return [directory / name for name in sorted(set(weight_map.values()))]
    single = directory / _SINGLE_NAME
    if single.is_file():
        return [single]
    raise CheckpointConversionError(f"重みが無い: {directory}")


def _same_bytes(a_shard: _Shard, a: _Tensor, b_shard: _Shard, b: _Tensor) -> bool:
    if (a.dtype, a.shape, a.end - a.start) != (b.dtype, b.shape, b.end - b.start):
        return False
    with a_shard.path.open("rb") as fa, b_shard.path.open("rb") as fb:
        fa.seek(a_shard.data_offset + a.start)
        fb.seek(b_shard.data_offset + b.start)
        remaining = a.end - a.start
        while remaining:
            n = min(_COPY_CHUNK, remaining)
            if fa.read(n) != fb.read(n):
                return False
            remaining -= n
    return True


def _copy_range(src: BinaryIO, dst: BinaryIO, start: int, length: int) -> None:
    src.seek(start)
    remaining = length
    while remaining:
        chunk = src.read(min(_COPY_CHUNK, remaining))
        if not chunk:
            raise CheckpointConversionError("safetensors の data 領域が header より短い")
        dst.write(chunk)
        remaining -= len(chunk)


def _write_shard(shard: _Shard, tensors: List[_Tensor], destination: Path) -> int:
    """``tensors`` (名前は付け替え済み、offset は元のファイルのもの) を ``destination`` に書く。

    data は元の並び順のまま詰め直し、byte 列はそのまま写す。header は 8 byte 境界まで空白で埋める
    (safetensors の仕様)。書いた data の大きさを返す。
    """
    header: Dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for t in tensors:
        size = t.end - t.start
        header[t.name] = {"dtype": t.dtype, "shape": list(t.shape), "data_offsets": [offset, offset + size]}
        offset += size
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    with shard.path.open("rb") as src, destination.open("wb") as dst:
        dst.write(struct.pack("<Q", len(encoded)))
        dst.write(encoded)
        for t in tensors:
            _copy_range(src, dst, shard.data_offset + t.start, t.end - t.start)
    return offset


def convert_weights(source: Path, payload: Path) -> List[str]:
    """``source`` (非 ``-hf``) の重みを ``-hf`` の名前で ``payload`` に書き、書いたファイル名を返す。

    単一ファイル (``model.safetensors``) はそのまま、分割形式 (index + shard) は同じ shard 名で書き、
    index の ``weight_map`` も付け替える。``lm_head`` は埋め込みと同じことを確かめてから外す。
    """
    source = Path(source)
    payload = Path(payload)
    shards = [_read_shard(path) for path in _source_shards(source)]
    located: Dict[str, Tuple[_Shard, _Tensor]] = {}
    for shard in shards:
        for t in shard.tensors:
            if t.name in located:
                raise CheckpointConversionError(f"同じ名前の重みが 2 つある: {t.name}")
            located[t.name] = (shard, t)

    if _TIED_LM_HEAD in located:
        if _EMBED_TOKENS not in located:
            raise CheckpointConversionError(f"{_EMBED_TOKENS} が無い")
        if not _same_bytes(*located[_TIED_LM_HEAD], *located[_EMBED_TOKENS]):
            raise CheckpointConversionError("lm_head が埋め込みと違う (共有でない重みは -hf の形式にできない)")

    renamed = {hf_weight_name(name) for name in located if name != _TIED_LM_HEAD}
    if len(renamed) != len(located) - (1 if _TIED_LM_HEAD in located else 0):
        raise CheckpointConversionError("付け替えた名前が重なる")

    payload.mkdir(parents=True, exist_ok=True)
    written: List[str] = []
    weight_map: Dict[str, str] = {}
    total_size = 0
    for shard in shards:
        tensors = [
            _Tensor(hf_weight_name(t.name), t.dtype, t.shape, t.start, t.end)
            for t in shard.tensors
            if t.name != _TIED_LM_HEAD
        ]
        if not tensors:
            continue  # lm_head だけの shard (index からも外れる)
        total_size += _write_shard(shard, tensors, payload / shard.path.name)
        written.append(shard.path.name)
        weight_map.update({t.name: shard.path.name for t in tensors})

    if (source / _INDEX_NAME).is_file():
        index = {"metadata": {"total_size": total_size}, "weight_map": dict(sorted(weight_map.items()))}
        (payload / _INDEX_NAME).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        written.append(_INDEX_NAME)
    return written


def convert_checkpoint(source: Path, payload: Path, *, config_dir: Path) -> None:
    """非 ``-hf`` の正本 ``source`` から ``-hf`` の正本の中身を ``payload`` に作る。

    重みは :func:`convert_weights`、残りは ``config_dir`` (``-hf`` の repo から取った
    :data:`CONFIG_FILES`) から写す。
    """
    source = Path(source)
    if not is_non_hf_checkpoint(source):
        raise CheckpointConversionError(f"非 -hf の Qwen3-ASR の正本ではない: {source}")
    written = convert_weights(source, payload)
    for name in CONFIG_FILES:
        shutil.copy2(Path(config_dir) / name, Path(payload) / name)
    logger.info(f"Qwen3-ASR の重みを -hf の形式へ変換した: {source} ({len(written)} files)")
