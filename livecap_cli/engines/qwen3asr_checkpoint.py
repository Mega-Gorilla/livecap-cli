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

**読む前に確かめること** (PR #527 レビュー):

* 元の重みの場所: index (``model.safetensors.index.json``) の shard 名は通常の取得経路と同じ規則
  (:func:`model_store.shards_of_index`) で読み、実体は dir の中か、hub の snapshot なら同じ repo の
  ``blobs/`` (symlink の先) にあるものだけを使う
* safetensors の header: header 長・offset・dtype × shape をファイルの大きさと突き合わせてから data を
  読む (safetensors の実装と同じ規則)。index の ``weight_map`` と shard の中身が合わなければ変換しない
* 変換した重みの一覧: tensor の (名前, dtype, shape) の一覧が、対応する ``-hf`` の repo の既知の一覧
  (:data:`KNOWN_WEIGHTS`) と一致することを :func:`verify_hf_weights` で確かめる。必要な tensor が欠けた
  重みや、別の大きさのモデルの重みを ``-hf`` の正本にしない

候補の探索・lock・manifest・publish は :func:`legacy_model_layouts.convert_legacy_dir` (旧配置の
取り込みと同じ枠組み)。元の配置は、engine が ``-hf`` の正本を実際にロードできた後に
:func:`legacy_model_layouts.remove_converted_sources` で消す。
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, List, Optional, Tuple

from .model_store import shards_of_index

logger = logging.getLogger(__name__)

__all__ = [
    "CONFIG_FILES",
    "KNOWN_WEIGHTS",
    "CheckpointConversionError",
    "WeightInventory",
    "convert_checkpoint",
    "convert_weights",
    "hf_weight_name",
    "is_non_hf_checkpoint",
    "non_hf_repo_id",
    "verify_hf_weights",
    "weight_inventory",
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

#: safetensors の dtype → 1 要素の byte 数 (safetensors の仕様)。ここに無い dtype の重みは変換しない
_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
#: safetensors の実装が受け付ける header の上限 (100 MB)
_MAX_HEADER_BYTES = 100_000_000


@dataclass(frozen=True)
class WeightInventory:
    """重みの一覧の指紋: tensor の数と、(名前, dtype, shape) の一覧の SHA-256。

    重みの中身 (byte 列) は含まない。「model が要る tensor が、要る形で全部あり、余計なものが無い」ことを
    header だけで確かめるためのもの。
    """

    tensors: int
    digest: str


#: ``-hf`` の repo の重みの一覧。変換した重みは、これと一致するものだけを正本にする
#: (:func:`verify_hf_weights`)。
#:
#: 公式の ``-hf`` repo の safetensors の header から取った (0.6B: commit ``7f1569a``、1.7B: commit
#: ``bcd2b5b``)。指紋はファイルの分け方に依らないので、公式が 1 ファイルで配る 1.7B と、非 ``-hf`` の
#: 2 分割を変換した 1.7B は同じ値になる (実モデルで確かめた、PR #527)。``-hf`` の repo の重みの構成が
#: 変わったら、ここに足すまでは変換せずに download する
KNOWN_WEIGHTS: Dict[str, WeightInventory] = {
    "Qwen/Qwen3-ASR-0.6B-hf": WeightInventory(
        611, "b39ae78a1305c3a07ccdaec886ac85adf3f59e7642f93c87f89aa615ee9dab63"
    ),
    "Qwen/Qwen3-ASR-1.7B-hf": WeightInventory(
        707, "6cf010d0aa3a50393fbedd77dab6bef0dfd8ed8994a4a27bd1d8d445f7781659"
    ),
}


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
    name: str  # dir からの相対名 (書き出すときの名前)
    path: Path  # 実体 (symlink を解決済み)
    data_offset: int  # ファイルの先頭から data 領域まで (8 + header 長)
    tensors: Tuple[_Tensor, ...]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _unique_object(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    """JSON の object を dict にする。同じ key が 2 度あれば ``ValueError`` (``json`` は黙って後を採る)。"""
    out: Dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"同じ key が 2 つある: {key}")
        out[key] = value
    return out


def _tensor_of(name: str, info: Any, path: Path) -> _Tensor:
    if not isinstance(info, dict):
        raise CheckpointConversionError(f"safetensors の header が壊れている ({name}): {path}")
    dtype, shape, offsets = info.get("dtype"), info.get("shape"), info.get("data_offsets")
    if (
        dtype not in _DTYPE_BYTES
        or not isinstance(shape, list)
        or not all(_is_int(d) and d >= 0 for d in shape)
        or not isinstance(offsets, list)
        or len(offsets) != 2
        or not all(_is_int(o) for o in offsets)
        or not 0 <= offsets[0] <= offsets[1]
    ):
        raise CheckpointConversionError(f"safetensors の header が壊れている ({name}): {path}")
    if offsets[1] - offsets[0] != math.prod(shape) * _DTYPE_BYTES[dtype]:
        raise CheckpointConversionError(f"tensor の大きさが dtype × shape と合わない ({name}): {path}")
    return _Tensor(name, dtype, tuple(shape), offsets[0], offsets[1])


def _read_shard(name: str, path: Path) -> _Shard:
    """safetensors の header を読み、**data を読む前に**ファイルの大きさと突き合わせる。

    safetensors の実装と同じ規則で確かめる: header 長がファイルに収まる、tensor が data 領域を先頭から
    隙間も重なりもなく埋める、最後の tensor の終わりがファイルの終わりに一致する、各 tensor の byte 数が
    dtype × shape に一致する。合わなければ :class:`CheckpointConversionError` (壊れた cache を変換しない)。
    """
    try:
        with path.open("rb") as f:
            file_size = os.fstat(f.fileno()).st_size
            raw = f.read(8)
            if len(raw) != 8:
                raise CheckpointConversionError(f"safetensors の header が読めない: {path}")
            (length,) = struct.unpack("<Q", raw)
            if not 0 < length <= min(file_size - 8, _MAX_HEADER_BYTES):
                raise CheckpointConversionError(f"safetensors の header 長がファイルの大きさと合わない: {path}")
            encoded = f.read(length)
    except OSError as exc:
        raise CheckpointConversionError(f"safetensors が読めない: {path} ({exc})") from exc
    try:
        if len(encoded) != length:
            raise ValueError("header が途中で切れている")
        header = json.loads(encoded.decode("utf-8"), object_pairs_hook=_unique_object)
    except ValueError as exc:
        raise CheckpointConversionError(f"safetensors の header が壊れている: {path} ({exc})") from exc
    if not isinstance(header, dict):
        raise CheckpointConversionError(f"safetensors の header が壊れている: {path}")
    tensors = [_tensor_of(key, info, path) for key, info in header.items() if key != "__metadata__"]
    tensors.sort(key=lambda t: (t.start, t.end))
    expected = 0
    for t in tensors:
        if t.start != expected:
            raise CheckpointConversionError(f"tensor の offset に隙間か重なりがある ({t.name}): {path}")
        expected = t.end
    if expected != file_size - 8 - length:
        raise CheckpointConversionError(f"data 領域がファイルの大きさと合わない: {path}")
    return _Shard(name, path, 8 + length, tuple(tensors))


def _weight_path(directory: Path, name: str, roots: Tuple[Path, ...]) -> Path:
    """``directory / name`` の実体。通常ファイルで、``roots`` のどれかの中にあるものだけ。"""
    path = directory / name
    try:
        real = path.resolve()
        inside = real.is_file() and any(real.is_relative_to(root) for root in roots)
    except OSError as exc:
        raise CheckpointConversionError(f"重みが読めない: {path} ({exc})") from exc
    if not inside:
        raise CheckpointConversionError(f"重みが無いか、dir の外を指している: {path}")
    return real


def _read_weights(directory: Path) -> Tuple[List[_Shard], Dict[str, Tuple[_Shard, _Tensor]], bool]:
    """``directory`` の重み (1 ファイル、または index + shard) の header を全部読んで確かめる。

    返すのは (shard の一覧、tensor 名 → (shard, tensor)、分割形式か)。確かめること:

    * shard 名は :func:`model_store.shards_of_index` の規則 (絶対 path・``..``・dir の外は不可)
    * index と重みの実体は ``directory`` の中か、hub の snapshot (``snapshots/<sha>/``) なら同じ repo の ``blobs/`` の中
      (hub は snapshot から ``../../blobs/<hash>`` への symlink を張る)
    * 各 shard の header (:func:`_read_shard`)、同じ名前の tensor が 2 つ無いこと
    * 分割形式では、index の ``weight_map`` が shard の中身と一致すること
    """
    roots: Tuple[Path, ...] = (directory.resolve(),)
    if directory.parent.name == "snapshots":
        roots += ((directory.parent.parent / "blobs").resolve(),)
    index = directory / _INDEX_NAME
    weight_map: Optional[Dict[str, str]] = None
    if index.is_file():
        real_index = _weight_path(directory, _INDEX_NAME, roots)  # index 自身も shard と同じ場所の規則
        names = shards_of_index(real_index)
        if names is None:
            raise CheckpointConversionError(f"index が読めないか、dir の外を指している: {index}")
        weight_map = json.loads(real_index.read_text(encoding="utf-8"))["weight_map"]
    elif (directory / _SINGLE_NAME).is_file():
        names = (_SINGLE_NAME,)
    else:
        raise CheckpointConversionError(f"重みが無い: {directory}")

    shards = [_read_shard(name, _weight_path(directory, name, roots)) for name in sorted(names)]
    located: Dict[str, Tuple[_Shard, _Tensor]] = {}
    for shard in shards:
        for t in shard.tensors:
            if t.name in located:
                raise CheckpointConversionError(f"同じ名前の重みが 2 つある: {t.name}")
            located[t.name] = (shard, t)
    if weight_map is not None and weight_map != {name: shard.name for name, (shard, _) in located.items()}:
        raise CheckpointConversionError(f"index の weight_map が shard の中身と合わない: {index}")
    return shards, located, weight_map is not None


def _inventory_of(tensors: Iterable[_Tensor]) -> WeightInventory:
    entries = sorted([t.name, t.dtype, list(t.shape)] for t in tensors)
    encoded = json.dumps(entries, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return WeightInventory(len(entries), hashlib.sha256(encoded).hexdigest())


def weight_inventory(directory: Path) -> WeightInventory:
    """``directory`` の重み (1 ファイルでも分割形式でも) の一覧の指紋。header だけを読む。"""
    _, located, _ = _read_weights(Path(directory))
    return _inventory_of(t for _, t in located.values())


def verify_hf_weights(directory: Path, repo_id: str) -> None:
    """``directory`` の重みの一覧が ``repo_id`` (``-hf`` の repo) の既知の一覧と一致することを確かめる。

    一致しなければ :class:`CheckpointConversionError`: tensor が欠けている、余計な tensor がある、shape /
    dtype が違う (別の大きさのモデルの重み)、header が壊れている、一覧を知らない repo。
    ファイルが揃っていること (manifest) では、重みが model として使えることは分からない。
    """
    expected = KNOWN_WEIGHTS.get(repo_id)
    if expected is None:
        raise CheckpointConversionError(f"重みの一覧を知らない repo: {repo_id}")
    actual = weight_inventory(directory)
    if actual != expected:
        raise CheckpointConversionError(
            f"重みの一覧が {repo_id} と一致しない: {directory} "
            f"(tensor {actual.tensors} 個 / 期待 {expected.tensors} 個、指紋 {actual.digest[:12]} / 期待 {expected.digest[:12]})"
        )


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
    元の重みは :func:`_read_weights` で確かめてから読む (場所、header、index との対応)。

    書いた重みが ``-hf`` の model の重みとして**過不足ない**かは、ここでは見ない。呼び出し側が
    :func:`verify_hf_weights` で確かめてから正本にする (:func:`legacy_model_layouts.convert_legacy_dir`
    の ``verify``)。
    """
    source = Path(source)
    payload = Path(payload)
    shards, located, sharded = _read_weights(source)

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
        destination = payload / shard.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        total_size += _write_shard(shard, tensors, destination)
        written.append(shard.name)
        weight_map.update({t.name: shard.name for t in tensors})

    if sharded:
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
