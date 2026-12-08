"""ModelRoot 契約の sentinel fixture と fake (Issue #456)。engine / translation の unit test が共有する
(``tests/core/conftest.py`` が fixture として登録する)。

``model_root_sentinels`` は「設定した ModelRoot の外へモデル資産を書かない」ことを
**実 path で**固定する。

* ``HF_HUB_CACHE`` を空の tmp、``HF_HUB_OFFLINE=1``、``HF_HOME`` を sentinel へ (#428 方式)。
  env だけでなく **import 済みの ``huggingface_hub.constants`` も差し替える** (定数は import 時に
  確定するため)。production が ``cache_dir=`` を落として既定 cache へ silent fallback したら必ず落ちる
* ``LIVECAP_CORE_MODELS_DIR`` / ``LIVECAP_CORE_CACHE_DIR`` を tmp へ
* 実 ``%LOCALAPPDATA%\\whisper_s2t\\whisper_s2t\\Cache\\models`` と ``~/.cache/huggingface/hub``
  の**ファイル**一覧を before / after で比較する (開始時に dir が無ければ before は空集合 —
  テスト中に新規作成された path も検出する)。**空 dir は違反にしない** —
  ``import whisper_s2t`` は upstream の ``os.makedirs`` で空 dir を必ず作る (#430)。
  ``platformdirs`` は Windows で ``SHGetKnownFolderPath`` を使い ``LOCALAPPDATA`` env を
  見ないので、env を差し替える方式では捕まえられない (#430 実測) — だから実 path を見る
* teardown で models_root 内に transient (``.cache`` / ``.locks`` / ``*.lock`` /
  ``*.incomplete`` / ``*.metadata`` / ``*.part``) が無いこと、``HF_HUB_CACHE`` が空のままで
  あることを assert する
* root の外の旧 cache (``legacy_model_layouts.external_hub_roots``、#453) は tmp の
  ``external_hub`` / ``external_whisper`` へ pin する。テストはそこへ hub 階層を seed して
  「copy で取り込む・元は変えない」を固定する。実 path (上の before / after) は見に行かない。
  teardown で外の tmp に transient / manifest (production が書いた痕跡) が無いことを assert する
"""

from __future__ import annotations

import fnmatch
import hashlib
import io
import json
import os
import struct
import tarfile
import types
from pathlib import Path

import pytest

from livecap_cli.engines import legacy_model_layouts, model_store
from livecap_cli.engines.model_store import MANIFEST_NAME, TRANSIENT_MARKERS, TRANSIENT_SUFFIXES
from livecap_cli.resources import _reset_resources_for_tests

FAKE_COMMIT = "c" * 40


class FakeSnapshotDownloadLocalDir:
    """``huggingface_hub.snapshot_download(local_dir=...)`` の代役 (ネットワーク無し)。

    実 library (1.x) と同じ配置で ``local_dir`` へ本体と
    ``.cache/huggingface/download/<name>.metadata`` (commit_hash / etag / timestamp の 3 行) を書く。
    ``allow_patterns`` / ``ignore_patterns`` を fnmatch で適用する。``fail`` を渡すと
    1 ファイル目の ``.incomplete`` を残して例外を投げる (中断の再現)。
    """

    def __init__(self, *, fail: Exception | None = None, files: dict | None = None):
        self.calls: list[dict] = []
        self.fail = fail
        self.files = dict(files or {})

    def __call__(self, repo_id, **kwargs):
        self.calls.append({"repo_id": repo_id, **kwargs})
        local_dir = Path(kwargs["local_dir"])
        meta = local_dir / ".cache" / "huggingface" / "download"
        meta.mkdir(parents=True, exist_ok=True)
        (local_dir / ".cache" / "huggingface" / ".gitignore").write_text("*", encoding="utf-8")
        allow = kwargs.get("allow_patterns")
        ignore = kwargs.get("ignore_patterns") or []
        for name, body in self.files.items():
            if allow is not None and not any(fnmatch.fnmatch(name, p) for p in allow):
                continue
            if any(fnmatch.fnmatch(name, p) for p in ignore):
                continue
            if self.fail is not None:
                (local_dir / f"{name}.incomplete").write_bytes(body[: len(body) // 2])
                raise self.fail
            (local_dir / name).write_bytes(body)
            (meta / f"{name}.metadata").write_text(f'{FAKE_COMMIT}\n"etag-{name}"\n0.0\n', encoding="utf-8")
        return str(local_dir)


def nemo_bytes(tag: str = "model", *, first_member: str = "./model_config.yaml", tar_format: int = tarfile.PAX_FORMAT) -> bytes:
    """本物の tar (``.nemo`` の形) を返す。``tag`` で中身が変わるので、テストがファイルを見分けられる。

    ``model_store.validate_model_file`` は tar の識別子 (offset 257 の ``ustar``) で判定するので、
    先頭が ``./.`` の偽データは通らない (#477)。``first_member`` / ``tar_format`` で実物の違い
    (parakeet_ja は GNU 形式で最初のメンバーが ``./<hash>_tokenizer.model``) を再現できる。
    mtime 等は固定なので、同じ引数なら同じ bytes になる。
    """
    data = tag.encode("utf-8")
    info = tarfile.TarInfo(first_member)
    info.size = len(data)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tar_format) as tar:
        tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def sharded_safetensors(shards: dict, *, index_name: str = "model.safetensors.index.json") -> dict:
    """HF の分割重み (``model.safetensors.index.json`` + shard 群) を ``{name: bytes}`` で返す。

    index の ``weight_map`` は**実在する shard を指す**本物の形にする。``b"{}"`` のような空の
    index は ``model_store.missing_required`` が「shard が確認できない」として弾く (#470)。
    """
    weight_map = {f"layer.{i}.weight": name for i, name in enumerate(shards)}
    index = json.dumps({"metadata": {"total_size": sum(len(b) for b in shards.values())}, "weight_map": weight_map})
    return {index_name: index.encode("utf-8"), **shards}


def safetensors_bytes(tensors: dict) -> bytes:
    """本物の safetensors ファイルの byte 列。``tensors`` は ``{name: (dtype, shape, data bytes)}``。

    data は ``tensors`` の順に詰め、header は 8 byte 境界まで空白で埋める (safetensors の仕様)。
    """
    header: dict = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    encoded = json.dumps(header).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded)) + encoded + b"".join(data for _, _, data in tensors.values())


#: 非 ``-hf`` の Qwen3-ASR の config (``thinker_config`` を持つ、#471)
NON_HF_QWEN3ASR_CONFIG = b'{"model_type": "qwen3_asr", "thinker_config": {"text_config": {"tie_word_embeddings": true}}}'


def non_hf_qwen3asr_weights(*, lm_head: bytes | None = None) -> dict:
    """非 ``-hf`` の Qwen3-ASR の重みの最小の形 (:func:`safetensors_bytes` に渡す ``{name: (dtype, shape, data)}``)。"""
    embed = struct_floats(1.0, 2.0, 3.0, 4.0)
    return {
        "thinker.audio_tower.conv2d1.weight": ("F32", (2,), struct_floats(0.5, -0.5)),
        "thinker.audio_tower.layers.0.fc1.bias": ("F32", (1,), struct_floats(0.25)),
        "thinker.audio_tower.proj1.weight": ("F32", (2,), struct_floats(1.5, 2.5)),
        "thinker.audio_tower.proj2.bias": ("F32", (1,), struct_floats(3.5)),
        "thinker.model.embed_tokens.weight": ("F32", (2, 2), embed),
        "thinker.lm_head.weight": ("F32", (2, 2), embed if lm_head is None else lm_head),
        "thinker.model.layers.0.self_attn.q_proj.weight": ("F32", (1,), struct_floats(7.0)),
        "thinker.model.norm.weight": ("F32", (1,), struct_floats(9.0)),
    }


def non_hf_qwen3asr_files(*, lm_head: bytes | None = None, weights: dict | None = None) -> dict:
    """非 ``-hf`` の Qwen3-ASR の正本 (0.3.0) の最小の形。重みは F32 の小さな tensor。

    ``lm_head`` を渡すと出力層をその byte 列にする (既定は埋め込みと同じ = 共有)。``weights`` を渡すと
    重みをそれにする (tensor を欠かす、shape を変える、など)。
    """
    return {
        "config.json": NON_HF_QWEN3ASR_CONFIG,
        "model.safetensors": safetensors_bytes(non_hf_qwen3asr_weights(lm_head=lm_head) if weights is None else weights),
        "tokenizer_config.json": b"{}",
        "preprocessor_config.json": b"{}",
    }


def hf_qwen3asr_tensors() -> dict:
    """:func:`non_hf_qwen3asr_weights` を ``-hf`` の形式にしたもの (:func:`safetensors_bytes` に渡す形)。

    名前の付け替えは本体の :func:`qwen3asr_checkpoint.hf_weight_name` と同じ表で行う (出力層は ``-hf`` では
    持たない)。
    """
    from livecap_cli.engines.qwen3asr_checkpoint import hf_weight_name

    return {hf_weight_name(name): spec for name, spec in non_hf_qwen3asr_weights().items() if name != "thinker.lm_head.weight"}


def hf_qwen3asr_weights() -> bytes:
    """:func:`non_hf_qwen3asr_files` の重みを ``-hf`` の形式へ変換したもの (``model.safetensors`` の byte 列)。

    ``-hf`` の正本を「重みが model として使える」形で置くテスト用。
    """
    return safetensors_bytes(hf_qwen3asr_tensors())


def use_fixture_qwen3asr_weights(monkeypatch, tmp_path: Path, *repo_ids: str) -> None:
    """``repo_ids`` の既知の重みの一覧 (``qwen3asr_checkpoint.KNOWN_WEIGHTS``) を、:func:`hf_qwen3asr_weights`
    の一覧に差し替える。本物の一覧 (0.6B は 611 tensor) の重みはテストで作れないため。"""
    from livecap_cli.engines import qwen3asr_checkpoint as ck

    directory = tmp_path / "fixture-qwen3asr-weights"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.safetensors").write_bytes(hf_qwen3asr_weights())
    inventory = ck.weight_inventory(directory)
    for repo_id in repo_ids:
        monkeypatch.setitem(ck.KNOWN_WEIGHTS, repo_id, inventory)


def struct_floats(*values: float) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def write_repo_dir(destination: Path, files: dict, *, repo_id: str, variant: str | None = None, with_manifest: bool = True) -> Path:
    """正本の flattened dir を直接作る (cache hit / 破損の前提を作るための helper)。"""
    destination.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (destination / name).parent.mkdir(parents=True, exist_ok=True)
        (destination / name).write_bytes(body if isinstance(body, bytes) else body.encode("utf-8"))
    if with_manifest:
        manifest = model_store.build_manifest_from_dir(destination, repo_id=repo_id, variant=variant, source="download")
        model_store.write_manifest(destination, manifest)
    return destination


def write_hub_snapshot(
    hub_root: Path, repo_id: str, files: dict, *, sha: str = FAKE_COMMIT, symlink_blobs: bool = False
) -> Path:
    """0.2.0 の管理 HF cache 階層 (``models--<org>--<name>/refs/main`` + ``snapshots/<sha>/``) を作る。

    ``symlink_blobs=True`` は **symlink が使える環境の本物の hub と同じ形** — 中身は
    ``blobs/<hash>`` に置き、``snapshots/<sha>/<name>`` はそこへの相対 symlink にする。symlink を
    作れない環境 (特権の無い Windows) では呼んだテストを skip する。
    """
    repo = hub_root / ("models--" + repo_id.replace("/", "--"))
    (repo / "refs").mkdir(parents=True, exist_ok=True)
    (repo / "refs" / "main").write_text(sha, encoding="utf-8")
    snapshot = repo / "snapshots" / sha
    snapshot.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not symlink_blobs:
            target.write_bytes(data)
            continue
        blob = repo / "blobs" / hashlib.sha256(data).hexdigest()
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(data)
        symlink_or_skip(Path(os.path.relpath(blob, target.parent)), target)
    return snapshot


def symlink_or_skip(target: Path, link: Path) -> None:
    """``link -> target`` の symlink を作る。作れない環境 (特権の無い Windows) では skip する。"""
    try:
        os.symlink(target, link)
    except OSError as exc:
        pytest.skip(f"symlink を作れない環境: {exc}")


def _external_model_dirs() -> list[Path]:
    """設定した root の外で、モデルが落ちてはならない実 path。

    **存在しないものも返す** — fixture 開始時に無かった dir がテスト中に新規作成されるのが
    まさに検出したい違反で、存在するものだけを見ると見逃す (PR #457 レビュー HIGH)。
    """
    candidates = [Path.home() / ".cache" / "huggingface" / "hub"]
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "whisper_s2t" / "whisper_s2t" / "Cache" / "models")
    return candidates


def file_fingerprints(root: Path) -> dict[str, tuple[int, int]]:
    """``root`` 配下の全ファイルの (size, mtime_ns)。「root の外の cache は 1 byte も変えない」の比較用。"""
    if not root.is_dir():
        return {}
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file() or p.is_symlink()
    }


def _file_listing(root: Path) -> set[str]:
    """``root`` 配下の**ファイル**一覧 (相対)。dir が無ければ空集合。"""
    if not root.is_dir():
        return set()
    try:
        return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    except OSError:
        return set()


def _pin_huggingface_hub_constants(monkeypatch, default_hub: Path) -> None:
    """``huggingface_hub`` は **import 時**に ``HF_HUB_CACHE`` / ``HF_HUB_OFFLINE`` を定数へ確定する
    (#428 で実測)。pytest collection の時点で import 済みなら env の差し替えは効かないので、
    定数そのものも差し替える。``snapshot_download`` / ``hf_hub_download`` は呼び出し時に
    ``constants.HF_HUB_CACHE`` / ``constants.HF_HUB_OFFLINE`` を読むので、これで
    「``cache_dir=`` を落として既定 cache へ silent fallback」は空 cache + offline で必ず落ちる。
    """
    try:
        import huggingface_hub.constants as hf_constants
    except ImportError:  # pragma: no cover - huggingface_hub は必須依存
        return
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(default_hub), raising=False)
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True, raising=False)
    monkeypatch.setattr(hf_constants, "HF_HOME", str(default_hub.parent / "sentinel-hf-home"), raising=False)


def _transient_leftovers(root: Path) -> list[str]:
    hits = []
    if not root.is_dir():
        return hits
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if any(part in TRANSIENT_MARKERS for part in rel.parts) or p.name.endswith(TRANSIENT_SUFFIXES):
            hits.append(str(rel))
    return hits


@pytest.fixture
def model_root_sentinels(tmp_path, monkeypatch):
    models_root = tmp_path / "models"
    cache_root = tmp_path / "cache"
    default_hub = tmp_path / "sentinel-hf-hub"
    default_hub.mkdir()
    monkeypatch.setenv("LIVECAP_CORE_MODELS_DIR", str(models_root))
    monkeypatch.setenv("LIVECAP_CORE_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("HF_HUB_CACHE", str(default_hub))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "sentinel-hf-home"))
    _pin_huggingface_hub_constants(monkeypatch, default_hub)
    external_hub = tmp_path / "external-hf-hub"
    external_whisper = tmp_path / "external-whisper-s2t-models"
    monkeypatch.setattr(
        legacy_model_layouts,
        "external_hub_roots",
        lambda: [
            legacy_model_layouts.ExternalCacheRoot("default HF cache", external_hub),
            legacy_model_layouts.ExternalCacheRoot("whisper_s2t cache", external_whisper),
        ],
    )
    _reset_resources_for_tests()

    external = _external_model_dirs()
    before = {root: _file_listing(root) for root in external}  # 不存在なら空集合

    yield types.SimpleNamespace(
        models_root=models_root,
        cache_root=cache_root,
        default_hub=default_hub,
        staging_root=cache_root / "downloads",
        hub_root=cache_root / "huggingface" / "hub",
        external_hub=external_hub,
        external_whisper=external_whisper,
    )

    _reset_resources_for_tests()
    assert not any(default_hub.iterdir()), "既定 HF cache (HF_HUB_CACHE sentinel) に何か書かれた"
    for root in external:
        new_files = _file_listing(root) - before[root]
        assert not new_files, f"設定した root の外にモデル関連ファイルが作られた: {root}: {sorted(new_files)[:5]}"
    leftovers = _transient_leftovers(models_root)
    assert not leftovers, f"models_root に transient が残っている: {leftovers[:5]}"
    for root in (external_hub, external_whisper):
        written = _transient_leftovers(root) + [str(p.relative_to(root)) for p in root.rglob(MANIFEST_NAME)] if root.is_dir() else []
        assert not written, f"root の外の旧 cache (pin 先) に production が書いた: {root}: {written[:5]}"
