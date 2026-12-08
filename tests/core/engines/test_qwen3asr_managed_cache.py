"""Qwen3-ASR の正本が **models_root の flattened dir** に置かれ、そこからロードされること
(Issue #428 → #456)。

production の経路::

    <models_root>/Qwen--Qwen3-ASR-0.6B-hf/       # 正本 (重み + tokenizer + livecap-manifest.json)
      ← legacy_model_layouts.migrate_dir()        # 旧配置 (0.2.0 hub snapshot + marker) があれば取り込む
      ← hf_cache.fetch_repo_dir()                 # 無ければ staging (<cache_root>/downloads/…) 経由で取得
      → AutoProcessor / Qwen3ASRForConditionalGeneration.from_pretrained(<正本 dir>)  (transformers 本体、#471)

固定する契約:

* ``snapshot_download`` は ``local_dir=<cache_root>/downloads/<name>/download`` +
  ``cache_dir=<cache_root>/huggingface/hub`` (transient lookup) + ``max_workers=1`` で呼ぶ。
  既定 HF cache (``HF_HUB_CACHE``) には何も書かない
* ``from_pretrained`` へ渡るのは **repo ID ではなく正本 dir** — repo ID を渡すと model /
  processor が既定 HF cache へ行く
* cache hit は **manifest の全ファイルがサイズ一致で実在**するときだけ。「非空 dir」は hit にしない。
  manifest 無しでも必要ファイルが揃う dir はその場で採用 (adopt) して再取得しない
* 旧 0.2.0 配置 (``<cache_root>/huggingface/hub/models--…`` + ``*.marker``) は cold load で
  取り込み、取り込み後に消す (二重保持の解消、再ダウンロード無し)
* 取得失敗時に正本を作らない (staging は resume 用に残す)。ロード失敗時は manifest を無効化
  して次回再取得する (self-heal)
* ``models_root`` に transient (``.cache`` / ``*.metadata`` / ``*.lock`` / ``*.incomplete``) を
  残さない (``model_root_sentinels`` の teardown)
* ``HF_HOME`` / ``HF_HUB_CACHE`` を書き換えない
* 0.1.0 が既定 HF cache (root の**外**) に落とした snapshot は cold load で **copy** して取り込み、
  外は 1 byte も変えない (#453)

* 以前の非 ``-hf`` 版 (0.3.0 の正本 ``Qwen--Qwen3-ASR-0.6B``、0.2.0 の hub snapshot、0.1.0 の
  既定 HF cache) は、重みを再ダウンロードせずに ``-hf`` の正本へ変換する (#471)。``-hf`` の repo
  からは config 類だけを取る。変換できなければ ``-hf`` を download する
* 変換した重みは、一覧が既知の一覧と一致するときだけ正本にする (PR #527 レビュー)。tensor が欠けた
  重み・別の大きさのモデルの重みは正本にしない
* root の中の元を消すのは、``-hf`` の正本を **disk から実際にロードできた後**だけ (root の外は消さない)。
  config / tokenizer / processor が読めない、重みが model と対応しない、などでロードに失敗したら元を
  残し、次のロードで元から変換し直す。memory cache から返したロードでは消さない
* 同じモデルを同時にロードしても、config 類の置き場を互いに消さない (置き場の作成・コピー・削除は
  正本の lock の中)

ネットワークもモデルも使わない。``snapshot_download`` と transformers の Qwen3-ASR は差し替える。
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from livecap_cli.engines import model_store as ms
from livecap_cli.engines.model_memory_cache import ModelMemoryCache
from livecap_cli.resources import _reset_resources_for_tests
from tests.core.model_root_fixtures import (
    FakeSnapshotDownloadLocalDir,
    file_fingerprints,
    hf_qwen3asr_weights,
    non_hf_qwen3asr_files,
    non_hf_qwen3asr_weights,
    sharded_safetensors,
    use_fixture_qwen3asr_weights,
    write_hub_snapshot,
    write_repo_dir,
)

REPO_ID = "Qwen/Qwen3-ASR-0.6B-hf"
DEST_NAME = "Qwen--Qwen3-ASR-0.6B-hf"
#: 実 repo (``-hf``) と同じ顔ぶれ (README / .gitattributes は取らない)。
REPO_FILES = {
    "config.json": b'{"model_type": "qwen3_asr"}',
    "generation_config.json": b'{"do_sample": false}',
    "model.safetensors": b"w" * 512,
    "tokenizer_config.json": b"{}",
    "tokenizer.json": b"{}",
    "processor_config.json": b"{}",
    "chat_template.jinja": b"{{ messages }}",
    "README.md": b"# readme",
    ".gitattributes": b"*.safetensors filter=lfs",
}
MODEL_FILES = {k: v for k, v in REPO_FILES.items() if k not in ("README.md", ".gitattributes")}


@pytest.fixture
def managed(model_root_sentinels, monkeypatch):
    """root を tmp へ (sentinel 付き)、transformers の Qwen3-ASR を差し替える。"""
    roots = model_root_sentinels
    ModelMemoryCache.clear()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoProcessor = MagicMock(name="AutoProcessor")
    fake_transformers.Qwen3ASRForConditionalGeneration = MagicMock(name="Qwen3ASRForConditionalGeneration")
    fake_transformers.Qwen3ASRForConditionalGeneration.from_pretrained.return_value = (
        MagicMock(name="loaded_model"),
        {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": []},
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    with patch("livecap_cli.engines.qwen3asr_engine.check_qwen3asr_availability", return_value=True):
        yield types.SimpleNamespace(
            models_root=roots.models_root,
            cache_root=roots.cache_root,
            default_hub=roots.default_hub,
            staging_root=roots.staging_root,
            hub_root=roots.hub_root,
            external_hub=roots.external_hub,
            destination=roots.models_root / DEST_NAME,
            from_pretrained=fake_transformers.Qwen3ASRForConditionalGeneration.from_pretrained,
            processor_from_pretrained=fake_transformers.AutoProcessor.from_pretrained,
        )
    _reset_resources_for_tests()
    ModelMemoryCache.clear()


def _engine():
    from livecap_cli.engines.qwen3asr_engine import Qwen3ASREngine

    return Qwen3ASREngine(device="cpu")


def _fake(**kwargs) -> FakeSnapshotDownloadLocalDir:
    return FakeSnapshotDownloadLocalDir(files=REPO_FILES, **kwargs)


def _load_with(fake):
    with patch("huggingface_hub.snapshot_download", fake):
        engine = _engine()
        engine.load_model()
    return engine


def _manifest(managed) -> ms.Manifest:
    manifest = ms.validate_repo_dir(managed.destination, repo_id=REPO_ID)
    assert manifest is not None, "正本 dir が manifest 込みで揃っていない"
    return manifest


class TestColdCache:
    def test_downloads_via_staging_into_models_root(self, managed):
        fake = _fake()

        _load_with(fake)

        (call,) = fake.calls
        assert call["repo_id"] == REPO_ID
        assert Path(call["local_dir"]) == managed.staging_root / DEST_NAME / "download", "staging は cache_root 側"
        assert Path(call["cache_dir"]) == managed.hub_root, "lookup 先も管理 cache (既定 HF cache へ落とさない)"
        assert call["max_workers"] == 1, "hf_hub の symlink 判定 race (huggingface_hub#4915) の回避"
        assert "README.md" in call["ignore_patterns"] and ".gitattributes" in call["ignore_patterns"]
        assert "local_files_only" not in call, "offline は HF_HUB_OFFLINE に任せる"
        assert managed.destination.is_dir()
        assert not (managed.staging_root / DEST_NAME).exists(), "成功後は staging を消す"
        assert not any(managed.default_hub.iterdir())

    def test_manifest_lists_model_files_only(self, managed):
        _load_with(_fake())

        manifest = _manifest(managed)
        assert manifest.source == "download"
        assert sorted(f.path for f in manifest.files) == sorted(MODEL_FILES)
        assert manifest.commit_sha == "c" * 40
        assert not (managed.destination / ".cache").exists(), "HF の管理メタデータを正本へ持ち込まない"

    def test_from_pretrained_receives_models_root_dir_not_repo_id(self, managed):
        _load_with(_fake())

        managed.from_pretrained.assert_called_once()
        (target,), kwargs = managed.from_pretrained.call_args
        assert target != REPO_ID, "repo ID を渡すと既定 HF cache へ行く"
        assert Path(target) == managed.destination
        assert Path(target).is_relative_to(managed.models_root), "正本は models_root 配下"
        assert not Path(target).is_relative_to(managed.cache_root), "cache_root は一時 (消しても良い) 領域"
        assert kwargs == {"device_map": "cpu", "dtype": "float32", "output_loading_info": True}
        managed.processor_from_pretrained.assert_called_once_with(str(managed.destination))

    def test_environment_is_not_rewritten(self, managed):
        _load_with(_fake())

        assert os.environ["HF_HUB_CACHE"] == str(managed.default_hub)
        assert os.environ["HF_HUB_OFFLINE"] == "1"


class TestCacheHit:
    def test_valid_manifest_skips_download(self, managed):
        write_repo_dir(managed.destination, MODEL_FILES, repo_id=REPO_ID)
        fake = _fake(fail=AssertionError("cache hit なので呼ばれてはならない"))

        _load_with(fake)

        assert fake.calls == []
        (target,), _ = managed.from_pretrained.call_args
        assert Path(target) == managed.destination

    def test_complete_dir_without_manifest_is_adopted(self, managed):
        """manifest だけ無い (別プロセス / 手動配置) → その場で採用し、再取得しない。"""
        write_repo_dir(managed.destination, MODEL_FILES, repo_id=REPO_ID, with_manifest=False)
        fake = _fake(fail=AssertionError("adopt できるので呼ばれてはならない"))

        _load_with(fake)

        assert fake.calls == []
        assert _manifest(managed).source == "adopted"

    def test_missing_weights_is_not_a_hit(self, managed):
        """config.json はあるが manifest に記録した重みが欠ける → miss → 再取得。"""
        write_repo_dir(managed.destination, MODEL_FILES, repo_id=REPO_ID)
        (managed.destination / "model.safetensors").unlink()
        fake = _fake()

        _load_with(fake)

        assert len(fake.calls) == 1
        assert (managed.destination / "model.safetensors").stat().st_size == 512
        assert _manifest(managed).source == "download"

    def test_size_mismatch_is_not_a_hit(self, managed):
        """ファイルは全部あるが size が manifest と違う (途中で切れた) → miss。"""
        write_repo_dir(managed.destination, MODEL_FILES, repo_id=REPO_ID)
        (managed.destination / "model.safetensors").write_bytes(b"w" * 100)
        fake = _fake()

        _load_with(fake)

        assert len(fake.calls) == 1

    def test_non_empty_dir_without_required_files_is_not_a_hit(self, managed):
        """「非空 dir」では hit にしない (#456 の中心的な規則)。"""
        managed.destination.mkdir(parents=True)
        (managed.destination / "config.json").write_text("{}", encoding="utf-8")
        assert not _engine()._is_model_cached(managed.destination)
        fake = _fake()

        _load_with(fake)

        assert len(fake.calls) == 1
        assert _manifest(managed) is not None

    def test_manifest_for_another_repo_is_not_a_hit(self, managed):
        write_repo_dir(managed.destination, MODEL_FILES, repo_id="Qwen/Qwen3-ASR-1.7B-hf")

        assert not _engine()._is_model_cached(managed.destination)

    def test_previous_non_hf_dir_is_not_used_as_is(self, managed):
        """非 ``-hf`` の形式ではない旧 dir (変換できない) は ``-hf`` の正本として使わない (#471)。``-hf`` を
        取得してロードできた後は、旧 dir は二重保持なので消す。"""
        previous = managed.models_root / "Qwen--Qwen3-ASR-0.6B"
        write_repo_dir(previous, {"config.json": b"{}", "model.safetensors": b"o" * 64}, repo_id="Qwen/Qwen3-ASR-0.6B")
        fake = _fake()

        _load_with(fake)

        (call,) = fake.calls
        assert "allow_patterns" not in call, "変換できる形ではないので config も取らず、-hf を丸ごと取得する"
        (target,), _ = managed.from_pretrained.call_args
        assert Path(target) == managed.destination
        assert (managed.destination / "model.safetensors").read_bytes() == REPO_FILES["model.safetensors"]
        assert not previous.exists()

NON_HF_REPO = "Qwen/Qwen3-ASR-0.6B"
NON_HF_DIR = "Qwen--Qwen3-ASR-0.6B"


def _real_known_weights() -> dict:
    from livecap_cli.engines.qwen3asr_checkpoint import KNOWN_WEIGHTS

    return dict(KNOWN_WEIGHTS)


#: 差し替える前の、本物の既知の重みの一覧 (import 時点の値)
REAL_KNOWN_WEIGHTS = _real_known_weights()


class _ConfigFetchFails(FakeSnapshotDownloadLocalDir):
    """config 類の取得 (``allow_patterns`` 付き) だけ失敗し、``-hf`` 本体の download は通る。"""

    def __call__(self, repo_id, **kwargs):
        if kwargs.get("allow_patterns") is not None:
            self.calls.append({"repo_id": repo_id, **kwargs})
            raise OSError("offline")
        return super().__call__(repo_id, **kwargs)


class TestNonHfConversion:
    """以前の非 ``-hf`` 版 (``qwen-asr`` 用) の重みを、再ダウンロードせずに ``-hf`` の正本へ変換する (#471)。

    既知の重みの一覧は fixture の重み (:func:`hf_qwen3asr_weights`) の一覧に差し替える。transformers は
    差し替えてあり、``managed.from_pretrained`` / ``managed.processor_from_pretrained`` の成否が
    「disk の正本を実際にロードできたか」になる。"""

    @pytest.fixture(autouse=True)
    def _known_weights(self, monkeypatch, tmp_path):
        use_fixture_qwen3asr_weights(monkeypatch, tmp_path, REPO_ID, "Qwen/Qwen3-ASR-1.7B-hf")

    def _config_calls(self, fake) -> list:
        from livecap_cli.engines.qwen3asr_checkpoint import CONFIG_FILES

        assert all(call["allow_patterns"] == list(CONFIG_FILES) for call in fake.calls if "allow_patterns" in call)
        return [call for call in fake.calls if "allow_patterns" in call]

    def _assert_converted(self, managed):
        safetensors_numpy = pytest.importorskip("safetensors.numpy")

        manifest = _manifest(managed)
        assert manifest.source == "converted"
        assert sorted(f.path for f in manifest.files) == sorted(MODEL_FILES)
        for name in MODEL_FILES:
            if name != "model.safetensors":
                assert (managed.destination / name).read_bytes() == REPO_FILES[name], f"{name} は -hf の repo のもの"
        names = set(safetensors_numpy.load_file(managed.destination / "model.safetensors"))
        assert "model.language_model.embed_tokens.weight" in names
        assert not [n for n in names if n.startswith("thinker.")], "重みの名前は -hf の形"
        (target,), _ = managed.from_pretrained.call_args
        assert Path(target) == managed.destination

    def _assert_no_config_leftovers(self, managed):
        assert not (managed.staging_root / "qwen3asr-hf-config").exists(), "config の置き場を残さない"
        assert not (managed.staging_root / f"{DEST_NAME}.config").exists(), "config の取得の staging も残さない"
        assert not [p for p in managed.staging_root.iterdir() if ".convert-" in p.name]

    def test_previous_canonical_is_converted_without_downloading_the_weights(self, managed):
        previous = write_repo_dir(managed.models_root / NON_HF_DIR, non_hf_qwen3asr_files(), repo_id=NON_HF_REPO)
        fake = _fake()

        _load_with(fake)

        (call,) = self._config_calls(fake)
        assert fake.calls == [call], "重み (-hf 本体) は取得しない"
        assert call["repo_id"] == REPO_ID
        self._assert_converted(managed)
        assert not previous.exists(), "変換した正本をロードできたら旧正本は消す (二重保持の解消)"
        self._assert_no_config_leftovers(managed)

    def test_existing_hf_canonical_only_removes_the_previous_one(self, managed):
        write_repo_dir(managed.destination, MODEL_FILES, repo_id=REPO_ID)
        previous = write_repo_dir(managed.models_root / NON_HF_DIR, non_hf_qwen3asr_files(), repo_id=NON_HF_REPO)

        _load_with(_fake(fail=AssertionError("-hf の正本があるので何も取らない")))

        assert _manifest(managed).source == "download", "正本はそのまま"
        assert not previous.exists(), "-hf の正本をロードできたので消す"

    @pytest.mark.parametrize("broken", ["config", "processor", "weights"])
    def test_existing_hf_canonical_that_fails_to_load_keeps_the_previous_one(self, managed, broken):
        """レビューの再現: ``-hf`` の正本の manifest と重みの一覧は正しいが、config が読めない (ほかに
        processor の設定が読めない、重みが model と対応しない)。ロードに失敗するので元を消さない —
        消すと戻せない。正本は無効化され、次のロードで元から変換し直せる。"""
        write_repo_dir(managed.destination, {**MODEL_FILES, "model.safetensors": hf_qwen3asr_weights()}, repo_id=REPO_ID)
        previous = write_repo_dir(managed.models_root / NON_HF_DIR, non_hf_qwen3asr_files(), repo_id=NON_HF_REPO)
        snapshot = write_hub_snapshot(managed.hub_root, NON_HF_REPO, non_hf_qwen3asr_files())
        loaded = managed.from_pretrained.return_value
        if broken == "config":
            managed.from_pretrained.side_effect = OSError("config.json is not a valid JSON file")
        elif broken == "processor":
            managed.processor_from_pretrained.side_effect = OSError("Can't load feature extractor")
        else:
            managed.from_pretrained.return_value = (loaded[0], {**loaded[1], "missing_keys": ["model.language_model.norm.weight"]})

        with patch("huggingface_hub.snapshot_download", _fake(fail=AssertionError("-hf の正本があるので何も取らない"))):
            with pytest.raises((OSError, RuntimeError)):
                _engine().load_model()

        assert ms.validate_repo_dir(previous, repo_id=NON_HF_REPO) is not None and snapshot.is_dir(), "元は無傷"
        assert ms.read_manifest(managed.destination).source == ms.INVALIDATED_SOURCE

        managed.from_pretrained.side_effect = managed.processor_from_pretrained.side_effect = None
        managed.from_pretrained.return_value = loaded
        fake = _fake()

        _load_with(fake)

        assert len(self._config_calls(fake)) == len(fake.calls) == 1, "重みは取り直さず、残した元から変換する"
        self._assert_converted(managed)
        assert not previous.exists() and not snapshot.exists(), "ロードできたので消す"

    def test_converted_canonical_that_fails_to_load_keeps_the_previous_one(self, managed):
        """変換した直後の正本でも同じ: ロードできるまで元を消さない。"""
        previous = write_repo_dir(managed.models_root / NON_HF_DIR, non_hf_qwen3asr_files(), repo_id=NON_HF_REPO)
        managed.from_pretrained.side_effect = OSError("config.json is not a valid JSON file")
        fake = _fake()

        with patch("huggingface_hub.snapshot_download", fake):
            with pytest.raises(OSError, match="not a valid JSON"):
                _engine().load_model()

        assert len(self._config_calls(fake)) == len(fake.calls) == 1, "変換はした"
        assert ms.read_manifest(managed.destination).source == ms.INVALIDATED_SOURCE
        assert ms.validate_repo_dir(previous, repo_id=NON_HF_REPO) is not None, "元は無傷"
        self._assert_no_config_leftovers(managed)

    def test_memory_cache_hit_does_not_remove_the_previous_one(self, managed):
        """memory cache から返したロードは、disk の正本を読めたことにならない。"""
        from livecap_cli.engines.qwen3asr_engine import Qwen3ASRBundle

        write_repo_dir(managed.destination, MODEL_FILES, repo_id=REPO_ID)
        previous = write_repo_dir(managed.models_root / NON_HF_DIR, non_hf_qwen3asr_files(), repo_id=NON_HF_REPO)
        engine = _engine()
        cache_key = f"qwen3asr_{engine.model_name.replace('/', '_')}_{engine.torch_device}_{engine.dtype}"
        ModelMemoryCache.set(cache_key, Qwen3ASRBundle(model=MagicMock(), processor=MagicMock()), strong=True)

        with patch("huggingface_hub.snapshot_download", _fake(fail=AssertionError("hit"))):
            engine.load_model()

        managed.from_pretrained.assert_not_called()
        assert ms.validate_repo_dir(previous, repo_id=NON_HF_REPO) is not None

    def test_weights_missing_a_tensor_are_not_published(self, managed):
        """レビューの再現: 埋め込みだけを持つ、形式上は正しい safetensors。``-hf`` の正本にしない
        (``-hf`` を download する)。"""
        embed_only = {name: spec for name, spec in non_hf_qwen3asr_weights().items() if name == "thinker.model.embed_tokens.weight"}
        previous = write_repo_dir(managed.models_root / NON_HF_DIR, non_hf_qwen3asr_files(weights=embed_only), repo_id=NON_HF_REPO)
        fake = _fake()

        _load_with(fake)

        assert len(self._config_calls(fake)) == 1 and len(fake.calls) == 2, "変換を公開せず、-hf を download する"
        assert _manifest(managed).source == "download"
        assert (managed.destination / "model.safetensors").read_bytes() == REPO_FILES["model.safetensors"]
        assert not previous.exists(), "download した -hf をロードできたので、使えない元は消す"
        self._assert_no_config_leftovers(managed)

    def test_weights_missing_a_tensor_are_kept_when_the_hf_download_fails(self, managed):
        """変換を公開せず、``-hf`` も取れなかったら、何も消さない。"""
        embed_only = {name: spec for name, spec in non_hf_qwen3asr_weights().items() if name == "thinker.model.embed_tokens.weight"}
        previous = write_repo_dir(managed.models_root / NON_HF_DIR, non_hf_qwen3asr_files(weights=embed_only), repo_id=NON_HF_REPO)

        class OnlyConfig(FakeSnapshotDownloadLocalDir):
            def __call__(self, repo_id, **kwargs):
                if kwargs.get("allow_patterns") is None:
                    raise OSError("offline")
                return super().__call__(repo_id, **kwargs)

        with patch("huggingface_hub.snapshot_download", OnlyConfig(files=REPO_FILES)):
            with pytest.raises(OSError, match="offline"):
                _engine().load_model()

        assert not managed.destination.exists(), "欠けた重みを正本にしない"
        assert ms.validate_repo_dir(previous, repo_id=NON_HF_REPO) is not None, "元は無傷"

    def test_weights_of_another_model_size_are_not_published(self, managed):
        from tests.core.model_root_fixtures import struct_floats

        other_size = {**non_hf_qwen3asr_weights(), "thinker.model.norm.weight": ("F32", (2,), struct_floats(9.0, 9.0))}
        write_repo_dir(managed.models_root / NON_HF_DIR, non_hf_qwen3asr_files(weights=other_size), repo_id=NON_HF_REPO)
        fake = _fake()

        _load_with(fake)

        assert len(fake.calls) == 2 and _manifest(managed).source == "download"
        assert (managed.destination / "model.safetensors").read_bytes() == REPO_FILES["model.safetensors"]

    def test_fixture_weights_are_not_converted_against_the_real_inventory(self, managed, monkeypatch):
        """差し替えない本物の一覧 (0.6B は 611 tensor) では、fixture の小さな重みは変換されない。"""
        from livecap_cli.engines import qwen3asr_checkpoint as ck

        monkeypatch.setitem(ck.KNOWN_WEIGHTS, REPO_ID, REAL_KNOWN_WEIGHTS[REPO_ID])
        assert ck.KNOWN_WEIGHTS[REPO_ID].tensors == 611
        write_repo_dir(managed.models_root / NON_HF_DIR, non_hf_qwen3asr_files(), repo_id=NON_HF_REPO)
        fake = _fake()

        _load_with(fake)

        assert len(fake.calls) == 2 and _manifest(managed).source == "download"
        assert (managed.destination / "model.safetensors").read_bytes() == REPO_FILES["model.safetensors"]

    def test_0_2_0_hub_snapshot_is_converted_and_removed(self, managed):
        snapshot = write_hub_snapshot(managed.hub_root, NON_HF_REPO, non_hf_qwen3asr_files())
        marker = managed.models_root / f"{NON_HF_DIR}.marker"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text('{"snapshot": "x", "files": []}', encoding="utf-8")
        fake = _fake()

        _load_with(fake)

        assert len(self._config_calls(fake)) == len(fake.calls) == 1
        self._assert_converted(managed)
        assert not snapshot.exists() and not (managed.hub_root / f"models--{NON_HF_DIR}").exists()
        assert not marker.exists()

    def test_external_cache_is_converted_and_left_untouched(self, managed):
        snapshot = write_hub_snapshot(managed.external_hub, NON_HF_REPO, non_hf_qwen3asr_files())
        before = file_fingerprints(managed.external_hub)
        fake = _fake()

        _load_with(fake)

        assert len(self._config_calls(fake)) == len(fake.calls) == 1
        self._assert_converted(managed)
        assert snapshot.is_dir() and file_fingerprints(managed.external_hub) == before, "root の外は消さない・変えない"

    def test_config_fetch_failure_falls_back_to_download(self, managed):
        previous = write_repo_dir(managed.models_root / NON_HF_DIR, non_hf_qwen3asr_files(), repo_id=NON_HF_REPO)
        snapshot = write_hub_snapshot(managed.hub_root, NON_HF_REPO, non_hf_qwen3asr_files())
        fake = _ConfigFetchFails(files=REPO_FILES)

        _load_with(fake)

        assert len(self._config_calls(fake)) == 1, "2 つ目の候補で取り直さない"
        assert len(fake.calls) == 2, "変換できないので -hf を download する"
        assert _manifest(managed).source == "download"
        assert not (managed.staging_root / "qwen3asr-hf-config").exists()
        assert not previous.exists() and not snapshot.exists(), "download した -hf をロードできたので二重保持を消す"

    def test_untied_lm_head_falls_back_to_download(self, managed):
        from tests.core.model_root_fixtures import struct_floats

        files = non_hf_qwen3asr_files(lm_head=struct_floats(1.0, 2.0, 3.0, 5.0))
        write_repo_dir(managed.models_root / NON_HF_DIR, files, repo_id=NON_HF_REPO)
        fake = _fake()

        _load_with(fake)

        assert len(self._config_calls(fake)) == 1 and len(fake.calls) == 2
        assert _manifest(managed).source == "download"
        assert (managed.destination / "model.safetensors").read_bytes() == REPO_FILES["model.safetensors"]
        self._assert_no_config_leftovers(managed)

    def test_two_loads_of_the_same_model_do_not_remove_each_others_config_dir(self, managed, monkeypatch):
        """レビューの再現: A の変換が失敗 → B が lock を取って config を用意 → A が置き場を消す、の順で B の
        コピーが ``FileNotFoundError`` になっていた。置き場の作成・コピー・削除は正本の lock の中で終える。

        A の片付けを「B が config を取り終えるまで」待たせて、この順を作る。lock の中で片付ける実装では B は
        lock を待っているので取り終えず、A は待ち切ってから消す (B はその後で自分の置き場を作る)。
        """
        from filelock import FileLock, Timeout

        from livecap_cli.engines import hf_cache, qwen3asr_engine

        write_repo_dir(managed.models_root / NON_HF_DIR, non_hf_qwen3asr_files(), repo_id=NON_HF_REPO)
        config_dir = managed.staging_root / "qwen3asr-hf-config" / f"{DEST_NAME}.config"
        a_in_convert, b_started, b_fetched = threading.Event(), threading.Event(), threading.Event()
        removed_inside_lock: list[bool] = []
        real_convert, real_fetch, real_rmtree = qwen3asr_engine.convert_checkpoint, hf_cache.fetch_repo_dir, shutil.rmtree

        def convert(source, payload, *, config_dir):
            if threading.current_thread().name == "A":
                a_in_convert.set()
                assert b_started.wait(10)
                raise OSError("A の変換は失敗する")
            return real_convert(source, payload, config_dir=config_dir)

        def fetch(*args, **kwargs):
            result = real_fetch(*args, **kwargs)
            if threading.current_thread().name == "B":
                b_fetched.set()
            return result

        def rmtree(path, *args, **kwargs):
            if Path(path) == config_dir:
                if threading.current_thread().name == "A":
                    b_fetched.wait(0.5)
                lock = FileLock(str(ms.model_lock_path(managed.staging_root, managed.destination)))
                try:
                    lock.acquire(timeout=0)
                except Timeout:
                    removed_inside_lock.append(True)
                else:
                    lock.release()
                    removed_inside_lock.append(False)
            return real_rmtree(path, *args, **kwargs)

        monkeypatch.setattr(qwen3asr_engine, "convert_checkpoint", convert)
        monkeypatch.setattr(hf_cache, "fetch_repo_dir", fetch)
        monkeypatch.setattr(shutil, "rmtree", rmtree)
        errors: list[BaseException] = []

        def reconcile(gate: threading.Event | None) -> None:
            try:
                if gate is not None:
                    gate.set()
                _engine()._reconcile_legacy_layouts(managed.destination)
            except BaseException as exc:  # noqa: BLE001 - thread の中の失敗を main へ渡す
                errors.append(exc)

        with patch("huggingface_hub.snapshot_download", _fake()):
            a = threading.Thread(target=reconcile, args=(None,), name="A")
            b = threading.Thread(target=reconcile, args=(b_started,), name="B")
            a.start()
            assert a_in_convert.wait(10), "A が lock の中で変換を始める"
            b.start()
            a.join(30)
            b.join(30)

        assert not a.is_alive() and not b.is_alive() and errors == []
        assert _manifest(managed).source == "converted", "B は自分の config で変換できる"
        assert removed_inside_lock == [True, True], "config の置き場は、どちらの呼び出しも正本の lock の中で消す"
        self._assert_no_config_leftovers(managed)

    def test_1_7b_converts_its_own_previous_canonical_and_leaves_the_0_6b_one(self, managed):
        from livecap_cli.engines.engine_factory import EngineFactory

        previous_06 = write_repo_dir(managed.models_root / NON_HF_DIR, non_hf_qwen3asr_files(), repo_id=NON_HF_REPO)
        previous_17 = write_repo_dir(
            managed.models_root / "Qwen--Qwen3-ASR-1.7B", non_hf_qwen3asr_files(), repo_id="Qwen/Qwen3-ASR-1.7B"
        )
        fake = _fake()

        with patch("huggingface_hub.snapshot_download", fake):
            EngineFactory.create_engine("qwen3asr_large", device="cpu").load_model()

        (call,) = self._config_calls(fake)
        assert fake.calls == [call] and call["repo_id"] == "Qwen/Qwen3-ASR-1.7B-hf"
        destination = managed.models_root / "Qwen--Qwen3-ASR-1.7B-hf"
        assert ms.validate_repo_dir(destination, repo_id="Qwen/Qwen3-ASR-1.7B-hf").source == "converted"
        assert not previous_17.exists()
        assert ms.validate_repo_dir(previous_06, repo_id=NON_HF_REPO) is not None, "0.6B の旧正本は 0.6B のロードで扱う"


class TestLegacyMigration:
    """0.2.0 (#428) の配置 = ``<cache_root>/huggingface/hub/models--…`` + ``<models_root>/*.marker``。"""

    def _legacy_020(self, managed) -> tuple[Path, Path]:
        snapshot = write_hub_snapshot(managed.hub_root, REPO_ID, REPO_FILES)
        marker = managed.models_root / f"{DEST_NAME}.marker"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text('{"snapshot": "x", "files": []}', encoding="utf-8")
        return snapshot, marker

    def test_hub_snapshot_is_migrated_without_download(self, managed):
        snapshot, marker = self._legacy_020(managed)
        fake = _fake(fail=AssertionError("旧配置から取り込めるので再ダウンロードしない"))

        _load_with(fake)

        assert fake.calls == []
        manifest = _manifest(managed)
        assert manifest.source == "migrated"
        assert sorted(f.path for f in manifest.files) == sorted(MODEL_FILES), "README 等は取り込まない"
        assert (managed.destination / "model.safetensors").read_bytes() == REPO_FILES["model.safetensors"]
        (target,), _ = managed.from_pretrained.call_args
        assert Path(target) == managed.destination

    def test_legacy_copies_are_removed_after_successful_publish(self, managed):
        snapshot, marker = self._legacy_020(managed)

        _load_with(_fake(fail=AssertionError("hit")))

        assert not snapshot.exists() and not (managed.hub_root / f"models--{DEST_NAME}").exists()
        assert not marker.exists(), "marker は正本が確定したら不要"

    def test_cache_hit_still_removes_duplicate_legacy_copies(self, managed):
        """正本が既に valid (hit) でも、同じ repo の旧配置 (二重保持) は消す — 旧配置の整理は
        download phase ではなく cache 判定の前 (``_reconcile_legacy_layouts``) で毎回行う。"""
        write_repo_dir(managed.destination, MODEL_FILES, repo_id=REPO_ID)
        snapshot, marker = self._legacy_020(managed)

        _load_with(_fake(fail=AssertionError("hit")))

        assert _manifest(managed).source == "download", "正本はそのまま"
        assert not snapshot.exists() and not marker.exists()

    def test_incomplete_legacy_snapshot_is_left_alone_and_download_runs(self, managed):
        """旧 snapshot に重みが無い (中断) → 取り込まず download。検証できない旧側は消さず、
        ``scan_legacy_layouts`` (``livecap-cli info``) に残骸として見える。"""
        from livecap_cli.engines.legacy_model_layouts import scan_legacy_layouts

        files = {k: v for k, v in REPO_FILES.items() if k != "model.safetensors"}
        snapshot = write_hub_snapshot(managed.hub_root, REPO_ID, files)
        fake = _fake()

        _load_with(fake)

        assert len(fake.calls) == 1
        assert _manifest(managed).source == "download"
        assert snapshot.is_dir(), "取り込めなかった旧配置は消さない (検証していないものは消さない)"
        assert [p for p, _ in scan_legacy_layouts(managed.models_root, managed.cache_root)] == [
            managed.hub_root / f"models--{DEST_NAME}"
        ]

    def test_load_failure_leaves_broken_dir_quarantined_on_refetch(self, managed):
        """self-heal 後の再取得で、壊れた旧正本は消さず ``<name>.invalid-*`` へ隔離される。"""
        write_repo_dir(managed.destination, MODEL_FILES, repo_id=REPO_ID)
        ms.invalidate_manifest(managed.destination, reason="test")

        _load_with(_fake())

        quarantined = [p for p in managed.models_root.iterdir() if p.name.startswith(f"{DEST_NAME}.invalid-")]
        assert len(quarantined) == 1 and (quarantined[0] / "model.safetensors").is_file()
        assert _manifest(managed).source == "download"


class TestExternalCacheAdoption:
    """0.1.0 の配置 = 既定 HF cache ``~/.cache/huggingface/hub/models--Qwen--…`` (root の外、#453)。"""

    def test_default_hf_cache_snapshot_is_copied_without_download(self, managed):
        snapshot = write_hub_snapshot(managed.external_hub, REPO_ID, REPO_FILES)
        before = file_fingerprints(managed.external_hub)
        fake = _fake(fail=AssertionError("root の外の snapshot から取り込めるので再ダウンロードしない"))

        _load_with(fake)

        assert fake.calls == []
        manifest = _manifest(managed)
        assert manifest.source == "migrated"
        assert sorted(f.path for f in manifest.files) == sorted(MODEL_FILES)
        assert snapshot.is_dir() and file_fingerprints(managed.external_hub) == before, "外は消さない・変えない"
        (target,), _ = managed.from_pretrained.call_args
        assert Path(target) == managed.destination

    def test_in_root_legacy_wins_over_the_external_cache(self, managed):
        inside = write_hub_snapshot(managed.hub_root, REPO_ID, {**REPO_FILES, "model.safetensors": b"inside" * 64})
        write_hub_snapshot(managed.external_hub, REPO_ID, {**REPO_FILES, "model.safetensors": b"outside" * 64})
        before = file_fingerprints(managed.external_hub)

        _load_with(_fake(fail=AssertionError("hit")))

        assert (managed.destination / "model.safetensors").read_bytes() == b"inside" * 64
        assert not inside.exists() and file_fingerprints(managed.external_hub) == before


class TestFailure:
    def test_failed_download_creates_no_destination(self, managed):
        fake = _fake(fail=RuntimeError("network down"))

        with patch("huggingface_hub.snapshot_download", fake):
            with pytest.raises(RuntimeError, match="network down"):
                _engine().load_model()

        assert not managed.destination.exists(), "取得に失敗した正本を作らない"
        assert (managed.staging_root / DEST_NAME / "download").is_dir(), "staging は resume 用に残す"
        managed.from_pretrained.assert_not_called()

    def test_snapshot_without_required_files_is_rejected(self, managed):
        fake = FakeSnapshotDownloadLocalDir(files={"config.json": b"{}", "README.md": b"#"})

        with patch("huggingface_hub.snapshot_download", fake):
            with pytest.raises(RuntimeError, match="必要ファイルが無い"):
                _engine().load_model()

        assert not managed.destination.exists()

    def test_load_failure_invalidates_manifest_for_self_heal(self, managed):
        """manifest に無い形で dir が壊れて from_pretrained が落ちたら manifest を消し、
        次回 load_model() で再取得できるようにする。"""
        write_repo_dir(managed.destination, MODEL_FILES, repo_id=REPO_ID)
        managed.from_pretrained.side_effect = OSError("corrupt safetensors header")

        with patch("huggingface_hub.snapshot_download", _fake(fail=AssertionError("hit なので呼ばれない"))):
            with pytest.raises(OSError, match="corrupt"):
                _engine().load_model()

        assert ms.validate_repo_dir(managed.destination) is None, "manifest が残ると永久に skip して落ち続ける"
        assert ms.read_manifest(managed.destination).source == ms.INVALIDATED_SOURCE
        assert not _engine()._is_model_cached(managed.destination)

        managed.from_pretrained.side_effect = None
        fake = _fake()
        _load_with(fake)
        assert len(fake.calls) == 1, "次回は再取得する (壊れた内容を adopt で再採用しない)"
        assert _manifest(managed).source == "download"


class TestRemovedApi:
    def test_huggingface_cache_context_manager_is_gone(self):
        from livecap_cli.resources.model_manager import ModelManager

        assert not hasattr(ModelManager, "huggingface_cache"), (
            "HF_HOME を実行時に書き換える旧 API は効かないので削除した (#428)"
        )

    def test_marker_api_is_gone(self):
        from livecap_cli.engines import hf_cache

        for name in ("resolve_snapshot", "read_marker", "write_marker", "invalidate_marker"):
            assert not hasattr(hf_cache, name), f"{name}: marker 方式は #456 で manifest + flattened dir に置き換えた"


class TestQwen3ASRLarge:
    """``qwen3asr_large`` (Qwen3-ASR-1.7B) — 同じクラスで repo だけが違う。

    ``-hf`` 版の重みは 1 ファイルだが、分割形式 (index + shard) でも正本として扱えること (#470) も
    ここで固定する。
    """

    REPO_17B = "Qwen/Qwen3-ASR-1.7B-hf"
    DEST_17B = "Qwen--Qwen3-ASR-1.7B-hf"
    SHARDS = {"model-00001-of-00002.safetensors": b"a" * 256, "model-00002-of-00002.safetensors": b"b" * 128}
    FILES_17B = {
        "config.json": b'{"model_type": "qwen3_asr"}',
        **sharded_safetensors(SHARDS),
        "generation_config.json": b"{}",
        "tokenizer_config.json": b"{}",
        "tokenizer.json": b"{}",
        "processor_config.json": b"{}",
        "chat_template.jinja": b"{{ messages }}",
        "README.md": b"# readme",
    }

    def _engine(self):
        from livecap_cli.engines.engine_factory import EngineFactory

        return EngineFactory.create_engine("qwen3asr_large", device="cpu")

    def test_metadata_selects_the_1_7b_repo_and_its_own_engine_id(self):
        engine = self._engine()

        assert engine.model_name == self.REPO_17B
        assert engine.engine_name == "qwen3asr_large", "VAD preset / metadata は engine ID 単位"

    def test_cold_load_publishes_all_shards_and_loads_the_local_dir(self, managed):
        fake = FakeSnapshotDownloadLocalDir(files=self.FILES_17B)

        with patch("huggingface_hub.snapshot_download", fake):
            self._engine().load_model()

        (call,) = fake.calls
        assert call["repo_id"] == self.REPO_17B
        destination = managed.models_root / self.DEST_17B
        manifest = ms.validate_repo_dir(destination, repo_id=self.REPO_17B, required=("config.json", "model.safetensors"))
        assert manifest is not None
        assert set(self.SHARDS) <= {f.path for f in manifest.files}
        assert "README.md" not in {f.path for f in manifest.files}
        (target,), _ = managed.from_pretrained.call_args
        assert Path(target) == destination

    def test_a_dir_missing_a_shard_is_not_a_hit(self, managed):
        files = {k: v for k, v in self.FILES_17B.items() if k not in ("README.md", "model-00002-of-00002.safetensors")}
        write_repo_dir(managed.models_root / self.DEST_17B, files, repo_id=self.REPO_17B)
        fake = FakeSnapshotDownloadLocalDir(files=self.FILES_17B)

        with patch("huggingface_hub.snapshot_download", fake):
            self._engine().load_model()

        assert len(fake.calls) == 1, "shard が欠けた正本は hit にせず取り直す"
        assert ms.validate_repo_dir(managed.models_root / self.DEST_17B, repo_id=self.REPO_17B, required=("model.safetensors",)) is not None

    def test_does_not_share_the_0_6b_model_dir(self, managed):
        write_repo_dir(managed.destination, MODEL_FILES, repo_id=REPO_ID)  # 0.6B の正本
        fake = FakeSnapshotDownloadLocalDir(files=self.FILES_17B)

        with patch("huggingface_hub.snapshot_download", fake):
            self._engine().load_model()

        assert len(fake.calls) == 1, "0.6B の正本を 1.7B として使わない"
        assert ms.validate_repo_dir(managed.destination, repo_id=REPO_ID) is not None, "0.6B の正本は無傷"
