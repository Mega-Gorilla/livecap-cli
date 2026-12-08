"""``livecap_cli.engines.legacy_model_layouts`` — 旧配置から ModelRoot の正本への取り込み (Issue #456)。

engine 側のテスト (``test_*_managed_cache.py`` / ``test_nemo_download.py``) は「engine が
正しい引数で helper を呼ぶ」ことを見る。ここでは helper 自体の規則を固定する:

* 候補の順序 (0.2.0 hub → hub/transformers → 0.1.0 transformers → 0.1.0 huggingface → engine subdir)
* marker が指す snapshot > ``refs/main`` > 唯一の snapshot。特定できなければ触らない
* 実体化 (symlink は dereference) → manifest (``source="migrated"``) → publish の**後にだけ**旧側を消す
* 取り込みに失敗した候補は消さない。root の外は消さない
* ``scan_legacy_layouts`` は削除せず列挙する (``livecap-cli info``)
* root の**外** (既定 HF cache / whisper_s2t の自前 cache、#453) は候補の**最後**、copy で取り込み、
  **1 byte も変えない**。``scan_external_caches`` は cli が使う repo だけを ``adopted`` 付きで列挙する
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from livecap_cli.engines import legacy_model_layouts as legacy
from livecap_cli.engines import model_store as ms
from livecap_cli.engines.reazonspeech_cache import required_files as rz_required_files
from tests.core.model_root_fixtures import (
    file_fingerprints,
    nemo_bytes,
    sharded_safetensors,
    symlink_or_skip,
    write_hub_snapshot,
    write_repo_dir,
)

REPO = "org/model"
DEST = "org--model"
#: tests/core の autouse fixture が pin する前の実装 (実装そのものを試すテスト用)
_REAL_EXTERNAL_HUB_ROOTS = legacy.external_hub_roots
FILES = {"config.json": b"{}", "model.bin": b"w" * 64, "README.md": b"#"}
REQUIRED = ("config.json", "model.bin")
#: ``scan_external_caches`` の fixture は **production が要求する必要ファイル / variant** で作る —
#: 弱い fixture だと `adopted` の判定が engine より甘くなっても test が気付かない (PR #463 再レビュー)
NEMO_BODY = nemo_bytes("n" * 16)  # `model_store.validate_model_file` が通る本物の tar
#: Qwen3-ASR (``-hf``) の正本に要るファイル (``Qwen3ASREngine.REQUIRED_FILES``、#471)
QWEN_FILES = {
    "config.json": b"{}",
    "generation_config.json": b"{}",
    "model.safetensors": b"q" * 30,
    "tokenizer.json": b"{}",
    "tokenizer_config.json": b"{}",
    "processor_config.json": b"{}",
    "chat_template.jinja": b"{}",
}
RIVA_FILES = {
    "config.json": b"{}",
    **sharded_safetensors({"model-00001-of-00002.safetensors": b"r" * 8, "model-00002-of-00002.safetensors": b"r" * 4}),
    "tokenizer.json": b"{}",
    "tokenizer_config.json": b"{}",
}
WHISPER_FILES = {"config.json": b"{}", "model.bin": b"w" * 7, "tokenizer.json": b"{}"}
OPUS_FILES = {
    "model.bin": b"c",
    "config.json": b"{}",
    "tokenizer_config.json": b"{}",
    "vocab.json": b"{}",
    "source.spm": b"S",
    "target.spm": b"T",
}
RZ_REPO = "reazon-research/reazonspeech-k2-v2"
RZ_INT8_DIR = "reazon-research--reazonspeech-k2-v2-int8"
RZ_FLOAT32_FILES = {name: b"f" * 8 for name in rz_required_files(use_int8=False).values()}
RZ_INT8_FILES = {name: b"i" * 4 for name in rz_required_files(use_int8=True).values()}


def _write_reazonspeech(models_root, *, use_int8: bool):
    return write_repo_dir(
        models_root / (RZ_INT8_DIR if use_int8 else "reazon-research--reazonspeech-k2-v2"),
        RZ_INT8_FILES if use_int8 else RZ_FLOAT32_FILES,
        repo_id=RZ_REPO,
        variant="int8" if use_int8 else "float32",
    )


@pytest.fixture
def roots(tmp_path):
    models_root = tmp_path / "models"
    cache_root = tmp_path / "cache"
    models_root.mkdir()
    cache_root.mkdir()
    return models_root, cache_root


@pytest.fixture
def external(tmp_path, monkeypatch):
    """root の外の旧 cache を tmp に pin する (実 ``~/.cache/huggingface/hub`` は見ない)。"""
    hub = tmp_path / "external-hf-hub"
    whisper = tmp_path / "external-whisper-s2t-models"
    monkeypatch.setattr(
        legacy,
        "external_hub_roots",
        lambda: [legacy.ExternalCacheRoot("default HF cache", hub), legacy.ExternalCacheRoot("whisper_s2t cache", whisper)],
    )
    return hub, whisper


def _migrate(models_root, cache_root, **kwargs):
    return legacy.migrate_dir(
        models_root / DEST,
        repo_id=REPO,
        models_root=models_root,
        cache_root=cache_root,
        staging_root=cache_root / "downloads",
        required=REQUIRED,
        **kwargs,
    )


class TestFindLegacyDirs:
    def test_orders_newest_layout_first_then_engine_subdirs(self, roots):
        models_root, cache_root = roots
        hf = cache_root / "huggingface"
        s_020 = write_hub_snapshot(hf / "hub", REPO, FILES)
        s_020t = write_hub_snapshot(hf / "hub" / "transformers", REPO, FILES)
        s_010t = write_hub_snapshot(hf / "transformers", REPO, FILES)
        s_010 = write_hub_snapshot(hf, REPO, FILES)
        sub = write_repo_dir(models_root / "eng" / DEST, FILES, repo_id=REPO, with_manifest=False)

        found = legacy.find_legacy_dirs(repo_id=REPO, models_root=models_root, cache_root=cache_root, destination_name=DEST, engine_subdirs=("eng",))

        assert [c.source for c in found] == [s_020, s_020t, s_010t, s_010, sub]
        assert [c.kind for c in found] == ["hub_snapshot"] * 4 + ["flattened_dir"]

    def test_legacy_names_at_root_and_in_engine_subdirs(self, roots):
        """#456 以前の正本 dir 名 (`<models_root>/<legacy_name>`) と、その名前の engine subdir 重複も候補。"""
        models_root, cache_root = roots
        old_root = write_repo_dir(models_root / "old-name", FILES, repo_id=REPO, with_manifest=False)
        old_sub = write_repo_dir(models_root / "eng" / "old-name", FILES, repo_id=REPO, with_manifest=False)
        new_sub = write_repo_dir(models_root / "eng" / DEST, FILES, repo_id=REPO, with_manifest=False)

        found = legacy.find_legacy_dirs(
            repo_id=REPO, models_root=models_root, cache_root=cache_root, destination_name=DEST,
            engine_subdirs=("eng",), legacy_names=("old-name",),
        )

        assert [c.source for c in found] == [old_root, new_sub, old_sub]
        manifest = legacy.migrate_dir(
            models_root / DEST, repo_id=REPO, models_root=models_root, cache_root=cache_root,
            staging_root=cache_root / "downloads", required=REQUIRED, legacy_names=("old-name",), engine_subdirs=("eng",),
        )
        assert manifest is not None and manifest.source == "migrated"
        assert not old_root.exists() and not old_sub.exists() and not new_sub.exists()

    def test_marker_snapshot_wins_over_refs_main(self, roots):
        models_root, cache_root = roots
        hub = cache_root / "huggingface" / "hub"
        write_hub_snapshot(hub, REPO, FILES, sha="a" * 40)
        marked = write_hub_snapshot(hub, REPO, FILES, sha="b" * 40)
        (hub / f"models--{DEST}" / "refs" / "main").write_text("a" * 40, encoding="utf-8")
        marker = models_root / f"{DEST}.marker"
        marker.write_text(json.dumps({"snapshot": f"models--{DEST}/snapshots/{'b' * 40}", "files": []}), encoding="utf-8")

        (found,) = legacy.find_legacy_dirs(repo_id=REPO, models_root=models_root, cache_root=cache_root, destination_name=DEST)

        assert found.source == marked.resolve()
        assert marker in found.cleanup and hub / f"models--{DEST}" in found.cleanup

    def test_marker_only_steers_the_managed_020_hub(self, roots):
        """`*.marker` は 0.2.0 の管理 hub (`<cache_root>/huggingface/hub`) の snapshot を指すもの。
        同じ相対 path が 0.1.0 の root にも在るときに、そちらの選択まで marker で曲げてはいけない
        (0.1.0 側は `refs/main` で決める)。"""
        models_root, cache_root = roots
        hf = cache_root / "huggingface"
        for root in (hf / "hub", hf):
            write_hub_snapshot(root, REPO, FILES, sha="b" * 40)
            write_hub_snapshot(root, REPO, FILES, sha="a" * 40)  # refs/main = a
        marker = models_root / f"{DEST}.marker"
        marker.write_text(json.dumps({"snapshot": f"models--{DEST}/snapshots/{'b' * 40}", "files": []}), encoding="utf-8")

        managed, legacy_010 = legacy.find_legacy_dirs(repo_id=REPO, models_root=models_root, cache_root=cache_root, destination_name=DEST)

        assert managed.source.name == "b" * 40, "管理 hub は marker が指す snapshot"
        assert legacy_010.source.name == "a" * 40, "0.1.0 の root は refs/main"

    def test_ambiguous_snapshot_is_skipped(self, roots):
        """refs/main 無し + snapshot が 2 つ → 特定できないので触らない。"""
        models_root, cache_root = roots
        hub = cache_root / "huggingface" / "hub"
        write_hub_snapshot(hub, REPO, FILES, sha="a" * 40)
        write_hub_snapshot(hub, REPO, FILES, sha="b" * 40)
        (hub / f"models--{DEST}" / "refs" / "main").unlink()

        assert legacy.find_legacy_dirs(repo_id=REPO, models_root=models_root, cache_root=cache_root, destination_name=DEST) == []


class TestMigrateDir:
    def test_migrates_hub_snapshot_and_removes_all_legacy_copies(self, roots):
        models_root, cache_root = roots
        hf = cache_root / "huggingface"
        s_020 = write_hub_snapshot(hf / "hub", REPO, FILES)
        s_010 = write_hub_snapshot(hf, REPO, FILES)
        marker = models_root / f"{DEST}.marker"
        marker.write_text("{}", encoding="utf-8")

        manifest = _migrate(models_root, cache_root, ignore_patterns=["README.md"])

        assert manifest is not None and manifest.source == "migrated"
        assert [f.path for f in manifest.files] == ["config.json", "model.bin"]
        assert (models_root / DEST / "model.bin").read_bytes() == FILES["model.bin"]
        assert not s_020.exists() and not s_010.exists() and not marker.exists(), "同じ repo の旧配置は全部消す"
        leftovers = [p for p in (cache_root / "downloads").iterdir()] if (cache_root / "downloads").exists() else []
        assert not [p for p in leftovers if p.suffix != ".lock"], f"staging payload / migration temp を残さない: {leftovers}"
        # `<destination>.lock` は cache_root に許可された transient (Unix では release 後も残る)
        assert all(p.suffix == ".lock" for p in leftovers)

    def test_required_generator_is_materialized_once(self, roots):
        """`required` が generator でも adopt 判定と候補の必須ファイル検査の両方で使える。"""
        models_root, cache_root = roots
        write_hub_snapshot(cache_root / "huggingface" / "hub", REPO, FILES)
        manifest = legacy.migrate_dir(
            models_root / DEST, repo_id=REPO, models_root=models_root, cache_root=cache_root,
            staging_root=cache_root / "downloads", required=(n for n in REQUIRED), ignore_patterns=["README.md"],
        )
        assert manifest is not None and [f.path for f in manifest.files] == ["config.json", "model.bin"]

    def test_stale_manifest_missing_current_required_is_not_adopted_and_legacy_survives(self, roots):
        """旧 required で作られた valid manifest の正本 + 新 required を満たす完全な旧 snapshot
        (PR #458 再レビュー HIGH): 不完全な正本を「採用」して完全な旧側を消してはならない。
        正本は旧 snapshot から作り直し (不完全な旧正本は隔離)、旧側はその後にだけ消える。"""
        models_root, cache_root = roots
        stale = write_repo_dir(models_root / DEST, {"config.json": b"{}"}, repo_id=REPO)  # model.bin を欠く
        snapshot = write_hub_snapshot(cache_root / "huggingface" / "hub", REPO, FILES)

        manifest = _migrate(models_root, cache_root, ignore_patterns=["README.md"])

        assert manifest is not None and manifest.source == "migrated"
        assert (models_root / DEST / "model.bin").read_bytes() == FILES["model.bin"]
        assert ms.validate_repo_dir(models_root / DEST, repo_id=REPO, required=REQUIRED) is not None
        assert not snapshot.exists(), "完全な正本が確定した後に旧側を消す"
        assert any(".invalid-" in p.name for p in models_root.iterdir()), "不完全な旧正本は隔離 (削除しない)"

    def test_stale_manifest_without_complete_legacy_keeps_everything(self, roots):
        """新 required を満たす候補が無ければ何も採用せず、何も消さない (download へ進む)。"""
        models_root, cache_root = roots
        write_repo_dir(models_root / DEST, {"config.json": b"{}"}, repo_id=REPO)
        snapshot = write_hub_snapshot(cache_root / "huggingface" / "hub", REPO, {"config.json": b"{}"})

        assert _migrate(models_root, cache_root) is None
        assert snapshot.exists() and (models_root / DEST / "config.json").exists()

    def test_adopts_destination_and_removes_duplicates(self, roots):
        models_root, cache_root = roots
        write_repo_dir(models_root / DEST, FILES, repo_id=REPO, with_manifest=False)
        dup = write_repo_dir(models_root / "eng" / DEST, FILES, repo_id=REPO, with_manifest=False)

        manifest = _migrate(models_root, cache_root, engine_subdirs=("eng",))

        assert manifest is not None and manifest.source == "adopted"
        assert not dup.exists() and not (models_root / "eng").exists()

    def test_returns_none_and_touches_nothing_when_no_candidate_is_complete(self, roots):
        models_root, cache_root = roots
        snapshot = write_hub_snapshot(cache_root / "huggingface" / "hub", REPO, {"config.json": b"{}"})

        assert _migrate(models_root, cache_root) is None
        assert snapshot.is_dir() and not (models_root / DEST).exists()

    def test_publish_failure_keeps_legacy_and_tries_next_candidate(self, roots):
        models_root, cache_root = roots
        broken = write_hub_snapshot(cache_root / "huggingface" / "hub", REPO, FILES)
        good = write_repo_dir(models_root / "eng" / DEST, FILES, repo_id=REPO, with_manifest=False)
        real_materialize = ms.materialize_files
        calls = []

        def flaky(src, dst, names):
            calls.append(src)
            if len(calls) == 1:
                raise OSError("disk full")
            return real_materialize(src, dst, names)

        with patch("livecap_cli.engines.legacy_model_layouts.materialize_files", flaky):
            manifest = _migrate(models_root, cache_root, engine_subdirs=("eng",))

        assert manifest is not None and manifest.source == "migrated"
        assert calls == [broken, good]
        assert not good.exists(), "取り込んだ候補は消す"
        assert not broken.exists(), "正本が確定したので、失敗した候補も同じ repo の旧配置として消す"
        assert not list((cache_root / "downloads").glob("*.migrate-*")), "失敗した payload を残さない"

    def test_never_deletes_outside_roots(self, roots, tmp_path):
        models_root, cache_root = roots
        outside = tmp_path / "elsewhere" / "x"
        outside.mkdir(parents=True)
        (outside / "f").write_bytes(b"1")

        legacy._remove_legacy([outside], roots=(models_root, cache_root))

        assert outside.exists()

    @pytest.mark.skipif(os.name == "nt", reason="symlink には特権が要る (Windows)")
    def test_dereferences_hub_symlinks(self, roots):
        models_root, cache_root = roots
        hub = cache_root / "huggingface" / "hub"
        repo = hub / f"models--{DEST}"
        blobs = repo / "blobs"
        blobs.mkdir(parents=True)
        (blobs / "h1").write_bytes(b"w" * 64)
        snapshot = repo / "snapshots" / ("c" * 40)
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_bytes(b"{}")
        os.symlink(Path("..") / ".." / "blobs" / "h1", snapshot / "model.bin")
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text("c" * 40, encoding="utf-8")

        manifest = _migrate(models_root, cache_root)

        assert manifest is not None
        target = models_root / DEST / "model.bin"
        assert not target.is_symlink() and target.read_bytes() == b"w" * 64
        assert not repo.exists()


def _migrate_nemo(dest: Path, models_root: Path, cache_root: Path | None = None, **kw) -> bool:
    return legacy.migrate_nemo_file(
        dest,
        models_root=models_root,
        staging_root=models_root.parent / "cache" / "downloads",
        validate=ms.validate_model_file,
        cache_root=cache_root,
        **kw,
    )


class TestMigrateNemoFile:
    def test_unnests_valid_inner_file_and_drops_siblings(self, roots):
        models_root, _ = roots
        dest = models_root / "org--m.nemo"
        dest.mkdir()
        (dest / "org--m.nemo").write_bytes(nemo_bytes("nemo"))
        (dest / "org--m.bin").write_bytes(b"stale")

        assert _migrate_nemo(dest, models_root) is True
        assert dest.is_file() and dest.read_bytes() == nemo_bytes("nemo")
        assert list(models_root.iterdir()) == [dest]

    def test_unnest_failure_restores_the_original_layout(self, roots):
        """`os.replace` が失敗したら退避 dir を元名へ戻す — 正規 path が消えて元データが hidden な
        parked dir に取り残されない (PR #458 再レビュー HIGH)。"""
        models_root, _ = roots
        dest = models_root / "org--m.nemo"
        dest.mkdir()
        (dest / "org--m.nemo").write_bytes(nemo_bytes("nemo"))
        (dest / "org--m.bin").write_bytes(b"sidecar")
        real_replace = os.replace

        def failing_replace(src, dst, *a, **k):
            if Path(dst) == dest:
                raise OSError("replace blocked")
            return real_replace(src, dst, *a, **k)

        with patch("livecap_cli.engines.legacy_model_layouts.os.replace", failing_replace):
            with pytest.raises(RuntimeError, match="復元した"):
                _migrate_nemo(dest, models_root)

        assert dest.is_dir(), "元の nested dir が正規の名前に戻る"
        assert (dest / "org--m.nemo").read_bytes() == nemo_bytes("nemo") and (dest / "org--m.bin").read_bytes() == b"sidecar"
        assert list(models_root.iterdir()) == [dest], "hidden な退避 dir を残さない"

    def test_invalid_candidate_survives_another_candidates_success(self, roots):
        """invalid な hub `.nemo` + valid な engine subdir 複製 → subdir を採用した後も、validator を
        通らなかった hub 側は**消さない** (PR #458 再レビュー MEDIUM: 全候補を一括 cleanup していた)。"""
        models_root, cache_root = roots
        hub = cache_root / "huggingface" / "hub"
        bad_snapshot = write_hub_snapshot(hub, "org/m", {"m.nemo": b"corrupt"})
        dest = models_root / "org--m.nemo"
        dup = models_root / "eng" / "org--m.nemo"
        dup.parent.mkdir()
        dup.write_bytes(nemo_bytes("good"))

        assert _migrate_nemo(dest, models_root, cache_root, repo_id="org/m", engine_subdirs=("eng",)) is True
        assert dest.read_bytes() == nemo_bytes("good")
        assert not dup.exists(), "採用した valid な複製は消す"
        assert (bad_snapshot / "m.nemo").read_bytes() == b"corrupt", "invalid な候補は残す (info に出る)"
        assert (hub / "models--org--m") in [p for p, _ in legacy.scan_legacy_layouts(models_root, cache_root)]

    def test_nested_dir_with_invalid_inner_file_is_quarantined(self, roots):
        """中の同名ファイルが validator を通らない → 動かさず dir ごと隔離 (削除しない)。"""
        models_root, _ = roots
        dest = models_root / "org--m.nemo"
        dest.mkdir()
        (dest / "org--m.nemo").write_bytes(b"garbage")

        assert _migrate_nemo(dest, models_root) is False
        assert not dest.exists(), "download が publish できるよう path を空ける"
        (quarantined,) = [p for p in models_root.iterdir() if ".invalid-" in p.name]
        assert (quarantined / "org--m.nemo").read_bytes() == b"garbage"

    def test_dir_without_inner_file_is_quarantined_so_download_can_publish(self, roots):
        """inner 無しの `.nemo/` dir を残すと `publish_file` の `os.replace` が dir 上で失敗し続ける
        (PR #458 レビュー HIGH) → 隔離して cold download を通す。"""
        models_root, _ = roots
        dest = models_root / "org--m.nemo"
        dest.mkdir()
        (dest / "other").write_bytes(b"?")

        assert _migrate_nemo(dest, models_root) is False
        assert not dest.exists()
        assert any(".invalid-" in p.name for p in models_root.iterdir())
        # cold download の publish (file → 空いた path) が通る
        dest.write_bytes(nemo_bytes("fresh"))
        assert ms.validate_model_file(dest)

    def test_corrupt_root_file_is_quarantined_and_valid_duplicate_becomes_the_root(self, roots):
        """root 側が truncated + engine subdir に valid な複製 → root を隔離し、複製を正本にする。
        以前は `destination.is_file()` だけで正本扱いし、valid な複製の方を消していた (レビュー HIGH)。"""
        models_root, _ = roots
        dest = models_root / "org--m.nemo"
        dest.write_bytes(b"trunc")
        dup = models_root / "eng" / "org--m.nemo"
        dup.parent.mkdir()
        dup.write_bytes(nemo_bytes("good"))

        assert _migrate_nemo(dest, models_root, engine_subdirs=("eng",)) is True
        assert dest.read_bytes() == nemo_bytes("good")
        assert not dup.exists() and not dup.parent.exists(), "正本が valid になった後に複製を消す"
        (quarantined,) = [p for p in models_root.iterdir() if ".invalid-" in p.name]
        assert quarantined.read_bytes() == b"trunc", "壊れた旧 root は削除ではなく隔離"

    def test_invalid_duplicate_is_left_alone_and_nothing_is_published(self, roots):
        """候補が validator を通らない → 何も配置せず、旧側も消さない (info の残骸一覧に出る)。"""
        models_root, _ = roots
        dest = models_root / "org--m.nemo"
        dup = models_root / "eng" / "org--m.nemo"
        dup.parent.mkdir()
        dup.write_bytes(b"bad")

        assert _migrate_nemo(dest, models_root, engine_subdirs=("eng",)) is False
        assert not dest.exists() and dup.read_bytes() == b"bad"

    def test_subdir_duplicate_moves_or_is_dropped(self, roots):
        models_root, _ = roots
        dest = models_root / "org--m.nemo"
        dup = models_root / "eng" / "org--m.nemo"
        dup.parent.mkdir()
        dup.write_bytes(nemo_bytes("from-subdir"))

        assert _migrate_nemo(dest, models_root, engine_subdirs=("eng",)) is True
        assert dest.read_bytes() == nemo_bytes("from-subdir") and not dup.parent.exists()
        assert not [p for p in models_root.iterdir() if p.name.startswith(".")], "temp を残さない"

        dup.parent.mkdir()
        dup.write_bytes(nemo_bytes("dup-again"))
        assert _migrate_nemo(dest, models_root, engine_subdirs=("eng",)) is False
        assert dest.read_bytes() == nemo_bytes("from-subdir") and not dup.exists()

    def test_hub_snapshot_nemo_is_materialized_and_repo_removed(self, roots):
        """0.1.0 の NeMo `from_pretrained` が落とした `<hub>/models--org--m/snapshots/<sha>/m.nemo`。"""
        models_root, cache_root = roots
        hub = cache_root / "huggingface" / "hub"
        snapshot = write_hub_snapshot(hub, "org/m", {"m.nemo": nemo_bytes("hub")})
        dest = models_root / "org--m.nemo"

        assert _migrate_nemo(dest, models_root, cache_root, repo_id="org/m") is True
        assert dest.read_bytes() == nemo_bytes("hub")
        assert not snapshot.exists() and not (hub / "models--org--m").exists()
        assert not [p for p in models_root.iterdir() if p.name.startswith(".")], "temp を残さない"

        # 正本があるときは hub 側を消すだけ
        write_hub_snapshot(hub, "org/m", {"m.nemo": nemo_bytes("dup")})
        assert _migrate_nemo(dest, models_root, cache_root, repo_id="org/m") is False
        assert dest.read_bytes() == nemo_bytes("hub") and not (hub / "models--org--m").exists()

    def test_hub_snapshot_nemo_symlinked_to_a_blob_is_materialized(self, roots):
        """symlink を使える環境の本物の hub (``snapshots/<sha>/m.nemo -> ../../blobs/<hash>``)。

        以前は Linux の ``os.link`` がリンク自体を hardlink し、正本の位置に壊れた相対リンクが
        置かれて ``<name>.nemo.invalid-<ts>`` へ隔離 → 毎回取得し直しになっていた。
        """
        models_root, cache_root = roots
        hub = cache_root / "huggingface" / "hub"
        write_hub_snapshot(hub, "org/m", {"m.nemo": nemo_bytes("hub")}, symlink_blobs=True)
        dest = models_root / "org--m.nemo"

        assert _migrate_nemo(dest, models_root, cache_root, repo_id="org/m") is True
        assert not dest.is_symlink() and dest.read_bytes() == nemo_bytes("hub")
        assert not [p for p in models_root.iterdir() if ".invalid-" in p.name], "隔離していない"
        assert not (hub / "models--org--m").exists(), "root の中の旧 cache は取り込み後に消す"

    def test_hub_snapshot_without_nemo_is_left_alone(self, roots):
        models_root, cache_root = roots
        hub = cache_root / "huggingface" / "hub"
        snapshot = write_hub_snapshot(hub, "org/m", {"config.json": b"{}"})

        assert _migrate_nemo(models_root / "org--m.nemo", models_root, cache_root, repo_id="org/m") is False
        assert snapshot.exists()

    def test_two_workers_migrating_the_same_duplicate_do_not_race(self, roots):
        """2 process (ここでは 2 thread + 共有 FileLock) が同じ旧配置を同時に取り込んでも例外にならず、
        正本は 1 つ、旧側は消える (PR #458 レビュー MEDIUM: migration が download の lock の外にあった)。"""
        import threading

        models_root, cache_root = roots
        dest = models_root / "org--m.nemo"
        dup = models_root / "eng" / "org--m.nemo"
        dup.parent.mkdir()
        dup.write_bytes(nemo_bytes("shared"))
        write_hub_snapshot(cache_root / "huggingface" / "hub", "org/m", {"m.nemo": nemo_bytes("shared")})
        errors: list = []
        results: list = []

        def worker():
            try:
                results.append(_migrate_nemo(dest, models_root, cache_root, repo_id="org/m", engine_subdirs=("eng",)))
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)

        assert errors == [], errors
        assert results.count(True) == 1 and results.count(False) == 3
        assert dest.read_bytes() == nemo_bytes("shared")
        assert not dup.exists() and not (cache_root / "huggingface" / "hub" / "models--org--m").exists()


class TestSharedLock:
    def test_migration_and_download_use_the_same_lock_file(self, roots):
        """migrate_dir / migrate_nemo_file と fetch_repo_dir / download_file が同じ lock を取る。"""
        from livecap_cli.engines.model_store import model_lock_path

        models_root, cache_root = roots
        staging_root = cache_root / "downloads"
        assert model_lock_path(staging_root, models_root / DEST) == staging_root / f"{DEST}.lock"
        assert model_lock_path(staging_root, models_root / "org--m.nemo") == staging_root / "org--m.nemo.lock"

    def test_migrate_dir_holds_the_destination_lock(self, roots):
        """lock を別スレッドが握っている間は migrate_dir が進まない。"""
        import threading
        import time

        from livecap_cli.engines.model_store import model_lock

        models_root, cache_root = roots
        write_hub_snapshot(cache_root / "huggingface" / "hub", REPO, FILES)
        done = threading.Event()
        started = threading.Event()

        def hold():
            with model_lock(cache_root / "downloads", models_root / DEST):
                started.set()
                time.sleep(0.6)
            done.set()

        holder = threading.Thread(target=hold)
        holder.start()
        started.wait(5)
        t0 = time.time()
        manifest = _migrate(models_root, cache_root)
        holder.join(5)
        assert manifest is not None
        assert done.is_set() and time.time() - t0 >= 0.4, "lock 保持中は待つ"

    def test_two_workers_migrating_the_same_hub_snapshot_do_not_race(self, roots):
        import threading

        models_root, cache_root = roots
        write_hub_snapshot(cache_root / "huggingface" / "hub", REPO, FILES)
        errors: list = []
        results: list = []

        def worker():
            try:
                results.append(_migrate(models_root, cache_root, ignore_patterns=["README.md"]))
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)

        assert errors == [], errors
        assert all(m is not None for m in results)
        sources = sorted(m.source for m in results)
        assert sources.count("migrated") >= 1, "1 worker が取り込む"
        assert ms.validate_repo_dir(models_root / DEST, repo_id=REPO) is not None
        assert not (cache_root / "huggingface" / "hub" / f"models--{DEST}").exists()


class TestRemoveLegacyArchives:
    def test_removes_named_archive_and_empty_extract_dir(self, roots):
        models_root, cache_root = roots
        downloads = cache_root / "downloads"
        downloads.mkdir()
        archive = downloads / "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01.tar.bz2"
        archive.write_bytes(b"t" * 16)
        other = downloads / "other.tar.bz2"
        other.write_bytes(b"o")
        (cache_root / "reazonspeech-extract").mkdir()

        removed = legacy.remove_legacy_archives(cache_root, [archive.name])

        assert removed == [archive] and not archive.exists()
        assert other.exists(), "名前指定したものだけ消す"
        assert not (cache_root / "reazonspeech-extract").exists(), "空になった展開先も消す"
        assert legacy.remove_legacy_archives(cache_root, [archive.name]) == [], "冪等"


class TestScan:
    def test_refs_only_transient_hub_repo_is_not_legacy(self, roots, caplog):
        """新方式の `snapshot_download(local_dir=, cache_dir=)` が cache_dir 側に残す
        `models--<repo>/refs/main` だけの metadata は旧配置ではない (PR #458 レビュー MEDIUM):
        scan は 0 件、find_legacy_dirs も warning を出さない。"""
        import logging

        models_root, cache_root = roots
        repo = cache_root / "huggingface" / "hub" / f"models--{DEST}"
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text("c" * 40, encoding="utf-8")
        (repo / ".no_exist").mkdir()

        assert legacy.scan_legacy_layouts(models_root, cache_root) == []
        with caplog.at_level(logging.WARNING):
            assert legacy.find_legacy_dirs(repo_id=REPO, models_root=models_root, cache_root=cache_root, destination_name=DEST) == []
        assert not [r for r in caplog.records if "特定できない" in r.getMessage()]
        assert repo.exists(), "触らない"

    def test_lists_every_legacy_shape_with_sizes(self, roots):
        models_root, cache_root = roots
        hf = cache_root / "huggingface"
        write_hub_snapshot(hf / "hub", REPO, FILES)
        write_hub_snapshot(hf / "transformers", "o/v", FILES)
        (cache_root / "downloads").mkdir()
        (cache_root / "downloads" / "x.tar.bz2").write_bytes(b"t" * 10)
        (models_root / f"{DEST}.marker").write_text("{}", encoding="utf-8")
        nested = models_root / "org--m.nemo"
        nested.mkdir()
        (nested / "org--m.nemo").write_bytes(b"n" * 5)
        write_repo_dir(models_root / "reazonspeech" / "r", {"a": b"1"}, repo_id="r/r", with_manifest=False)
        write_repo_dir(models_root / "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01", {"tokens.txt": b"12"}, repo_id="r/r", with_manifest=False)
        write_repo_dir(models_root / DEST, FILES, repo_id=REPO)  # 正本は列挙しない
        (models_root / f"{DEST}.invalid-20260101-000000-abc123").mkdir()
        (models_root / f"{DEST}.invalid-20260101-000000-abc123" / "model.bin").write_bytes(b"q" * 7)
        (models_root / "org--m2.nemo.invalid-20260101-000000-def456").write_bytes(b"n" * 9)  # 隔離された **file**

        hits = dict(legacy.scan_legacy_layouts(models_root, cache_root))

        assert hits[hf / "hub" / f"models--{DEST}"] == sum(len(v) for v in FILES.values()) + 40
        assert hits[hf / "transformers" / "models--o--v"] > 0
        assert hits[cache_root / "downloads" / "x.tar.bz2"] == 10
        assert hits[models_root / f"{DEST}.marker"] == 2
        assert hits[nested] == 5
        assert hits[models_root / "reazonspeech"] == 1
        assert hits[models_root / "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"] == 2, "#456 以前の int8 dir 名"
        assert hits[models_root / f"{DEST}.invalid-20260101-000000-abc123"] == 7
        assert hits[models_root / "org--m2.nemo.invalid-20260101-000000-def456"] == 9, "隔離された .nemo file も列挙 (数 GB が不可視にならない)"
        assert models_root / DEST not in hits
        assert all(p.exists() for p in hits), "scan は消さない"

    def test_quarantined_dangling_symlink_is_listed_without_crashing(self, roots):
        """旧版が Linux で隔離した壊れた相対リンク (``-> ../../blobs/<hash>``) があっても落ちない。

        ``stat()`` はリンクを辿るので、以前は ``livecap-cli info`` が ``FileNotFoundError`` で落ちていた。
        """
        models_root, cache_root = roots
        quarantined = models_root / "org--m.nemo.invalid-20261110-155024-74876a"
        symlink_or_skip(Path("..") / ".." / "blobs" / "d99e", quarantined)

        hits = dict(legacy.scan_legacy_layouts(models_root, cache_root))

        assert hits[quarantined] == 0, "symlink はデータを持たない"
        assert quarantined.is_symlink(), "scan は消さない"


class TestExternalHubRoots:
    """root の外の旧 cache の位置は huggingface_hub / platformdirs の解決をそのまま使う (#453)。"""

    def test_follows_huggingface_hub_constants_and_platformdirs(self, tmp_path, monkeypatch):
        import huggingface_hub.constants as hf_constants
        from platformdirs import user_cache_dir

        monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path / "hf-hub-from-env"), raising=False)

        roots = _REAL_EXTERNAL_HUB_ROOTS()

        assert [(r.label, r.path) for r in roots] == [
            ("default HF cache", tmp_path / "hf-hub-from-env"),
            ("whisper_s2t cache", Path(user_cache_dir("whisper_s2t")) / "models"),
        ]
        assert not (tmp_path / "hf-hub-from-env").exists(), "位置を返すだけで dir は作らない"

    def test_without_platformdirs_only_the_hf_cache_is_known(self, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "platformdirs", None)  # import が ImportError になる

        assert [r.label for r in _REAL_EXTERNAL_HUB_ROOTS()] == ["default HF cache"]

    def test_two_external_roots_resolving_to_the_same_dir_are_listed_once(self, roots, tmp_path, monkeypatch):
        """``HF_HOME`` を whisper_s2t の cache に向けた等で 2 つの root が同じ dir を指す場合、
        repo を 2 回列挙すると ``info`` の合計サイズが二重に出る。"""
        models_root, cache_root = roots
        shared = tmp_path / "shared-external"
        monkeypatch.setattr(
            legacy,
            "external_hub_roots",
            lambda: [
                legacy.ExternalCacheRoot("default HF cache", shared),
                legacy.ExternalCacheRoot("whisper_s2t cache", shared),
            ],
        )
        write_hub_snapshot(shared, "Qwen/Qwen3-ASR-0.6B-hf", QWEN_FILES)

        assert len(legacy.scan_external_caches(models_root, cache_root)) == 1
        assert len(legacy.find_legacy_dirs(repo_id="Qwen/Qwen3-ASR-0.6B-hf", models_root=models_root, cache_root=cache_root, destination_name="Qwen--Qwen3-ASR-0.6B-hf")) == 1

    def test_external_root_inside_the_configured_roots_is_not_external(self, roots, monkeypatch):
        """`HF_HOME` を cache_root に向けている環境: 既定 HF cache = `<cache_root>/huggingface/hub` は
        root の中の旧配置として (消す側で) 扱い、外としては列挙しない。"""
        models_root, cache_root = roots
        inside = cache_root / "huggingface" / "hub"
        monkeypatch.setattr(legacy, "external_hub_roots", lambda: [legacy.ExternalCacheRoot("default HF cache", inside)])
        write_hub_snapshot(inside, REPO, FILES)

        found = legacy.find_legacy_dirs(repo_id=REPO, models_root=models_root, cache_root=cache_root, destination_name=DEST)

        assert len(found) == 1 and found[0].cleanup != (), "中の候補として 1 回だけ (cleanup 付き)"
        assert legacy.scan_external_caches(models_root, cache_root) == []


class TestExternalCandidates:
    def test_external_snapshot_comes_last_with_empty_cleanup(self, roots, external):
        models_root, cache_root = roots
        hub, whisper = external
        s_in = write_hub_snapshot(cache_root / "huggingface", REPO, FILES)  # 0.1.0 (root の中)
        s_hf = write_hub_snapshot(hub, REPO, FILES)
        s_ws = write_hub_snapshot(whisper, REPO, FILES)

        found = legacy.find_legacy_dirs(repo_id=REPO, models_root=models_root, cache_root=cache_root, destination_name=DEST)

        assert [c.source for c in found] == [s_in, s_hf, s_ws]
        assert found[0].cleanup != () and found[1].cleanup == () and found[2].cleanup == ()
        assert "default HF cache" in found[1].note and "whisper_s2t cache" in found[2].note

    def test_in_root_flattened_duplicate_comes_before_the_external_snapshot(self, roots, external):
        """root の中の重複 (engine subdir / 旧 dir 名) は外の cache より先。同一 volume で hardlink が
        使えて、取り込み後に消せる候補を優先する (探索を 1 実装にしたときの順序の回帰)。"""
        models_root, cache_root = roots
        hub, _ = external
        dup = write_repo_dir(models_root / "eng" / DEST, FILES, repo_id=REPO, with_manifest=False)
        s_ext = write_hub_snapshot(hub, REPO, FILES)

        found = legacy.find_legacy_dirs(
            repo_id=REPO, models_root=models_root, cache_root=cache_root, destination_name=DEST, engine_subdirs=("eng",)
        )

        assert [c.source for c in found] == [dup, s_ext]
        assert found[0].cleanup == (dup,) and found[1].cleanup == ()

    def test_refs_only_external_repo_is_ignored(self, roots, external):
        models_root, cache_root = roots
        hub, _ = external
        repo = hub / f"models--{DEST}"
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text("c" * 40, encoding="utf-8")

        assert legacy.find_legacy_dirs(repo_id=REPO, models_root=models_root, cache_root=cache_root, destination_name=DEST) == []

    def test_migrates_by_copy_and_leaves_the_external_cache_byte_identical(self, roots, external):
        models_root, cache_root = roots
        hub, _ = external
        snapshot = write_hub_snapshot(hub, REPO, FILES)
        before = file_fingerprints(hub)

        manifest = _migrate(models_root, cache_root)

        assert manifest is not None and manifest.source == "migrated"
        assert sorted(f.path for f in manifest.files) == sorted(FILES)
        assert (models_root / DEST / "model.bin").read_bytes() == FILES["model.bin"]
        assert file_fingerprints(hub) == before, "root の外は 1 byte も変えない"
        assert snapshot.is_dir()
        assert not list((cache_root / "downloads").glob("*.migrate-*")), "staging は片付ける"

    def test_in_root_candidate_wins_and_external_survives(self, roots, external):
        models_root, cache_root = roots
        hub, _ = external
        inside = write_hub_snapshot(cache_root / "huggingface" / "hub", REPO, {**FILES, "model.bin": b"inside" * 8})
        write_hub_snapshot(hub, REPO, {**FILES, "model.bin": b"outside" * 8})
        before = file_fingerprints(hub)

        _migrate(models_root, cache_root)

        assert (models_root / DEST / "model.bin").read_bytes() == b"inside" * 8
        assert not inside.exists(), "中の旧配置は取り込み後に消す"
        assert file_fingerprints(hub) == before

    def test_external_snapshot_missing_required_is_skipped(self, roots, external):
        models_root, cache_root = roots
        hub, _ = external
        write_hub_snapshot(hub, REPO, {"config.json": b"{}"})
        before = file_fingerprints(hub)

        assert _migrate(models_root, cache_root) is None
        assert not (models_root / DEST).exists()
        assert file_fingerprints(hub) == before

    def test_cache_hit_never_touches_the_external_cache(self, roots, external):
        models_root, cache_root = roots
        hub, _ = external
        write_repo_dir(models_root / DEST, FILES, repo_id=REPO)
        write_hub_snapshot(hub, REPO, FILES)
        before = file_fingerprints(hub)

        manifest = _migrate(models_root, cache_root)

        assert manifest is not None and manifest.source == "download"
        assert file_fingerprints(hub) == before


class TestExternalNemo:
    def _nemo(self, roots, external, *, inner=nemo_bytes("EXTERNAL"), symlink_blobs=False):
        models_root, cache_root = roots
        hub, _ = external
        snapshot = write_hub_snapshot(hub, "nvidia/m", {"m.nemo": inner}, symlink_blobs=symlink_blobs)
        return models_root, cache_root, hub, snapshot / "m.nemo"

    def _migrate(self, models_root, cache_root, validate=ms.validate_model_file):
        return legacy.migrate_nemo_file(
            models_root / "nvidia--m.nemo",
            models_root=models_root,
            staging_root=cache_root / "downloads",
            validate=validate,
            cache_root=cache_root,
            repo_id="nvidia/m",
            engine_subdirs=("eng",),
        )

    def test_external_hub_nemo_is_copied_and_never_deleted(self, roots, external):
        models_root, cache_root, hub, source = self._nemo(roots, external)
        before = file_fingerprints(hub)

        assert self._migrate(models_root, cache_root) is True
        assert (models_root / "nvidia--m.nemo").read_bytes() == nemo_bytes("EXTERNAL")
        assert source.is_file() and file_fingerprints(hub) == before

    def test_external_hub_nemo_symlinked_to_a_blob_is_copied_and_never_deleted(self, roots, external):
        """既定 HF cache (``~/.cache/huggingface/hub``) は symlink を使える環境では blob への symlink。"""
        models_root, cache_root, hub, source = self._nemo(roots, external, symlink_blobs=True)
        before = file_fingerprints(hub)

        assert self._migrate(models_root, cache_root) is True
        dest = models_root / "nvidia--m.nemo"
        assert not dest.is_symlink() and dest.read_bytes() == nemo_bytes("EXTERNAL")
        assert source.is_symlink() and file_fingerprints(hub) == before, "root の外は 1 byte も変えない"

    def test_in_root_duplicate_wins_over_external(self, roots, external):
        models_root, cache_root, hub, _ = self._nemo(roots, external)
        dup = models_root / "eng" / "nvidia--m.nemo"
        dup.parent.mkdir()
        dup.write_bytes(nemo_bytes("INSIDE"))
        before = file_fingerprints(hub)

        self._migrate(models_root, cache_root)

        assert (models_root / "nvidia--m.nemo").read_bytes() == nemo_bytes("INSIDE")
        assert not dup.exists() and file_fingerprints(hub) == before

    def test_in_root_hub_snapshot_wins_over_external(self, roots, external):
        models_root, cache_root, hub, _ = self._nemo(roots, external)
        inside = write_hub_snapshot(cache_root / "huggingface" / "hub", "nvidia/m", {"m.nemo": nemo_bytes("INSIDE")})
        before = file_fingerprints(hub)

        self._migrate(models_root, cache_root)

        assert (models_root / "nvidia--m.nemo").read_bytes() == nemo_bytes("INSIDE")
        assert not inside.exists() and file_fingerprints(hub) == before

    def test_invalid_external_nemo_is_not_adopted(self, roots, external):
        models_root, cache_root, hub, source = self._nemo(roots, external, inner=b"truncated")
        before = file_fingerprints(hub)

        assert self._migrate(models_root, cache_root) is False
        assert not (models_root / "nvidia--m.nemo").exists()
        assert source.is_file() and file_fingerprints(hub) == before


class TestScanExternal:
    def test_lists_only_known_repos_with_adopted_flag(self, roots, external):
        models_root, cache_root = roots
        hub, whisper = external
        qwen = write_hub_snapshot(hub, "Qwen/Qwen3-ASR-0.6B-hf", QWEN_FILES).parent.parent
        riva = write_hub_snapshot(hub, "nvidia/Riva-Translate-4B-Instruct", RIVA_FILES).parent.parent
        nemo = write_hub_snapshot(hub, "nvidia/parakeet-tdt-0.6b-v3", {"parakeet-tdt-0.6b-v3.nemo": NEMO_BODY}).parent.parent
        opus = write_hub_snapshot(hub, "Helsinki-NLP/opus-mt-ja-en", {"pytorch_model.bin": b"o" * 5}).parent.parent
        write_hub_snapshot(hub, "pfnet/plamo-2-translate", {"model.safetensors": b"x" * 99})  # 他アプリのモデル
        refs_only = hub / "models--mistralai--Voxtral-Mini-3B-2507"
        (refs_only / "refs").mkdir(parents=True)
        (refs_only / "refs" / "main").write_text("c" * 40, encoding="utf-8")
        ws = write_hub_snapshot(whisper, "Systran/faster-whisper-base", WHISPER_FILES).parent.parent
        # 正本: Qwen (valid manifest)、NeMo (.nemo file)、OPUS-MT (opus-mt/ 配下)。Riva は tombstone (invalid)
        write_repo_dir(models_root / "Qwen--Qwen3-ASR-0.6B-hf", QWEN_FILES, repo_id="Qwen/Qwen3-ASR-0.6B-hf")
        (models_root / "nvidia--parakeet-tdt-0.6b-v3.nemo").write_bytes(NEMO_BODY)
        write_repo_dir(models_root / "opus-mt" / "Helsinki-NLP--opus-mt-ja-en", OPUS_FILES, repo_id="Helsinki-NLP/opus-mt-ja-en")
        write_repo_dir(models_root / "nvidia--Riva-Translate-4B-Instruct", RIVA_FILES, repo_id="nvidia/Riva-Translate-4B-Instruct")
        ms.invalidate_manifest(models_root / "nvidia--Riva-Translate-4B-Instruct", reason="load failed")
        write_repo_dir(models_root / "nvidia--Riva-Translate-4B-Instruct.invalid-20260101-000000-abc123", RIVA_FILES, repo_id="nvidia/Riva-Translate-4B-Instruct")
        before = file_fingerprints(hub), file_fingerprints(whisper)

        hits = {h.path: h for h in legacy.scan_external_caches(models_root, cache_root)}

        assert set(hits) == {qwen, riva, nemo, opus, ws}, "cli が使う repo だけ (plamo / refs だけの Voxtral は出ない)"
        assert (hits[qwen].bytes, hits[qwen].repo_id, hits[qwen].adopted, hits[qwen].label) == (
            sum(len(v) for v in QWEN_FILES.values()) + 40,
            "Qwen/Qwen3-ASR-0.6B-hf",
            True,
            "default HF cache",
        )
        assert hits[qwen].missing == ()
        assert hits[riva].adopted is False, "tombstone (invalidated) と隔離された dir は正本ではない"
        assert hits[riva].missing == ("nvidia--Riva-Translate-4B-Instruct",)
        assert hits[nemo].adopted is True and hits[opus].adopted is True
        assert (hits[ws].adopted, hits[ws].missing, hits[ws].label) == (False, ("Systran--faster-whisper-base",), "whisper_s2t cache")
        assert (file_fingerprints(hub), file_fingerprints(whisper)) == before, "scan は消さない・変えない"

    def test_reazonspeech_needs_both_variants_before_it_counts_as_adopted(self, roots, external):
        """1 repo から float32 と int8 の 2 正本を作る。片方だけで `adopted` にすると、利用者が外の
        cache を消した後で int8 に切り替えたときに再ダウンロードになる (PR #463 レビュー MEDIUM)。"""
        models_root, cache_root = roots
        hub, _ = external
        write_hub_snapshot(hub, RZ_REPO, {**RZ_FLOAT32_FILES, **RZ_INT8_FILES})
        _write_reazonspeech(models_root, use_int8=False)

        (float32_only,) = legacy.scan_external_caches(models_root, cache_root)

        assert float32_only.adopted is False, "int8 の正本が無い"
        assert float32_only.missing == (RZ_INT8_DIR,)

        _write_reazonspeech(models_root, use_int8=True)

        (both,) = legacy.scan_external_caches(models_root, cache_root)

        assert both.adopted is True and both.missing == ()

    def test_int8_destination_with_the_float32_variant_is_not_adopted(self, roots, external):
        """path と repo id は合っていても、manifest の ``variant`` が production の契約 (``int8``) と
        違えば engine は正本として拒否する。``adopted`` も同じ強さで判定する (PR #463 再レビュー)。"""
        models_root, cache_root = roots
        hub, _ = external
        write_hub_snapshot(hub, RZ_REPO, {**RZ_FLOAT32_FILES, **RZ_INT8_FILES})
        _write_reazonspeech(models_root, use_int8=False)
        write_repo_dir(models_root / RZ_INT8_DIR, RZ_INT8_FILES, repo_id=RZ_REPO, variant="float32")  # 誤った variant

        (hit,) = legacy.scan_external_caches(models_root, cache_root)

        assert hit.adopted is False and hit.missing == (RZ_INT8_DIR,)

    def test_destination_missing_a_required_file_is_not_adopted(self, roots, external):
        """manifest は非空で valid だが production が要求する必要ファイルが欠けている dir
        (例: tokenizer 無しの Qwen) は正本ではない。"""
        models_root, cache_root = roots
        hub, _ = external
        qwen = write_hub_snapshot(hub, "Qwen/Qwen3-ASR-0.6B-hf", QWEN_FILES).parent.parent
        partial = {k: v for k, v in QWEN_FILES.items() if k != "tokenizer_config.json"}
        write_repo_dir(models_root / "Qwen--Qwen3-ASR-0.6B-hf", partial, repo_id="Qwen/Qwen3-ASR-0.6B-hf")

        (hit,) = legacy.scan_external_caches(models_root, cache_root)

        assert hit.path == qwen
        assert ms.validate_repo_dir(models_root / "Qwen--Qwen3-ASR-0.6B-hf", repo_id="Qwen/Qwen3-ASR-0.6B-hf") is not None, (
            "manifest 自体は valid (required を渡さないと通ってしまう)"
        )
        assert hit.adopted is False and hit.missing == ("Qwen--Qwen3-ASR-0.6B-hf",)

    def test_nemo_that_fails_the_production_validator_is_not_adopted(self, roots, external):
        """``.nemo`` は engine と同じ ``model_store.validate_model_file`` (先頭 4 byte) で判定する。
        中身が壊れた file を「採用済み」と案内してはいけない。"""
        models_root, cache_root = roots
        hub, _ = external
        write_hub_snapshot(hub, "nvidia/parakeet-tdt-0.6b-v3", {"parakeet-tdt-0.6b-v3.nemo": NEMO_BODY})
        destination = models_root / "nvidia--parakeet-tdt-0.6b-v3.nemo"
        destination.write_bytes(b"truncated")

        (hit,) = legacy.scan_external_caches(models_root, cache_root)

        assert hit.adopted is False and hit.missing == ("nvidia--parakeet-tdt-0.6b-v3.nemo",)

        destination.write_bytes(NEMO_BODY)

        (fixed,) = legacy.scan_external_caches(models_root, cache_root)

        assert fixed.adopted is True

    def test_known_repo_destinations_are_relative_to_models_root(self):
        """``{flat}`` は ``<org>--<name>``。NeMo は ``.nemo`` file、OPUS-MT は ``opus-mt/`` 配下。"""
        resolve = lambda repo: legacy._known_repo(repo).resolve(repo)  # noqa: E731

        assert resolve("Qwen/Qwen3-ASR-0.6B-hf") == ("Qwen--Qwen3-ASR-0.6B-hf",)
        assert resolve(RZ_REPO) == ("reazon-research--reazonspeech-k2-v2", RZ_INT8_DIR)
        assert resolve("nvidia/canary-1b-flash") == ("nvidia--canary-1b-flash.nemo",)
        assert resolve("Helsinki-NLP/opus-mt-ja-en") == ("opus-mt/Helsinki-NLP--opus-mt-ja-en",)
        assert legacy._known_repo("pfnet/plamo-2-translate") is None

    def test_every_declared_destination_names_its_production_validator_inputs(self):
        """宣言側の穴埋め防止: dir の destination は ``required`` を持ち (空だと「非空 dir」判定に
        戻ってしまう)、単一ファイルの destination は ``.nemo`` だけ。"""
        for known in legacy.KNOWN_MODEL_REPOS:
            for destination in known.destinations:
                if destination.path.endswith(".nemo"):
                    assert destination.required == () and destination.variant is None, known.pattern
                else:
                    assert destination.required, f"{known.pattern}: required が空"

    def test_missing_external_root_yields_nothing(self, roots, external):
        models_root, cache_root = roots
        assert legacy.scan_external_caches(models_root, cache_root) == []
        assert not external[0].exists() and not external[1].exists(), "scan は dir を作らない"


class TestShardedMigration:
    """分割重みの旧 snapshot も取り込める / shard が欠けた snapshot は取り込まない (#470)。"""

    SHARDS = {"model-00001-of-00002.safetensors": b"a" * 16, "model-00002-of-00002.safetensors": b"b" * 8}

    def _files(self, *, drop=()):
        files = {"config.json": b"{}", **sharded_safetensors(self.SHARDS)}
        for name in drop:
            files.pop(name)
        return files

    def test_complete_sharded_snapshot_is_migrated(self, roots):
        models_root, cache_root = roots
        write_hub_snapshot(cache_root / "huggingface" / "hub", REPO, self._files())

        manifest = legacy.migrate_dir(
            models_root / DEST,
            repo_id=REPO,
            models_root=models_root,
            cache_root=cache_root,
            staging_root=cache_root / "downloads",
            required=("config.json", "model.safetensors"),
        )

        assert manifest is not None and manifest.source == "migrated"
        assert {f.path for f in manifest.files} == {"config.json", "model.safetensors.index.json", *self.SHARDS}

    def test_snapshot_missing_a_shard_is_left_alone(self, roots):
        models_root, cache_root = roots
        snapshot = write_hub_snapshot(cache_root / "huggingface" / "hub", REPO, self._files(drop=("model-00002-of-00002.safetensors",)))

        manifest = legacy.migrate_dir(
            models_root / DEST,
            repo_id=REPO,
            models_root=models_root,
            cache_root=cache_root,
            staging_root=cache_root / "downloads",
            required=("config.json", "model.safetensors"),
        )

        assert manifest is None and not (models_root / DEST).exists()
        assert snapshot.is_dir(), "取り込めない旧配置は消さない"


class TestConvertLegacyDir:
    """形式の違う旧版の repo から変換して正本を作る (#471)。枠組みは ``migrate_dir`` と同じ:
    候補の順、``accepts`` で絞る、manifest (``source="converted"``) → publish、root の外は読むだけ。

    旧版の配置の削除だけは違う (PR #527 レビュー): 変換では消さない。変換した payload は publish の前に
    ``verify`` を通し、旧版は engine が正本を実際にロードできた後に ``remove_converted_sources`` で消す。"""

    OLD_REPO = "org/model-old"
    OLD_DIR = "org--model-old"
    OLD_FILES = {"config.json": b'{"old": true}', "weights.bin": b"o" * 16}

    def _convert(self, models_root, cache_root, *, convert=None, accepts=None, calls=None, verify=None):
        def default_convert(source: Path, payload: Path) -> None:
            if calls is not None:
                calls.append(source)
            payload.mkdir(parents=True)
            (payload / "config.json").write_bytes(b"{}")
            (payload / "model.bin").write_bytes((source / "weights.bin").read_bytes())

        return legacy.convert_legacy_dir(
            models_root / DEST,
            repo_id=REPO,
            source_repo_id=self.OLD_REPO,
            models_root=models_root,
            cache_root=cache_root,
            staging_root=cache_root / "downloads",
            required=REQUIRED,
            accepts=accepts or (lambda d: (d / "weights.bin").is_file()),
            convert=convert or default_convert,
            verify=verify or (lambda d: None),
            legacy_names=(self.OLD_DIR,),
        )

    def _remove(self, models_root, cache_root) -> None:
        """engine が正本をロードできた後に呼ぶ片付け。"""
        legacy.remove_converted_sources(
            models_root / DEST,
            repo_id=REPO,
            source_repo_id=self.OLD_REPO,
            models_root=models_root,
            cache_root=cache_root,
            staging_root=cache_root / "downloads",
            required=REQUIRED,
            legacy_names=(self.OLD_DIR,),
        )

    def test_converts_the_old_canonical_dir_and_keeps_it_until_the_load(self, roots):
        models_root, cache_root = roots
        old = write_repo_dir(models_root / self.OLD_DIR, self.OLD_FILES, repo_id=self.OLD_REPO)

        manifest = self._convert(models_root, cache_root)

        assert manifest is not None and manifest.source == "converted" and manifest.repo_id == REPO
        assert (models_root / DEST / "model.bin").read_bytes() == b"o" * 16
        assert ms.validate_repo_dir(old, repo_id=self.OLD_REPO) is not None, "変換しただけでは旧版を消さない"
        assert not [p for p in (cache_root / "downloads").iterdir() if ".convert-" in p.name], "payload を残さない"

        self._remove(models_root, cache_root)

        assert not old.exists(), "正本をロードできた後に、root の中の旧版を消す (二重保持の解消)"

    def test_hub_snapshot_is_tried_first_and_every_in_root_copy_is_removed_after_the_load(self, roots):
        models_root, cache_root = roots
        snapshot = write_hub_snapshot(cache_root / "huggingface" / "hub", self.OLD_REPO, self.OLD_FILES)
        marker = models_root / f"{self.OLD_DIR}.marker"
        marker.write_text("{}", encoding="utf-8")
        old = write_repo_dir(models_root / self.OLD_DIR, self.OLD_FILES, repo_id=self.OLD_REPO)
        calls: list[Path] = []

        self._convert(models_root, cache_root, calls=calls)

        assert calls == [snapshot], "0.2.0 の hub snapshot が先 (find_legacy_dirs の順)"
        assert snapshot.is_dir() and marker.exists() and old.is_dir()

        self._remove(models_root, cache_root)

        assert not snapshot.parent.parent.exists() and not marker.exists() and not old.exists()

    def test_existing_destination_is_not_converted_and_the_old_copies_are_kept(self, roots):
        """正本が既にあっても、ここでは旧版を消さない — ファイルが揃っているだけで、ロードできるとは限らない。"""
        models_root, cache_root = roots
        write_repo_dir(models_root / DEST, FILES, repo_id=REPO)
        old = write_repo_dir(models_root / self.OLD_DIR, self.OLD_FILES, repo_id=self.OLD_REPO)
        calls: list[Path] = []

        def unexpected(directory: Path) -> None:
            raise AssertionError("verify は変換した payload にだけ使う")

        manifest = self._convert(models_root, cache_root, calls=calls, verify=unexpected)

        assert calls == [], "正本があれば変換しない"
        assert manifest is not None and manifest.source == "download"
        assert ms.validate_repo_dir(old, repo_id=self.OLD_REPO) is not None

    def test_unaccepted_candidates_are_left_alone(self, roots):
        models_root, cache_root = roots
        old = write_repo_dir(models_root / self.OLD_DIR, {"config.json": b"{}"}, repo_id=self.OLD_REPO)

        assert self._convert(models_root, cache_root) is None
        assert old.is_dir() and not (models_root / DEST).exists()

    def test_failed_conversion_tries_the_next_candidate(self, roots):
        models_root, cache_root = roots
        snapshot = write_hub_snapshot(cache_root / "huggingface" / "hub", self.OLD_REPO, self.OLD_FILES)
        old = write_repo_dir(models_root / self.OLD_DIR, self.OLD_FILES, repo_id=self.OLD_REPO)
        tried: list[Path] = []

        def flaky(source: Path, payload: Path) -> None:
            tried.append(source)
            payload.mkdir(parents=True)
            if source == snapshot:
                (payload / "partial").write_bytes(b"x")
                raise RuntimeError("boom")
            (payload / "config.json").write_bytes(b"{}")
            (payload / "model.bin").write_bytes(b"m")

        manifest = self._convert(models_root, cache_root, convert=flaky)

        assert tried == [snapshot, old]
        assert manifest is not None and manifest.source == "converted"
        assert snapshot.is_dir() and old.is_dir()
        assert not [p for p in (cache_root / "downloads").iterdir() if ".convert-" in p.name]

    def test_every_failure_keeps_everything(self, roots):
        models_root, cache_root = roots
        old = write_repo_dir(models_root / self.OLD_DIR, self.OLD_FILES, repo_id=self.OLD_REPO)

        def broken(source: Path, payload: Path) -> None:
            raise RuntimeError("offline")

        assert self._convert(models_root, cache_root, convert=broken) is None
        assert old.is_dir() and not (models_root / DEST).exists()

    def test_payload_missing_a_required_file_is_not_published(self, roots):
        models_root, cache_root = roots
        old = write_repo_dir(models_root / self.OLD_DIR, self.OLD_FILES, repo_id=self.OLD_REPO)

        def incomplete(source: Path, payload: Path) -> None:
            payload.mkdir(parents=True)
            (payload / "config.json").write_bytes(b"{}")

        assert self._convert(models_root, cache_root, convert=incomplete) is None
        assert old.is_dir() and not (models_root / DEST).exists()

    def test_payload_that_fails_verify_is_not_published(self, roots):
        """必要ファイルが揃っていても、``verify`` を通らない payload (重みが欠けている、など) は正本にしない。"""
        models_root, cache_root = roots
        old = write_repo_dir(models_root / self.OLD_DIR, self.OLD_FILES, repo_id=self.OLD_REPO)
        verified: list[tuple[Path, bool]] = []

        def refuse(directory: Path) -> None:
            verified.append((directory, (models_root / DEST).exists()))
            raise RuntimeError("重みが足りない")

        assert self._convert(models_root, cache_root, verify=refuse) is None
        ((payload, destination_existed),) = verified
        assert payload.parent == cache_root / "downloads" and not destination_existed, "publish の前に payload を確かめる"
        assert not (models_root / DEST).exists(), "確かめられない payload を正本にしない"
        assert ms.validate_repo_dir(old, repo_id=self.OLD_REPO) is not None, "旧版は無傷"
        assert not [p for p in (cache_root / "downloads").iterdir() if ".convert-" in p.name], "payload を残さない"

    def test_verify_failure_tries_the_next_candidate(self, roots):
        models_root, cache_root = roots
        write_hub_snapshot(cache_root / "huggingface" / "hub", self.OLD_REPO, {**self.OLD_FILES, "weights.bin": b"bad"})
        write_repo_dir(models_root / self.OLD_DIR, self.OLD_FILES, repo_id=self.OLD_REPO)

        def verify(directory: Path) -> None:
            if (directory / "model.bin").read_bytes() == b"bad":
                raise RuntimeError("重みが足りない")

        manifest = self._convert(models_root, cache_root, verify=verify)

        assert manifest is not None and manifest.source == "converted"
        assert (models_root / DEST / "model.bin").read_bytes() == b"o" * 16, "2 つ目の候補から作った"

    def test_external_cache_is_converted_by_reading_only(self, roots, external):
        models_root, cache_root = roots
        hub, _ = external
        write_hub_snapshot(hub, self.OLD_REPO, self.OLD_FILES)
        before = file_fingerprints(hub)

        manifest = self._convert(models_root, cache_root)
        self._remove(models_root, cache_root)

        assert manifest is not None and manifest.source == "converted"
        assert file_fingerprints(hub) == before, "root の外は 1 byte も変えない (ロードの後の片付けでも)"

    def test_holds_the_destination_lock(self, roots):
        models_root, cache_root = roots
        write_repo_dir(models_root / self.OLD_DIR, self.OLD_FILES, repo_id=self.OLD_REPO)
        seen: list[bool] = []

        def probe(source: Path, payload: Path) -> None:
            from filelock import FileLock, Timeout

            lock = FileLock(str(ms.model_lock_path(cache_root / "downloads", models_root / DEST)))
            try:
                lock.acquire(timeout=0)
            except Timeout:
                seen.append(True)
            else:
                lock.release()
                seen.append(False)
            raise RuntimeError("stop")

        self._convert(models_root, cache_root, convert=probe)

        assert seen == [True], "download / migrate_dir と同じ lock の中で変換する"

    def test_old_copies_are_kept_when_the_destination_is_missing_or_invalidated(self, roots):
        """片付けは lock の中で正本を見直す。正本が無い / ロードに失敗して無効化された後なら、旧版を消さない
        (次のロードで旧版から変換し直せる)。"""
        models_root, cache_root = roots
        old = write_repo_dir(models_root / self.OLD_DIR, self.OLD_FILES, repo_id=self.OLD_REPO)
        snapshot = write_hub_snapshot(cache_root / "huggingface" / "hub", self.OLD_REPO, self.OLD_FILES)

        self._remove(models_root, cache_root)

        assert old.is_dir() and snapshot.is_dir(), "正本が無い"

        write_repo_dir(models_root / DEST, FILES, repo_id=REPO)
        ms.invalidate_manifest(models_root / DEST, reason="load failed")
        self._remove(models_root, cache_root)

        assert old.is_dir() and snapshot.is_dir(), "正本が無効化されている"

        calls: list[Path] = []
        manifest = self._convert(models_root, cache_root, calls=calls)

        assert calls == [snapshot] and manifest is not None and manifest.source == "converted", "旧版から作り直せる"


class TestConvertibleQwen3AsrLayouts:
    """非 ``-hf`` の Qwen3-ASR (0.3.0 まで) は ``livecap-cli info`` に見える (#471)。"""

    def test_old_canonical_dir_is_listed_as_legacy(self, roots):
        models_root, cache_root = roots
        old = write_repo_dir(models_root / "Qwen--Qwen3-ASR-1.7B", {"config.json": b"{}", "model.safetensors": b"w" * 5}, repo_id="Qwen/Qwen3-ASR-1.7B")
        write_repo_dir(models_root / "Qwen--Qwen3-ASR-0.6B-hf", QWEN_FILES, repo_id="Qwen/Qwen3-ASR-0.6B-hf")

        hits = dict(legacy.scan_legacy_layouts(models_root, cache_root))

        assert hits[old] > 0
        assert models_root / "Qwen--Qwen3-ASR-0.6B-hf" not in hits, "-hf の正本は旧配置ではない"

    def test_external_non_hf_cache_is_adopted_once_the_hf_canonical_exists(self, roots, external):
        models_root, cache_root = roots
        hub, _ = external
        repo_dir = write_hub_snapshot(hub, "Qwen/Qwen3-ASR-0.6B", {"config.json": b"{}", "model.safetensors": b"w" * 5}).parent.parent

        (hit,) = legacy.scan_external_caches(models_root, cache_root)

        assert (hit.path, hit.repo_id, hit.adopted, hit.missing) == (
            repo_dir,
            "Qwen/Qwen3-ASR-0.6B",
            False,
            ("Qwen--Qwen3-ASR-0.6B-hf",),
        )

        write_repo_dir(models_root / "Qwen--Qwen3-ASR-0.6B-hf", QWEN_FILES, repo_id="Qwen/Qwen3-ASR-0.6B-hf")

        (adopted,) = legacy.scan_external_caches(models_root, cache_root)

        assert adopted.adopted is True and adopted.missing == ()

    def test_converted_destination_is_the_engines_hf_destination(self):
        """変換先として宣言した正本は、``-hf`` の engine が実際に使う path / repo id / required と同じ。"""
        from livecap_cli.engines.qwen3asr_engine import Qwen3ASREngine

        for size in ("0.6B", "1.7B"):
            engine = Qwen3ASREngine(device="cpu", model_name=f"Qwen/Qwen3-ASR-{size}-hf")
            spec = engine._repo_dir_spec()
            (destination,) = legacy._known_repo(f"Qwen/Qwen3-ASR-{size}").destinations
            assert destination.resolve(f"Qwen/Qwen3-ASR-{size}") == engine._get_local_model_path(Path("R")).name
            assert destination.manifest_repo_id(f"Qwen/Qwen3-ASR-{size}") == spec.repo_id
            assert destination.required == spec.required
            assert f"Qwen--Qwen3-ASR-{size}" in legacy.LEGACY_CONVERTIBLE_DIR_NAMES
