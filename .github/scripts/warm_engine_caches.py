"""Prepare managed models without inference on hosted CPU, or warm a GPU cache.

Usage::

    python .github/scripts/warm_engine_caches.py <target> [<target> ...]
    python .github/scripts/warm_engine_caches.py all
    python .github/scripts/warm_engine_caches.py --prepare-cpu <target> [<target> ...]

--prepare-cpu downloads only the required assets, never loads the models and
fails on preparation errors. The CPU-only target ``voxtral-processor`` omits
the weights and uses a separate directory; ``voxtral`` prepares the full model.

Targets are the keys of ``TARGETS``. A failed load is printed as ``SKIP`` and does
not fail the step - the tests that need the model decide (most of them require
``PASSED``). Each engine is cleaned up before the next one so VRAM does not pile up.

Run separately on reviewed commits (Windows: every target; Linux: everything but Voxtral,
which needs 16 GB). Notes on targets:

* ``reazonspeech-int8``: the #409 cache identity check needs both the int8 and the
  float32 model; without int8 it skips and the gate stops working.
* ``qwen3asr``: the non-ASCII probe needs the managed model before going offline.
"""

from __future__ import annotations

import gc
import os
import sys
from typing import Any, Sequence

#: target -> EngineFactory.create_engine() keyword arguments (device is always cuda)
TARGETS: dict[str, dict[str, Any]] = {
    "reazonspeech": {"engine_type": "reazonspeech"},
    "reazonspeech-int8": {"engine_type": "reazonspeech", "use_int8": True},
    "whispers2t": {"engine_type": "whispers2t", "language": "en", "model_size": "base"},
    "parakeet": {"engine_type": "parakeet"},
    "parakeet_ja": {"engine_type": "parakeet_ja"},
    "canary": {"engine_type": "canary", "language": "en"},
    "voxtral": {"engine_type": "voxtral", "language": "en"},
    "qwen3asr": {"engine_type": "qwen3asr"},
}


def _patch_uname_for_lhotse() -> None:
    """lhotse calls ``os.uname()``, which Windows lacks. Keep in sync with ``tests/conftest.py``."""
    if sys.platform != "win32" or hasattr(os, "uname"):
        return
    from collections import namedtuple

    UnameResult = namedtuple("UnameResult", ["sysname", "nodename", "release", "version", "machine"])

    def uname():
        # Avoid platform.* calls that might recurse back to os.uname
        return UnameResult(
            sysname="Windows",
            nodename=os.environ.get("COMPUTERNAME", "unknown"),
            release=os.environ.get("OS", "unknown"),
            version="10.0.xxxx",
            machine=os.environ.get("PROCESSOR_ARCHITECTURE", "AMD64"),
        )

    os.uname = uname


def resolve_targets(names: Sequence[str], *, cpu: bool = False) -> list[str]:
    """``all`` -> every target in order; otherwise the given names, validated."""
    if list(names) == ["all"]:
        return list(TARGETS)
    choices = [*TARGETS, "voxtral-processor"] if cpu else list(TARGETS)
    unknown = [name for name in names if name not in choices]
    if unknown or not names:
        raise ValueError(f"unknown or missing targets {unknown or names!r}; choose from {choices} or 'all'")
    return list(names)


def prepare_cpu(name: str) -> None:
    from livecap_cli import EngineFactory
    from livecap_cli.engines.hf_cache import fetch_repo_dir

    processor_only = name == "voxtral-processor"
    engine = EngineFactory.create_engine(**TARGETS["voxtral" if processor_only else name], device="cpu")
    manager = engine.model_manager
    models = manager.get_models_dir()
    if processor_only:
        # Never publish an incomplete checkpoint at the production model path.
        files = ("config.json", "preprocessor_config.json", "tekken.json")
        path = engine._get_local_model_path(models)
        fetch_repo_dir(
            engine.model_name,
            hub_root=manager.get_huggingface_cache_dir(),
            staging_root=manager.get_temp_dir("downloads"),
            destination=path.with_name(path.name + "-processor"),
            variant="processor",
            allow_patterns=files,
            required=files,
        )
    else:
        engine._get_or_download_model(models)


def warm(name: str) -> bool:
    import torch

    from livecap_cli import EngineFactory

    options = dict(TARGETS[name])
    engine_type = options.pop("engine_type")
    engine = None
    try:
        engine = EngineFactory.create_engine(engine_type=engine_type, device="cuda", **options)
        engine.load_model()
        print(f"[{name}] cached at: {engine.model_manager.models_root}", flush=True)
        return True
    except Exception as exc:  # noqa: BLE001 - a failed warm-up is reported, the tests decide
        print(f"[{name}] SKIP (warm-up failed): {exc}", flush=True)
        return False
    finally:
        if engine is not None and hasattr(engine, "cleanup"):
            engine.cleanup()
        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(argv: Sequence[str]) -> int:
    cpu = len(argv) > 1 and argv[1] == "--prepare-cpu"
    try:
        names = resolve_targets(argv[2:] if cpu else argv[1:], cpu=cpu)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _patch_uname_for_lhotse()
    for name in names:
        if cpu:
            prepare_cpu(name)
        else:
            warm(name)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
