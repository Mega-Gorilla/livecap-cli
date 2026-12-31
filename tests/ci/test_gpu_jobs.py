"""CPU-only Integration Tests and separate, required-PASS GPU checks."""

from __future__ import annotations

import fnmatch
import importlib.util
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / ".github" / "scripts"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "integration-tests.yml"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


warm = _load("warm_engine_caches")
required = _load("run_required_tests")


@pytest.fixture(scope="module")
def jobs():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def _step(job: dict, name: str) -> dict:
    return next(step for step in job["steps"] if step.get("name") == name)


class TestWarmEngineCaches:
    def test_all_is_every_target_in_order(self):
        assert warm.resolve_targets(["all"]) == list(warm.TARGETS)

    @pytest.mark.parametrize("names", [[], ["nope"], ["parakeet", "nope"]])
    def test_unknown_or_missing_targets_are_rejected(self, names):
        with pytest.raises(ValueError):
            warm.resolve_targets(names)

    def test_int8_reazonspeech_is_warmed(self):
        """#409 の cache identity は int8 / float32 の両方を要求する。int8 が無いと skip してゲートが効かない。"""
        assert warm.TARGETS["reazonspeech-int8"] == {"engine_type": "reazonspeech", "use_int8": True}

    def test_unknown_target_exits_2(self):
        assert warm.main(["warm", "nope"]) == 2

    def test_voxtral_weights_and_processor_are_separate(self, monkeypatch, tmp_path):
        from livecap_cli import EngineFactory
        from livecap_cli.engines import hf_cache

        full, configs = [], []
        engine = SimpleNamespace(
            model_name="voxtral", _get_local_model_path=lambda root: root / "voxtral",
            model_manager=SimpleNamespace(
                get_models_dir=lambda: tmp_path, get_huggingface_cache_dir=lambda: tmp_path,
                get_temp_dir=lambda name: tmp_path / name,
            ),
            _get_or_download_model=full.append,
        )
        monkeypatch.setattr(EngineFactory, "create_engine", lambda **kw: engine)
        monkeypatch.setattr(hf_cache, "fetch_repo_dir", lambda repo, **kw: configs.append(kw))
        monkeypatch.setattr(warm, "_patch_uname_for_lhotse", lambda: None)
        assert warm.main(["warm", "--prepare-cpu", "voxtral-processor"]) == 0
        assert not full and configs[0]["destination"] == tmp_path / "voxtral-processor"
        assert set(configs[0]["allow_patterns"]) == {"config.json", "preprocessor_config.json", "tekken.json"}
        assert warm.main(["warm", "--prepare-cpu", "voxtral"]) == 0
        assert full == [tmp_path] and len(configs) == 1
        assert warm.main(["warm", "voxtral-processor"]) == 2

    def test_cpu_preparation_does_not_warm_cuda_or_swallow_errors(self, monkeypatch):
        def fail(name):
            raise RuntimeError(name)

        monkeypatch.setattr(warm, "_patch_uname_for_lhotse", lambda: None)
        monkeypatch.setattr(warm, "warm", lambda name: pytest.fail(name))
        monkeypatch.setattr(warm, "prepare_cpu", fail)
        with pytest.raises(RuntimeError, match="canary"):
            warm.main(["warm", "--prepare-cpu", "canary"])


class TestRunRequiredTests:
    @pytest.fixture(autouse=True)
    def summary(self, monkeypatch, tmp_path):
        path = tmp_path / "summary.md"
        monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(path))
        monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
        return path

    def test_missing_passes_are_reported(self):
        output = "test_a PASSED\ntest_b SKIPPED (no model)\n"
        assert required.missing_passes(output, ["test_a", "test_b", "test_c"]) == ["test_b", "test_c"]

    def test_required_passes_match_complete_test_names(self):
        output = "tests/a.py::C::test_b[value] PASSED [ 50%]\ntests/a.py::test_other_test_a PASSED [100%]"
        assert required.missing_passes(output, ["test_a", "test_b[value]"]) == ["test_a"]

    def _fake_pytest(self, monkeypatch, *, code: int, stdout: str):
        def run(command, **kwargs):
            assert command[1:3] == ["-m", "pytest"]
            assert "GITHUB_STEP_SUMMARY" not in kwargs["env"]
            assert "GITHUB_OUTPUT" not in kwargs["env"]
            return subprocess.CompletedProcess(command, code, stdout=stdout, stderr="")

        monkeypatch.setattr(required.subprocess, "run", run)

    def test_all_required_passed(self, monkeypatch, summary):
        _label, _args, tests = required.SUITES["reazonspeech-cache-identity"]
        self._fake_pytest(monkeypatch, code=0, stdout="\n".join(f"{t} PASSED" for t in tests))
        assert required.main(["run", "reazonspeech-cache-identity"]) == 0
        report = summary.read_text(encoding="utf-8")
        assert "**Status**: Success" in report and "4/4" in report

    @pytest.mark.parametrize("suite", required.SUITES)
    def test_green_exit_with_a_skip_still_fails(self, monkeypatch, suite, summary):
        """exit 0 でも、要求した test が PASSED していなければ落とす (skip が黙って緑にならない)。"""
        _, _, tests = required.SUITES[suite]
        assert tests
        output = "\n".join(f"{t} PASSED" for t in tests[:-1]) + f"\n{tests[-1]} SKIPPED"
        self._fake_pytest(monkeypatch, code=0, stdout=output)
        assert required.main(["run", suite]) == 1
        report = summary.read_text(encoding="utf-8")
        assert "Failure" in report and "Success" not in report
        assert tests[-1] in report and "pytest exit: 0; gate exit: 1" in report

    def test_pytest_failure_is_propagated(self, monkeypatch, summary):
        self._fake_pytest(monkeypatch, code=3, stdout="")
        assert required.main(["run", "reazonspeech-cache-identity"]) == 3
        report = summary.read_text(encoding="utf-8")
        assert "Failure" in report and "pytest exit: 3; gate exit: 3" in report

    def test_unknown_suite(self):
        assert required.main(["run", "nope"]) == 2


def test_cpu_pipeline_covers_both_platforms_and_requires_windows_realtime(jobs):
    pipeline = jobs["transcription-pipeline"]
    assert pipeline["runs-on"] == "${{ matrix.os }}"
    assert set(pipeline["strategy"]["matrix"]["os"]) == {"ubuntu-latest", "windows-latest"}
    step = _step(pipeline, "Require realtime E2E (Windows CPU)")
    assert step["if"] == "runner.os == 'Windows'"
    assert step["env"]["LIVECAP_ENABLE_REALTIME_E2E"] == "1"
    assert step["env"]["LIVECAP_REQUIRE_REALTIME_E2E"] == "1"
    assert "run_required_tests.py realtime-cpu" in step["run"]
    control = _step(pipeline, "Require Windows CPU kernel cache control")
    assert control["if"] == "runner.os == 'Windows'"
    assert "run_required_tests.py windows-runtime-cpu" in control["run"]
    assert required.SUITES["windows-runtime-cpu"][2] == ["test_cpu_path_is_unaffected"]
    assert "test_cpu_path_is_unaffected" in required.SUITES["windows-runtime"][2]


def test_cpu_smoke_is_required(jobs):
    job = jobs["engine-smoke-cpu"]
    assert job["runs-on"] == "ubuntu-latest"
    step = _step(job, "Require WhisperS2T CPU smoke")
    assert step["env"]["LIVECAP_REQUIRE_ENGINE_SMOKE"] == "1"
    assert "run_required_tests.py smoke-cpu" in step["run"]


def test_windows_cpu_probes_are_a_required_subset_of_full_nonascii():
    _, args, cases = required.SUITES["nonascii-cpu"]
    assert set(cases) == {
        "test_real_model_boundary[engine.whispers2t.load_model]",
        "test_real_model_boundary[engine.whispers2t.utterance_wav]",
    }
    assert set(cases) <= set(required.SUITES["nonascii"][2])
    assert {arg.split("::")[-1] for arg in args if "::" in arg} == set(cases)


def _collected_cases(*args):
    # Compare against pytest's selection, not a second copy of the gate's list.
    env = os.environ.copy()
    for name in ("GITHUB_STEP_SUMMARY", "GITHUB_OUTPUT", "PYTEST_ADDOPTS"):
        env.pop(name, None)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "--color=no", *args],
        env=env, cwd=REPO_ROOT, capture_output=True, encoding="utf-8", errors="replace", timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return {
        line.rsplit("::", 1)[-1] for line in result.stdout.splitlines()
        if line.startswith("tests/") and "::" in line
    }


def test_default_collection_excludes_both_reazonspeech_smoke_cases():
    cases = _collected_cases("tests/integration/engines")
    assert "test_engine_smoke_with_real_audio[whispers2t_cpu_en]" in cases
    assert not any("reazonspeech_cpu_ja" in case for case in cases)


def test_windows_model_contracts(jobs):
    job = jobs["model-contracts-cpu"]
    assert job["needs"] == "nonascii-scope"
    assert job["runs-on"] == "windows-latest"
    assert job["env"]["CUDA_VISIBLE_DEVICES"] == "-1"
    assert job["env"]["LIVECAP_NONASCII_REAL_MODELS"] == "1"
    assert job["env"]["LIVECAP_CORE_ASCII_STAGING_DIR"] == "${{ github.workspace }}/.ci-staging"
    rows = job["strategy"]["matrix"]["include"]
    assert {row["model"]: row["contract"] for row in rows} == {
        "reazonspeech": "reazonspeech-cache-identity",
        "voxtral": "voxtral-language",
        "parakeet": "nemo-temp-parakeet",
        "canary": "nemo-temp-canary",
    }
    warmup = _step(job, "Prepare managed assets without inference")
    contract = _step(job, "Require CPU contract")
    assert "--prepare-cpu ${{ matrix.targets }}" in warmup["run"]
    assert "run_required_tests.py ${{ matrix.contract }}" in contract["run"]
    assert "if" not in contract and job["steps"].index(warmup) < job["steps"].index(contract)
    check = _step(job, "Require non-ASCII CPU probes")
    assert "run_required_tests.py nonascii-${{ matrix.model }}" in check["run"]
    assert check["if"] == "needs.nonascii-scope.outputs.run == 'true'"
    qwen = _step(job, "Require Qwen3-ASR CPU load")
    assert "run_required_tests.py nonascii-qwen3asr" in qwen["run"]
    assert qwen["if"] == _step(job, "Prepare Qwen3-ASR")["if"] == "matrix.model == 'voxtral' && " + check["if"]
    smoke = _step(job, "Require ReazonSpeech CPU smoke and confidence")
    assert "run_required_tests.py reazonspeech-cpu" in smoke["run"]
    assert smoke["if"] == "matrix.model == 'reazonspeech'"
    assert "reazonspeech-int8" in next(r["targets"].split() for r in rows if r["model"] == "reazonspeech")
    assert next(r["targets"] for r in rows if r["model"] == "voxtral") == "voxtral-processor"
    assert set(required.SUITES["nemo-temp"][2]) == {
        case for name in ("parakeet", "canary") for case in required.SUITES["nemo-temp-" + name][2]
    }


def test_voxtral_load_uses_a_dedicated_windows_cpu_job(jobs):
    job = jobs["voxtral-load-cpu"]
    assert job["needs"] == "nonascii-scope"
    assert job["if"] == "needs.nonascii-scope.outputs.run == 'true'"
    assert job["runs-on"] == "windows-latest"
    assert job["env"]["CUDA_VISIBLE_DEVICES"] == "-1"
    assert job["env"]["LIVECAP_NONASCII_REAL_MODELS"] == "1"
    for name in ("LIVECAP_CORE_MODELS_DIR", "LIVECAP_CORE_CACHE_DIR", "LIVECAP_NONASCII_ROOT"):
        assert job["env"][name].startswith("${{ github.workspace }}/")
    assert "--extra engines-qwen3asr" in _step(job, "Sync CPU dependencies")["run"]
    warmup = _step(job, "Prepare Voxtral weights")
    check = _step(job, "Require Voxtral CPU load")
    assert warmup["run"].endswith("--prepare-cpu voxtral")
    assert check["run"].endswith("run_required_tests.py nonascii-voxtral-load")
    assert check["env"]["HF_HUB_OFFLINE"] == "1"
    assert "if" not in check and job["steps"].index(warmup) < job["steps"].index(check)


def test_hosted_probes_cover_original_collection_except_gpu_and_voxtral_inference(jobs):
    timeout = _step(jobs["transcription-pipeline"], "Require non-ASCII harness timeout")
    assert "run_required_tests.py nonascii-timeout" in timeout["run"]
    assert timeout["if"] == "runner.os == 'Windows' && needs.nonascii-scope.outputs.run == 'true'"
    rows = jobs["model-contracts-cpu"]["strategy"]["matrix"]["include"]
    suites = ["nonascii-cpu", "nonascii-qwen3asr", "nonascii-timeout", "nonascii-voxtral-load"]
    suites.extend("nonascii-" + row["model"] for row in rows)
    hosted = set()
    for suite in suites:
        _, args, cases = required.SUITES[suite]
        assert {arg.split("::")[-1] for arg in args if "::" in arg} == set(cases)
        hosted.update(cases)
    collected = _collected_cases("tests/nonascii", "-m", "nonascii_paths and slow")
    assert collected == set(required.SUITES["nonascii"][2])
    assert hosted == collected - {
        "test_real_model_boundary[engine.voxtral.utterance_wav]",
        "test_gpu_boundary[framework.pytorch.cuda_jiterator_kernel_cache]",
    }


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_runtime_child_requires_cuda_without_retry(monkeypatch, capsys, device):
    """Exercise the actual child script with a fake engine, without a GPU."""
    runtime = runpy.run_path(str(REPO_ROOT / "tests/integration/runtime/test_whispers2t_nonascii_temp.py"))
    calls = []

    def create(name, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            device=device, load_model=lambda: None,
            transcribe=lambda *args: SimpleNamespace(text="ok"),
        )

    monkeypatch.setitem(sys.modules, "livecap_cli.engines", SimpleNamespace(EngineFactory=SimpleNamespace(create_engine=create)))
    monkeypatch.setitem(sys.modules, "livecap_cli.runtime", SimpleNamespace(current_pytorch_runtime=lambda: None))
    monkeypatch.setattr(sys, "argv", ["-c", str(runtime["_AUDIO"])])
    exec(runtime["_CHILD"], {})
    result = json.loads(capsys.readouterr().out.split(runtime["_SENTINEL"])[1])
    assert calls[0]["device"] == "cuda" and calls[0]["allow_cpu_fallback"] is False
    assert result["ok"] is (device == "cuda")
    if device == "cpu":
        assert "CUDA required" in result["error"]


def test_manual_gpu_gates_are_preserved():
    assert len(required.SUITES["nonascii"][2]) == 16
    assert len(required.SUITES["windows-runtime"][2]) == 7
    assert len(required.SUITES["voxtral-language"][2]) == 5
    assert len(required.SUITES["nemo-temp"][2]) == 2
    _, linux_args, linux_tests = required.SUITES["smoke-linux-gpu"]
    _, _, windows_tests = required.SUITES["smoke-windows-gpu"]
    assert "not voxtral" in linux_args
    assert set(windows_tests) - set(linux_tests) == {
        "test_engine_smoke_with_real_audio[voxtral_gpu_en]",
        "test_engine_smoke_with_real_audio[voxtral_gpu_default_language]",
    }


def test_scripts_are_in_the_pull_request_paths():
    triggers = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    paths = (triggers.get("on") or triggers[True])["pull_request"]["paths"]
    for script in SCRIPTS.glob("*.py"):
        rel = script.relative_to(REPO_ROOT).as_posix()
        assert any(fnmatch.fnmatch(rel, pattern) for pattern in paths), rel
