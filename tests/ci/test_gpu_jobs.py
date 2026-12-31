"""CPU-only Integration Tests and separate, required-PASS GPU checks."""

from __future__ import annotations

import fnmatch
import importlib.util
import subprocess
from pathlib import Path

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


class TestRunRequiredTests:
    def test_missing_passes_are_reported(self):
        output = "test_a PASSED\ntest_b SKIPPED (no model)\n"
        assert required.missing_passes(output, ["test_a", "test_b", "test_c"]) == ["test_b", "test_c"]

    def test_required_passes_match_complete_test_names(self):
        output = "tests/a.py::C::test_b[value] PASSED [ 50%]\ntests/a.py::test_other_test_a PASSED [100%]"
        assert required.missing_passes(output, ["test_a", "test_b[value]"]) == ["test_a"]

    def _fake_pytest(self, monkeypatch, *, code: int, stdout: str):
        def run(command, **kwargs):
            assert command[1:3] == ["-m", "pytest"]
            return subprocess.CompletedProcess(command, code, stdout=stdout, stderr="")

        monkeypatch.setattr(required.subprocess, "run", run)

    def test_all_required_passed(self, monkeypatch):
        _label, _args, tests = required.SUITES["reazonspeech-cache-identity"]
        self._fake_pytest(monkeypatch, code=0, stdout="\n".join(f"{t} PASSED" for t in tests))
        assert required.main(["run", "reazonspeech-cache-identity"]) == 0

    @pytest.mark.parametrize("suite", required.SUITES)
    def test_green_exit_with_a_skip_still_fails(self, monkeypatch, suite):
        """exit 0 でも、要求した test が PASSED していなければ落とす (skip が黙って緑にならない)。"""
        _, _, tests = required.SUITES[suite]
        assert tests
        output = "\n".join(f"{t} PASSED" for t in tests[:-1]) + f"\n{tests[-1]} SKIPPED"
        self._fake_pytest(monkeypatch, code=0, stdout=output)
        assert required.main(["run", suite]) == 1

    def test_pytest_failure_is_propagated(self, monkeypatch):
        self._fake_pytest(monkeypatch, code=3, stdout="")
        assert required.main(["run", "reazonspeech-cache-identity"]) == 3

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


def test_cpu_smoke_is_required(jobs):
    job = jobs["engine-smoke-cpu"]
    assert job["runs-on"] == "ubuntu-latest"
    step = _step(job, "Require WhisperS2T CPU smoke")
    assert step["env"]["LIVECAP_REQUIRE_ENGINE_SMOKE"] == "1"
    assert "run_required_tests.py smoke-cpu" in step["run"]


def test_manual_gpu_gates_are_preserved():
    assert len(required.SUITES["nonascii"][2]) == 11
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
