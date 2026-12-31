"""Public workflows use hosted runners and cancel only superseded PR runs."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"

PR_GROUP = "${{ github.workflow }}-${{ github.event.pull_request.number || github.run_id }}"
PR_ONLY_CANCEL = "${{ github.event_name == 'pull_request' }}"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _triggers(workflow: dict) -> set[str]:
    # PyYAML は `on:` を真偽値 True として読む
    on = workflow.get("on", workflow.get(True))
    if isinstance(on, str):
        return {on}
    if isinstance(on, list):
        return set(on)
    return set(on or {})


ALL = sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])
PR_TRIGGERED = [p for p in ALL if "pull_request" in _triggers(_load(p))]


def test_the_expected_workflows_are_covered():
    names = {p.name for p in PR_TRIGGERED}
    assert {"core-tests.yml", "core-tests-windows.yml", "integration-tests.yml"} <= names


@pytest.mark.parametrize("path", PR_TRIGGERED, ids=lambda p: p.name)
def test_pr_runs_cancel_superseded_runs_of_the_same_pr(path):
    concurrency = _load(path).get("concurrency")

    assert concurrency == {"group": PR_GROUP, "cancel-in-progress": PR_ONLY_CANCEL}, (
        f"{path.name}: PR の run は PR 番号ごとの group で取り消し、PR 以外は run_id で取り消さない"
    )


@pytest.mark.parametrize("path", ALL, ids=lambda p: p.name)
def test_public_jobs_use_only_github_hosted_cpu_runners(path):
    """Check the entire directory, including manual workflows and matrix jobs."""
    workflow = _load(path)
    hosted = {"ubuntu-latest", "windows-latest"}
    for name, job in workflow["jobs"].items():
        runner = job.get("runs-on")
        if runner == "${{ matrix.os }}":
            matrix = job["strategy"]["matrix"]
            assert "include" not in matrix, (path.name, name)
            labels = matrix["os"]
            assert isinstance(labels, list) and labels, (path.name, name)
        else:
            labels = [runner]
        for label in labels:
            assert isinstance(label, str) and label in hosted, (path.name, name, label)
