"""Regression checks for the evaluated components, independent of the simulator."""
import ast
import inspect
from pathlib import Path
import re

import pytest

from ambench_harness.x650 import benchmark, cloud_execution, cloud_grasp, entry_bank
from ambench_harness.x650 import benchmark_insert_probe


@pytest.mark.parametrize("name", [
    "cloud_grasp", "cloud_strips", "grasp_safety", "insertion", "allocation",
    "fast_control", "arc_nmpc", "flight", "mpc",
])
def test_pure_modules_do_not_dispatch_by_job_seed_or_scene(name):
    # A guard against accidental routing. This is not a proof against hidden priors.
    tree = ast.parse(Path(benchmark.__file__).with_name(name + ".py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert not re.search(r"\b[KAI][123]\b", node.value)
        if isinstance(node, ast.arg):
            assert node.arg not in {"job", "task", "target_id", "seed", "layout", "case", "report"}
        if isinstance(node, ast.ImportFrom):
            assert not {"missions", "high_lamp", "shelf", "side_plan", "side_score", "workcell"} & {
                alias.name for alias in node.names
            }


def test_model_receives_only_the_four_measured_fields():
    from dataclasses import fields
    assert {f.name for f in fields(cloud_grasp.Observation)} == {"mask", "depth", "K", "camera_to_world"}
    for function in (cloud_execution.side, cloud_execution.top):
        assert not {"case", "seed", "job", "target", "score"} & set(inspect.signature(function).parameters)


def test_shared_layout_single_exposure_and_disjoint_diagnostic():
    left, right = (benchmark.protocol(m) for m in ("geometry", "mask"))
    differing = {key for key in left.keys() | right.keys() if left.get(key) != right.get(key)}
    assert differing == {"version", "method", "selector", "observation_policy", "proposal_method"}
    assert left["viewpoint_mode"] == "single" and left["retries"] == 0
    assert set(benchmark.VERSIONS.values()).isdisjoint(
        benchmark_insert_probe.VERSIONS.values())
    entry_bank.validate(benchmark.calibration())


def test_losing_or_modifying_the_calibration_is_fatal(monkeypatch, tmp_path):
    path = tmp_path/"changed.json"
    path.write_bytes(benchmark.BANK.read_bytes() + b" ")
    monkeypatch.setattr(benchmark, "BANK", path)
    with pytest.raises(ValueError, match="calibration"):
        benchmark.calibration()
