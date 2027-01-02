"""Independent replay selection and geometry; no physics process required."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.diagnostics import x650_stage_retention as diag


def fixture():
    plan = dict(mode="run", methods=["stable"], seeds=[21], jobs=["I1", "I2", "I3"],
                cells=[], identities={"stable": diag.stage.METHODS["stable"]}, hashes={})
    report = dict(mode="run", ready=True, issues=[], slots=[])
    for job, count in (("I1", 1), ("I2", 1), ("I3", 2)):
        hashes = [str(i)*64 for i in range(1, count+1)]
        plan["hashes"][job+"-21"] = hashes
        for i, sha in enumerate(hashes, 1):
            plan["cells"].append([f"stable-{i}", job, 21])
            report["slots"].append(dict(job=job, seed=21, index=i, sha256=sha, method="stable",
                    status="scored", observed=True, mismatch=None, grasped=(i==1)))
    return plan, report


def test_selects_only_four_targets():
    plan, report = fixture()
    rows = diag.index_report(plan, report, "stable", [21])
    assert len(rows) == 4 and rows["I3", 21, 2]["grasped"] is False


@pytest.mark.parametrize("wrong", ["seed", "duplicate_seed", "method", "miss", "repeat",
                                   "incomplete", "bad_source", "not_scored", "swapped", "missing"])
def test_rejects_incomplete_or_modified_evidence(wrong):
    plan, report = fixture()
    method = "stable"
    seeds = [21]
    if wrong == "seed":
        seeds = [2]
    if wrong == "duplicate_seed":
        seeds = [21, 21]
    if wrong == "method":
        method = "segmented"
    if wrong == "miss":
        plan["cells"].pop()
    if wrong == "repeat":
        report["slots"][-1] = report["slots"][-2]
    if wrong == "incomplete":
        report["ready"] = False
    if wrong == "bad_source":
        report["slots"][-1]["sha256"] = "1"*64
    if wrong == "not_scored":
        report["slots"][0]["grasped"] = None
    if wrong == "swapped":
        report["slots"][0]["method"] = "pointed"
    if wrong == "missing":
        report["slots"].pop()
    with pytest.raises(ValueError):
        diag.index_report(plan, report, method, seeds)


def test_only_selected_cycle():
    data = dict(t=np.arange(5)/120, cycle=np.array([0, 0, 0, 1, 1]))
    assert diag.selected_cycle(data, 2).tolist() == [3, 4]
    with pytest.raises(ValueError):
        diag.selected_cycle(data, 1)
    data["cycle"] = np.array([0, 1, 0, 1, 1])
    with pytest.raises(ValueError):
        diag.selected_cycle(data, 2)


@pytest.mark.parametrize("yaw", [0., .35, -2.])
def test_sleeve_projection_is_rigid_transform_invariant(yaw):
    n = 3
    world = Rotation.from_euler("z", yaw)
    orientation = world*Rotation.from_euler("y", np.pi/2)
    p = np.broadcast_to([.35, -.2, 3.], (n, 3))
    offset = world.apply([[0., 0., 0.], [-.025, 0., 0.], [.1, 0., 0.]])
    body = np.column_stack((p, np.tile(world.as_quat(), (n, 1))))
    tcp = np.column_stack((p+offset, np.tile(orientation.as_quat(), (n, 1))))
    width = diag.sleeve_overlap(tcp, body, [-.0093, .0093])
    assert np.allclose(width, [.0186, .0093, 0.])
