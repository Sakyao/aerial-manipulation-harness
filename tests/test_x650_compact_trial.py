"""Check backend isolation, timing nesting and counterfactual evidence without starting Kit."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.x650 import compact_trial as ct
from ambench_harness.x650.control_replay import pack


class Solver:
    def reset(self):
        pass

    def solve_native(self, *args):
        return 0, 1, np.array([.1, -.13, 43., .04, -.03, .01])


def inputs():
    p = np.array([.02, -.1, 1.2])
    state = p, np.eye(3), np.zeros(3), np.zeros(3), ct.l1.ARM, np.array([.031, .031]), np.zeros(4)
    return pack(state, p, 0., ct.l1.ARM, ct.l1.OPEN, None)


def test_balanced_schedule_and_locked_configuration(tmp_path):
    rows = ct._schedule(ct.JOBS, [601, 602, 603], True)
    assert len(rows) == 27
    for j in ct.JOBS:
        assert {r["backend"] for r in rows[::3] if r["job"] == j} == set(ct.PATHS)
    for row in rows:
        a = ct._args(dict(kit_root="kit", arc_solver="solver"), row, tmp_path)
        assert a[a.index("--observation-policy")+1] == "feedback"
        assert {"--active-view", "--slew-reference", "--timing"} <= set(a)
        assert ("--fast-control" in a) == (row["backend"] == "fast")
        assert ("--arc-native" in a) == (row["backend"] != "linear")
    with pytest.raises(ValueError):
        ct._schedule(["K1"], [601, 601], False)
    with pytest.raises(ValueError):
        ct._schedule(["K2"], [601], False)


@pytest.mark.parametrize("name", list(ct.PATHS))
def test_installed_path_records_command_and_restores_production(monkeypatch, tmp_path, name):
    before = ct.l1.run, ct.l1.make_control, ct.l1.LoadCompensation
    plant = ct.compact_replay.benchmark._Sink()

    def fake_episode(_, model, case, home, out, video, control, *args):
        assert (type(control), type(control.compensation)) == ct.PATHS[name]
        control.step(*ct.unpack(inputs()))
        return dict(ticks=1)

    monkeypatch.setattr(ct.l1, "_episode", fake_episode)
    with ct._installed(name, dict(backend=name)):
        result = ct.l1.run(plant, ct.l1.X650Model("tilt"), dict(job="K1"), None, tmp_path, False,
                           timing=True, fast_control=name == "fast", arc_solver=None if name=="linear" else Solver())
    assert (ct.l1.run, ct.l1.make_control, ct.l1.LoadCompensation) == before
    assert result["trial"] == dict(backend=name, **ct._label(name))
    actual = ct._array(tmp_path/"trial_outputs.npz", 1, 15 if name == "linear" else 33)
    cmd, arm, finger = plant.command
    assert ct._equal(actual[0, :12], np.r_[cmd.thrust, cmd.tilt, arm, finger])
    with pytest.raises(RuntimeError):
        with ct._installed(name, {}):
            raise RuntimeError("stop")
    assert (ct.l1.run, ct.l1.make_control, ct.l1.LoadCompensation) == before


def test_motion_timing_excludes_settle_and_checks_nested_clock(tmp_path):
    t = ct.StepTiming()
    t.samples = [(0, 200, 50, 400, 500, 0, 1000), (0, 200, 70, 550, 400, 0, 1100)]
    raw = dict(timing=t.save(tmp_path, ct.HZ, ros=False, video=False))
    solver = tmp_path/"nmpc.csv"
    solver.write_text("tick,status,solve_ns\n"+"".join(f"{i},0,999\n" for i in range(ct.HZ))
                      + "120,0,110\n121,0,115\n")
    times = ct._timing(tmp_path, raw, 2, True)
    assert times["solve"].tolist() == [110, 115]
    assert times["outside_solve"].tolist() == [290, 435]
    with pytest.raises(ValueError, match="Unexpected"):
        ct._timing(tmp_path, {}, 0, True)
    solver.write_text(solver.read_text().replace(",115", ",250"))
    with pytest.raises(ValueError, match="native"):
        ct._timing(tmp_path, raw, 2, True)
    with pytest.raises(ValueError, match="linear"):
        ct._timing(tmp_path, raw, 2, False)


def record(n=2):
    return dict(case={}, scene={}, settled={}, frame={"depth":np.zeros((2, 2))},
                inputs=np.zeros((ct.HZ+n, 38)), outputs=np.zeros((ct.HZ+n, 33)),
                timing={"control":np.array([200,300])} if n else {},
                metrics=dict(job="K1", seed=601, ticks=n, success=False, outcome="no_grasp", stages={},
                             audit_passed=None, evidence_sha256={"states.csv":"abc"} if n else {}))


def test_pair_requires_equal_nominal_inputs_and_checks_signed_zero(tmp_path):
    arms = dict(fast=record(), compact=record())
    assert ct._pair(arms, tmp_path)["motion_timing_pair"]
    arms["compact"]["outputs"][ct.HZ, 0] = -0.
    with pytest.raises(ValueError, match="ARC outputs"):
        ct._pair(arms, tmp_path)
    arms["compact"]["case"]["seed"] = 602
    with pytest.raises(ValueError, match="nominal"):
        ct._pair(arms, tmp_path)


def test_different_feedback_uses_both_replays_and_retains_real_verdict(tmp_path, monkeypatch):
    arms = dict(fast=record(), compact=record(0))
    arms["fast"]["metrics"]["success"] = True
    arms["compact"]["frame"]["depth"][0,0] = 1.
    calls = []

    def replay(data, name, build):
        calls.append((name, len(data)))
        return np.zeros((len(data), 33))

    monkeypatch.setattr(ct, "_replay", replay)
    p = ct._pair(arms, tmp_path, "build")
    assert calls == [("compact", ct.HZ+2), ("fast", ct.HZ)]
    assert p["same_input_evidence"] == "cross_replay" and p["bitwise_equal"]
    assert not any(p[k] for k in ("same_physical_verdict", "same_inputs", "motion_timing_pair", "same_first_frame"))
    assert ct._pair(arms, tmp_path) == p
    assert len(calls) == 2
    arms["fast"]["outputs"][2, 17] = .02
    with pytest.raises(ValueError, match="diverged"):
        ct._pair(arms, tmp_path)


def test_refusal_is_valid_but_does_not_create_motion_measurements(tmp_path):
    assert not ct._timing(tmp_path, {}, 0, True)
    pair = ct._pair(dict(fast=record(0), compact=record(0)), tmp_path)
    assert pair["same_inputs"] and not pair["motion_timing_pair"] and pair["same_states"] is None


def test_batch_dispatches_new_processes_audits_and_blocks_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(ct, "_runtime", lambda _: {})
    monkeypatch.setattr(ct, "_audit_arm", lambda out, row, identity: record())
    started = []

    class Child:
        def __init__(self, cmd, **kwargs):
            assert cmd[1:4] == ["-m", ct.MODULE, "_child"]
            self.pid = 200 + len(started)
            started.append(cmd)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(ct.subprocess, "Popen", Child)
    args = SimpleNamespace(output=tmp_path/"run", kit_root=tmp_path/"kit", arc_solver=tmp_path/"build",
                           jobs=["K1"], seed=[601, 602], include_linear=False)
    report = ct.run(args)
    assert len(started) == 4 and report["verified_pairs"] == 2 and report["complete"]
    assert report["matched_arc"]["all"]["fast"]["ticks"] == 4
    ct.main(["verify", "--input", str(args.output)])
    with pytest.raises(FileExistsError):
        ct.run(args)
    p = args.output/"K1-601"/"compact.process.json"
    p.write_text(p.read_text().replace("201", "200"))
    assert not ct.audit(args.output)["complete"]
    with pytest.raises(ValueError, match="differs"):
        ct.main(["verify", "--input", str(args.output)])


@pytest.mark.skipif(not os.getenv("X650_ARC_BUILD"), reason="requires native solver")
def test_native_cross_replay_all_columns():
    data = np.tile(inputs(), (ct.HZ+2, 1))
    data[-1, 30] = .04
    outputs = [ct._replay(data, k, Path(os.environ["X650_ARC_BUILD"])) for k in ("fast", "compact")]
    assert outputs[0].shape == (ct.HZ+2, 33) and ct._equal(*outputs)
