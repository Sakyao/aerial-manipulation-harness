"""Protocol and process tests with synthetic traces. No Isaac or model claims."""
import copy
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.x650 import delivery, recover_protocol as p, recover_run as runner
from ambench_harness.x650 import recover_vlm as vlm, transfer_recovery as tr, workcell
from ambench_harness.x650.arc_native import _LIB
from test_x650_recover_protocol import camera, trace
from test_x650_recover_vlm import Scripted, info


def _sample(job, *, offset=0., shift=0.):
    old, report, measurements = trace()
    case = workcell.make_case(old["seed"], job)
    for key in ("objects", "anchors", "sizes", "rotations"):
        report[key] = {case["target"]: report[key][old["target"]]}
    a = measurements["states"]
    dx = offset*delivery._blend(a[:, 0], 17.5, 31.75) + shift*delivery._blend(a[:, 0], 32.25, 36.25)
    a[:, [1, 8]] += dx[:, None]
    return case, report, measurements


def test_layout_speed_causality_and_handoff_budget():
    model = runner.X650Model("tilt")
    for job in tr.JOBS:
        for seed in range(701, 706):
            case = workcell.make_case(seed, job)
            source = case["layout"][case["task"]][:3]
            assert case["destination"] == [-.51, .53, .932]
            assert .70-abs(case["destination"][0]+tr.OFFSET) == pytest.approx(.45)
            nominal = delivery.trajectory(model, np.array([-1., -.4, 1.78]), runner.ARM,
                                          dict(center=source, yaw=.8), case["destination"])
            base = p.path(nominal, "nominal")
            lateral = tr.path(nominal, "lateral")
            revised = tr.path(nominal, "lateral", [-.26, 0.])
            for i in range(6):
                np.testing.assert_array_equal(lateral[i][:p.START], base[i][:p.START])
                np.testing.assert_array_equal(lateral[i][:p.HANDOFF], revised[i][:p.HANDOFF])
                np.testing.assert_allclose(revised[i][p.HANDOFF+p.EXTRA:], base[i][p.HANDOFF+p.EXTRA:])
            np.testing.assert_allclose(lateral[2][p.HANDOFF]-base[2][p.HANDOFF], [.26, 0., 0.])
            assert np.linalg.norm(revised[3][p.START:p.HANDOFF+p.EXTRA], axis=1).max() < .15
    with pytest.raises(ValueError):
        tr.path(nominal, "short")
    with pytest.raises(ValueError):
        tr.path(nominal, "lateral", [.301, 0.])
    nominal[2][p.START+1, 0] += .1
    with pytest.raises(ValueError, match="150"):
        tr.path(nominal, "lateral")


@pytest.mark.parametrize("job", tr.JOBS)
def test_measured_handoff_final_score_and_no_label_leak(job):
    for c, offset in zip(tr.CONDITIONS, [0., tr.OFFSET]):
        case, report, raw = _sample(job, offset=offset)
        a = raw["states"][:p.HANDOFF+1]
        first = tr.classify(case, report, a, c)
        assert first["verified"] and first["held"] and first["grasp"]
        assert first["transport"] == (c == "nominal")
        other = next(x for x in tr.CONDITIONS if x != c)
        assert not tr.classify(case, report, a, other)["verified"]
        packet = tr.observation(a, camera(), case["destination"])
        for agent in p.AGENTS:
            action = p.decide(packet, agent)
            assert (action["skill"] == "translate") == (agent == "feedback" and c == "lateral")
            _, _, revised = _sample(job, offset=offset, shift=action["delta_xy_m"][0])
            result = p.score(case, report, revised["states"], action)
            assert result["success"] == (agent == "feedback" or c == "nominal")
        a[-1, 15:] = .031
        assert not tr.classify(case, report, a, c)["verified"]
    _, _, wrong = _sample(job, offset=-tr.OFFSET)
    assert not tr.classify(case, report, wrong["states"][:p.HANDOFF+1], "lateral")["verified"]
    _, _, drift = _sample(job, offset=tr.OFFSET)
    drift["states"][p.HANDOFF-12, [2, 9]] += .051
    assert not tr.classify(case, report, drift["states"][:p.HANDOFF+1], "lateral")["verified"]


def test_preview_blinding_raw_replay_and_unchanged_k1():
    orig = (runner.protocol, runner.workcell, vlm.GOAL, vlm._request)
    worker = Scripted(["continue", "translate"])
    exp = tr.Preview(info(), worker)
    for job, expected in zip(tr.JOBS, ("continue", "translate")):
        with tr._adapt(job):
            case, _, raw = _sample(job, offset=.26)
            assert runner.workcell.make_case(201, "K1")["job"] == job
            a = raw["states"][:p.HANDOFF+1]
            packet = runner.protocol.observation(a, camera(), case["destination"])
            a[:, 1:8] = -10.
            assert packet == runner.protocol.observation(a, camera(), case["destination"])
            with pytest.raises(ValueError):
                exp.decide(dict(packet, seed=201), "preview")
            action, receipt = exp.decide(packet, "preview")
            assert action["skill"] == expected
            assert tr.Preview(info()).replay(packet, "preview", receipt)[0] == action
            receipt["response"]["raw"] = "tampered"
            with pytest.raises(ValueError):
                tr.Preview(info()).replay(packet, "preview", receipt)
    assert worker.inputs[0] == worker.inputs[1]
    prompt = worker.inputs[0]["prompt"]
    assert "translate 260.0 0.0" in prompt and "continue 0.0 260.0" in prompt
    assert all(v not in prompt for v in ("carried can", "A1", "I1", "nominal", "lateral", "seed", "mask"))
    assert orig == (runner.protocol, runner.workcell, vlm.GOAL, vlm._request)
    assert workcell.make_case(201, "K1")["job"] == "K1"


def test_full_pairwise_prefix_and_eligibility(tmp_path):
    agents = (*p.AGENTS, "preview")
    records, traces, folders = {}, {}, {}
    for c, offset in zip(tr.CONDITIONS, (0., .26)):
        for a in agents:
            item = dict(job="A1", seed=201, condition=c, agent=a)
            records[c, a] = dict(item=item, files={"case.json": "a", "A1_native_201.json": "b"},
                                 mass_kg=.1, excluded=None)
            traces[c, a] = _sample("A1", offset=offset)[2]
            folder = tmp_path/f"{c}-{a}"
            folders[c, a] = folder
            folder.mkdir()
            np.savez(folder/"wrist_handoff.npz", **camera())
    report = tr._match(records, traces, folders, agents)
    assert report["matched"] and len(report["checks"]) == 9
    traces["lateral", "feedback"]["states"][3000, 1] += .002
    traces["lateral", "preview"]["states"][3000, 1] -= .002
    assert tr._match(records, traces, folders, agents)["excluded"] == ["lateral/feedback/preview"]
    records["nominal", "continue"]["excluded"] = "handoff_not_realized"
    assert tr._match(records, traces, folders, agents)["excluded"] == ["nominal/continue: handoff_not_realized"]


def test_metrics_do_not_credit_invalid_or_unmatched_cases():
    agents = (*p.AGENTS, "preview")
    def row(ok, intervene=False, valid=True):
        return dict(final=dict(success=ok, intervened=intervene), decision=dict(valid=valid))
    cases = dict(nominal=dict(zip(agents, [row(True), row(False, True), row(True, valid=False)])),
                 lateral=dict(zip(agents, [row(False), row(True, True), row(True, True)])))
    excluded = dict(seed=202, matched=False)
    table = tr._metrics([dict(seed=201, matched=True, cases=cases), excluded], agents)
    assert table["matched_seeds"] == 1 and table["excluded_seeds"] == [202]
    normal, lateral = table["by_condition"].values()
    assert normal["feedback"]["interventions"] == normal["feedback"]["vs_continue"]["lost"] == 1
    assert normal["preview"]["physical_completed"] == normal["preview"]["invalid"] == 1
    assert normal["preview"]["valid_completed"] == normal["preview"]["correct_skill"] == 0
    assert normal["preview"]["vs_continue"]["physical_net_gain"] == 0
    assert normal["preview"]["vs_continue"]["net_gain"] == -1
    assert lateral["preview"]["vs_continue"]["net_gain"] == 1
    assert tr._metrics([excluded], agents)["by_condition"]["lateral"]["feedback"]["vs_continue"]["net_gain"] is None


def test_incomplete_schedules_or_incompatible_builds_rejected(tmp_path):
    paths = []
    for arm in tr.ARMS:
        root = tmp_path/arm
        root.mkdir()
        paths.append(root)
        episodes = tr._items(tr.JOBS, [701], arm)
        cfg = tr._config(arm, arm == "preview", "a"*64, "b"*64, info() if arm == "preview" else None)
        plan = dict(jobs=tr.JOBS, seeds=[701], episodes=episodes, config=cfg)
        bad = copy.deepcopy(plan)
        bad["episodes"][1] = bad["episodes"][0]
        runner.save_json(root/"schedule.json", bad)
        with pytest.raises(ValueError, match="schedule"):
            tr.verify([root])
        runner.save_json(root/"schedule.json", plan)
    for roots in (paths, paths*2, paths[:1]*2):
        with pytest.raises(ValueError):
            tr.verify(roots)
    for jobs, seeds in [(["K1"], [701]), (tr.JOBS, [701, 701]), (["A1", "A1"], [701])]:
        with pytest.raises(ValueError):
            tr._items(jobs, seeds, "rules")


# Exercise the real PID/socket boundaries while replacing only the physical
# execution and its archive reader. The child must use the requested scene.
CHILD = """
import os, sys
import numpy as np
from ambench_harness.x650 import transfer_recovery as tr, recover_run as runner
def stand_in(root, cache, solver, config, schedule, experiment, index):
    item = schedule[index]
    case = runner.workcell.make_case(item['seed'], 'K1')
    assert case['job'] == item['job']
    folder = root/f'item_{index:04d}'
    folder.mkdir()
    runner.save_json(folder/'process.json',dict(pid=os.getpid(),parent_pid=os.getppid()))
    data = np.zeros((tr.p.HANDOFF+1,17))
    data[:,14] = 1.
    data[:,8:11] = [-.25,.53,1.1]
    frame = dict(rgb=np.zeros((8,8,3), np.uint8), depth=np.ones((8,8)), K=np.eye(3),
                 camera_to_world=np.eye(4))
    packet = runner.protocol.observation(data, frame, case['destination'])
    if experiment:
        action, receipt = experiment.decide(packet,'untrusted')
        assert action['skill'] == 'translate' and receipt['agent'] == 'preview'
    runner.save_json(folder/'recovery.json',dict(excluded=None,config=config,item=item))
runner._physics = stand_in
tr.main()
"""


def test_isolated_runs_cross_job_worker_reuse_and_standalone_audit(tmp_path, monkeypatch):
    solver = tmp_path/"solver"
    (solver/"c_generated_code").mkdir(parents=True)
    for name in ("x650_arc.json", _LIB, "c_generated_code/libacados_ocp_solver_x650_arc."+_LIB.split(".")[-1]):
        (solver/name).write_text("stand-in")
    (tmp_path/"config.json").write_text("{}")
    command = tr._command
    def child(*args):
        return [sys.executable, "-c", CHILD, *command(*args)[4:]]
    monkeypatch.setattr(tr, "_command", child)
    class Worker(Scripted):
        instances = []
        def __init__(self, *args):
            super().__init__(["translate"]*4)
            self.info = info()
            self.instances.append(self)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
    monkeypatch.setattr(vlm, "Worker", Worker)
    def read(folder, item, cfg, model, *, experiment):
        r = runner.load(folder/"recovery.json")
        assert r == dict(excluded=None, config=cfg, item=item)
        assert runner.workcell.make_case(701, "K1")["job"] == item["job"]
        files = {"case.json": "a", f"{item['job']}_native_701.json": "b"}
        return dict(r, excluded="synthetic", mass_kg=.1, files=files), None
    monkeypatch.setattr(runner, "_read_episode", read)
    roots = []
    for arm in tr.ARMS:
        root = tmp_path/arm
        roots.append(root)
        args = SimpleNamespace(output=root, arc_solver=solver, kit_root=None, jobs=tr.JOBS, arm=arm,
                               model=tmp_path, model_python=sys.executable, threads=2, seed=[701], video=False)
        report = tr.run(args)
        assert report == tr.verify([root])
        assert all(r["matched_seeds"] == 0 for r in report["metrics"].values())
        with pytest.raises(FileExistsError):
            tr.run(args)
    assert len(Worker.instances) == 1 and len(Worker.instances[0].inputs) == 4
    joint = tr.verify(roots)
    assert set(joint["configs"]) == set(tr.ARMS)
    assert joint["sources_match_local"]
    assert all(x["excluded_seeds"] == [701] for x in joint["metrics"].values())
    markers = [runner.load(f) for f in roots[1].glob("item_*/process.json")]
    assert len({r["pid"] for r in markers}) == 4 and {r["parent_pid"] for r in markers} == {os.getpid()}
