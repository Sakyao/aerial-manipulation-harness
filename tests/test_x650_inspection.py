"""Generated sensor packets. No physical success claims."""
from functools import partial
import json
import socket

import numpy as np
import pytest

from ambench_harness.x650 import (benchmark, delivery, expert_view, flight, grasp_stage, rgbd, ros_control,
                                  ros_solver, ros_wire, side_plan, tabletop_policy as camera, view_tools, workcell)
from ambench_harness.x650.evaluation import dependencies, inspection, inspection_runner, phases, plan, results
from ambench_harness.x650.model import WORK_ARM, X650Model
from scripts import x650_eval

model = X650Model("tilt")


def packet(p=(0., 0., 1.8), tick=0, mask=True):
    z = np.ones((384,384), dtype=np.float32)
    x = np.zeros_like(z, dtype=bool)
    if mask:
        x[150:234,150:234] = True
    state = (np.asarray(p), np.eye(3), np.zeros(3), np.zeros(3), camera.ARM.copy(),
             np.full(2,.031), np.zeros(4))
    pose = rgbd.wrist_pose(model, state)
    center = pose[:3,3]+pose[:3,2]
    return dict(rgb=np.indices((384,384,3))[1].astype(np.uint8), depth=z, K=rgbd.wrist_intrinsics(),
                camera_to_world=pose, instance=x, mask=x.copy(), actors=np.array([[*center,0.,0.,0.,1.]]),
                landmark=center, tick=tick, frame=1, view=np.asarray(p), **dict(zip(expert_view.STATE,state)))


def test_private_channels_and_camera_are_separate_copies():
    data = packet()
    obs = inspection.public(dict(data, reward=True, privileged="hidden"), model)
    assert set(vars(obs)) == {"instruction","rgb","depth","intrinsics","camera_pose","proprioception","remaining_s"}
    data["rgb"].fill(0)
    data["depth"].fill(0)
    assert obs.rgb.max() > 0 and obs.depth.min() == 1.
    a, b = set(), set()
    assert view_tools.map_update(obs, a) == view_tools.map_update(inspection.public(packet(mask=False),model), b)
    assert view_tools.map_update(obs, a)["new"] == 0


@pytest.mark.parametrize("method", ["frontier","sweep"])
def test_search_takes_both_views_and_never_reacts_to_private_visibility(method):
    def execute(visible):
        commands = []
        def sense(i, tick, p):
            return inspection.public(packet(p, tick, mask=visible), model)
        trace, n = inspection.run_policy(model,"search",method,camera.ARM,np.array([0.,0.,1.8]),None,
                                         sense,commands.append)
        assert len(trace) == 3 and trace[-1]["action"] == "submit"
        assert 0 < n == sum(map(len,commands)) <= view_tools.BUDGET_S*flight.HZ
        assert np.allclose(commands[0][-1,:3]+commands[1][-1,:3], [0,0,3.6])
        return np.concatenate(commands)
    np.testing.assert_array_equal(execute(False), execute(True))


@pytest.mark.parametrize("phase,method", [("search","sweep"), ("navigation","nominal")])
def test_dynamic_dispatch_is_one_choice_and_matches_fixed(phase, method):
    def run(selected, answer):
        calls, commands = [], []
        def sense(i, tick, p):
            return inspection.public(packet(p, tick, mask=not i), model)
        def ask(label, prompt, rgb):
            assert label == "tool_1" and "mask" not in prompt and "mirror" not in prompt
            calls.append(prompt)
            return answer
        trace, n = inspection.run_policy(model, phase, selected, camera.ARM, np.array([0.,0.,1.8]),
                                         np.array([.15,0.,1.8]), sense, commands.append, ask=ask)
        return trace, n, calls, commands
    trace, n, calls, cmds = run("dynamic", "A")
    fixed, length, none, reference = run(method, "")
    assert len(calls) == 1 and not none and n == length > 0
    assert trace[0].pop("tools")[0]["backend"] == method and trace == fixed
    np.testing.assert_array_equal(np.concatenate(cmds), np.concatenate(reference))
    denied, n, calls, cmds = run("dynamic", "X")
    assert n == 0 and not cmds and len(calls) == 1 and denied[0]["reason"] == "tool_declined"
    if phase == "search":
        assert run("dynamic@mirror", "A")[2] == calls


def test_immutable_standalone_tool_reply(tmp_path, monkeypatch):
    from scripts import x650_rgb_service as service
    rgb = packet()["rgb"]
    def ask(prompt, image):
        return dict(raw="B", prompt=prompt, rgb_sha256=service._image(prompt, image))
    monkeypatch.setattr(service, "question", ask)
    live = inspection.tool_reply(tmp_path, live=True)
    replay = inspection.tool_reply(tmp_path, live=False)
    assert live("tool_1","choose",rgb) == "B"
    monkeypatch.setattr(service, "question", pytest.fail)
    assert replay("tool_1","choose",rgb) == "B"
    for call in [lambda: replay("tool_1","changed",rgb), lambda: replay("tool_1","choose",rgb ^ 1),
                 lambda: live("tool_2","choose",rgb), lambda: live("tool_1","choose",rgb)]:
        with pytest.raises(ValueError):
            call()


def test_standalone_decision_budget_and_split():
    args = x650_eval.parser().parse_args(["plan", "--suite", "stage", "--seed", "4", "--stages",
        "search", "navigation", "--search-methods", "sweep", "dynamic", "dynamic@mirror",
        "--navigation-methods", "dynamic@60"])
    search, nav = plan.matrix(**plan.selection(args))
    for step, calls in ((search,24), (nav,12)):
        assert plan.needs_vlm(step) and step["transport"] == "ros2"
        cells = inspection_runner.grid(step["phase"], step["methods"], step["jobs"], step["seeds"])
        assert inspection_runner.model_budget(cells) == calls
    args.seed = list(range(46))
    steps = plan.matrix(**plan.selection(args))
    assert len(steps) == 5 and len(set(s["name"] for s in steps)) == 5
    assert sum(s["count"] for s in steps) == 46*12*4
    for step in steps:
        cells = inspection_runner.grid(step["phase"], step["methods"], step["jobs"], step["seeds"])
        assert inspection_runner.model_budget(cells) <= plan.MODEL_LIMIT


def test_mirror_is_privileged_only_and_never_changes_the_scene():
    original = packet()
    def observe(i, tick, p):
        return inspection.public(packet(p,tick), model)
    def run(method):
        return inspection.run_policy(model,"search",method,camera.ARM,original["base_position"],None,
                                     observe,lambda c: None)
    assert run("sweep") == run("sweep@mirror")
    assert inspection_runner.parse("arc_frontier@mirror-3") == ("arc_frontier@mirror",3,0)


def test_lateral_loss_predicted_from_camera_only():
    frame = view_tools.frame(inspection.public(packet(),model))
    frame["camera_to_world"] = np.eye(4)
    frame["K"] = np.array([[200.,0.,192.],[0.,200.,192.],[0.,0.,1.]])
    assert view_tools.view_loss(frame) == {"left":12,"right":12}
    frame["depth"][:,192:] = 0.
    assert view_tools.view_loss(frame) == {"left":0,"right":25}
    frame["depth"][:] = np.nan
    assert view_tools.view_loss(frame) is None
    with pytest.raises(ValueError):
        view_tools.view_loss(dict(frame, reward=False))


def test_depth_frontier_changes_sweep_direction():
    data = packet()
    data["depth"][:,:100] = 0.
    obs = inspection.public(data, model)
    a = view_tools.next_view(obs, (), method="frontier")
    b = view_tools.next_view(obs, (), method="sweep")
    np.testing.assert_allclose(np.add(a["goal"], b["goal"]), 2*obs.proprioception)


def test_no_private_pose_override_or_unbounded_motion():
    obs = inspection.public(packet(), model)
    with pytest.raises(ValueError):
        phases.evaluate_navigation(partial(view_tools.approach,method="nominal"), initial=obs, estimate=(10,0,0))
    commands = view_tools.approach(obs, (.1, 0., 1.8), method="cautious")["commands"]
    commands[3,7] = 0.
    with pytest.raises(ValueError, match="Unsafe"):
        view_tools.check_motion(model, obs, commands, camera.ARM)


def test_unissued_after_depth_refusal():
    def sense(i, tick, expected):
        d = packet()
        d["depth"][:] = 0.
        return inspection.public(d, model)
    trace, n = inspection.run_policy(model, "navigation", "nominal", camera.ARM, np.array([0.,0.,1.8]),
                                     np.array([.15,0.,1.8]), sense, pytest.fail)
    assert n == 0 and trace[0]["reason"] == "insufficient_navigation_depth"


def test_inspection_axes_and_controlled_perturbations(tmp_path):
    steps = plan.matrix("stage", None, [1], stages=["search", "navigation"],
                        navigation_methods=["nominal","nominal@30"],transport="ros2")
    assert [s["count"] for s in steps] == [12,24]
    for s in steps:
        assert not plan.needs_vlm(s)
        cells = inspection_runner.grid(s["phase"], s["methods"], s["jobs"], s["seeds"])
        assert set(map(tuple,cells)) == set(results.expected_cells(s, {}))
        assert s["transport"] == "ros2"
        cmd, = plan.verification(tmp_path, s, None)
        assert "verify" in cmd and "run" not in cmd
    for kwargs in [dict(stages=["operation"],search_methods=["frontier"]),
                   dict(stages=["navigation"], navigation_methods=["fast"]),
                   dict(stages=["search"],search_methods=["sweep"]*2)]:
        with pytest.raises(ValueError):
            plan.matrix("stage",None,[1],**kwargs)
    with benchmark.scene("I2","geometry"):
        case = inspection.side_case("I2",3410,industrial_layout="seeded")
        a, b = [inspection.setup(model,case,{},"navigation",1,error) for error in (0,30)]
        np.testing.assert_array_equal(a[2],b[2])
        assert np.linalg.norm(a[3]-b[3]) == pytest.approx(.03)
        np.testing.assert_array_equal(a[4],b[4])


def test_distinct_denominators():
    rows = [dict(job="A3",seed=3,index=i,method="sweep",phase="search",success=i<=2,suite="inspection")
            for i in (1,2,3)]
    info = dependencies.analyze([],{},rows)
    all_jobs, = (m for m in info["metrics"] if m["job"] == "all")
    assert all_jobs["passed"] == 2 and all_jobs["eligible"] == 3 and all_jobs["metric"] == "view_coverage"
    assert not info["links"] and "operation" in info["absent_phases"]


def test_default_dynamic_ros_and_explicit_baseline():
    def steps(*extra):
        args = x650_eval.parser().parse_args(["plan","--suite","autonomy","--seed","4",*extra])
        return plan.matrix(**plan.selection(args))
    assert steps()[0]["transport"] == "ros2" and steps()[0]["methods"] == ["dynamic"]
    assert steps("--policy","roles","--transport","direct")[0]["transport"] == "direct"
    assert steps("--grounding","joint")[0]["transport"] == "ros2"
    assert plan.matrix("full",None,[3],transport="ros2")[0]["transport"] == "ros2"


def test_one_transport_for_all_physical_adapters():
    for mode in ("direct", "ros2"):
        extra = ["--transport", mode] if mode == "direct" else []
        args = x650_eval.parser().parse_args(["plan", "--suite", "all", "--seed", "4", *extra])
        grid = plan.matrix(**plan.selection(args))
        assert {s["methods"][0] for s in grid if s["kind"] == "autonomy"} == {"dynamic","joint","roles"}
        for step in grid:
            if step["kind"] == "points":
                assert "transport" not in step
            else:
                assert step["transport"] == mode


def test_ros_stationary_capture_accepts_only_empty_recorder_or_empty_time(tmp_path):
    n = ros_wire.HZ
    ros = dict(protocol=ros_control.PROTOCOL, ticks=n, topics=list(ros_wire.TOPICS),
               namespace="/x650_test", domain=17, p95_roundtrip_ms=1.)
    (tmp_path/"result.json").write_text(json.dumps(dict(ticks=0, nmpc=dict(transport="ros2",ros=ros))))
    tx, rx = np.zeros((n,33)), np.zeros((n,35))
    rx[:,1] = 10.
    np.savez(tmp_path/"ros_control.npz", requests=tx, responses=rx, tick=np.arange(n),
             roundtrip_ns=np.full(n,1_000_000))
    np.savetxt(tmp_path/"nmpc.csv",np.column_stack((np.arange(n), rx[:,:2])),delimiter=",",header="solver")
    np.savetxt(tmp_path/"allocation.csv",rx[:,17:],delimiter=",",header="wrench")
    for fields in ({}, {"t":np.empty(0)}):
        np.savez(tmp_path/"states.npz",**fields)
        ros_control.verify(tmp_path, "ros2")
    for fields in ({"t":[0.]}, {"t":np.empty((0,1))}, {"base":np.empty((0,3))}):
        np.savez(tmp_path/"states.npz",**fields)
        with pytest.raises(ValueError, match="Unexpected motion"):
            ros_control.verify(tmp_path, "ros2")
    with pytest.raises(ValueError):
        ros_control.verify(tmp_path, "direct")


def test_lockstep_wire_stale_disconnect_and_nonfinite():
    a,b = socket.socketpair()
    with a,b:
        for val, seq in ((1.,2),(float("nan"),0)):
            a.sendall(ros_wire.RESPONSE.pack(seq,*([val]*35)))
            with pytest.raises(ValueError):
                ros_wire.receive(b, ros_wire.RESPONSE, 0)
        ros_wire.close_request(a)
        assert ros_wire.receive(b, ros_wire.REQUEST, 8, allow_end=True) is None
        a.close()
        with pytest.raises(ConnectionError):
            ros_wire.receive(b,ros_wire.RESPONSE,3)
    assert ros_wire.stamp(120) == (1,0)


def test_body_twist_and_reference_roundtrip():
    state = (np.ones(3), np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]),
             np.array([.1,.3,.7]), np.arange(3), WORK_ARM, np.full(2,.0156), np.zeros(4))
    ref = (np.arange(3),.3,WORK_ARM,.021,np.arange(3))
    values = ros_control.encode(state, *ref)
    assert len(values) == 33
    np.testing.assert_allclose(values[7:10], [.3,-.1,.7])
    check, *goal = ros_solver.unpack(values)
    for a,b in zip((*state,*ref),(*check,*goal),strict=True):
        np.testing.assert_allclose(a,b,atol=1.e-12)


def test_refused_response_has_no_delivery_to_plant():
    values = np.zeros(35)
    values[1] = 1000
    assert ros_control.command(values,model)[-1] == 0.
    for position,error in [(2,500.),(0,1.),(5,np.inf),(7,100.),(13,-1.)]:
        invalid = values.copy()
        invalid[position] = error
        with pytest.raises(ValueError):
            ros_control.command(invalid,model)


def test_ros_cannot_silently_fall_back(tmp_path, monkeypatch):
    monkeypatch.setenv("X650_ROS_PREFIX",str(tmp_path/"missing"))
    with pytest.raises(ValueError):
        ros_control.settings()
    with pytest.raises(RuntimeError,match="no controller"):
        with ros_control.session("ros2", tmp_path):
            pass
    assert ros_control.ACTIVE.get() is None
