"""Synthetic camera and scripted archived pointing receipts. No model or simulator."""
import csv
from itertools import product
import json

import numpy as np
import pytest

from scripts.diagnostics import x650_pointing_ambiguity as audit


point = audit.point


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf8")


def camera():
    return dict(K=np.array([[200.,0,192],[0,200,192],[0,0,1]]), camera_to_world=np.eye(4),
                depth=np.zeros((384,384),dtype=np.float32), rgb=np.zeros((384,384,3),dtype=np.uint8),
                mask=np.zeros((384,384),dtype=bool), frame=8)


def test_hull_matches_pinhole_axial_depth_and_correct_anchor():
    frame = camera()
    frame["camera_to_world"][0,3] = .3
    scene = dict(rotations={"fruit":[1.,0.,0.,0.]}, anchors={"fruit":[.1,0,0]},
                 support_vertices={"fruit":list(product([-.1,.1],[-.05,.05],[-.01,.01]))})
    q = 2**-.5
    info, hull = audit._project(frame, scene, "fruit", np.array([.3,-.1,1.,0,0,q,q]))
    assert np.allclose(info["center_world_m"], [.3,0,1])
    assert np.allclose(info["center_xy"],[191.5,191.5])
    # Measured 90-degree rotation puts the wider side along the y image axis.
    assert hull[192,192] == pytest.approx(.99)
    assert hull[208,192] == pytest.approx(.99) and hull[192,208] == 0
    for z,x in [(-1.,0.),(1.,3.)]:
        shifted, empty = audit._project(frame, scene, "fruit", np.array([x,0,z,0,0,0,1]))
        assert not shifted["center_in_view"] and not empty.any()


def test_color_occlusion_missing_depth_and_mask_overlap_do_not_promote_other_fruit():
    frame = camera()
    info = dict(center_in_view=True, center_xy=[192.,192.])
    hull = np.zeros_like(frame["depth"])
    hull[180:200,180:200] = 1
    frame["depth"][:] = 1
    frame["rgb"][:] = [205,190,20]

    def check():
        return audit._assess(frame, info, hull, "remaining", audit._yellow(frame["rgb"]), [192,192])

    assert all(check()["supported"].values())
    frame["depth"][192,192] = .7
    assert check()["supported"]["reference"] and not check()["point_on_support"]["reference"]
    for depth in (.70, 0, np.nan, np.inf, 1.02):
        frame["depth"][:] = depth
        assert not any(check()["supported"].values())
    frame["depth"][:] = 1.002
    assert check()["supported"] == dict(reference=True, strict=False, loose=True)
    frame["mask"][:] = True
    assert not any(check()["supported"].values())
    frame["mask"][:] = False
    frame["rgb"][:] = [120,170,35]
    assert not any(check()["supported"].values())


@pytest.fixture
def archive(tmp_path, monkeypatch):
    root, log = tmp_path/"shard", tmp_path/"log"
    folder = root/"A3-302"
    folder.mkdir(parents=True)
    (log/"answers").mkdir(parents=True)
    names = [f"/World/f{i}" for i in range(9)]
    labels = {n:("yellow" if i < 3 else "green") for i,n in enumerate(names)}
    case = dict(seed=302, targets=names[:3], protected_fruit=names[3:])
    cube = list(product([-.05,.05],repeat=3))
    scene = dict(fruit_labels=labels, rotations=dict.fromkeys(names,[1,0,0,0]),
                 anchors=dict.fromkeys(names,[0,0,0]), support_vertices=dict.fromkeys(names,cube))
    frame, states = camera(), {}
    for i,n in enumerate(names):
        # Use synchronized pose at tick one. Tick zero is a different view.
        pose = np.array([(-.6 if i == 1 else 0. if i == 0 else 3.),0,1,0,0,0,1])
        states[f"f{i}"] = np.stack([pose+[4,0,0,0,0,0,0],pose,pose])
        _, depth = audit._project(frame, scene, n, pose)
        if i == 0:
            frame["mask"][:] = depth > 0
        frame["depth"][depth>0] = depth[depth>0]
        frame["rgb"][depth>0] = [200,185,15]
    np.savez_compressed(folder/"states.npz", t=np.arange(3)/120, phase=["pick"]*3, cycle=[0,0,0], **states)
    np.savez_compressed(folder/"wrist_1.npz", **frame)
    np.savez_compressed(folder/"wrist_1_second.npz", rgb=np.zeros_like(frame["rgb"]))
    save(folder/"case.json",case)
    save(folder/"scene.json",scene)
    save(folder/"observations.json", [dict(target=names[0],tick=t,mask_pixels=int(frame["mask"].sum())) for t in (1,2)])
    rows = [dict(directory=str(folder),seed=302,spans=[dict(target=names[0],views=2,start=0,stop=3)])]
    monkeypatch.setattr(audit, "_episodes", lambda p:(rows, "1"*64))
    monkeypatch.setattr(point, "Worker", lambda *a: pytest.fail("Unexpected inference"))
    model = dict(model=point.MODEL.name, **{"class":"Qwen3VLForConditionalGeneration"},
                 torch="test", transformers="test", device="cpu", dtype="torch.float32", threads=1,
                 generation="greedy", config_sha256="0"*64, max_new_tokens=12, startup_s=.1)
    plan = dict(protocol=point.PROTOCOL, model=model, audit_sha256=["1"*64])
    save(log/"plan.json",plan)
    q = dict(job="A3", seed=302, target_index=1, file="wrist_1.npz",
             prompt=point.PROMPT.format(target=point.TARGETS["A3"][0]))
    response = dict(raw="[188,500]",inference_s=.1,model_px=[384,384])
    receipt = point._receipt(q,frame["rgb"],response)
    save(log/"answers/0000.json",receipt)
    checked = point._judge(q, folder/q["file"], receipt)
    save(log/"report.json",dict(protocol=point.PROTOCOL,physical_execution=False,plan_sha256=point._hash(plan),
                                predictions=[checked],by_job={"A3":point._metrics([checked],3)},
                                unobserved=[dict(job="A3",seed=302,target_index=j) for j in (2,3)]))
    return root, log


def test_first_exposure_other_fruit_stays_official_miss_and_replay_is_optional(archive,tmp_path):
    root, log = archive
    before = (log/"report.json").read_bytes()
    report = audit.analyze(root)
    image = report["images"][0]
    assert image["tick"] == 1 and image["sensor_frame"] == 8 and "designated_hit" not in image
    assert image["alternatives"]["reference"] == ["/World/f1"]
    assert report["model_log"] is None and len(report["unobserved"]) == 2
    out = tmp_path/"output"
    assert audit.main(["--input",str(root),"--output",str(out),"--model-log",str(log)]) == 0
    paired = json.loads((out/"ambiguity.json").read_text())
    assert paired["images"][0]["alternatives"] == image["alternatives"]
    summary = paired["summary"]["reference"]
    assert summary["all"]["designated_hits"] == 0 and summary["all"]["points_on_possible_alternative"] == 1
    assert summary["excluding_frames"]["observed"] == 0 and summary["excluding_frames"]["hit_per_observation"] is None
    assert (log/"report.json").read_bytes() == before
    with (out/"fruit.tsv").open(encoding="utf-8-sig") as file:
        assert len(list(csv.DictReader(file,delimiter="\t"))) == 9
    with pytest.raises(SystemExit):
        audit.main(["--input",str(root),"--output",str(out)])


@pytest.mark.parametrize("change",["receipt","denominator","reordered","mask","time","labels"])
def test_reject_mismatched_observation_or_model_archive(archive,change):
    root,log = archive
    folder = root/"A3-302"
    if change == "mask":
        with np.load(folder/"wrist_1.npz") as data:
            frame = dict(data)
        frame["mask"][1,2] = True
        np.savez_compressed(folder/"wrist_1.npz", **frame)
    else:
        file = {"receipt":log/"answers/0000.json","time":folder/"observations.json",
                "labels":folder/"scene.json"}.get(change,log/"report.json")
        data = json.loads(file.read_text())
        if change == "receipt":
            data["response"]["raw"] = "[500,500]"
        elif change == "denominator":
            data["by_job"]["A3"]["observed"] = 0
        elif change == "reordered":
            data["predictions"][0]["target_index"] = 2
        elif change == "time":
            data[0]["tick"] = 0
        elif change == "labels":
            data["fruit_labels"]["/World/f1"] = "green"
        save(file,data)
    with pytest.raises(ValueError):
        audit.analyze(root, log)


def test_exclusion_by_whole_episode_retains_nonpoint_answers():
    rows = [dict(seed=seed, designated_hit=hit,
                 alternatives=dict.fromkeys(audit.RULES, ["candidate"] if flag else []),
                 point_on_possible_alternative=dict.fromkeys(audit.RULES, []))
            for seed,hit,flag in [(301,False,False),(302,True,True),(302,True,False)]]
    s = audit._summarize(rows, True)["reference"]
    assert s["all"]["hit_per_observation"] == 2/3
    assert s["excluding_frames"]["hit_per_observation"] == .5
    assert s["excluding_seeds"]["hit_per_observation"] == 0.


def test_draft_a3_archive_is_not_an_input(tmp_path):
    save(tmp_path/"audit.json",dict(jobs={"A3":[]},seeds=list(audit.benchmark.SEEDS),verified=False))
    with pytest.raises(ValueError,match="complete A3"):
        audit.analyze(tmp_path)
