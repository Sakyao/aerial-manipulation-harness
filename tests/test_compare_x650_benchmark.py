"""Synthetic paired blocks and audit failures. No task runs or simulator access."""
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts import compare_x650_benchmark as study
from test_export_x650_benchmark import dump, row

export = study.export


def sample(job, seed, grips=None, success=True):
    count = export.TARGETS[job]
    grips = [True]*count if grips is None else grips
    return dict(job=job, seed=seed, success=success, entered=len(grips), targets=count,
                grasped=sum(grips), stages=[("grasp", v) for v in grips], status="verified",
                spans=[dict(target=f"target-{k}") for k in range(len(grips))])


def matrix():
    return dict(records=[sample(*key) for key in export.GRID])


def test_only_shared_opportunities_contribute_to_paired_grasp_rate():
    x = sample("A3", 301)
    y = sample("A3", 301, [True], False)  # first fruit grasped, lost during delivery
    pairs = study._pair(x, y)
    assert pairs["shared_gsr"] == [1, 1, 1, 0, 0]
    assert pairs["coverage"] == pairs["yield_rate"] == [3, 1, 3, 2, 0]
    assert pairs["tsr"] == [1, 0, 1, 1, 0]
    y = sample("I3", 301, [False], False)
    assert study._pair(sample("I3", 301), y)["shared_gsr"] == [1, 0, 1, 1, 0]
    y["spans"][0]["target"] = "wrong"
    with pytest.raises(ValueError, match="target order"):
        study._pair(sample("I3", 301), y)


def test_i3_entered_spare_has_no_final_verdict_if_old_lamp_is_disturbed(tmp_path):
    from test_x650_side_stages import lamp_exchange
    from ambench_harness.x650 import side_score
    folder = tmp_path/"I3-301"
    folder.mkdir()
    case, data, records = lamp_exchange(folder)
    case.update(seed=301)
    data["old_lamp"][-10:,1] += .025
    result = side_score.score(case, case, data)
    assert result["outcome"] == "old_disturbed_after_release" and result["stages"]["new_grasp"] is None
    dump(folder/"case.json", case)
    dump(folder/"result.json", dict(result, seed=301))
    dump(folder/"observations.json", records)
    np.savez(folder/"states.npz", **data)
    source = dict(job="I3",seed=301,score=result,success=False,outcome=result["outcome"],
                  video="not_recorded",video_requested=False)
    actual = export._episode(folder, source)
    assert actual["exposed"] == 2 and actual["unscored"] == actual["entered"] == actual["grasped"] == 1
    assert actual["spans"][1]["unscored"] == result["outcome"] and not actual["success"]
    assert actual["failed_cycle"] == 1 and actual["failed_stage"] == "lamp_retreat"
    assert list(study._grips(actual).values()) == [True]
    other = dict(actual, success=True, entered=2, grasped=2, stages=[("grasp",True)]*2,
                 spans=[dict(target=s["target"]) for s in actual["spans"]])
    assert study._pair(actual,other)["shared_gsr"] == [1,1,1,0,0]
    result.update(outcome="no_grasp",detail="missing_support")
    source.update(outcome="no_grasp")
    dump(folder/"result.json", dict(result, seed=301))
    with pytest.raises(ValueError, match="no adjudicated verdict"):
        export._episode(folder, source)
    records[-1].update(refusal=result["detail"])
    dump(folder/"observations.json", records)
    mixed = export._episode(folder, source)
    assert mixed["outcome"] == "no_grasp" and mixed["failed_cycle"] == 1
    assert mixed["unscored"] == mixed["entered"] == 1
    dump(folder/"boundary_1.json", {"stages":{"old_retreat":False}})
    with pytest.raises(ValueError, match="no adjudicated verdict"):
        export._episode(folder, source)


def test_saturation_cannot_create_a_confident_tie_or_establish_equivalence():
    out = study.compare(matrix(), matrix())
    assert len(out["calibration"]["floor_or_ceiling"]) == 18
    assert out["calibration"]["margin"] is None and not out["calibration"]["statistical_screen_passed"]
    assert all(m["envelope"] > .4 and not m["sensitivity"][0]["all_inside"] for m in out["margins"])
    for metric in out["metrics"]:
        assert metric["delta"] == 0. and metric["degenerate"] and metric["bootstrap"] == [0., 0.]
        assert metric["conservative"][0] < 0 < metric["conservative"][1]


def test_only_the_middle_95_percent_can_be_degenerate_and_envelope_rounds_outward():
    stats = study._interval(np.r_[np.zeros(99), 1.])
    assert stats["degenerate"] and stats["bootstrap"] == [0., 0.]
    assert study._halfwidth(.400001) == "40.01"


def test_seed_clustering_does_not_pretend_to_have_30_independent_draws():
    x, y = matrix(), matrix()
    for i,r in enumerate(y["records"]):
        if r["job"] == "A3" and r["seed"] == 301:
            y["records"][i] = sample("A3", 301, [False], False)
    out = study.compare(x, y)
    gs = next(r for r in out["metrics"] if r["metric"] == "shared_gsr" and r["job"] == "A3")
    assert gs["denominator"] == 28 and gs["sampled_seeds"] == 10 and gs["delta"] == pytest.approx(1/28)
    indices = np.random.default_rng(study.RNG_SEED).integers(0, 10, (study.DRAWS, 10))
    copies = (indices == 0).sum(axis=1)
    expected = np.quantile(copies/(30-2*copies), [.025, .975])
    np.testing.assert_allclose(gs["bootstrap"], expected)
    assert out["macro"]["shared_gsr"]["delta"] == pytest.approx(1/28/9)


def test_unreached_grasp_has_no_comparison_and_suppresses_macro():
    x, y = matrix(), matrix()
    for i,r in enumerate(y["records"]):
        if r["job"] == "K3":
            y["records"][i] = sample("K3", r["seed"], [], False)
    out = study.compare(x, y)
    gs = next(r for r in out["metrics"] if r["metric"] == "shared_gsr" and r["job"] == "K3")
    assert gs["valid_draws"] == 0 and gs["sampled_seeds"] == 0
    assert gs["delta"] is gs["conservative"] is out["macro"]["shared_gsr"]["delta"] is None
    assert out["macro"]["coverage"]["delta"] == pytest.approx(1/9)


def test_missing_or_duplicate_seed_never_counts_as_a_new_pair():
    y = matrix()
    y["records"][-1] = y["records"][0]
    with pytest.raises(ValueError, match="complete"):
        study.compare(matrix(), y)


def test_untextured_lamps_require_both_complete_matching_layers(tmp_path):
    dirs = [tmp_path/"a",tmp_path/"b"]
    for d in dirs:
        d.mkdir()
    files = [d/"lamp-v1-I3-301.usda" for d in dirs]
    case = dict(version="lamp-v1", job="I3",seed=301)
    files[0].write_bytes(b"#usda 1.0\n")
    with pytest.raises(ValueError,match="Missing lamp"):
        study._layer_pair(dirs,case,{}, {}, None)
    files[1].write_bytes(files[0].read_bytes())
    info = study._layer_pair(dirs,case,{}, {}, None)
    assert info["recorded_at_creation"] is False and info["raw"] == [info["normalized"]]*2
    files[1].write_bytes(b"#usda 1.0\nmodified")
    with pytest.raises(ValueError,match="Different lamp"):
        study._layer_pair(dirs,case,{}, {}, None)


def create_folder(root, job, seed, method):
    data = row(root, job, seed)
    folder = Path(data["directory"])
    case = export._load(folder/"case.json")
    case.update(scene=f"{job}-layout")
    dump(folder/"case.json", case)
    dump(folder/(case["scene"]+".json" if job.endswith("1") else "scene.json"), dict(layout=[0., 0., 1.]))
    raw = export._load(folder/"result.json")
    raw.update(controller="arc_nmpc", hz=120, task_version="mock", platform="x650_tilt",
               engine="isaac_lab_physx", perception="depth_and_mask", retries=0, fast_control=True)
    if method == study.BASELINE:
        data["proposal_method"] = raw["proposal_method"] = method
    dump(folder/"result.json", raw)
    pose = [0., 0., 0., 0., 0., 0., 1.]
    dump(folder/"settle.json", dict(initial=pose, settled=pose))
    if not job.endswith("1"):
        with np.load(folder/"states.npz") as f:
            arrays = dict(f)
        n = len(arrays["phase"])
        np.savez(folder/"states.npz", **arrays, base=np.tile(pose,(n,1)), arm=np.zeros((n,3)),
                 tilt=np.zeros((n,4)), fingers=np.zeros((n,2)))
    path = "wrist.npz" if job.endswith("1") else "wrist_1.npz"
    np.savez(folder/path, depth=np.ones((2, 2)), mask=np.ones((2, 2),bool), K=np.eye(3),
             camera_to_world=np.eye(4), frame=np.array(1))
    return data


@pytest.mark.parametrize("error", ["scene", "permission", "tag", "wrist", "different_measured"])
def test_input_matching_does_not_erase_real_physics_differences(tmp_path, error):
    folders = [tmp_path/"primary", tmp_path/"baseline"]
    for folder in folders:
        folder.mkdir()
    a, b = (create_folder(root, "K2", 301, method) for root,method in zip(folders,[study.PRIMARY,study.BASELINE]))
    folder = Path(b["directory"])
    raw = export._load(folder/"result.json")
    if error == "scene":
        dump(folder/"scene.json", dict(layout=[.1, 0., 1.]))
    if error == "permission":
        raw["perception"] = "privileged"
    if error == "tag":
        del raw["proposal_method"]
    if error == "wrist":
        (folder/"wrist_1.npz").unlink()
    dump(folder/"result.json", raw)
    if error == "different_measured":
        settle = export._load(folder/"settle.json")
        settle["settled"][0] += .0002
        dump(folder/"settle.json", settle)
        paired = study._match(a,b)
        assert paired["settled"]["mm"] == pytest.approx(.2) and not paired["settled"]["exact"]
        assert paired["first_frame"] == "identical"
    else:
        with pytest.raises((ValueError,KeyError)):
            study._match(a,b)


def test_complete_cli_reaudits_both_arms_and_restores_protocol(tmp_path, monkeypatch):
    checks, calls = {}, []

    def replay(out, job, seed, video):
        calls.append(export.batch.PROTOCOL["observation_policy"])
        return checks[out.resolve()]

    monkeypatch.setattr(export.batch, "_replay", replay)
    original = dict(export.batch.PROTOCOL)
    with study.mask_study.audit_context() as api:
        baseline = dict(api.PROTOCOL)
    for protocol in (original, baseline):
        method = protocol["observation_policy"]
        folder = tmp_path/method
        folder.mkdir()
        dump(folder/"manifest.json", dict(protocol=protocol, jobs=export.JOBS, seeds=export.SEEDS, video="all"))
        rows = {job:[] for job in export.JOBS}
        for job,seed in export.GRID:
            data = create_folder(folder, job, seed, method)
            checks[Path(data["directory"])] = {k:v for k,v in data.items() if k not in
                ("status", "verified", "video_requested", "log", "directory", "proposal_method")}
            rows[job].append(data)
        dump(folder/"audit.json", dict(jobs=rows, seeds=export.SEEDS, protocol=protocol, inputs=[str(folder)],
                                       errors=[], verified=True, planned=90, checked=90))
    output = tmp_path/"report"
    args = ["--primary",str(tmp_path/study.PRIMARY),"--baseline",str(tmp_path/study.BASELINE),"--output",str(output)]
    assert study.main(args) == 0
    assert calls == [study.PRIMARY]*90+[study.BASELINE]*90
    assert export.batch.PROTOCOL == original
    for name,n in [("arms",18), ("blocks",360), ("matching",90), ("paired",40), ("difficulty",30)]:
        with (output/(name+".tsv")).open(encoding="utf-8-sig") as stream:
            assert len(list(csv.DictReader(stream,delimiter="\t"))) == n
    assert "不作同级等难认定" in (output/"report.md").read_text()
    path = tmp_path/study.BASELINE/"K1-301"/"result.json"
    data = export._load(path)
    del data["proposal_method"]
    dump(path,data)
    with pytest.raises(SystemExit):
        study.main(args[:-1]+[str(tmp_path/"bad")])
    assert export.batch.PROTOCOL == original and not (tmp_path/"bad").exists()


@pytest.mark.parametrize("change", ["valid", "proof_missing", "hash", "asset", "location", "different",
                                    "note", "collider", "filename", "scene_report", "uri", "link"])
def test_relocated_scene_only_allows_documented_texture_snapshot_change(tmp_path, change):
    folders = [tmp_path/snap for snap in ("one", "two")]
    scenes = []
    proof = dict(version="x650-texture-proof-v1", files={})
    for i, folder in enumerate(folders):
        folder.mkdir()
        name = "plastered_wall_02_diff_1k.jpg"
        if i and change == "filename":
            name = "plastered_wall_02_nor_gl_1k.jpg"
        root = "other" if i and change == "location" else "study"
        uri = f"/{root}/{folder.name}/src/ambench_harness/unified/textures/{name}"
        data = f"  asset inputs:file = @{uri}@\nfloat mass = 1\n".encode()
        if i and change == "collider":
            data = data.replace(b"mass = 1", b"mass = 2")
        if change == "note":
            data += f"# @{uri}@".encode()
        path = folder/"room.usda"
        if i and change == "link":
            (folder/"target").write_bytes(data)
            path.symlink_to(folder/"target")
        else:
            path.write_bytes(data)
        scenes.append(dict(layer_sha256=sha256(data).hexdigest(), real=True))
        row = dict(snapshot=folder.name, name=name, sha256=sha256((study._TEXTURES/name).read_bytes()).hexdigest())
        if i and change == "asset":
            row["sha256"] = "0"*64
        if i and change == "different":
            row["snapshot"] = "one"
        if i and change == "hash":
            scenes[i]["layer_sha256"] = "1"*64
        if i and change == "scene_report":
            scenes[i]["real"] = False
        if not i or change != "uri":
            proof["files"][sha256(uri.encode()).hexdigest()] = row
    if change == "proof_missing":
        proof = None
    if change == "valid":
        pair = study._layer_pair(folders, dict(scene="room"), *scenes, proof)
        assert len(set(pair["raw"]+[pair["normalized"]])) == 3
        assert [t["snapshot"] for t in pair["textures"]] == ["one", "two"]
    else:
        with pytest.raises(ValueError):
            study._layer_pair(folders, dict(scene="room"), *scenes, proof)
