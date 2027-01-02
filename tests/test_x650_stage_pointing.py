"""Synthetic observation-only pointing, batch transport, receipt and physical plan tests."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pytest

from ambench_harness.unified.stages import digest
from ambench_harness.x650 import cloud_execution, grasp_stage as stage, grasp_stage_audit as audit
from ambench_harness.x650 import point_object as point, tabletop_wire as wire
from scripts import x650_grasp_stage as entry, x650_stage_pointing as points


def scene(tint=1):
    rgb = np.full((384,384,3), tint, np.uint8)
    k = np.array([[350.,0.,191.5], [0.,350.,191.5], [0.,0.,1.]])
    z = np.full((384,384), .6, np.float32)
    z[171:212,170:208] = .55
    return dict(rgb=rgb, depth=z, K=k, camera_to_world=np.eye(4))


def test_visible_centroid_uses_axial_depth_and_does_not_recover_missing_predictions():
    depth = np.full((3,4), 2., dtype=float)
    K = np.array([[100.,0.,2.],[0.,200.,1.],[0.,0.,1.]])
    selected = np.zeros_like(depth, bool)
    truth = selected.copy()
    truth[1,2], selected[1,3] = True, True
    error = points.localization.surface_error(depth, K, selected, truth)
    assert error["error_mm"] == pytest.approx(20.) and error["points"] == 1
    assert error["reference_m"] == pytest.approx([0.,0.,2.])
    assert error["estimate_m"] == pytest.approx([.02,0.,2.])
    depth[1,3] = np.nan
    error = points.localization.surface_error(depth, K, selected, truth)
    assert error["estimate_m"] is None and error["error_mm"] is None and not error["points"]
    with pytest.raises(ValueError):
        points.localization.surface_error(depth, K, truth, selected)
    with pytest.raises(ValueError):
        points.localization.surface_error(depth, K, truth, selected.astype(np.uint8))


def test_compact_depth_segment_and_no_exposed_mask(monkeypatch):
    frame = scene()
    correct = frame["depth"] < .58
    for backup in (False, True):
        if backup:
            monkeypatch.setattr(point.point_region, "segment", lambda *a:np.zeros_like(correct))
        predicted, receipt = point.predict(frame, "[500,500]", .124)
        mask = predicted["mask"]
        assert receipt["status"] == "point" and receipt["pixel"] == [192,192]
        assert (mask & correct).sum() / (mask | correct).sum() > .98
        assert receipt["pixels"] == mask.sum() and receipt["region_sha256"] == sha256(mask.tobytes()).hexdigest()
        assert not point.predict(frame, "[40,40]", .124)[0]["mask"].any()
        assert not point.predict(frame, "[500,500]", .01)[0]["mask"].any()
    with pytest.raises(ValueError, match="Unexpected"):
        point.predict(dict(frame, mask=correct), "[500,500]", .124)
    with pytest.raises(ValueError, match="travel"):
        point.predict(frame, "[500,500]", np.inf)


@pytest.mark.parametrize("raw,status", [
    ("NOT_VISIBLE","not_visible"), ("","invalid"), ("[500,500] or [120,120]","invalid"),
    ("[500,0.5]","invalid"), ("[099,32]","invalid"), ("[1001,20]","invalid")])
def test_abstention_without_center_fallback(raw, status):
    result, log = point.predict(scene(), raw, .124)
    assert log["status"] == status and log["pixel"] is None
    assert log["pixels"] == 0 and not result["mask"].any()


@pytest.mark.parametrize("missing", [0., np.inf, np.nan, -.5])
def test_missing_depth_no_nearest_object_substitution(missing):
    frame = scene()
    frame["depth"][192,192] = missing
    assert not point.predict(frame, "[500,500]", .124)[0]["mask"].any()


def test_pointed_stage_has_no_access_to_truth_or_hidden_fallback(tmp_path, monkeypatch):
    class PublicOnly(dict):
        def __getitem__(self, key):
            if key in ("mask", "actors", "seed", "target"):
                raise AssertionError(key)
            return super().__getitem__(key)

    frame = PublicOnly(scene(), mask=np.ones((384,384), bool), view=np.zeros(3))
    sha = sha256(frame["rgb"].tobytes()).hexdigest()
    seen = []

    def top(_model, sensor, _view, method):
        assert set(sensor) == {"depth","rgb","K","mask","camera_to_world"}
        assert method == "stable"
        seen.append(sensor["mask"].sum())
        return "measured", None, "empty"
    monkeypatch.setattr(cloud_execution, "top", top)
    receipt = {}
    args = (None, "pointed", frame, {}, {}, 0, 0, None, receipt, lambda _g: pytest.fail("no motion"))
    answer = dict(rgb_sha256=sha, raw="NOT_VISIBLE")
    for invalid in (None, dict(answer, rgb_sha256="other"), dict(answer, seed=1)):
        with pytest.raises(ValueError):
            stage.execute(*args, answer=invalid)
    stage.execute(*args, answer=answer)
    assert seen == [0] and receipt["refusal"] == "empty"
    receipt.clear()
    answer = dict(answer, raw="[500,500]")
    stage.execute(*args, answer=answer)
    assert 0 < seen[-1] < 2000
    (tmp_path/"decision.json").write_text(json.dumps(receipt))
    replay = (tmp_path, None, "pointed", frame, {}, {}, 0, 0, True, False, answer, 0, {})
    audit._replay_action(*replay)
    receipt["perception"]["pixels"] += 1
    (tmp_path/"decision.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="receipt"):
        audit._replay_action(*replay)


def test_separate_model_worker_sees_no_filename_depth_or_identity(monkeypatch):
    seen = []

    def ground(packet, checkpoint):
        header, rgb = wire._unpack(packet)
        assert set(header) == {"prompt"} and set(rgb) == {"rgb"}
        seen.append((header["prompt"], int(rgb["rgb"][0,0,0]), checkpoint))
        return {"raw":"[501,491]"}

    def invoke(stream, cmd, **kwargs):
        out = BytesIO()
        wire._serve_batch(BytesIO(stream), out, cmd[-1])
        return out.getvalue()

    monkeypatch.setattr(wire, "_ground", ground)
    monkeypatch.setattr(wire, "_invoke", invoke)
    queries = [("find it", scene(j)["rgb"]) for j in (2,1,2)]
    assert wire.batch_ground(queries, "/checkpoint", "GPU") == [{"raw":"[501,491]"}]*3
    assert seen == [("find it",j,"/checkpoint") for j in (2,1,2)]
    monkeypatch.setattr(wire, "_invoke", lambda *a, **kw:b'{"raw":"NOT_VISIBLE"}\n')
    with pytest.raises(ValueError, match="Missing"):
        wire.batch_ground(queries, "model", "GPU")
    for invalid in ([], [("", scene()["rgb"])], [("find it", scene()["depth"])], queries*200):
        with pytest.raises(ValueError):
            wire.batch_ground(invalid, "model", "GPU")


@pytest.mark.parametrize("packet", [b"123", b"\0\0\0\0", b"\0\0\0\4x", b"1234"])
def test_batch_corruption_refused(packet):
    with pytest.raises(ValueError):
        wire._serve_batch(BytesIO(packet), BytesIO(), "model")


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    source, model, output = [tmp_path/d for d in ("inputs", "model", "out")]
    model.mkdir()
    (model/"config.json").write_text("{}")
    slots = []
    plan = dict(mode="prepare", jobs=["K1", "A3"], targets={"K1-16":["can"],"A3-17":["lemon"]},
                planned=2, wall_starts={"A3-17":[{"key":"test"}]})
    for folder, job, seed, tint in (("expert","K1",16,1),("expert-1","A3",17,2)):
        path = source/folder/f"{job}-{seed}"/"input_1.npz"
        path.parent.mkdir(parents=True)
        frame = scene(tint)
        np.savez_compressed(path, **frame, mask=frame["depth"] < .58)
        slots.append(dict(job=job,seed=seed,index=1,status="accepted",sha256=digest(path)))
    (source/"plan.json").write_text(json.dumps(plan))
    monkeypatch.setattr(entry,"verify",lambda root:dict(ready=True,slots=slots))
    monkeypatch.setattr(points.parallel, "resources", lambda root:(50,0,20,{3:("GPU-1",20000)}))

    def predict(queries, checkpoint, device):
        assert checkpoint == model and device == "GPU-1"
        assert len(queries) == 2 and all("K1" not in q and "A3" not in q for q,_ in queries)
        return [dict(raw="[500,500]" if rgb[0,0,0] == 1 else "NOT_VISIBLE", checkpoint="model",
                     config_sha256=digest(model/"config.json"), inference_s=.25, load_s=0.,
                     transformers="test", torch="test", device=device, dtype="bfloat16",
                     decoding="greedy", max_tokens=56) for _,rgb in queries]

    monkeypatch.setattr(wire,"batch_ground",predict)
    args = ["--input",str(source),"--output",str(output)]
    points.main(["run",*args,"--model",str(model),"--model-gpu","3"])
    return source,plan,slots,output,args


def test_frozen_responses_join_by_exposure(prepared):
    root, plan, slots, out, args = prepared
    points.main(["verify",*args])
    rows = audit.read(out/"pointing.json")
    vlm, center = rows["totals"][-2:]
    assert vlm["hit"] == vlm["iou50"] == 1 and center["hit"] == center["iou50"] == 2
    assert vlm["observed"] == 2 and rows["rows"][1]["vlm"]["status"] == "not_visible"
    for method in ("pointed","surface"):
        assert rows["rows"][0]["vlm"]["localization"][method]["error_mm"] is not None
        assert rows["rows"][1]["vlm"]["localization"][method]["error_mm"] is None
    responses = out/"responses.json"
    test = entry.run_plan(root, ["pointed"], "solver", pointing=responses)
    assert audit.answer_for(test, ("pointed-1","A3",17), 1)["raw"] == "NOT_VISIBLE"
    assert audit.answer_for(test, ("pointed-1","K1",16), 1)["raw"] == "[500,500]"
    assert audit.answer_for(test, ("stable-1","A3",17), 1) is None
    with pytest.raises(ValueError):
        entry.run_plan(root, ["pointed"], "solver")
    with pytest.raises(ValueError):
        entry.run_plan(root, ["midpoint"], "solver", pointing=responses)
    rows["rows"][0]["vlm"]["hit"] = False
    (out/"pointing.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="scores"):
        points.main(["verify",*args])


@pytest.mark.parametrize("key", ["input","rejected","prompt","extra","source","order","decode","missing","raw"])
def test_reject_unbound_answers(prepared, key):
    root, plan, slots, out, _ = prepared
    path = out/"responses.json"
    data = audit.read(path)
    row = data["rows"][0]
    if key == "input":
        (root/"expert"/"K1-16"/"input_1.npz").write_bytes(b"")
    elif key == "rejected":
        slots[0]["status"] = "invalid_expert_view"
    elif key == "prompt":
        row["question"]["prompt"] = "privileged clue"
    elif key == "extra":
        row["answer"]["actors"] = []
    elif key == "source":
        data["sources"] = {}
    elif key == "order":
        data["rows"].reverse()
    elif key == "decode":
        row["answer"]["decoding"] = "beam"
    elif key == "missing":
        data["rows"].pop()
    elif key == "raw":
        row["answer"]["raw"] = "[4,1]"
    path.write_text(json.dumps(data))
    if key != "raw":
        with pytest.raises(ValueError):
            points.validate(path,root,plan,slots)
    with pytest.raises(ValueError):
        entry.run_plan(root, ["pointed"], "solver", pointing=path)


def test_command_metric_distinguishes_a_proposal_and_an_issued_command(prepared):
    from scripts.diagnostics import x650_stage_gate as gate
    root,plan,slots,out,args = prepared
    measured = audit.read(out/"pointing.json")["rows"][0]
    slot = slots[0]
    granted = dict(decision={},perception=measured["vlm"].copy())
    assert gate.row("pointed",granted,slot,measured)["commanded"]
    denied = gate.row("pointed",dict(granted,refusal="time budget"),slot,measured)
    assert denied["proposed"] and not denied["commanded"] and denied["hit"]
    assert not gate.row("midpoint",dict(refusal="no contact"),slot,measured)["proposed"]
    assert gate.row("stable",dict(decision={}),slot,measured)["hit"] is None
    granted["perception"]["pixel"] = [45, 66]
    with pytest.raises(ValueError,match="pixel"):
        gate.row("pointed",granted,slot,measured)
    for invalid in ({},{"refusal":None},{"refusal":""}):
        with pytest.raises(ValueError):
            gate.row("stable",invalid,slot,measured)


def test_decision_ablation_identical_camera_and_no_truth_fallback(monkeypatch):
    from scripts.diagnostics import x650_stage_gate as gate
    frame = dict(scene(),mask=np.zeros((384,384),bool),view=np.zeros(3))
    sha = sha256(frame["rgb"].tobytes()).hexdigest()
    answer = dict(raw="NOT_VISIBLE",rgb_sha256=sha)
    captured = []
    def receive(_model, sensor, _view, method):
        captured.append((method,int(sensor["mask"].sum())))
        return "measured",None,"refused"
    monkeypatch.setattr(cloud_execution,"top",receive)
    for m in gate.METHODS:
        d = gate.choose(None,m,frame,{"job":"K1"},{},0,False,answer)
        assert d["refusal"] == "refused"
        if m == "center":
            assert d["perception"]["pixel"] == [192,192] and d["perception"]["pixels"] > 0
    assert captured[:3] == [("stable",0),("midpoint",0),("stable",0)] and captured[3][0] == "stable"
    assert answer["raw"] == "NOT_VISIBLE" and not frame["mask"].any()
    with pytest.raises(ValueError,match="Unknown"):
        gate.choose(None,"assisted",frame,{}, {},0,False,answer)


def test_gate_rejects_partial_or_non_disjoint_evidence(prepared):
    from scripts.diagnostics import x650_stage_gate as gate
    root,plan,slots,out,args = prepared
    plan.update(jobs=["K1"],seeds=[16,17],targets={"K1-16":["one"],"K1-17":["two"]})
    (root/"plan.json").write_text(json.dumps(plan))
    report = dict(mode="prepare",ready=True,issues=[],slots=[slots[0],slots[0]])
    (root/"report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError,match="Incomplete"):
        gate.analyze(root,out)
    for dst in (root,root/"sub",out/"sub"):
        with pytest.raises(ValueError,match="fresh"):
            gate.main(["--input",str(root),"--grounding",str(out),"--output",str(dst)])


def test_sam_single_click_no_scene_and_no_second_choice(monkeypatch):
    from ambench_harness.x650 import click_segment as segment
    image=scene()["rgb"]
    alternatives=np.zeros((3,384,384),bool)
    alternatives[0,160:170,90:95]=True
    alternatives[1]=True
    alternatives[2,192,192]=True

    def model(rgb,pixel):
        assert np.array_equal(rgb,image) and pixel==[192,192]
        return alternatives,[.9,.1,.9]

    def invoke(data,cmd,**kw):
        dst=BytesIO()
        segment.serve(BytesIO(data),dst,model)
        return b"{}\n"+dst.getvalue()

    monkeypatch.setattr(wire,"_invoke",invoke)
    _,records=segment.batch([(image,[192,192])],"model","gpu")
    reply=records[0]
    assert reply["selected"]==0 and reply["pixels"]==50
    assert np.array_equal(segment.region(image,[192,192],reply),alternatives[0])
    # Selection is made once by the model, even if the chosen mask misses the click.
    assert not segment.region(image,None,None).any()
    for change in (dict(selected=2),dict(pixel=[191,192]),dict(mask=""),dict(pixels=5),
                   dict(scores=[.01,.9,.1]),dict(ground_truth=1),dict(mask_sha256="wrong"),
                   dict(scores=[0.,float("nan"),.3]),dict(inference_s=float("inf"))):
        with pytest.raises(ValueError):
            segment.region(image,[192,192],dict(reply,**change))
    with pytest.raises(ValueError):
        segment.region(image,None,reply)
    with pytest.raises(ValueError):
        segment.region(scene(3)["rgb"],[192,192],reply)
    for extra,items in ((dict(pixel=[192,192],task="name"),dict(rgb=image)),
                        (dict(pixel=[192,192]),dict(rgb=image,mask=alternatives[0]))):
        raw=wire._pack(extra,items)
        with pytest.raises(ValueError,match="request"):
            segment.serve(BytesIO(len(raw).to_bytes(4,"big")+raw),BytesIO(),model)


def test_sam_batch_and_stage_bind_every_mask(prepared,monkeypatch):
    from ambench_harness.x650 import click_segment as segment
    from scripts import x650_stage_masks as masks
    root,plan,slots,out,args=prepared
    model=root.parent/"segmenter"
    model.mkdir()
    for f in masks.FILES:
        (model/f).write_bytes(f.encode())
    (root/"report.json").write_text(json.dumps(dict(mode="prepare",ready=True,issues=[],slots=slots)))
    files=root.parent/"masks"
    monkeypatch.setattr(masks.parallel,"resources",lambda _p:(100,0,20,{3:("gpu",23000)}))

    def predict(pairs,checkpoint,device):
        assert checkpoint==model and device=="gpu" and len(pairs)==3
        proposals=np.zeros((3,384,384),bool)
        proposals[1,186:202,185:205]=True
        return dict(torch="test",transformers="test",dtype="float32",gpu=device),[
            segment.output(rgb,pixel,proposals,[.1,.8,.2],.02) for rgb,pixel in pairs]

    monkeypatch.setattr(segment,"batch",predict)
    points_file=out/"responses.json"
    args=["--input",str(root),"--pointing",str(points_file),"--output",str(files)]
    masks.main(["run",*args,"--model",str(model),"--model-gpu","3"])
    masks.main(["verify",*args])
    evidence=files/"predictions.json"
    result=entry.run_plan(root,["segmented","pointed","midpoint"],"solver",
                          pointing=points_file,segmentation=evidence)
    item=audit.answer_for(result,("segmented-1","K1",16),1)
    assert item["segmentation"]["pixels"]==320
    assert audit.answer_for(result,("segmented-1","A3",17),1)["segmentation"] is None
    assert "segmentation" not in audit.answer_for(result,("pointed-1","K1",16),1)
    for methods,src,options in ((["pointed"],points_file,evidence),(["segmented"],None,evidence),
                                (["segmented"],points_file,None),(["midpoint"],None,evidence)):
        with pytest.raises(ValueError):
            entry.run_plan(root,methods,"solver",pointing=src,segmentation=options)
    seen=[]
    def take(_model,sensor,_view,method):
        assert set(sensor)=={"mask","rgb","depth","camera_to_world","K"} and method=="stable"
        seen.append(sensor["mask"].sum())
        return "measured",None,"refused"
    monkeypatch.setattr(cloud_execution,"top",take)
    for job,seed,tint in [("K1",16,1),("A3",17,2)]:
        answer=audit.answer_for(result,("segmented-1",job,seed),1)
        sensor=dict(scene(tint),view=np.zeros(3))
        receipt={}
        stage.execute(None,"segmented",sensor,{}, {},0,0,None,receipt,lambda _:None,answer=answer)
        assert receipt["perception"]["method"]==segment.PROTOCOL
    assert seen==[320,0]
    changed=audit.read(evidence)
    changed["rows"][0]["vlm"]["pixels"]+=1
    evidence.write_text(json.dumps(changed))
    with pytest.raises(ValueError):
        masks.main(["verify",*args])
    with pytest.raises(ValueError):
        entry.run_plan(root,["segmented"],"solver",pointing=points_file,segmentation=evidence)


def test_offline_sam_center_is_an_independent_arm(monkeypatch):
    from ambench_harness.x650 import click_segment as segment
    from scripts.diagnostics import x650_stage_gate as gate
    rgb=scene()["rgb"]
    alternatives=np.zeros((3,384,384),bool)
    alternatives[1,182:202,182:202]=True
    sha=sha256(rgb.tobytes()).hexdigest()
    proposal=segment.output(rgb,[192,192],alternatives,[.01,.2,.1],.5)
    point=dict(raw="NOT_VISIBLE",rgb_sha256=sha,segmentation=None)
    frame=dict(scene(),view=np.zeros(3))
    monkeypatch.setattr(cloud_execution,"top",lambda *a:("measured",None,"refused"))
    def measured(name,answer):
        return gate.choose(None,name,frame,{"job":"K1"},{},0,False,answer)
    assert measured("segmented",point)["perception"]["pixels"]==0
    center=measured("segmented_center",dict(point,segmentation=proposal))
    assert center["perception"]["pixels"]==400
    assert center["perception"]["pixel"]==[192,192] and point["raw"]=="NOT_VISIBLE"
    with pytest.raises(ValueError):
        measured("segmented",dict(point,segmentation=proposal))
    with pytest.raises(ValueError):
        measured("segmented_center",point)


@pytest.mark.parametrize("raw", ["437,137", " 437, 137\n", "[437, 137]"])
def test_one_point_allows_balanced_optional_brackets(raw):
    assert point.parse(raw,384,384) == ("point",[167,52])


@pytest.mark.parametrize("raw", ["437,137]", "[437,137", "437 137", "437,137,437,137",
                                 "001,2", "-1,350", "4.5,5", "1001,500", "see 437,137",
                                 "437,137,0", "(437,137)", "[[437,137]]", None])
def test_point_parser_does_not_guess_a_correction(raw):
    assert point.parse(raw,384,384) == ("invalid",None)


def test_replay_binds_questions_and_original_bytes_without_calling_the_model(prepared, monkeypatch):
    root, plan, slots, out, _ = prepared
    dest = out.with_name("replayed")
    frozen = (out/"responses.json").read_bytes()
    monkeypatch.setattr(wire, "batch_ground", lambda *a:pytest.fail("No inference for replay"))
    args = ["--input",str(root),"--output",str(dest)]
    command = ["replay",*args,"--original",str(out),"--response-sha256"]
    with pytest.raises(ValueError, match="unmodified"):
        points.main([*command,"0"*64])
    assert not dest.exists()
    points.main([*command,sha256(frozen).hexdigest()])
    points.main(["verify",*args])
    assert (out/"responses.json").read_bytes() == (dest/"responses.json").read_bytes() == frozen
    assert audit.read(dest/"replay.json")["additional_model_calls"] == 0
    (dest/"responses.json").write_bytes(frozen+b" ")
    with pytest.raises(ValueError, match="unmodified"):
        points.main(["verify",*args])
    (dest/"responses.json").write_bytes(frozen)
    old = audit.read(out/"pointing.json")
    old["rows"][0]["vlm"]["raw"] = "1000,1000"
    (out/"pointing.json").write_text(json.dumps(old))
    with pytest.raises(ValueError, match="Original score"):
        points.main(["verify",*args])


def test_mask_admission_waits_only_before_inference(tmp_path, monkeypatch):
    from scripts import x650_stage_masks as masks
    samples = iter([(30.,0.,9.,{2:("uuid",21000)}), (21.,0.,9.,{2:("uuid",23000)}),
                    (25.,0.,9.,{2:("uuid",23000)}), (30.,0.,7.,{2:("uuid",23000)})])
    waits = []
    monkeypatch.setattr(masks.parallel, "resources", lambda path:next(samples))
    monkeypatch.setattr(masks.time, "sleep", waits.append)
    assert masks._device(tmp_path,2,100) == "uuid"
    assert waits == [15., 15.]
    with pytest.raises(ValueError, match="before segmentation"):
        masks._device(tmp_path,2,0)
    assert len(waits) == 2
