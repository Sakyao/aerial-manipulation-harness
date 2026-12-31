"""Live socket boundaries and physical audit dispatch without a GPU or language model."""
import base64
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from scripts import x650_point_trial as t


class Stub:
    info = {"class":"Qwen3VLForConditionalGeneration","model":"example","device":"cpu",
            "dtype":"torch.float32","generation":"greedy","torch":"fixture","transformers":"fixture",
            "threads":1,"startup_s":1.2,"max_new_tokens":12,"config_sha256":"f"*64}

    def __init__(self,*args):
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self,*args):
        pass

    def ensure_alive(self):
        pass

    def ask(self, request):
        assert set(request) == {"prompt","rgb_png"}
        assert request["prompt"] == t._prompt("K1")
        with Image.open(io.BytesIO(base64.b64decode(request["rgb_png"]))) as im:
            assert im.format=="PNG" and im.size==(384,384) and not im.info and im.mode=="RGB"
        self.calls.append(request["prompt"])
        return {"raw":"[500,500]","inference_s":.35,"model_px":[384,384]}


def frame():
    return dict(rgb=np.random.default_rng(42).integers(256,size=t.SHAPE,dtype=np.uint8),
                depth=np.full((384,384),.6,dtype=np.float32), K=np.eye(3),
                mask=np.ones((384,384),bool), frame=15, camera_to_world=np.eye(4))


@pytest.fixture
def segment(monkeypatch):
    from ambench_harness.x650 import point_region

    def grow(rgb, depth, K, pixel):
        assert pixel == [192,192] and rgb.shape == t.SHAPE and K.shape==(3,3)
        output = np.zeros(depth.shape, bool)
        output[180:206, 168:215] = True
        return output
    monkeypatch.setattr(point_region,"segment",grow)


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    root = tmp_path/"example"
    root.mkdir()
    for name in ("config.json", "preprocessor_config.json", "tokenizer.json", "generation_config.json"):
        (root/name).write_bytes(b"{}")
    (root/"chat_template.jinja").write_bytes(b"template")
    weights = {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}
    for name, filename in weights.items():
        (root/filename).write_bytes(name.encode())
    (root/"model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
    monkeypatch.setitem(Stub.info, "config_sha256", t._digest(b"{}"))
    return root


def simulate(folder, count=1):
    parent, child = socket.socketpair()
    for s in (parent,child):
        s.settimeout(5)
    stub, records = Stub(), []
    with ThreadPoolExecutor(max_workers=1) as pool, parent, child:
        control = pool.submit(t._serve,parent,stub,"K1")
        for index in range(count):
            value=t._capture(frame,child,"K1",folder,records)
            assert int(value["mask"].sum()) == 26*47
            np.savez(folder/("wrist.npz" if index==count-1 else "wrist_initial.npz"),**value)
        child.close()
        control.result(timeout=10)
    assert len(stub.calls)==len(records)==count
    t.pointing._write(folder/"points.json",records)
    return dict(points_sha256=t._digest((folder/"points.json").read_bytes()),observation_count=count)


@pytest.mark.parametrize("count",[1,2])
def test_one_and_two_queries_preserve_the_held_out_mask(tmp_path,segment,count):
    raw=simulate(tmp_path,count)
    views=t._views(tmp_path,"K1",raw,t._identity(Stub.info))
    assert len(views)==count
    assert all(r["hit"] and r["iou"]==26*47/(384*384) and r["pixel"]==[192,192] for r in views)
    with pytest.raises(ValueError,match="Changed task"):
        t._views(tmp_path,"A1",raw,t._identity(Stub.info))


@pytest.mark.parametrize("corruption",["rgb","mask","model","receipt","reference","extra","order","field"])
def test_all_join_keys_matter(tmp_path,segment,corruption):
    raw=simulate(tmp_path)
    model=t._identity(Stub.info)
    if corruption in ("rgb","mask"):
        with np.load(tmp_path/"wrist.npz") as saved:
            view=dict(saved)
        view[corruption].flat[0]^=True
        np.savez(tmp_path/"wrist.npz",**view)
    elif corruption=="reference":
        np.save(tmp_path/"judge_1.npy",np.zeros((384,384),bool))
    elif corruption=="extra":
        np.save(tmp_path/"judge_2.npy",np.zeros((384,384),bool))
    elif corruption=="order":
        raw["observation_count"]=2
    elif corruption=="model":
        model["threads"]=2
    else:
        path=tmp_path/"points.json"
        value=json.loads(path.read_text())
        if corruption=="receipt":
            value[0]["response"]["receipt"]["response"]["raw"]="NOT_VISIBLE"
        else:
            value[0]["response"]["receipt"]["file"]="reveal seed"
        path.write_text(json.dumps(value))
        if corruption=="field":
            raw["points_sha256"]=t._digest(path.read_bytes())
    with pytest.raises(ValueError):
        t._views(tmp_path,"K1",raw,model)


@pytest.mark.parametrize("text,kind",[("NOT_VISIBLE","not_visible"),("move closer","invalid"),
                                      ("[1001, 1001]","invalid")])
def test_bad_point_never_falls_back_to_oracle(segment,text,kind):
    sample=frame()
    reply=dict(model=Stub.info,receipt=t.pointing._receipt(dict(prompt=t._prompt("K1")), sample["rgb"],
        dict(raw=text,inference_s=.1,model_px=[384,384])))
    with pytest.raises(ValueError,match="only RGB"):
        t._predict("K1",sample,reply)
    public = {k:sample[k] for k in ("rgb","depth","K")}
    mask, report=t._predict("K1",public,reply)
    assert not mask.any() and report["answer"]==kind and report["pixel"] is None


def test_socket_rejects_labels_and_bad_packet():
    for packet in ({"rgb":"eg==","seed":304},{"rgb":"eg=="},{"rgb":"***"}):
        with pytest.raises(ValueError):
            t._decision(Stub(),"K1",packet)


def test_launch_passes_only_the_selected_channel_to_a_real_process(monkeypatch):
    original = subprocess.Popen
    code = """
import sys, socket, numpy as np
from scripts import x650_point_trial as t
with socket.socket(fileno=int(sys.argv[1])) as conn:
    for i in range(2):
        reply=t._request(conn,np.zeros(t.SHAPE,dtype=np.uint8))
        assert reply['receipt']['response']['raw']=='[500,500]'
"""
    def stand_in(args, **kwargs):
        assert Path(args[args.index("_child")-1]) == Path(t.__file__).resolve()
        fd=args[args.index("_child")+1]
        assert int(fd)==kwargs["pass_fds"][-1]
        return original([sys.executable,"-c",code,fd],**kwargs)
    monkeypatch.setattr(t.subprocess,"Popen",stand_in)
    worker=Stub()
    response=t._invoke(worker,[sys.executable,"-m","ambench_harness.x650.l1","--job","K1"],
                       pass_fds=(), checkpoint_sha256="c"*64)
    assert response.returncode==0 and len(worker.calls)==2


def test_independent_study_never_mixes_with_primary(monkeypatch, tmp_path, segment, checkpoint):
    plan = ["--jobs","K1","--seed","801","802","--kit-root",str(tmp_path/"kit"),
            "--arc-solver",str(tmp_path/"build"),"--output",str(tmp_path/"trial"),"--model",str(checkpoint)]
    attempts=[]
    def invoke(worker,cmd,**kwargs):
        output=Path(cmd[cmd.index("--output")+1])
        assert "--video" in cmd and "--fast-control" in cmd
        attempts.append(output.name)
        output.mkdir()
        raw=simulate(output)
        raw.update(edition=t.EPISODE,point_protocol=t.VERSION, checkpoint_sha256=kwargs["checkpoint_sha256"],
                   physical_evidence={"edition":"x650-nine-v2"})
        t.pointing._write(output/"result.json",raw)
        return SimpleNamespace(returncode=0)
    def physical(out,**flags):
        assert flags==dict(video=True,point_region=True)
        seed=int(out.name.split("-")[-1])
        return dict(job="K1",seed=seed,fast_control=True,controller="arc_nmpc",solver_interface="native",
                    settle_checked=True,finger_slew_from="reference",compensation_limit_n=6.,
                    carry_offset_m=0.,viewpoint_mode="on_rejection", observation_policy="depth_evidence_v4",
                    video="verified",outcome="delivery_success" if seed==801 else "placement_not_stable",
                    success=seed==801, stages=dict(grasp=True), viewpoint_tick=None)
    monkeypatch.setattr(t,"Worker",Stub)
    monkeypatch.setattr(t,"_invoke",invoke)
    monkeypatch.setattr(t.check_l1,"check_episode",physical)
    monkeypatch.setattr(t.benchmark_v2,"_evidence",lambda *a:dict(edition="x650-nine-v2"))
    hashed = []
    original = t._file_digest
    def count(path):
        hashed.append(path.name)
        return original(path)
    monkeypatch.setattr(t, "_file_digest", count)
    assert t.main(["run",*plan])==0
    assert len(hashed) == len(set(hashed)) == len(t._checkpoint_files(checkpoint))
    assert t._read(tmp_path/"trial"/"manifest.json")["protocol"]["version"] == t.VERSION
    assert t.main(["run",*plan,"--resume"])==0
    # A result survives an interrupted parent or failed shutdown. No extra flight.
    exit_file = tmp_path/"trial"/"logs"/"K1-801.exit.json"
    exit_file.rename(tmp_path/"receipt")
    assert t.main(["run",*plan,"--resume"])==1
    assert t._read(tmp_path/"trial"/"audit.json")["jobs"]["K1"][0]["status"] == "verification_failure"
    exit_file.write_text('{"returncode": 1}')
    assert t.main(["run",*plan,"--resume"])==1
    exit_file.write_text('{"returncode": 0}')
    (checkpoint/"model-00002-of-00002.safetensors").write_bytes(b"different")
    with pytest.raises(ValueError, match="incompatible"):
        t.main(["run",*plan,"--resume"])
    assert attempts==["K1-801","K1-802"]
    assert t.batch.PROTOCOL["version"]=="x650-nine-v1"
    with pytest.raises(ValueError,match="incompatible"):
        t.batch._manifest(tmp_path/"trial")
    monkeypatch.setattr(t,"Worker",lambda *a:pytest.fail("replay cannot start a model"))
    monkeypatch.setattr(t,"_checkpoint_files",lambda *a:pytest.fail("replay cannot access the checkpoint"))
    checkpoint.rename(tmp_path/"offline")
    assert t.main(["verify","--input",str(tmp_path/"trial"),"--output",str(tmp_path/"check")])==0
    result=t._read(tmp_path/"check"/"metrics.json")["jobs"]["K1"]
    assert result["started"]==2 and result["grasped"]==2 and result["completed"]==1
    assert result["calls"]==result["first_hit"]==2
    raw_path = tmp_path/"trial"/"K1-801"/"result.json"
    raw = t._read(raw_path)
    raw["checkpoint_sha256"] = "0"*64
    raw_path.write_text(json.dumps(raw))
    assert t.main(["verify","--input",str(tmp_path/"trial"),"--output",str(tmp_path/"wrong")])==1
    assert "recorded checkpoint" in t._read(tmp_path/"wrong"/"audit.json")["errors"][0]


@pytest.mark.parametrize("name, role", [
    ("model-00001-of-00002.safetensors", "weights"), ("tokenizer.json", "processor"),
    ("preprocessor_config.json", "processor"), ("chat_template.jinja", "processor"),
    ("generation_config.json", "processor"),
])
def test_checkpoint_identity_binds_weights_and_processor_without_paths(checkpoint, name, role):
    before = t._checkpoint(checkpoint, t._checkpoint_files(checkpoint))
    assert str(checkpoint) not in json.dumps(before) and name not in json.dumps(before)
    (checkpoint/name).write_bytes(b"changed")
    after = t._checkpoint(checkpoint, t._checkpoint_files(checkpoint))
    assert before[role]["sha256"] != after[role]["sha256"]
    assert before["config_sha256"] == after["config_sha256"]


def test_missing_shard_is_not_a_new_checkpoint(checkpoint):
    (checkpoint/"model-00002-of-00002.safetensors").rename(checkpoint/"missing")
    with pytest.raises(ValueError, match="checkpoint shard"):
        t._checkpoint_files(checkpoint)


def test_legacy_read_only_evidence_lists_missing_exit_and_i1_conflict(tmp_path, monkeypatch):
    root = tmp_path/"old"
    out = root/"I1-101"
    out.mkdir(parents=True)
    protocol = t._protocol(t._identity(Stub.info), None)
    assert protocol["version"] == "x650-point-l1-v1" and "checkpoint" not in protocol
    t.pointing._write(root/"manifest.json", dict(protocol=protocol, jobs=["I1"], seeds=[101], video="all"))
    t.pointing._write(out/"result.json", dict(edition=t.EPISODE, physical_evidence={}))
    monkeypatch.setattr(t.benchmark_v2, "_evidence", lambda *a: {})
    monkeypatch.setattr(t, "_views", lambda *a: [dict(hit=True,proposal_pixels=60,answer="point",inference_s=.3)])
    monkeypatch.setattr(t, "Worker", lambda *a: pytest.fail("No model during verify"))
    monkeypatch.setattr(t, "_checkpoint_files", lambda *a: pytest.fail("No model files during verify"))
    def physical(*args, **kw):
        return dict(job="I1",seed=101,fast_control=True,controller="arc_nmpc",solver_interface="native",
                    settle_checked=True,finger_slew_from="reference",compensation_limit_n=6.,carry_offset_m=0.,
                    viewpoint_mode="on_rejection",observation_policy="depth_evidence_v4",video="verified",
                    outcome="delivery_success",success=True,stages=dict(grasp=True),viewpoint_tick=None,
                    audit_passed=False)
    monkeypatch.setattr(t.check_l1, "check_episode", physical)
    assert t.main(["verify", "--input", str(root), "--output", str(tmp_path/"check")]) == 0
    summary = t._read(tmp_path/"check"/"metrics.json")
    assert summary["version"] == t.EPISODE
    assert any("Checkpoint equality" in s for s in summary["limitations"])
    info = summary["jobs"]["I1"]
    assert info["missing_exit_seeds"] == info["audit_conflict_seeds"] == [101]
    assert info["completed"] == 1


def test_single_frame_refusal_replays_with_real_v4_and_no_video(tmp_path, checkpoint):
    """Synthetic flat table, scripted click, full offline replay including the solver log."""
    from test_x650_check_l1 import record, _solver_log

    root = tmp_path/"batch"
    (root/"logs").mkdir(parents=True)
    out = root/"K1-101"
    record(out, 101, visible=False, job="K1")
    assets = t._checkpoint(checkpoint, t._checkpoint_files(checkpoint))
    protocol = t._protocol(t._identity(Stub.info), assets)
    t.pointing._write(root/"manifest.json", dict(protocol=protocol, jobs=["K1"], seeds=[101], video="all"))
    t.pointing._write(root/"logs"/"K1-101.exit.json", dict(returncode=0))
    (out/"K1_native_101.usda").write_text("#usda 1.0\n")
    with np.load(out/"wrist.npz") as archive:
        wrist = dict(archive)
    rgb = np.zeros(t.SHAPE, dtype="uint8")
    np.savez(out/"wrist.npz", rgb=rgb, **wrist)
    np.save(out/"judge_1.npy", wrist["mask"])
    response = t._decision(Stub(), "K1", {"rgb": base64.b64encode(rgb.tobytes()).decode()})
    t.pointing._write(out/"points.json", [dict(response=response,
                                               reference_sha256=t._digest(wrist["mask"].tobytes()))])
    _solver_log(out)
    result = t._read(out/"result.json")
    result["nmpc"]["interface"] = "native"
    result.update(method="point_region_geometry", perception="wrist_rgb_point_and_axial_depth",
                  edition=t.EPISODE, point_protocol=t.VERSION, checkpoint_sha256=t.pointing._hash(assets),
                  physical_evidence=t.benchmark_v2._evidence(out, "K1", 101, "geometry"),
                  points_sha256=t._digest((out/"points.json").read_bytes()), fast_control=True,
                  observation_policy="depth_evidence_v4", observation_count=1, surface_profile="unknown",
                  viewpoint_mode="on_rejection", viewpoint_error="geometry_search_viewpoint_no_target_depth",
                  finger_slew_from="reference", compensation_limit_n=6., carry_offset_m=0.)
    t.l1.save_json(out/"result.json", result)
    dest = tmp_path/"check"
    assert t.main(["verify", "--input", str(root), "--output", str(dest)]) == 0
    info = t._read(dest/"metrics.json")["jobs"]["K1"]
    assert info["started"] == info["calls"] == 1
    assert info["first_hit"] == info["first_region"] == info["grasped"] == info["completed"] == 0
