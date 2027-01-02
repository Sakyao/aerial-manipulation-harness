"""Offline scoring checks using the existing synthetic image fixture and mock receipts."""
import json
from hashlib import sha256

import numpy as np
import pytest

from scripts.diagnostics import x650_pointing_controls as controls
from test_x650_pointing import matrix

point = controls.point


def test_center_and_random_share_first_views_including_empty_masks(matrix,monkeypatch,tmp_path):
    args,calls,_ = matrix
    monkeypatch.setattr(point,"Worker",lambda *_: pytest.fail("No worker allowed"))
    output = tmp_path/"controls"
    assert controls.main(["--input", *map(str,args.input), "--output",str(output)]) == 0
    assert not calls
    report = json.loads((output/"controls.json").read_text())
    t = report["totals"]
    assert report["center_xy"] == [192,192] and not report["inference"]
    assert report["prior_xy"] == [191,69] and t["prior_hits"] == 0
    assert (t["planned"],t["observed"],t["center_hits"]) == (12,10,9)
    assert t["uniform_rate"] == pytest.approx(9/(10*384**2))
    assert report["by_job"]["K3"]["center_rate"] is None
    assert report["by_job"]["A1"]["center_rate"] == 0.
    assert "model_hits" not in t and "未读入模型" in (output/"report.md").read_text()
    assert len((output/"images.tsv").read_text().splitlines()) == 11
    with pytest.raises(SystemExit):
        controls.main(["--input", *map(str,args.input), "--output",str(output)])


def test_same_receipts_from_relocated_model_archive_no_inference(matrix,monkeypatch,tmp_path):
    args,_,_ = matrix
    original = point.run(args)
    old = args.input[0].parent
    moved = old.rename(tmp_path/"relocated")
    monkeypatch.setattr(point,"Worker",lambda *_: pytest.fail("Cannot run model"))
    output = tmp_path/"paired"
    assert controls.main(["--model-log",str(args.output),"--output",str(output),
                          "--map-root",str(old),str(moved)]) == 0
    report = json.loads((output/"controls.json").read_text())
    t = report["totals"]
    assert report["unobserved"] == original["unobserved"] and report["model_log_rechecked"]
    assert (t["both"],t["model_only"],t["center_only"],t["neither"]) == (6,0,3,1)
    assert t["model_rate"] == original["totals"]["hit_per_observation"] == .6
    assert t["model_minus_center"] == -.3 and t["center_degenerate"]
    assert t["model_minus_prior"] == .6 and t["prior_delta_percentile_95"] == [.6,.6]
    assert t["model_only_vs_prior"] == 6 and t["prior_neither"] == 4
    assert t["other_comparable"] == 0 and t["other_rate"] is t["model_minus_other"] is None
    assert report["by_job"]["K3"]["center_delta_percentile_95"] is None
    assert report["by_job"]["K2"]["model_rate"] == 0
    assert t["nonempty_center_misses"] == 0 and t["model_rate_on_nonempty_center_misses"] is None
    assert str(tmp_path) not in json.dumps(report)
    assert (output/"controls.tsv").read_bytes().startswith(b"\xef\xbb\xbf")


@pytest.mark.parametrize("edit", ["rgb","mask","raw","report","audit","wrong_order"])
def test_changed_images_denominators_and_archives_rejected(matrix,edit):
    args,_,_ = matrix
    point.run(args)
    if edit in ("rgb","mask"):
        path = args.input[0]/"K1-901"/"wrist_initial.npz"
        with np.load(path,allow_pickle=False) as data:
            arrays = dict(data)
        arrays[edit][0,0] = 1
        np.savez_compressed(path,**arrays)
    if edit == "raw":
        (args.output/"answers"/"0002.json").unlink()
    if edit == "report":
        (args.output/"report.json").write_text("{}")
    if edit == "audit":
        plan = args.output/"plan.json"
        data = json.loads(plan.read_text())
        data["audit_sha256"] = ["changed"]
        plan.write_text(json.dumps(data))
    if edit == "wrong_order":
        args.input.reverse()
    with pytest.raises(ValueError):
        controls.analyze(args.input,args.output)


def test_leave_one_seed_out_never_uses_own_answer_other_task_or_other_target(tmp_path):
    questions, predictions = [], []
    for j,(job,seed,index,point_xy) in enumerate([
            ("A3",301,1,[15,18]), ("A3",302,1,None), ("A3",303,1,[192,192]),
            ("A3",301,2,[15,18]), ("A2",301,1,[15,18])]):
        rgb = np.zeros((384,384,3),np.uint8)
        mask = np.zeros((384,384),bool)
        mask[18,15] = True
        file = tmp_path/f"{j}.npz"
        np.savez(file,rgb=rgb,mask=mask)
        q = dict(job=job,seed=seed,target_index=index,file=file.name)
        questions.append((q,file))
        predictions.append(dict(q,rgb_sha256=sha256(rgb.tobytes()).hexdigest(),
            mask_sha256=sha256(mask.tobytes()).hexdigest(),mask_pixels=1,pixel_xy=point_xy,
            hit=point_xy==[15,18],answer="point" if point_xy else "not_visible"))
    rows = controls._rows(questions,dict(predictions=predictions))
    assert [r["other_expected"] for r in rows] == [0.,.5,.5,None,None]
    t = controls._metrics(rows,5,True)
    assert t["model_rate_on_nonempty_center_misses"] == .6
    assert t["other_comparable"] == 3 and t["other_rate"] == t["model_rate_on_comparable"] == 1/3
    assert t["model_minus_other"] == 0


def test_bootstrap_preserves_multitarget_history(monkeypatch):
    monkeypatch.setattr(controls.benchmark,"SEEDS",(301,302))
    groups = {"A3":[dict(seed=301,model_hit=True,center_hit=False)]*3+
                   [dict(seed=302,model_hit=False,center_hit=True)]}
    total, tasks = {}, {"A3":{}}
    controls._bootstrap(groups,total,tasks)
    assert total["center_valid_draws"] == controls.BOOTSTRAPS
    assert total["center_delta_percentile_95"] == [-1.,1.] and total == tasks["A3"]
