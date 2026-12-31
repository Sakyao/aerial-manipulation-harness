"""Synthetic reports only. The original v2 writer and per-batch checker remain active."""
import copy
import json
from hashlib import sha256

import pytest

from scripts import x650_pool_difficulty as pool
import test_x650_v2_report as fixture
from test_x650_v2_report import archive

single, export = pool.single, pool.export


def _dump(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


@pytest.fixture
def first(tmp_path, archive, monkeypatch):
    # Use the real paired report writer with archived public perception labels.
    create = fixture.create_folder
    def make(root, job, seed, method):
        item = create(root,job,seed,method)
        path = root/f"{job}-{seed}"/"result.json"
        sensor = "wrist_axial_depth_and_instance_mask" if job.endswith("1") else "wrist_depth_instance_mask_public_shape"
        _dump(path, dict(export._load(path),perception=sensor))
        return item
    monkeypatch.setattr(fixture,"create_folder",make)
    geo, mask = archive("geo"), archive("mask","mask")
    path = tmp_path/"batch"
    single.v2.main(["--primary",str(geo),"--baseline",str(mask),"--output",str(path)])
    return path/"comparison.json"


def test_single_batch_matches_single_report_with_same_margin(first,tmp_path):
    expected = single.analyze(export._load(first), 8.)
    out = tmp_path/"pool"
    assert pool.main(["--input",str(first.parent),"--output",str(out),"--margin-pp","8"]) == 0
    report = export._load(out/"difficulty.json")
    for key in ("calibration","levels","margin_pp","margin_role","seeds","same_level_equivalence"):
        assert report[key] == json.loads(json.dumps(expected[key]))
    assert report["batches"][0]["comparison_sha256"] == sha256(first.read_bytes()).hexdigest()
    assert not report["physical_replay_performed"] and not report["raw_evidence_rechecked"]
    assert len((out/"cells.tsv").read_text().splitlines()) == 19
    assert len((out/"contrasts.tsv").read_text().splitlines()) == 31
    assert "全成或全败警告" in (out/"report.md").read_text()
    with pytest.raises(SystemExit):
        pool.main(["--input",str(first),"--output",str(out)])


def _new(seed_start, *, fail=False):
    """Synthetic checked trial fields with deliberate floor and ceiling effects."""
    from test_x650_difficulty import trial
    seeds = list(range(seed_start,seed_start+10))
    arms = []
    with single.v2._grid(seeds):
        for method in ("geometry","mask"):
            with single.v2.benchmark_v2.audit_context(method) as batch:
                rows = []
                for j,s in export.GRID:
                    success = j != "A3" and not (fail and j == "I3")
                    row = trial(j,s,success=success)
                    row.update(edition_evidence=dict(edition=batch.PROTOCOL["version"],job=j,seed=s,layer_sha256="1"*64),
                               audit=method,directory=f"{method}/{j}-{s}",video_requested=True)
                    rows.append(row)
                arm = export.summarize(rows,partial=False)
                arm.update(attrition=single.v2.difficulty._arm(arm,allow_partial=False)[0]["by_job"],
                           audits={method:"2"*64}, physical_replay_performed=False)
                arms.append(arm)
        matches = [dict(job=j,seed=s,layer=dict(raw=["1"*64]*2),
                        perception="wrist_axial_depth_and_instance_mask" if j.endswith("1")
                        else "wrist_depth_instance_mask_public_shape") for j,s in export.GRID]
        return dict(primary=arms[0],baseline=arms[1],seeds=seeds,audits={"geometry":"2"*64,"mask":"2"*64},
                    matching=matches,physical_replay_performed=False,**pool.paired.compare(*arms))


@pytest.fixture(scope="module")
def original():
    return _new(801)


def test_pool_uses_one_boolean_per_episode_without_inflating_a3_or_i3(tmp_path,original):
    a = _dump(tmp_path/"a.json",original)
    b = _dump(tmp_path/"b.json",_new(821,fail=True))
    data = pool.analyze([b,a])
    screen = data["calibration"]
    assert data["n_per_cell"] == 20 and data["episodes"] == 360
    assert data["seeds"] == list(range(801,811))+list(range(821,831))
    assert screen["margin"] is None and data["margin_role"]=="none"
    assert len(screen["floor_or_ceiling"]) == 16 and not screen["statistical_screen_passed"]
    for rates in screen["rates"].values():
        assert rates["A3"]["success"] == 0 and rates["A3"]["trials"] == 20
        assert rates["I3"]["success"] == 10 and rates["I3"]["trials"] == 20
        assert rates["I3"]["tsr"] == .5
        assert rates["K1"]["interval"][0] > original["calibration"]["rates"][pool.METHODS[0]]["K1"]["interval"][0]
    assert sum(c["kind"]=="same_level" for c in screen["contrasts"]) == 18
    assert sum(c["kind"]=="easier_minus_harder" for c in screen["contrasts"]) == 12


@pytest.mark.parametrize("issue",["overlap","partial","protocol","camera","video","layers","scores","seed_counts"])
def test_reject_incompatible_input_without_writing_or_changing_original_grid(tmp_path,original,issue):
    data = copy.deepcopy(original)
    arms = data["primary"],data["baseline"]
    if issue == "partial":
        data["seeds"].pop()
    elif issue == "protocol":
        arms[1]["protocol"]["retries"] = 1
    elif issue == "camera":
        data["matching"][0]["perception"] = "privileged_reference"
    elif issue == "video":
        arms[0]["records"][1]["video_requested"] = False
    elif issue == "layers":
        data["matching"][0]["layer"]["raw"][0] = "0"*64
    elif issue == "scores":
        arms[0]["records"][2]["success"] = False
    elif issue == "seed_counts":
        data["seed_counts"][0]["counts"]["tsr"][0] = 2
    path = _dump(tmp_path/"bad.json",data)
    sources = [str(path)]
    if issue == "overlap":
        sources.append(str(_dump(tmp_path/"overlap.json",_new(810))))
    grid = export.GRID,export.SEEDS,export.batch.PROTOCOL
    with pytest.raises(SystemExit):
        pool.main(["--input",*sources,"--output",str(tmp_path/"out")])
    assert not (tmp_path/"out").exists()
    assert grid == (export.GRID,export.SEEDS,export.batch.PROTOCOL)


def test_video_plan_and_margin_must_be_consistent(tmp_path,original):
    other = _new(900)
    for label in ("primary","baseline"):
        other[label]["records"][3]["video_requested"] = False
    a = _dump(tmp_path/"a.json",original)
    b = _dump(tmp_path/"b.json",other)
    with pytest.raises(ValueError,match="recording schedules"):
        pool.analyze([a,b])
    with pytest.raises(ValueError,match="margin"):
        pool.analyze([a],100.)
