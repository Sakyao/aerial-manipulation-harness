"""Synthetic v2 archives. No physics or external assets are used."""
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from scripts import x650_v2_report as report
from test_compare_x650_benchmark import create_folder
from test_export_x650_benchmark import dump
from test_x650_can_study import record

export, v2 = report.export, report.benchmark_v2
load = export._load


@pytest.fixture
def archive(tmp_path, monkeypatch):
    # Retain the v2 wrappers, scene and inertia checks, audit lookup and pair matching.
    # Substitute only the low-level Isaac replayer and the synthetic fruit reference.
    checks = {}
    monkeypatch.setattr(export.batch, "_replay", lambda path, job, seed, video: checks[path])
    points = np.random.default_rng(1).normal(size=(718, 3)).round(3)*.01
    monkeypatch.setattr(v2, "LEMON_POINTS", sha256(np.rint(points*1e9).astype("<i8").tobytes()).hexdigest())

    def make(label, method="geometry", jobs=export.JOBS, seeds=report.DEFAULT_SEEDS):
        root = tmp_path/label
        root.mkdir()
        with v2.audit_context(method) as batch:
            plan = dict(jobs=jobs, seeds=seeds, protocol=batch.PROTOCOL, video="all")
            dump(root/"manifest.json", plan)
            for job, seed in product(jobs, seeds):
                item = create_folder(root, job, seed, batch.PROTOCOL["observation_policy"])
                folder = Path(item["directory"])
                raw = load(folder/"result.json")
                case = load(folder/"case.json")
                layers = b"#usda 1.0\n"
                scene = {}
                if job in batch.LAMPS:
                    case.pop("scene")
                    case.update(version="lamp-v1")
                    name = f"lamp-v1-{job}-{seed}"
                else:
                    name = case["scene"] = f"{job}_native_{seed}"
                dump(folder/"case.json", case)
                if job.startswith("A"):
                    n = 1 if job == "A1" else 9
                    names = ["/World/lemon"] + [f"/World/lemon_{i}" for i in range(2, n+1)]
                    scene.update(objects=dict.fromkeys(names, [0.]*3), anchors=dict.fromkeys(names, [0.]*3),
                                 rotations=dict.fromkeys(names, [1., 0., 0., 0.]),
                                 support_vertices=dict.fromkeys(names, points.tolist()))
                    layers += f"@/mock/{v2.LEMON_DIR}/lemon_01.usd@\n".encode()*n
                if job in ("K2", "K3"):
                    tag = v2.can_study._tag("cylinder", method)
                    dump(folder/"physics.json", dict(record("cylinder"), job=job, seed=seed, protocol=tag))
                    raw.update(physics_study=tag, physics_sha256=v2.can_study._digest(folder/"physics.json"))
                if job not in batch.LAMPS:
                    scene.update(layer_sha256=sha256(layers).hexdigest())
                (folder/(name+".usda")).write_bytes(layers)
                dump(folder/(name+".json"), scene)
                if not job.endswith("1"):
                    dump(folder/"scene.json", scene)
                if method == "mask" and job == "I3" and seed == seeds[0]:
                    for result in (raw, item["score"], item):
                        result.update(success=False, outcome="new_insufficient_retreat")
                    raw["stages"]["new_retreat"] = item["score"]["stages"]["new_retreat"] = False
                raw.update(edition=v2.VERSIONS[method], edition_evidence=v2._evidence(folder, job, seed, method))
                dump(folder/"result.json", raw)
                checks[folder] = {k:v for k, v in item.items() if k not in (
                    "directory", "status", "log", "verified", "proposal_method", "video_requested")}
            assert batch._audit(root, [root], jobs, seeds, lambda j,s: batch._inspect(root, plan, j,s)) == 0
        return root
    return make


def test_primary_maps_split_archives_and_preserves_nonconsecutive_seeds(tmp_path, archive):
    seeds = list(range(917, 897, -2))
    a, b = archive("a", seeds=seeds[:3]), archive("b", seeds=seeds[3:])
    audit = load(a/"audit.json")
    audit["inputs"] = ["/old/a"]
    for rows in audit["jobs"].values():
        for row in rows:
            for field in ("directory", "log"):
                row[field] = row[field].replace(str(a), "/old/a")
    dump(a/"audit.json", audit)
    out = tmp_path/"single"
    original = export.GRID, export.SEEDS, export.batch.PROTOCOL
    args = ["--primary", str(a), str(b/"audit.json"), "--output", str(out), "--map-root",
            "/old/a", str(a), "--seed", *map(str, seeds)]
    assert report.main(args) == 0
    assert (export.GRID, export.SEEDS, export.batch.PROTOCOL) == original
    summary = load(out/"summary.json")
    assert summary["seeds"] == seeds and summary["statuses"] == {"verified": 90}
    assert len(summary["audits"]) == 2 and summary["totals"]["grasped"] == 120
    assert summary["protocol"]["version"] == "x650-nine-v2"
    text = (out/"report.md").read_text()
    assert "301" not in text and "310" not in text and "、".join(map(str,seeds)) in text
    assert "碰撞网格" in text and "均质圆柱" in text and "未证明难度相当" in text
    with pytest.raises(SystemExit):
        report.main(args)


def test_paired_v2_reuses_full_protocol_and_reports_strict_failures(tmp_path, archive):
    geo, mask = archive("geo"), archive("mask", "mask")
    frame = mask/"K2-802"/"wrist_1.npz"
    with np.load(frame) as stream:
        data = dict(stream)
    data["mask"][0,0] = False
    np.savez(frame, **data)
    out = tmp_path/"pair"
    assert report.main(["--primary", str(geo), "--baseline", str(mask), "--output", str(out)]) == 0
    result = load(out/"comparison.json")
    assert len(result["matching"]) == len(result["seed_counts"]) == 90
    assert result["macro"]["tsr"]["delta"] == pytest.approx(1/90)
    assert result["macro"]["shared_gsr"]["delta"] == 0
    assert result["baseline"]["attrition"]["I3"]["losses"]["all_held_incomplete"] == 1
    assert result["baseline"]["protocol"]["version"] == "x650-nine-mask-v2"
    assert result["calibration"]["margin"] is None and result["bootstrap_draws"] == 20000
    assert sum(m["first_frame"] == "different" for m in result["matching"]) == 1
    assert all(m["layer"]["raw"] == [r["edition_evidence"]["layer_sha256"] for r in (a,b)]
               for m,a,b in zip(result["matching"], result["primary"]["records"], result["baseline"]["records"]))
    for folder in (out, out/"primary", out/"baseline"):
        text = (folder/"report.md").read_text()
        assert "301" not in text and "310" not in text and "801" in text and "810" in text
        assert "整回合损失分解" in text and "x650-nine" in text
    assert "掩码中点候选" in (out/"baseline"/"report.md").read_text()
    assert load(out/"primary"/"summary.json") == result["primary"]
    assert load(out/"baseline"/"summary.json") == result["baseline"]


@pytest.mark.parametrize("fault,expected", [
    ("v1", "inconsistent v2"), ("wrong_arm", "incompatible protocol"), ("layer", "checksum disagree"),
    ("inertia", "Can identity"), ("scores", "audit.success"), ("duplicate", "Duplicate job/seed"),
    ("missing", "Incomplete v2 matrix")])
def test_no_publication_on_broken_evidence_and_no_context_leak(tmp_path, archive, fault, expected, capsys):
    saved = export.GRID, export.SEEDS, export._episode, export.batch.PROTOCOL, export.batch._replay
    root = archive("a", method="mask" if fault=="wrong_arm" else "geometry", jobs=["K2"], seeds=[801])
    folder = root/"K2-801"
    if fault == "layer":
        (folder/"K2_native_801.usda").write_bytes(b"#usda 1.0\nchanged")
    if fault == "v1":
        raw = load(folder/"result.json")
        raw.pop("edition")
        dump(folder/"result.json", raw)
    if fault == "inertia":
        dump(folder/"physics.json", dict(record(), seed=801))
    if fault == "scores":
        audit = load(root/"audit.json")
        audit["jobs"]["K2"][0]["success"] = False
        dump(root/"audit.json", audit)
    paths = [root, root] if fault == "duplicate" else [root]
    out = tmp_path/"out"
    with pytest.raises(SystemExit):
        report.main(["--primary", *map(str, paths), "--output", str(out)])
    assert expected in capsys.readouterr().err
    assert not out.exists()
    assert (export.GRID, export.SEEDS, export._episode, export.batch.PROTOCOL, export.batch._replay) == saved


@pytest.mark.parametrize("seeds", [list(range(9)), list(range(11)), [0]*10, [*range(9), -1]])
def test_ten_unique_nonnegative_seeds_required(seeds):
    with pytest.raises(ValueError), report._grid(seeds):
        pytest.fail("Accepted invalid seed plan")
