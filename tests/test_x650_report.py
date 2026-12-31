"""Synthetic measured archives. No physics or external assets are used."""
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from scripts import x650_report as report
from test_compare_x650_benchmark import create_folder
from test_export_x650_benchmark import dump

export, bench = report.export, report.benchmark
load = export._load


@pytest.fixture
def archive(tmp_path, monkeypatch):
    # Keep the recorded protocol, scene hashes, audit lookup and pair matching.
    # Substitute only the low-level Isaac replayer and the synthetic fruit reference.
    checks = {}
    monkeypatch.setattr(export.batch, "_check_record", lambda path, job, seed, video: checks[path])
    points = np.random.default_rng(1).normal(size=(718, 3)).round(3)*.01
    monkeypatch.setattr(bench.assets, "LEMON_POINTS", sha256(np.rint(points*1e9).astype("<i8").tobytes()).hexdigest())

    monkeypatch.setattr(bench.shelf, "evidence", lambda *a: {"target": bench.shelf.TARGET})
    def make(label, method="geometry", jobs=export.JOBS, seeds=report.DEFAULT_SEEDS, suite=bench):
        root = tmp_path/label
        root.mkdir()
        with suite.audit_context(method) as batch:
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
                    case = bench.high_lamp.make_case(job, seed)
                    scene.update(case)
                    layers += b'def Xform "Receptacle" {}\n'
                    for lamp in case["objects"]:
                        layers += f'def Xform "{lamp}" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {{}}\n'.encode()
                    scene["textures_sha256"] = bench.high_lamp._textures()
                else:
                    case["scene"] = f"{job}_native_{seed}"
                name = case["scene"]
                dump(folder/"case.json", case)
                if job.startswith("A"):
                    n = 1 if job == "A1" else 9
                    names = ["/World/lemon"] + [f"/World/lemon_{i}" for i in range(2, n+1)]
                    scene.update(objects=dict.fromkeys(names, [0.]*3), anchors=dict.fromkeys(names, [0.]*3),
                                 rotations=dict.fromkeys(names, [1., 0., 0., 0.]),
                                 support_vertices=dict.fromkeys(names, points.tolist()))
                    layers += f"@/mock/{bench.assets.LEMON_DIR}/lemon_01.usd@\n".encode()*n
                scene.update(layer_sha256=sha256(layers).hexdigest())
                (folder/(name+".usda")).write_bytes(layers)
                dump(folder/(name+".json"), scene)
                if not batch.top_entry(job):
                    dump(folder/"scene.json", scene)
                if method == "mask" and job == "I3" and seed == seeds[0]:
                    for result in (raw, item["score"], item):
                        result.update(success=False, outcome="new_insufficient_retreat")
                    raw["stages"]["new_retreat"] = item["score"]["stages"]["new_retreat"] = False
                raw.update(**bench._labels(method), edition_evidence=bench.evidence(folder, job, seed, method))
                dump(folder/"result.json", raw)
                (root/"logs").mkdir(exist_ok=True)
                dump(root/"logs"/(folder.name+".exit.json"), {"returncode": 0})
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
    assert summary["protocol"]["version"] == "x650-nine-measured"
    text = (out/"report.md").read_text()
    assert "301" not in text and "310" not in text and "、".join(map(str,seeds)) in text
    assert "果实网格" in text and "高位工位" in text and "未证明难度相当" in text
    with pytest.raises(SystemExit):
        report.main(args)


def test_paired_reuses_full_protocol_and_reports_strict_failures(tmp_path, archive):
    geo, mask = archive("geo"), archive("mask", "mask")
    frame = mask/"K2-1502"/"wrist_1.npz"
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
    assert result["baseline"]["protocol"]["version"] == "x650-nine-midpoint"
    assert result["calibration"]["margin"] is None and result["bootstrap_draws"] == 20000
    assert sum(m["first_frame"] == "different" for m in result["matching"]) == 1
    assert all(m["layer"]["raw"] == [r["edition_evidence"]["layer_sha256"] for r in (a,b)]
               for m,a,b in zip(result["matching"], result["primary"]["records"], result["baseline"]["records"]))
    for folder in (out, out/"primary", out/"baseline"):
        text = (folder/"report.md").read_text()
        assert "301" not in text and "310" not in text and "1501" in text and "1510" in text
        assert "整回合损失分解" in text and "x650-nine" in text
    assert "掩码中点候选" in (out/"baseline"/"report.md").read_text()
    assert load(out/"primary"/"summary.json") == result["primary"]
    assert load(out/"baseline"/"summary.json") == result["baseline"]


@pytest.mark.parametrize("fault,expected", [
    ("wrong_policy", "Unexpected policy"), ("wrong_arm", "incompatible protocol"), ("layer", "checksum disagree"),
    ("inertia", "Unexpected physics"), ("scores", "audit.success"), ("duplicate", "Duplicate job/seed"),
    ("missing", "Incomplete measured matrix")])
def test_no_publication_on_broken_evidence_and_no_context_leak(tmp_path, archive, fault, expected, capsys):
    saved = export.GRID, export.SEEDS, export._episode, export.batch.PROTOCOL, export.batch._replay
    root = archive("a", method="mask" if fault=="wrong_arm" else "geometry", jobs=["K2"], seeds=[1501])
    folder = root/"K2-1501"
    if fault == "layer":
        (folder/"K2_native_1501.usda").write_bytes(b"#usda 1.0\nchanged")
    if fault == "wrong_policy":
        raw = load(folder/"result.json")
        raw.pop("edition")
        dump(folder/"result.json", raw)
    if fault == "inertia":
        dump(folder/"physics.json", dict(seed=1501))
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


def test_aligned_results_are_paired_and_do_not_mix_with_nominal(tmp_path, archive):
    aligned = report.benchmark_assembly
    primary = archive("observed", suite=aligned)
    second = archive("center", "mask", suite=aligned)
    out = tmp_path/"paired"
    args = ["--primary",str(primary),"--baseline",str(second),"--output",str(out)]
    with pytest.raises(SystemExit):
        report.main(args)
    assert not out.exists()
    assert report.main(["--track","aligned",*args]) == 0
    document = (out/"report.md").read_text()
    assert "截面对位" in document and all(v in document for v in aligned.VERSIONS.values())
    nominal = archive("nominal", "mask")
    with pytest.raises(SystemExit):
        report.main(["--track","aligned","--primary",str(primary),"--baseline",str(nominal),
                     "--output",str(tmp_path/"invalid")])
    assert export.batch.PROTOCOL["version"] == bench.VERSIONS["geometry"]
