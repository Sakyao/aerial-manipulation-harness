"""Check paired insertion interventions and report physical evidence.

Use two previously verified x650_parallel result roots, without altering either
flight. The two virtual 4 mm changes are sensitivity tests on the measured
point cloud only, never robot trials.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ambench_harness.x650 import benchmark, benchmark_assembly, benchmark_insert_probe as probe, cloud_grasp
from ambench_harness.x650 import high_score, insertion
from ambench_harness.x650.model import X650Model


def _read(path):
    return json.loads(path.read_bytes())


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _flight(root, job, seed, version):
    label = f"{job}-{seed}"
    batch = root/"geometry"/label
    path = batch/label
    raw = _read(path/"result.json")
    audit = _read(batch/"audit.json")
    row, = audit["jobs"][job]
    _require(audit["verified"] and audit["checked"] == audit["planned"] == 1
             and audit["protocol"]["version"] == raw["edition"] == version
             and row["verified"] and row["outcome"] == raw["outcome"]
             and row["success"] is raw["success"] and row["seed"] == raw["seed"] == seed
             and raw["job"] == job and raw["nmpc"]["failures"] == raw["retries"] == 0
             and _read(batch/"logs"/(label+".exit.json"))["returncode"] == 0,
             f"Unverified {label}")
    return path, raw


def _physical(data):
    """Record insertion-end values before release, distinct from final values."""
    ids = np.flatnonzero(data["segment"] == "insert")
    if not len(ids):
        return {}
    xyz, rotation = high_score._pose(data["new_lamp"], len(data["t"]))
    depth, gap, angle, _, inserted, _ = high_score.geometry(xyz, rotation)
    i = ids[-1]
    return dict(end_depth_mm=float(depth[i]*1000), end_axis_deg=float(np.rad2deg(angle[i])),
                end_gap_mm=float(gap[i]*1000), end_z_mm=float(1000*(xyz[i,2]-high_score.WALL[2])),
                final_depth_mm=float(depth[-1]*1000), inserted_ticks=int(np.count_nonzero(inserted)))


def estimate(scene, grasp, axis, perturbation=0.):
    point = np.asarray(grasp["center"])+[0., 0., perturbation/1000.]
    fit = insertion.estimate(scene, dict(grasp, center=point))
    shift = insertion.correction(fit, axis)
    return None if shift is None else np.asarray(shift)*1000


def audit(model, baseline, diagnostic, job, seed, *, track="insertion"):
    protocol = {"insertion":probe, "aligned":benchmark_assembly}[track]
    a, x = _flight(baseline, job, seed, benchmark.VERSIONS["geometry"])
    b, y = _flight(diagnostic, job, seed, protocol.VERSIONS["geometry"])
    case = _read(a/"case.json")
    _require(case == _read(b/"case.json") and _read(a/"scene.json") == _read(b/"scene.json")
             and x["edition_evidence"]["layer_sha256"] == y["edition_evidence"]["layer_sha256"]
             and all(x.get(k) == y.get(k) for k in (
                 "platform", "controller", "engine", "route_version", "safety_rule", "proposal_method",
                 "pickup_motion", "transfer_jaw_margin_m")), "Incompatible paired trials")
    before, after = [_read(p/"observations.json") for p in (a,b)]
    meta = [r.get("decision", {}).get("diagnostics", {}).pop("insertion", None) for r in after]
    _require(before == after, "The intervention changed a pickup decision")
    row = dict(job=job, seed=seed, baseline=x["outcome"], diagnostic=y["outcome"],
               before_ok=x["success"], after_ok=y["success"], baseline_grip=x["stages"]["new_grasp"],
               diagnostic_grip=y["stages"]["new_grasp"], attempts=len(before))
    for i in range(1,len(before)+1):
        with (np.load(a/f"wrist_{i}.npz", allow_pickle=False) as f,
              np.load(b/f"wrist_{i}.npz", allow_pickle=False) as g):
            for key in cloud_grasp.INPUTS:
                np.testing.assert_array_equal(f[key], g[key])
    with (np.load(a/"states.npz", allow_pickle=False) as left,
          np.load(b/"states.npz", allow_pickle=False) as right):
        for key in ("reference", "heading"):
            np.testing.assert_array_equal(left[key][left["phase"] == "pick"],
                                          right[key][right["phase"] == "pick"])
        for prefix, data in (("before_", left), ("after_", right)):
            row.update({prefix+k:v for k,v in _physical(data).items()})
        if not meta or meta[-1] is None or not before[-1]["target"].endswith("/new_lamp"):
            return dict(row, intervention="unavailable")
        with np.load(a/f"wrist_{len(before)}.npz", allow_pickle=False) as f:
            frame = cloud_grasp.Observation.capture({k:f[k] for k in cloud_grasp.INPUTS})
        scene = cloud_grasp.measure(model, frame)
        grip = before[-1]["decision"]
        axis = np.asarray(case["axis"])
        offset = estimate(scene, grip, axis)
        logged = meta[-1]["tool_offset_m"]
        _require(meta[-1]["method"] == insertion.METHOD and
                 (logged is None) == (offset is None), "Different alignment algorithm")
        if offset is None:
            return dict(row, intervention="rejected")
        np.testing.assert_allclose(offset, np.asarray(logged)*1000, rtol=0., atol=.001)
        np.testing.assert_allclose(offset @ axis, 0., rtol=0., atol=.001)
        if "after_end_depth_mm" not in row or "before_end_depth_mm" not in row:
            return dict(row, intervention="not_reached")
        def end_reference(data):
            return data["reference"][np.flatnonzero(data["segment"]=="insert")[-1],:3]
        np.testing.assert_allclose(1000*(end_reference(right)-end_reference(left)), offset, rtol=0., atol=.001)
        for name, change in (("minus", -4.), ("plus", 4.)):
            value = estimate(scene, grip, axis, change)
            row["offline_z_after_"+name+"_4_mm"] = None if value is None else float(value[2])
        return dict(row, intervention="measured", **{"shift_"+k+"_mm":float(v)
                    for k,v in zip("xyz",offset)})


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--track", choices=("insertion","aligned"), default="insertion")
    cli.add_argument("--diagnostic", type=Path, required=True)
    cli.add_argument("--seed", type=int, nargs="+", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(argv)
    _require(len(args.seed) == len(set(args.seed)), "Repeated seeds")
    model = X650Model("tilt")
    rows = [audit(model, args.baseline, args.diagnostic, j, s, track=args.track) for j in probe.JOBS for s in args.seed]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=keys, delimiter="\t", lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    print(json.dumps(dict(pairs=len(rows), verified_offsets=sum(r["intervention"]=="measured" for r in rows),
                          baseline=sum(r["before_ok"] for r in rows),
                          diagnostic=sum(r["after_ok"] for r in rows))))


if __name__ == "__main__":
    main()
