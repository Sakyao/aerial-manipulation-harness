"""Offline lamp diagnostics from measured states. No score changes or policy inputs."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import high_lamp, lamp_score, side_score
from ambench_harness.x650.flight import HZ
from ambench_harness.x650.model import X650Model


def rows(folder):
    def read(name):
        return json.loads((folder/name).read_text())

    case, result = read("case.json"), read("result.json")
    audit = read("../audit.json")
    job = case["job"]
    entry, = audit["jobs"][job]
    if (not audit["verified"] or not entry["verified"] or entry["seed"] != case["seed"]
            or (result["job"], result["seed"]) != (job, case["seed"])
            or entry["outcome"] != result["outcome"] or result["engine"] != "isaac_lab_physx"
            or result["task_version"] != case["version"] or result["retries"] != 0):
        raise ValueError(f"Inconsistent episode {folder}")
    high = case["version"] == high_lamp.VERSION
    if not high and case["version"] != "lamp-v4":
        raise ValueError("Expected high service or the earlier workbench")
    with np.load(folder/"states.npz", allow_pickle=False) as archive:
        data = dict(archive)
    side_score._validate(case, case, data)
    model = X650Model("tilt")
    tool = Rotation.from_matrix(model.fk(arm=np.deg2rad(case["arm_init_deg"]))["gripper_tcp_link"][:3, :3])
    reference = Rotation.from_euler("z", data["heading"][:, None]) * tool
    angle = (reference.inv() * Rotation.from_quat(data["tcp"][:, 3:])).magnitude()
    for obs in read("observations.json"):
        target = side_score.path_key(obs["target"])
        old = target == "old_lamp"
        tick = obs["tick"]
        cycle = data["cycle"][tick]
        same = data["cycle"] == cycle
        close = np.flatnonzero(same & (data["segment"] == "close"))
        if not len(close):
            if obs.get("refusal"):
                continue
            raise ValueError("Expected a closure or a refusal")
        end = close[-1]
        start_open = np.flatnonzero(same & (data["phase"] == "open"))[0]
        pick = np.flatnonzero(same & (data["phase"] == "pick"))[-1]
        if not tick < end < pick < start_open:
            raise ValueError("Invalid sequence")
        lamp, tcp = data[target], data["tcp"]
        local = Rotation.from_quat(tcp[:, 3:]).inv().apply(lamp[:, :3]-tcp[:, :3])
        drift = np.linalg.norm(local[end:start_open]-local[end], axis=1)
        opened = np.flatnonzero(same & (data["phase"] == "open"))[-1]
        aperture = model.opening(0.) + data["fingers"][end:pick+1].sum(axis=1)
        extraction = (lamp[:, :3]-lamp[tick, :3]) @ ([-1., 0., 0.] if old else [0., 0., 1.])
        goal = np.asarray(case["recycle" if old or job == "I1" else "seat"])
        # A diagnostic for the physical stage after approach, independent of official validity.
        direction = 2 if high else 0
        window = slice(end, pick+1)
        during = lamp_score._first(extraction[window] >= .100, count=HZ//2+1)
        yield dict(protocol=audit["protocol"]["version"], job=job, seed=case["seed"],
                   target=target, outcome=result["outcome"],
                   grasp=result["stages"][target.removesuffix("_lamp")+"_grasp"],
                   tcp_axis="z" if high else "x", gate_mm=11 if high else 14,
                   offset_close_mm=round(1000*abs(local[end, direction]), 3),
                   min_offset_to_pick_end_mm=round(1000*abs(local[window, direction]).min(), 3),
                   extraction_mm=round(1000*extraction[pick], 3),
                   extracted_100mm_for_half_second=during is not None,
                   peak_drift_before_open_mm=round(1000*drift.max(), 3),
                   peak_aperture_error_mm=round(1000*abs(aperture-case["width_m"]).max(), 3),
                   peak_tool_tracking_error_deg=round(float(np.rad2deg(angle[same].max())), 3),
                   x_error_at_open_mm=round(1000*(lamp[start_open, 0]-goal[0]), 3),
                   height_at_open_mm=round(1000*lamp[start_open, 2], 3),
                   height_after_open_mm=round(1000*lamp[opened, 2], 3),
                   final_height_mm=round(1000*lamp[-1, 2], 3))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+", help="Episode folders with adjacent parent audit.json")
    args = parser.parse_args(argv)
    writer = None
    for folder in args.folders:
        for row in rows(folder):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), delimiter="\t")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
