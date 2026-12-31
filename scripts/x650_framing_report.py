"""Compare paired overhead starts without replacing primary results."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ambench_harness.x650 import benchmark_framing as framing, benchmark_robust as primary
from ambench_harness.x650.model import X650Model
from scripts import x650_parallel


def read(root, job, seed, edition):
    name = f"{job}-{seed}"
    cell = ("geometry", job, seed)
    folder = x650_parallel.folder(root.resolve(), cell)
    label = "framing" if edition is framing else "robust"
    record = x650_parallel.result(root.resolve(), cell, label)
    with edition.audit_context("geometry") as api:
        plan = api._manifest(folder)
        if plan["jobs"] != [job] or plan["seeds"] != [seed] or plan["video"] != "all":
            raise ValueError(f"Unexpected paired trial {folder}")
        row = api._inspect(folder, plan, job, seed)
        if not row["verified"] or any(row[k] != record[k] for k in ("outcome", "success")):
            raise ValueError(f"Unverified {folder}: {row.get('error', 'inconsistent outcome')}")
    trial = folder/name
    case = json.loads((trial/"case.json").read_text())
    raw = json.loads((trial/"result.json").read_text())
    with np.load(trial/"wrist.npz", allow_pickle=False) as frame:
        mask = frame["mask"].astype(bool)
    v, u = np.where(mask)
    border = min(v.min(), u.min(), mask.shape[0]-1-v.max(), mask.shape[1]-1-u.max()) if len(v) else None
    return case, (border, row["outcome"] != "no_grasp", row["score"]["stages"]["grasp"],
                  row["success"], row["outcome"], raw.get("detail", ""))


def paired(main_root, diag_root):
    shift = framing.camera_shift(X650Model("tilt"))
    for job in framing.JOBS:
        for seed in framing.SEEDS:
            a, initial = read(main_root, job, seed, primary)
            b, changed = read(diag_root, job, seed, framing)
            delta = np.asarray(b.pop("base_init_m")) - a.pop("base_init_m")
            if a != b or not np.allclose(delta, shift, rtol=0., atol=1.e-8):
                raise ValueError(f"Unmatched start {job}-{seed}")
            yield [job, seed, *initial, *changed]


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--primary", type=Path, required=True)
    cli.add_argument("--diagnostic", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(argv)
    rows = list(paired(args.primary, args.diagnostic))
    fields = ("距边界像素", "通过抓姿检查", "实际抓稳", "完整成功", "结果", "说明")
    with args.output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["任务", "种子", *(p+s for p in ("原站位", "调整站位") for s in fields)])
        writer.writerows(rows)
    for job in framing.JOBS:
        group = [r for r in rows if r[0] == job]
        for name, start in (("original", 2), ("framed", 2+len(fields))):
            counts = [sum(bool(r[start+i]) for r in group) for i in range(1, 4)]
            print(job, name, "planned", len(group), "accepted/grasped/completed", *counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
