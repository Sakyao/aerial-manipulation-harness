"""Evaluate consecutive perception stages on immutable wrist captures."""

from dataclasses import replace
import json
from time import monotonic

import numpy as np
from PIL import Image

from . import unified
from .tools import make_episode_registry
from .tools.contracts import Detection
from .unified.stages import digest

STAGES = ("detection", "segmentation", "localization")


def bounds(mask):
    v, u = np.nonzero(mask)
    return [int(u.min()), int(v.min()), int(u.max()) + 1, int(v.max()) + 1]


def box_iou(a, b):
    def area(box):
        return max(0., box[2]-box[0]) * max(0., box[3]-box[1])
    common = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return float(common / (area(a) + area(b) - common))


def score(view, truth, target, stages, methods, registry, directory):
    from ambench_learn.policies.vlm_tools.vision import measure, _back_project
    box = bounds(truth)
    row = dict(prompt=target, outcome="completed", oracle_box=box)
    if "detection" in stages:
        candidates = list(registry.detect(methods["detection"], view, "wrist", target))
        if not candidates:
            return dict(row, outcome="no_detection", box_iou=0.)
        first = candidates[0]
        box = list(map(float, first.box if isinstance(first, Detection) else first))
        row.update(predicted_box=box, box_iou=box_iou(box, row["oracle_box"]))
    mask = truth
    if "segmentation" in stages:
        mask = np.asarray(registry.segment(methods["segmentation"], view, box), dtype=bool)
        if mask.shape != truth.shape:
            raise ValueError("Unexpected segmentation dimensions")
        Image.fromarray(mask.astype(np.uint8) * 255).save(directory / "prediction.png")
        row["mask_iou"] = float((truth & mask).sum() / (truth | mask).sum())
        if not mask.any():
            return dict(row, outcome="empty_mask")
    if "localization" in stages:
        masked = replace(view, depth=np.where(mask, view.depth, 0))
        landmark = measure(masked, box, "wrist")
        if landmark is None:
            return dict(row, outcome="no_location")
        v, u = np.nonzero(truth)
        surface = np.median(_back_project(view, u, v, view.depth[v, u]), axis=0)
        row.update(surface_median_m=surface.tolist(), predicted_m=landmark.point.tolist(),
                   surface_error_m=float(np.linalg.norm(surface - landmark.point)))
    return row


def run(args, parser, root):
    from .adapters.airvla_policy import _view
    from .cli import _load_config
    s = STAGES.index(args.stages[0])
    if (not args.unified or tuple(args.stages) != STAGES[s:s+len(args.stages)]
            or args.methods or args.video or args.references_only
            or args.starts_from or not args.references_from or args.cases
            or (args.case_limit is not None and args.case_limit < 1)):
        parser.error("Choose consecutive perception stages with --unified --references-from RUN. "
                     "Cases come from RUN. Select backends with --config.")
    source = args.references_from.resolve()
    prior = json.loads((source / "manifest.json").read_text())
    from .unified.missions import PROTOCOL
    if prior.get("success_protocol") != PROTOCOL or any("job" not in c for c in prior["cases"]):
        parser.error("Use current work-order wrist references")
    if prior["benchmark"] != unified.NAME or prior["camera"] != "wrist":
        parser.error("Expected unified wrist references")
    config = _load_config((args.config or root / "configs/ambench-table2.json").resolve(),
                          None, None, controller="mpc")
    config["methods"] = {k: config["methods"][k] for k in args.stages if k != "localization"}
    cases = prior["cases"][:args.case_limit]
    for case in cases:
        name = case["id"]
        if not name or "/" in name or name in (".", ".."):
            raise ValueError("Invalid case id")
        if not (source / name / "reference/grasp.json").is_file():
            parser.error(f"Reference collection is incomplete at {name}")
    manifest = dict(protocol="frozen_wrist_perception_v1", source=str(source),
                    stages=args.stages, cases=cases, methods=config["methods"],
                    source_catalogue=prior["task_catalogue"], upstream=("rgb", "oracle_box", "oracle_mask")[s],
                    models={k: config["backends"].get(k, {}).get("model") for k in config["methods"].values()})
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return 0
    if not args.output_dir:
        parser.error("Expected --output-dir")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)

    def save(name, data):
        (out / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

    save("manifest.json", manifest)
    registry = make_episode_registry(config, out, cases[0]["seed"])
    rows = []
    for case in cases:
        name = case["id"]
        folder = source / name / "reference"
        ref = json.loads((folder / "grasp.json").read_text())
        if ref["case_id"] != name or ref["outcome"] != "reference_ready":
            rows.append(dict(case_id=name, outcome="invalid_reference"))
            continue
        if ref["diagnostics"].get("closed_door_reference"):
            rows.append(dict(case_id=name, outcome="closed_door"))
            continue
        path = folder / "observation.npz"
        if digest(path) != ref["diagnostics"]["observation_sha256"]:
            raise ValueError(f"Reference checksum mismatch for {name}")
        directory = out / name
        directory.mkdir()
        with np.load(path, allow_pickle=False) as frame:
            view = _view(frame, depth=frame["depth_m"])
            started = monotonic()
            target = case["task"].replace("_", " ")
            if case.get("mission") == "work_order" and case["task"] == "cabinet_can":
                target = "red can"
            if case["task"] == "stock":
                target = "metal block"
            row = score(view, frame["mask"], target, args.stages,
                        config["methods"], registry, directory)
        rows.append(dict(row, case_id=name, observation_sha256=ref["diagnostics"]["observation_sha256"],
                         elapsed_s=monotonic()-started))
    valid = sum(r["outcome"] not in ("invalid_reference", "closed_door") for r in rows)
    completed = sum(r["outcome"] == "completed" for r in rows)
    save("results.json", dict(trials=rows, valid=valid, completed=completed))
    lines = ["# " + " → ".join(args.stages), "", "三维误差相对于目标可见表面的中位点。缺失输出单列。",
             "", "| 案例 | 输出 | 框 IoU | 掩码 IoU | 三维误差 m |", "|---|---|---:|---:|---:|"]
    lines.insert(1, f"\n完整输出 {completed}/{valid}，初态无效 {len(rows) - valid}。有输出不代表预测正确。")
    for r in rows:
        values = [f"{r[k]:.4f}" if k in r else "—" for k in ("box_iou", "mask_iou", "surface_error_m")]
        lines.append(f"| {r['case_id']} | {r['outcome']} | " + " | ".join(values) + " |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return 0
