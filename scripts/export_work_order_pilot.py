"""Offline audit of full, single-attempt FA-Hexa V5 work orders.

python scripts/export_work_order_pilot.py RUN... --seeds 201 202 \
    --methods geometry ggcnn --output-dir NEW_DIR

The plan is explicit. Missing artifacts and infrastructure errors are not task
failures. Invalid cohorts, duplicate keys and contradictory evidence are errors.
Requires src on PYTHONPATH, NumPy and SciPy. No simulator or model import.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ambench_harness import unified
from ambench_harness.unified import HZ, missions
from ambench_harness.unified.stages import STAGES, digest

JOBS = tuple(x+str(i) for x in "KAI" for i in range(1, 4))
SCORES = ("access", "grasp", "transport", "release", "place", "retreat")
INCOMPLETE = {"stage_start_mismatch", "reset_mismatch", "scene_not_settled", "startup_settling_failed",
              "simulation_stopped", "pre_handoff_timeout", "scene_start_mismatch",
              "invalid_reference_already_detached", "runtime_failed", "worker_timeout", "session_error",
              "renderer_error"}
SHAPES = dict(time_s=(), base_m=(3,), tool_pose=(7,), jaw_m=(), object_m=(3,),
              command=(8,), arm_rad=(4,), base_quat=(4,), object_quat=(4,))
CONFIG = dict(benchmark="unified", platform="fa_hexa", controller="mpc", physics_hz=HZ, grasp_mpc_hz=HZ,
              camera="wrist", depth="sensor", target="simulator_instance_mask", references_only=False,
              motion_profile="control_tick_quintic", env_profile="FAHexa-Abs-MPC", grasp_budget_s=18.,
              mpc_initial_guess="level_hover_at_reset", success_protocol=missions.PROTOCOL,
              run_type="single_attempt", extraction_m=.10, hold_s=.50,
              stage_eval=dict(stages=list(STAGES), motion={}, grasp_retries=0, source=None))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False)


def targets(case):
    return case.get("assembly_steps", case.get("targets", [case["target"]]))


def manifest_cases(m, plan, methods, profiles):
    for k, v in CONFIG.items():
        require(m.get(k) == v, f"Unexpected {k} for a full single-attempt work order")
    require(m["task_catalogue"] == unified.fingerprint(), "Task catalogue differs from local V5")
    require(not ({"expert", "retry_policy"} & m.keys()) and m.get("baseline") is not False,
            "Expert or retry run")
    declared = m["methods"]
    require(declared and len(declared) == len(set(declared)) and set(declared) <= set(methods),
            "Duplicate or unexpected methods")
    for method in declared:
        profile = dict(execution=m["execution_by_method"][method],
                       contact_stop_n=m["contact_stop_n"].get(method),
                       protocol=m.get("grasp_pose_protocols", {}).get(method))
        if method == "geometry":
            profile.update(profile=m["geometry_profile"], ranking=m.get("geometry_insertion_ranking"))
        if method == "ggcnn":
            profile["crop"] = m.get("planar_grasp_crops", {}).get(method)
        require(profiles.setdefault(method, profile) == profile, f"Mixed {method} settings")
    require(m["cases"] and sorted(c["job"] for c in m["cases"]) == sorted(m["jobs"])
            and len({c["seed"] for c in m["cases"]}) == 1, "Expected one seed and distinct jobs per run")
    for c in m["cases"]:
        key = c["job"], c["seed"]
        require(key in plan and canonical(c) == canonical(plan[key]), f"Wrong case or seed {key}")
        scene = m["room"]["scenes"][c["scene"]]
        require(scene["seed"] == c["seed"] and scene["destination"] == c["destination"]
                and scene["receiver"] == c["receiver"] and set(targets(c)) <= scene["anchors"].keys()
                and m["budget_by_case_s"][c["id"]] == missions.duration(c, m["grasp_budget_s"]),
                f"Wrong physical scene or budget {key}")
        yield c, scene


def mask(folder, case, target, *, reset=False):
    ref = read(folder/"grasp.json")
    diag = ref["diagnostics"]
    path = folder/"observation.npz"
    require(ref["case_id"] == case["id"] and ref["target"] == target and ref["method"] == "capture"
            and diag["observation_sha256"] == digest(path), f"{folder}: observation identity or checksum")
    with np.load(path, allow_pickle=False) as a:
        valid, depth = a["mask"], a["depth_m"]
        n = int(valid.sum())
        ids = diag["target_instance_ids"]
        paths = list(ids.values())
        door = reset and case["job"] == "K3"
        require(valid.dtype == bool and valid.ndim == 2 and valid.shape == depth.shape
                and np.isfinite(depth[valid]).all() and (depth[valid] > 0).all()
                and n == diag["target_pixels"] and (not n or paths)
                and all(p == target or p.startswith(target+"/") for p in paths)
                and (n >= 30 or door) == (ref["outcome"] == "reference_ready"),
                f"{folder}: invalid simulator instance mask")
        camera = np.r_[a["position_m"], a["optical_quat_wxyz"]]
        require(np.allclose(camera, ref["initial_state"]["poses"]["camera"], rtol=0, atol=1e-6),
                f"{folder}: reference camera mismatch")
    return ref


def pose_match(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.shape == b.shape == (7,) and np.linalg.norm(a[:3]-b[:3]) <= .010
            and abs(np.linalg.norm(a[3:])-1.) < 1.e-4 and abs(np.linalg.norm(b[3:])-1.) < 1.e-4
            and (Rotation.from_quat(a[3:]).inv()*Rotation.from_quat(b[3:])).magnitude() <= .04)


def check_state(state, a, k, target, scene):
    # CSV/NPZ stores the scored landmark. Reference poses store the rigid-body origin.
    poses = state["poses"]
    obs = np.asarray(poses[target])
    center = obs[:3]+Rotation.from_quat(np.roll(obs[3:], -1)).apply(scene["anchors"][target])
    require(pose_match(poses["tool"], a["tool_pose"][k])
            and pose_match(poses["base"], np.r_[a["base_m"][k], a["base_quat"][k]])
            and pose_match(np.r_[center, obs[3:]], np.r_[a["object_m"][k], a["object_quat"][k]])
            and np.max(np.abs(a["arm_rad"][k]-state["joints"])) <= .04
            and abs(a["jaw_m"][k]-state["gripper_m"]) <= .003, f"Initial state mismatch at tick {k}")


def trace(base, r):
    path = base/"trajectory.npz"
    require(r["trajectory"] == path.name and digest(path) == r["trajectory_sha256"],
            f"{base}: trajectory checksum")
    with np.load(path, allow_pickle=False) as f:
        a = {k: f[k] for k in SHAPES}
    n = len(a["time_s"])
    require(n and all(a[k].shape == (n, *shape) and np.isfinite(a[k]).all() for k, shape in SHAPES.items())
            and np.allclose(a["time_s"], np.arange(n)/HZ, atol=1e-8, rtol=0)
            and abs(r["scored_s"]-(n-1)/HZ) < 1e-8 and r["warmup_s"] == 0
            and all(np.allclose(np.linalg.norm(q, axis=1), 1., atol=1e-4)
                    for q in (a["command"][:, 3:7], a["tool_pose"][:, 3:], a["object_quat"], a["base_quat"])),
            f"{base}: malformed 120 Hz trajectory")
    ticks = {}
    for e in r["phase_events"]:
        k = round(e["time_s"]*HZ)
        require(e["phase"] not in ticks and max(ticks.values(), default=-1) < k < n
                and abs(k/HZ-e["time_s"]) < 1.e-8, f"{base}: phase events")
        ticks[e["phase"]] = k
    require(ticks and min(ticks.values()) == 0, f"{base}: missing initial phase")
    return a, ticks


def operational_error(row):
    if (row.get("infrastructure_error") or row.get("returncode", 0) != 0
            or row["outcome"] in INCOMPLETE or row["outcome"].startswith("worker_exit_")):
        return row["outcome"]
    return None


def cycle(base, r, case, scene, ref, method, i, start):
    target = targets(case)[i]
    directory = f"cycle_{i+1}" if i else "."
    require(r["method"] == method and r["case_id"] == case["id"] and r["target"] == target
            and r["protocol"] == missions.PROTOCOL and r["evaluated_stages"] == list(STAGES)
            and not r.get("attempts") and not r.get("motion_policy")
            and r.get("directory", ".") == directory and type(r["success"]) is bool,
            f"{base}: invalid target {i+1}")
    folder = base/directory
    a, ticks = trace(folder, r)
    if not i:
        check_state(ref["initial_state"], a, 0, target, scene)
    end = start+len(a["time_s"])-1
    if len(targets(case)) > 1:
        require(abs(r["start_s"]-start/HZ) < 1.e-8 and abs(r["end_s"]-end/HZ) < 1.e-8,
                f"{folder}: discontinuous cycles")
    # Access/return can fail before the backend is invoked. no_grasp has
    # already consumed its first attempt even when the trajectory has one row.
    entered = r["initial_state"] is not None
    s = {k: r["stages"].get(k) for k in SCORES}
    require(all(x is None or type(x) is bool for x in s.values()), f"{folder}: invalid stages")
    if case["job"] == "K3":
        require(type(s["access"]) is bool and (not entered or s["access"]), f"{folder}: door access")
    live = i > 0 or case["job"] in ("K3", "I2")
    capture = mask(folder/"live", case, target) if live and "pick" in ticks else ref
    if entered:
        state, recorded = r["initial_state"], capture["initial_state"]
        require("pick" in ticks and capture["outcome"] == "reference_ready" and type(s["grasp"]) is bool
                and r["diagnostics"]["observation_sha256"] == capture["diagnostics"]["observation_sha256"]
                and state["poses"].keys() == recorded["poses"].keys()
                and all(pose_match(p, recorded["poses"][key]) for key, p in state["poses"].items())
                and np.max(np.abs(np.subtract(state["joints"], recorded["joints"]))) <= .04
                and abs(state["gripper_m"]-recorded["gripper_m"]) <= .003,
                f"{folder}: grasp observation or start mismatch")
        check_state(state, a, ticks["pick"], target, scene)
        if s["grasp"]:
            require(r["close_commanded"] and r["max_extraction_m"] >= .1
                    and r["continuous_hold_s"] >= .5-1.e-9, f"{folder}: unsupported grasp")
        if r["outcome"] == "no_grasp":
            require(not s["grasp"] and not r["close_commanded"], f"{folder}: inconsistent no_grasp")
    else:
        require(live and not r["close_commanded"] and not s["grasp"] and r["outcome"] != "no_grasp",
                f"{folder}: ambiguous unentered grasp")
        s["grasp"] = None
    for name, prior, phase in (("transport", "grasp", "carry"), ("release", "transport", "open"),
                               ("place", "transport", "lower"), ("retreat", "place", "retreat")):
        require((s[name] is not None) == (s[prior] is True and phase in ticks
                and (name != "retreat" or r["eligible_starts"].get("retreat") is True)),
                f"{folder}: inconsistent {name} denominator")
    require(r["success"] is (s["retreat"] is True) and (not s["place"] or s["release"] is True),
            f"{folder}: inconsistent target success")
    return dict(status="attempted" if entered else "not_entered", outcome=r["outcome"],
                close_commanded=r["close_commanded"], delivered=r["success"],
                observation_sha256=capture["diagnostics"]["observation_sha256"] if entered else None,
                trajectory_sha256=r["trajectory_sha256"], **s), end+1


def episode(root, case, scene, method):
    base = root/case["id"]/method
    for folder in (base.parent/"reference", base):
        row = read(folder/"grasp.json")
        if reason := operational_error(row):
            return reason, None, []
    ref = read(base.parent/"reference"/"grasp.json")
    if ref["outcome"] != "reference_ready":
        return "reference_"+ref["outcome"], None, []
    mask(base.parent/"reference", case, case["target"], reset=True)
    raw = read(base/"result.json")
    require(all(raw[k] == CONFIG[k] for k in ("platform", "success_protocol", "physics_hz", "grasp_mpc_hz"))
            and all(k in row and row[k] == v for k, v in raw["grasp_trial"].items())
            and row["returncode"] == 0 and type(row["success"]) is bool
            and not row.get("attempts") and "grasp_scores" not in row
            and raw["simulation_seconds"] == row["sim_seconds"], f"{base}: conflicting simulator result")
    required = targets(case)
    rounds = row.get("cycles", [row])
    require(0 < len(rounds) <= len(required) and ("cycles" in row) == (len(required)>1)
            and all(row[k] == rounds[0][k] for k in ("target", "trajectory_sha256", "stages", "method",
                                                      "protocol", "case_id", "evaluated_stages")),
            f"{base}: invalid multi-target summary")
    rows, tick = [], 0
    for i, r in enumerate(rounds):
        if reason := operational_error(r):
            return reason, None, []
        entry, tick = cycle(base, r, case, scene, ref, method, i, tick)
        rows.append(entry)
    complete = len(rounds) == len(required) and all(c["success"] for c in rounds)
    if case["job"] == "A3":
        delivered = row["delivered_targets"]
        require(len(delivered) == len(set(delivered)) == row["harvested_count"]
                and set(delivered) <= {r["target"] for r in rounds if r["success"]}
                and row["required_count"] == 3, f"{base}: fruit count")
        complete = complete and len(delivered) == 3 and not row["protected_fruit_moved"]
    if case["job"] == "I3":
        require((len(rounds) == 1 or rounds[0]["success"]) and row["installed"] is complete,
                f"{base}: inconsistent assembly")
    require(row["success"] is complete and abs(row["sim_seconds"]-(tick-1)/HZ) < 1.e-8,
            f"{base}: incomplete delivery or clock mismatch")
    return None, row, rows


def rate(values):
    scores = [x for x in values if x is not None]
    n = len(scores)
    k = sum(scores)
    return dict(successes=k, n=n, rate=k/n if n else None)


def totals(episodes, items):
    scored = [e for e in episodes if e["status"] == "scored"]
    attempts = [r for r in items if r["status"] == "attempted"]
    return dict(planned=len(episodes), missing=len(episodes)-len(scored), planned_targets=len(items),
                missing_targets=sum(t["status"] == "missing" for t in items),
                not_entered=sum(t["status"] == "not_entered" for t in items),
                no_grasp=sum(t["outcome"] == "no_grasp" for t in attempts),
                tsr=rate(e["success"] for e in scored), gsr=rate(t["grasp"] for t in attempts),
                stages={k: rate(t[k] for t in items) for k in SCORES},
                outcomes=dict(Counter(e["outcome"] for e in scored)))


def analyze(roots, seeds, methods):
    require(seeds and len(set(seeds)) == len(seeds) and all(type(i) is int and i >= 0 for i in seeds),
            "Expected distinct nonnegative seeds")
    require(methods and len(set(methods)) == len(methods) and set(methods) <= {"geometry", "ggcnn"},
            "Expected distinct pilot methods geometry and/or ggcnn")
    spec = dict(mission="work_order", jobs=list(JOBS), seeds=seeds, l1_modes=["native"])
    plan = {(c["job"], c["seed"]): c for c in unified.build_cases(spec)}
    found, profiles, sources, absent, inputs = {}, {}, {}, [], []
    for root in map(Path, roots):
        file = root/"manifest.json"
        if not file.is_file():
            absent.append(str(root))
            continue
        manifest = read(file)
        inputs.append(dict(directory=str(root), manifest_sha256=digest(file)))
        for case, scene in manifest_cases(manifest, plan, methods, profiles):
            key = case["job"], case["seed"]
            for method in manifest["methods"]:
                idx = (*key, method)
                require(idx not in found, f"Duplicate work order {idx}")
                try:
                    reason, row, rows = episode(root, case, scene, method)
                except FileNotFoundError as error:
                    reason, row, rows = "missing_file:"+str(Path(error.filename).relative_to(root)), None, []
                if row is not None:
                    signature = canonical([scene, digest(root/case["id"]/"reference"/"observation.npz")])
                    require(sources.setdefault(key, signature) == signature, f"Different references for {key}")
                found[idx] = reason, row, rows, str(root)
    episodes, items, missing = [], [], []
    for seed in seeds:
        for job in JOBS:
            case = plan[job, seed]
            for method in methods:
                reason, row, rows, root = found.get((job, seed, method), ("not_scheduled_or_missing", None, [], None))
                identity = dict(job=job, seed=seed, method=method, case_id=case["id"])
                scored = row is not None
                if not scored:
                    missing.append(dict(identity, reason=reason, directory=root))
                episodes.append(dict(identity, status="scored" if scored else "missing",
                                     reason=reason, outcome=row["outcome"] if scored else None,
                                     success=row["success"] if scored else None,
                                     sim_s=row["sim_seconds"] if scored else None,
                                     target_count=len(targets(case)),
                                     first_attempts=sum(e["status"] == "attempted" for e in rows) if scored else None,
                                     grasp_successes=sum(e["grasp"] is True for e in rows) if scored else None,
                                     directory=root))
                for i, target in enumerate(targets(case)):
                    entry = dict.fromkeys(("outcome", "close_commanded", "delivered", "observation_sha256",
                                           "trajectory_sha256", *SCORES))
                    entry["status"] = "not_entered" if scored else "missing"
                    if i < len(rows):
                        entry.update(rows[i])
                    items.append(dict(identity, index=i+1, target=target, **entry))
    shared = set.intersection(*({e["case_id"] for e in episodes if e["method"] == method
                                 and e["status"] == "scored"} for method in methods))
    matched = set.intersection(*({(r["case_id"], r["index"]) for r in items if
                                  r["method"] == method and r["status"] == "attempted"} for method in methods))
    summary = {}
    for method in methods:
        es = [x for x in episodes if x["method"] == method]
        ts = [x for x in items if x["method"] == method]
        summary[method] = dict(all=totals(es, ts), by_job={
            j: totals([x for x in es if x["job"] == j], [x for x in ts if x["job"] == j]) for j in JOBS},
            matched_tsr=rate(e["success"] for e in es if e["case_id"] in shared),
            matched_gsr=rate(x["grasp"] for x in ts if (x["case_id"], x["index"]) in matched))
    audit = dict(protocol=missions.PROTOCOL, task_catalogue=unified.fingerprint(), seeds=seeds, methods=methods,
                 profiles=profiles, inputs=inputs, missing_manifests=absent, planned=len(episodes),
                 scored=len(episodes)-len(missing), complete=not missing, missing=missing, summary=summary,
                 paired_cases=sorted(shared), paired_targets=sorted(matched))
    return episodes, items, audit


def markdown(audit):
    def ratio(r):
        return f'{r["successes"]} / {r["n"]}' if r["n"] else "—"

    lines = ["# FA-Hexa V5 全程评测", "",
             f'计划 {audit["planned"]} 回合，已核验 {audit["scored"]}，缺测 {len(audit["missing"])}。',
             "腕部相机使用传感器深度和仿真实例掩码。固定后续运动策略，每目标只计首试。",
             "GSR 按实际进入抓取的目标计，无候选记失败。TSR 按完整作业计，包含撤离。"
             "未进入的目标单列，缺测不计入任一成功率。分阶段列按有效目标计。",
             "", "| 方法 | 作业 | 缺测回合 | 未进入目标 | 无候选 | 开门 | GSR | 运输 | 释放 | 放稳 | 撤离 | TSR |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method, summary in audit["summary"].items():
        for job, block in {**summary["by_job"], "合计": summary["all"]}.items():
            vals = [method, job, block["missing"], block["not_entered"], block["no_grasp"],
                    *(ratio(block["stages"][k]) for k in SCORES), ratio(block["tsr"])]
            lines.append("| "+" | ".join(map(str, vals))+" |")
    lines += ["", "合计按目标或回合汇总。横向比较时仅保留各方法均有结果的作业和均进入的目标。"
              "后续目标可能受前序动作影响，不能视作独立抓取实验。", "",
              "| 方法 | 同目标序号 GSR | 同作业 TSR |", "|---|---:|---:|"]
    for method, block in audit["summary"].items():
        lines.append(f'| {method} | {ratio(block["matched_gsr"])} | {ratio(block["matched_tsr"])} |')
    return "\n".join(lines)+"\n"


def export(roots, seeds, methods, output_dir):
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(out)
    episodes, items, audit = analyze(roots, seeds, methods)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("episodes.tsv", episodes), ("targets.tsv", items)):
        with (out/name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: int(v) if type(v) is bool else v for k, v in row.items()})
    (out/"summary.md").write_text(markdown(audit), encoding="utf-8")
    (out/"audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--seeds", required=True, type=int, nargs="+")
    parser.add_argument("--methods", required=True, nargs="+")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    audit = export(**vars(args))
    print(f'{args.output_dir}: {audit["scored"]}/{audit["planned"]} scored; {len(audit["missing"])} missing')


if __name__ == "__main__":
    main()
