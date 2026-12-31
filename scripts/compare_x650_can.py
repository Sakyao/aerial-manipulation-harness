"""Offline, paired audit of K2/K3 before and after changing only the can inertia."""
import argparse
from collections import Counter
from contextlib import nullcontext
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import median
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import binomtest

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import export_x650_benchmark as export, x650_side_diagnostics as diagnostics
from ambench_harness.unified.stages import digest
from ambench_harness.unified.transfer import TransferTrial
from ambench_harness.x650 import can_study as can, mask_study, props_check, side_score, side_stages
from ambench_harness.x650.flight import HZ
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.search import calibrated_hand

load, require = export._load, export._require
SEEDS = tuple(range(301, 311))
METHODS = {"geometry": "Geometry Search", "mask": "掩码中点"}
METRICS = ("grasp", "transport", "release", "place", "retreat", "success")
VERSION = "x650-can-inertia-pairs-v1"


def _hash(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _probe(path):
    """This is a separate pre-settle probe. Never populate old episodes with these readings."""
    raw = load(path)
    jobs = raw["jobs"]
    require(raw["protocol"] == props_check.VERSION and raw["seed"] == 301 and raw["complete"] is True
            and raw["stage"] == "initialized_before_settle" and raw["control_ticks"] == 0
            and raw["asset_changes"] is False and raw["engine"] == "isaac_lab_physx"
            and not raw["errors"] and Counter(raw["planned"]) == Counter(jobs.keys())
            and set(can.JOBS) <= jobs.keys(), "Expected a complete unmodified K2/K3 seed-301 import probe")
    urdf = digest(X650Model("tilt").path)
    observations = {}
    for job in can.JOBS:
        probe = props_check._verified(jobs[job], job, 301)
        folder = path.parent/f"{job}-301"
        hashes = {}
        if folder.exists():
            item, layer = folder/"props.json", folder/f"{job}_native_301.usda"
            require(load(item) == probe and digest(layer) == probe["scene_sha256"],
                    "Probe raw object record or scene does not match summary")
            hashes = dict(props_sha256=digest(item), layer_sha256=digest(layer))
        obj = probe["objects"][can.TARGET]
        usd = obj["usd"]
        attr = usd["authored"][can.TARGET]["diagonalInertia"]
        require(probe["urdf_sha256"] == urdf and obj["scene_key"] == "cabinet_can"
                and "inertia_exceeds_mass_times_diameter_squared" in obj["flags"]
                and dict(job=job, path=can.TARGET) in raw["flagged_objects"],
                "Probe model, target or diagnostic mismatch")
        can._equal(usd["root_scale"], (3,), np.ones(3))
        can._equal(usd["root_mass_kg"], (), can.MASS_KG)
        can._equal(attr["value"], (3,), np.full(3, .01))
        can._equal(attr["strongest_first"][0], (3,), np.full(3, .01))
        can._equal(obj["physx_kg"], (), can.MASS_KG)
        can._equal(obj["physx_kg_m2"], (3, 3), np.eye(3)*.01)
        com = can._equal(obj["physx_local_com_pose"], (7,))
        require(np.linalg.norm(com[:3]) <= 1.e-5 and abs(np.linalg.norm(com[3:])-1) <= 1.e-5,
                "Probe centre of mass or orientation mismatch")
        observations[job] = dict(scene_sha256=probe["scene_sha256"], urdf_sha256=urdf, raw_verified=hashes,
            mass_kg=obj["physx_kg"], tensor_kg_m2=obj["physx_kg_m2"], com_pose=com.tolist(),
            aabb_bound_kg_m2=obj["upper_bound_kg_m2"], largest_over_aabb_bound=obj["largest_over_bound"])
    return dict(protocol=raw["protocol"], seed=301, stage=raw["stage"], sha256=digest(path),
                per_historical_episode=False, jobs=observations)


def _physics(folder, result, mode, method):
    path = folder/"physics.json"
    if mode == "original":
        require(not path.exists() and not {"physics_study", "physics_sha256"} & result.keys(),
                "Expected original evidence without runtime mass-property measurements")
        return None
    tag = can._tag("cylinder", method)
    require(mode == "cylinder" and result["physics_study"] == tag and result["physics_sha256"] == digest(path),
            "Cylinder intervention identity or physics digest mismatch")
    data = load(path)
    can.check_record(data, mode, method, result["job"], result["seed"])
    return dict(sha256=digest(path), protocol=tag, asset_sha256=data["asset_sha256"],
                mass_kg=data["physx_kg"], tensor_kg_m2=data["physx_kg_m2"],
                com_pose=data["physx_local_com_pose"])


def _layer(layer, scene, probe_hash):
    """Allow only a deployment-directory change inside the two known wall texture URIs."""
    raw = layer.read_bytes()
    require(sha256(raw).hexdigest() == scene["layer_sha256"], "Scene checksum mismatch")
    pattern = rb"(?m)^([ \t]*asset inputs:file = @/[^@\n]+/)([^/@\n]+)(/src/ambench_harness/unified/textures/plastered_wall_02_(diff|nor_gl)_1k\.jpg@)$"
    hits = re.findall(pattern, raw)
    names = {b"freeze-v1", b"extensions-v1", b"can-physics-v1", b"props-v1"}
    require(sorted(v[3] for v in hits) == [b"diff", b"nor_gl"] and len({v[1] for v in hits}) == 1
            and hits[0][1] in names,
            "Unexpected deployment or wall texture references")
    def rewrite(name):
        return sha256(re.sub(pattern, lambda m:m[1]+name+m[3], raw)).hexdigest()
    if probe_hash is not None:
        require(probe_hash in {rewrite(name) for name in names},
                "301 scene differs from import probe")
    return rewrite(b"DEPLOYMENT")


def _first_hold(case, scene, data, item):
    """Reuse the benchmark hold gate at the original samples, including the K3 access offset."""
    if "grasp" not in item["stages"]:
        return None
    window = item["stages"]["grasp"]
    start, stop = window["start_tick"], window["stop_exclusive"]
    trial = TransferTrial(dict(case=case, method="geometry", output=".", reference=".", duration=18.))
    trial.start_task({}, scene)
    trial.adapter = SimpleNamespace(gripper=calibrated_hand(X650Model("tilt")))
    positions = side_score._center(scene, can.TARGET, data["cabinet_can"])
    for i in range(start, stop):
        tool = data["tcp"][i, [0, 1, 2, 6, 3, 4, 5]]
        travel = float(trial.axis @ (positions[i]-positions[start]))
        trial._observe_hold((i-start)/HZ, positions[i], tool, data["fingers"][i].sum(), travel)
        if trial.judge.stages["grasp"]:
            return i
    return None


def _events(case, scene, data, item):
    detail = diagnostics._transfer(case, scene, data, item)
    event = detail.get("events_ticks", {})
    confirmations = event.get("place_confirmations", [])
    resets = detail.get("place_resets", [])
    first = _first_hold(case, scene, data, item)
    require((first is not None) == (item["grasp_success"] is True), "Inconsistent first grasp confirmation")
    times = {phase: int(start) for phase, start, _ in side_stages._runs(data["phase"], 0, len(data["t"]))}
    times.update(first_held=first, released=event.get("released"),
                 first_placed=confirmations[0] if confirmations else None,
                 last_place_anchor=event.get("last_place_anchor"),
                 final_place_confirmation=confirmations[-1] if detail.get("placed_at_retreat") else None,
                 first_clear_candidate=event.get("first_clear_candidate"),
                 retreat_motion_check=event.get("retreat_motion_check"),
                 last_reset=resets[-1]["tick"] if resets else None)
    timeline = dict(first_held_tick=first, grasp_status=item["grasp_status"],
                    closed=item["closure_commanded"], max_extraction_mm=detail.get("max_extraction_mm"),
                    hold_s=detail.get("hold_s"), disturbed=detail.get("disturbed"),
                    dropped=detail.get("dropped"), retreat_eligible=detail.get("placed_at_retreat"),
                    confirmations=confirmations, resets=resets, ticks=times,
                    seconds={k: v/HZ if v is not None else None for k, v in times.items()})
    for field in ("carry_start", "open_start", "release"):
        timeline[field+"_tilt_deg"] = detail.get(field, {}).get("tilt_deg")
    for phase in ("open", "retreat"):
        measurements = detail.get(phase, {})
        tail = measurements.get("last_half_second") or {}
        timeline[phase+"_peak_tilt_deg"] = measurements.get("tilt_deg", {}).get("max")
        timeline[phase+"_tail_rotation_deg"] = tail.get("peak_rotation_deg")
        timeline[phase+"_tail_translation_mm"] = tail.get("peak_translation_mm")
        timeline[phase+"_min_edge_margin_mm"] = measurements.get("min_edge_margin_mm")
        timeline[phase+"_unsupported_ticks"] = measurements.get("unsupported_ticks")
    return timeline


def _episode(folder, row, mode, method, probe):
    raw, scene, case, settle, shots = [load(folder/(k+".json")) for k in
                                      ("result", "scene", "case", "settle", "observations")]
    job, seed = row["job"], row["seed"]
    score, nmpc = row["score"], raw["nmpc"]
    target = case["target"]
    require(target == can.TARGET and case["receiver"] == "shelf_tray" and case["mode"] == "native"
            and case["job"] == job == raw["job"] and case["seed"] == seed == raw["seed"]
            and raw["success"] is score["success"] is row["success"]
            and raw["outcome"] == score["outcome"] == row["outcome"]
            and raw["task_version"] == export.missions.PROTOCOL
            and raw["route_version"] == export.batch.PROTOCOL["route_version"]
            and raw["perception"] == "wrist_depth_instance_mask_public_shape"
            and (raw.get("proposal_method") == mask_study.mask.POLICY if method == "mask"
                 else "proposal_method" not in raw), "Unexpected identity, task, method or verdict")
    require(nmpc["solver"] == "acados" and nmpc["interface"] == "native"
            and nmpc["algorithm"] == "SQP_RTI" and nmpc["qp"] == "PARTIAL_CONDENSING_HPIPM"
            and nmpc["horizon_steps"] == 32 and nmpc["horizon_s"] == .64
            and nmpc["failures"] == 0 and nmpc["solves"] == HZ+raw["ticks"],
            "Incompatible controller or incomplete solver timing")
    name = case["scene"]
    require(load(folder/(name+".json")) == scene, "Generated scene differs from trial")
    normalized = _layer(folder/(name+".usda"), scene, probe["jobs"][job]["scene_sha256"] if seed == 301 else None)
    physical = _physics(folder, raw, mode, method)
    with np.load(folder/"states.npz", allow_pickle=False) as stream:
        data = dict(stream)
    item, = side_stages._manifest(folder, case, scene, data, score, shots)
    require(item["target"] == target and item["grasp_status"] != "unscored", "Missing target verdict")
    trial = item["evidence"]["transfer"]
    stages = {k: (trial["stages"][k] if trial else None) for k in METRICS[:-1]}
    require(stages["grasp"] is item["grasp_success"] and (stages["retreat"] is True) == score["success"],
            "Contradictory grasp or withdrawal")
    if job == "K3":
        require((score["access"]["opening_m"] >= export.missions.MIN_OPEN) == bool(shots),
                "Access differs from grasp entry")
    events = _events(case, scene, data, item)
    require(events["retreat_eligible"] is None or events["retreat_eligible"] == (stages["place"] is True),
            "Withdrawal eligibility disagrees with placement")
    actors = side_stages._keys(scene, job)
    require(all(set(settle[k]) == set(actors) for k in ("initial", "settled")), "Missing settled actor")
    start = {k: data[k][0].tolist() for k in ("tcp", "base", "arm", "tilt", "fingers")}
    names = ["case.json", "scene.json", "settle.json", "result.json", "observations.json",
             "nmpc.csv", "states.npz", "overview.mp4", "video_ticks.csv"]
    names.extend(p.name for p in sorted(folder.glob("wrist_*.npz")))
    return dict(method=method, job=job, seed=seed, mode=mode,
                identity=_hash([case, dict(scene, layer_sha256=normalized)]),
                scene_sha256=scene["layer_sha256"], normalized_layer_sha256=normalized,
                files={key:digest(folder/key) for key in names},
                physics=physical, initial=settle["initial"], settled=settle["settled"], robot=start,
                access=score["access"], events=events, ticks=raw["ticks"], seconds=raw["seconds"],
                nmpc=nmpc, success=score["success"], outcome=score["outcome"], **stages)


def _shard(root, mode, method, probe):
    root = Path(root).resolve()
    if mode == "cylinder":
        context = can.audit_context(mode, method)
    else:
        context = mask_study.audit_context() if method == "mask" else nullcontext(export.batch)
    with context as batch:
        require(batch is export.batch, "Duplicate verifier import")
        plan = batch._manifest(root)
        jobs = list(can.JOBS) if mode == "cylinder" else ["K1", *can.JOBS]
        require(plan["jobs"] == jobs and plan["seeds"] == list(SEEDS) and plan["video"] == "all",
                "Expected the complete 301–310 K shard with all videos")
        path = root/"audit.json"
        header = load(path)
        require(header["verified"] is True and len(header["inputs"]) == 1 and list(header["jobs"]) == jobs
                and header["seeds"] == list(SEEDS), "Incomplete or combined K shard")
        # The original absolute root may be on the server. Only the explicitly
        # supplied local directory is read. Never chase other audit inputs.
        original = Path(header["inputs"][0])
        require(original.is_absolute(), "Expected an absolute original root")
        mapping = [(original, root)]
        keys, entries, sources = export._read_audit(path, mapping)
        require(keys == list(sources) and all(base == root for base, _ in sources.values()),
                "Audit grid or location mismatch")
        records = []
        for key, row in zip(keys, entries, strict=True):
            job, seed = key
            if job not in can.JOBS:
                continue
            folder, _, exit_file = batch._files(root, f"{job}-{seed}")
            require(load(exit_file) == {"returncode": 0}, "Missing clean worker exit")
            _, fresh = export._recheck(row, sources[key], mapping)
            records.append(_episode(folder, fresh, mode, method, probe))
            print(method, mode, folder.name, fresh["outcome"], flush=True)
        return dict(mode=mode, method=method, protocol=plan["protocol"],
                    solver_path_hash=_hash(plan["arc_solver"]), manifest_sha256=digest(root/"manifest.json"),
                    audit_sha256=digest(path), records=records)


def _pose(a, b):
    x, y = np.asarray(a), np.asarray(b)
    require(x.shape == y.shape == (7,) and np.isfinite([x, y]).all()
            and np.allclose([np.linalg.norm(s[3:]) for s in (x, y)], 1., atol=1.e-4), "Invalid pose")
    angle = float((Rotation.from_quat(x[3:]).inv()*Rotation.from_quat(y[3:])).magnitude())
    return float(np.linalg.norm(x[:3]-y[:3])), angle


def _match(a, b):
    require(a["identity"] == b["identity"] and (a["job"], a["seed"]) == (b["job"], b["seed"]),
            "Nominal case or scene mismatch")
    limits = side_stages.LIMITS
    result = {}
    for field in ("initial", "settled"):
        require(a[field].keys() == b[field].keys(), "Actor mismatch")
        shifts = [_pose(a[field][k], b[field][k]) for k in a[field]]
        m, rad = map(max, zip(*shifts))
        result.update({field+"_mm": 1000*m, field+"_deg": float(np.degrees(rad))})
        if field == "initial":
            require(m <= limits["actor_m"] and rad <= limits["actor_rad"], "Different actor reset")
    for key in ("base", "tcp"):
        m, rad = _pose(a["robot"][key], b["robot"][key])
        require(m <= limits[key+"_m"] and rad <= limits[key+"_rad"], "Different robot start")
        result.update({key+"_mm": 1000*m, key+"_deg": float(np.degrees(rad))})
    for key in ("arm", "tilt", "fingers"):
        error = float(np.max(abs(np.asarray(a["robot"][key])-b["robot"][key])))
        require(error <= limits["finger_m" if key == "fingers" else "joint_rad"], "Joint reset mismatch")
        result[key+("_m" if key == "fingers" else "_rad")] = error
    return result


def _contrast(pairs, key):
    common = [(a, b) for a, b in pairs if a[key] is not None and b[key] is not None]
    gained = [a["seed"] for a, b in common if b[key] and not a[key]]
    lost = [a["seed"] for a, b in common if a[key] and not b[key]]
    discordant = len(gained)+len(lost)
    return dict(common=len(common), original=sum(a[key] for a, _ in common),
                cylinder=sum(b[key] for _, b in common), gained=gained, lost=lost,
                net_pp=100*(len(gained)-len(lost))/len(common) if common else None,
                exact_p=binomtest(len(gained), discordant).pvalue if discordant else (1. if common else None))


def _stats(rows):
    def med(values):
        numbers = [v for v in values if v is not None]
        return dict(median=median(numbers) if numbers else None, n=len(numbers))
    table = {k:dict(n=sum(r[k] is not None for r in rows), passed=sum(r[k] is True for r in rows))
             for k in METRICS}
    event = [r["events"] for r in rows]
    detail = {k:med(e[k] for e in event) for k in ("carry_start_tilt_deg", "open_peak_tilt_deg",
              "open_tail_rotation_deg", "retreat_tail_rotation_deg", "hold_s")}
    return dict(stages=table, outcomes=dict(Counter(r["outcome"] for r in rows)), **detail,
                temporary_only=sum(bool(e["confirmations"]) and not e["retreat_eligible"] for e in event),
                execution_s=med(r["seconds"] for r in rows), solver_mean_ms=med(r["nmpc"]["mean_ms"] for r in rows),
                solver_p95_ms=med(r["nmpc"]["p95_ms"] for r in rows))


def compare(shards, probe):
    methods = list(dict.fromkeys(s["method"] for s in shards))
    require(set(methods) in ({"geometry"}, set(METHODS)) and
            Counter((s["method"], s["mode"]) for s in shards) ==
            Counter((m, v) for m in methods for v in ("original", "cylinder")), "Missing or duplicate shard")
    require(len({s["solver_path_hash"] for s in shards}) == 1, "Different declared ARC build paths")
    grid = [(j, s) for j in can.JOBS for s in SEEDS]
    index, rows = {}, []
    for shard in shards:
        key = shard["method"], shard["mode"]
        require([(r["job"], r["seed"]) for r in shard["records"]] == grid
                and all((r["method"], r["mode"]) == key for r in shard["records"]), "Incomplete episode matrix")
        index[key] = dict(zip(grid, shard["records"]))
        rows.extend(shard["records"])
    # Cross-method checks also catch a consistent but different scene in one pair.
    matches = []
    for job, seed in grid:
        for left, right in combinations(index, 2):
            errors = _match(index[left][job, seed], index[right][job, seed])
            matches.append(dict(job=job, seed=seed, left="/".join(left), right="/".join(right), **errors))
    summary = []
    for method in methods:
        for job in can.JOBS:
            a, b = [[index[method, mode][job, seed] for seed in SEEDS] for mode in ("original", "cylinder")]
            pairs = list(zip(a, b))
            summary.append(dict(method=method, job=job, original=_stats(a), cylinder=_stats(b),
                                paired={k:_contrast(pairs, k) for k in METRICS}))
    return dict(protocol=VERSION, offline_only=True, probe=probe, seeds=list(SEEDS), hz=HZ,
                sources=[{k:v for k,v in s.items() if k != "records"} for s in shards],
                comparisons=summary, matches=matches, episodes=rows)


def _tsv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=keys, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _flat(row):
    event = row["events"]
    result = {k:row[k] for k in ("job", "method", "mode", "seed", "outcome", *METRICS, "ticks", "seconds")}
    result.update({k:v for k,v in event.items() if not isinstance(v, (dict, list))})
    result.update({k+"_tick":v for k,v in event["ticks"].items()})
    result.update({k+"_s":v for k,v in event["seconds"].items()})
    result.update({"nmpc_"+k:v for k,v in row["nmpc"].items()})
    return dict(result, resets=len(event["resets"]), revoked=sum(r["was_confirmed"] for r in event["resets"]),
                door_open_m=row["access"].get("opening_m"), scene_sha256=row["scene_sha256"],
                physics_sha256=(row["physics"] or {}).get("sha256"), result_sha256=row["files"]["result.json"])


def _summary_text(report):
    def count(stats):
        return f"{stats['passed']} 次 / {stats['n']} 次" if stats["n"] else "未进入"
    def value(stats):
        return f"{stats['median']:.3f}" if stats["n"] else "—"
    def seeds(values):
        return "、".join(map(str, values)) or "无"
    def rate(result):
        return f"{result['net_pp']:+.0f} 个百分点"

    rows, matches = report["comparisons"], report["matches"]
    lines = [
        "# X650 厨房取罐的转动惯量对照", "",
        f"已复核 {len(report['episodes'])} 条服务器 Isaac Lab 物理轨迹及连续录像。"
        "下表只比较 K2 开架取罐、K3 推门取罐。每一行使用同一抓姿方法、同一任务的 301–310 十个种子。"
        "新增成功指原组失败且圆柱组成功，新增失败反之。原组成绩保持不变。", "",
        "| 抓姿方法 | 任务 | 原组全程成功 | 圆柱组全程成功 | 新增成功种子 | 新增失败种子 | 净变化 | 双侧精确 p |",
        "|---|---|---:|---:|---|---|---:|---:|"]
    for row in rows:
        pair = row["paired"]["success"]
        lines.append(f"| {METHODS[row['method']]} | {row['job']} | {pair['original']} 次 | {pair['cylinder']} 次 | "
                     f"{seeds(pair['gained'])} | {seeds(pair['lost'])} | {rate(pair)} | {pair['exact_p']:.4g} |")
    lines.extend(["", "## 抓取、放置和撤离", "",
        "每格给出成功次数和具备相应判分条件的次数。推门失败未进入抓取，抓姿拒绝算已进入抓取且失败。"
        "抓取按提取至少 100 mm 且夹持稳定至少 0.5 s 判分。临时放稳只统计开爪段一度通过、到撤离前又失效的回合。", "",
        "| 方法 | 任务 | 惯量 | 抓稳 | 运输 | 释放 | 放稳 | 撤离 | 仅临时放稳 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|"])
    specs = [(METHODS[r["method"]], r["job"], label, r[k]) for r in rows
             for k,label in (("original","原组"), ("cylinder","圆柱"))]
    for name, job, label, stats in specs:
        stages = " | ".join(count(stats["stages"][k]) for k in METRICS[:-1])
        lines.append(f"| {name} | {job} | {label} | {stages} | {stats['temporary_only']} |")
    lines.extend(["", "放稳要求罐体在盘内、得到支撑、夹爪张开，且相对稳定起点的位移不超过 3 mm、"
        "转角不超过 0.04 rad，持续至少 0.5 s。超过阈值会重新计时。即使执行了撤离动作，"
        "若开爪段结束时尚未放稳，撤离也没有有效起点。撤离时另查退出净空及已放稳物体是否被扰动。",
        "", "## 姿态和计时", "", "以下均为回合级中位数。取有对应阶段的数据，开爪段包括控制器按计划执行过该段的失败回合。"
        "倾角是罐轴相对初始竖直方向的夹角，尾窗转角是开爪段末 0.5 s 内相对于窗口起点的最大三维转角。"
        "求解时间包含开头 1 s 稳定期的求解调用，任务仿真时长从轨迹第 0 步计算。", "",
        "| 方法 | 任务 | 惯量 | 进入运输倾角 ° | 开爪峰值 ° | 开爪尾窗转角 ° | 仿真 s | 求解均值 ms | 求解 P95 ms |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|"])
    for name, job, label, stats in specs:
        vals = " | ".join(value(stats[k]) for k in ("carry_start_tilt_deg", "open_peak_tilt_deg",
            "open_tail_rotation_deg", "execution_s", "solver_mean_ms", "solver_p95_ms"))
        lines.append(f"| {name} | {job} | {label} | {vals} |")
    lines.extend(["", "## 证据与限制", "",
        "- 原组没有逐回合的运行时惯量记录。另以 301 的 K2、K3 初始化查询复核，PhysX 实测质量约 5 g，"
        "三轴惯量均约 0.01 kg·m²。该查询发生在稳定前，没有执行控制动作，只能佐证历史导入方式。",
        "- 圆柱组每个回合均检查物理引擎读数和文件摘要。质量仍为 5 g，半径 20 mm、高 64 mm 的均匀实心圆柱"
        "对应横向惯量 2.2067 × 10⁻⁶、轴向惯量 1.0000 × 10⁻⁶ kg·m²。这是对指定质量与形状的建模假设，"
        "真实罐体质量分布、摩擦和接触力没有测量。",
        f"- 名义任务和场景一致。所有同任务同种子组间，物体与柜门初始位置最大差 {max(x['initial_mm'] for x in matches):.5f} mm，"
        f"初始姿态最大差 {max(x['initial_deg'] for x in matches):.5f}°，稳定后位置最大差 "
        f"{max(x['settled_mm'] for x in matches):.5f} mm。核验了初始机器人状态。"
        "不同惯量可以改变稳定后的物理状态、图像和后续控制，不能假定实际抓姿完全相同。",
        "- 各自核验原始 USD 层哈希后，仅在跨目录比较中统一两张墙面贴图的部署目录名。此项未核验外部贴图字节。"
        "检查了所声明的求解器路径、参数及逐步求解状态，归档不含历史求解器二进制哈希。",
        "- 单格只有十个配对，一例改变即对应 10 个百分点。重复使用相同种子，不能把不同任务或方法的行视为独立重复。"
        "双侧精确检验只使用增损不一致的配对，未作多重比较校正。该诊断源于已观测到的失败，仍需新种子验证。"
        "此处是对已存轨迹的离线复核，不计为额外物理实验。", "",
        "逐回合事件见 episodes.tsv，配对阶段成绩见 pairs.tsv，计时重置细节、测量来源和哈希见 summary.json。"])
    return "\n".join(lines)+"\n"


def write(report, output):
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    text = _summary_text(report)
    output.mkdir(parents=True, exist_ok=False)
    (output/"summary.json").write_text(payload+"\n", encoding="utf-8")
    (output/"summary.md").write_text(text, encoding="utf-8")
    _tsv(output/"episodes.tsv", [_flat(r) for r in report["episodes"]])
    _tsv(output/"pairs.tsv", [dict(method=r["method"], job=r["job"], stage=k,
         **{key:(",".join(map(str,v)) if isinstance(v,list) else v) for key,v in values.items()})
         for r in report["comparisons"] for k,values in r["paired"].items()])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("geometry", "geometry-cylinder", "mask", "mask-cylinder", "props", "output"):
        parser.add_argument("--"+name, required=not name.startswith("mask"), type=Path)
    args = parser.parse_args(argv)
    if bool(args.mask) != bool(args.mask_cylinder):
        parser.error("Supply both mask shards or neither")
    inputs = [(args.geometry, "original", "geometry"), (args.geometry_cylinder, "cylinder", "geometry")]
    if args.mask:
        inputs.extend([(args.mask, "original", "mask"), (args.mask_cylinder, "cylinder", "mask")])
    if args.output.exists() or len({d.resolve() for d, _, _ in inputs}) != len(inputs):
        parser.error("Choose distinct input shards and a new output directory")
    if any(args.output.resolve().is_relative_to(d.resolve()) for d, _, _ in inputs):
        parser.error("Keep the output outside raw simulation shards")
    probe = _probe(args.props)
    report = compare([_shard(*item, probe) for item in inputs], probe)
    write(report, args.output)
    print(args.output/"summary.md")


if __name__ == "__main__":
    main()
