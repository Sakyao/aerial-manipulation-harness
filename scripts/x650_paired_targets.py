"""Compare shared targets within one audited X650 edition and one proposal method."""
import argparse
from collections import Counter
from contextlib import nullcontext
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np
from scipy.spatial.transform import Rotation

if not __package__:
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/"src"), str(root/"benchmarks/ambench/source/ambench_learn")]

from scripts import x650_v2_report as v2
from ambench_harness.x650 import check_l1, check_side, side_plan, side_score

export, paired = v2.export, v2.paired
_load, _require = export._load, export._require
VERSIONS = {"x650-nine-v1": "geometry", "x650-nine-mask-v1": "mask",
            **{v:k for k,v in v2.benchmark_v2.VERSIONS.items()}}
LABELS = {"K": "同一罐", "A": "第一果", "I": "新灯"}
POSES = {"camera": "腕相机", "object": "目标刚体", "relative": "相机中的目标"}
STATUS = {"not_reached": "未进入", "invalid_start": "入口无效", "unscored": "已观察未判分",
          "refused": "拒绝候选", "grasp_failed": "抓取未过", "delivery_failed": "抓稳后未交付",
          "delivered": "交付通过"}


def _context(version):
    _require(version in VERSIONS, "Unknown single-arm benchmark edition")
    method = VERSIONS[version]
    if version in v2.benchmark_v2.VERSIONS.values():
        return v2.benchmark_v2.audit_context(method)
    return paired.mask_study.audit_context() if method == "mask" else nullcontext()


def _audits(summary, trials, roots):
    """Resolve paths via the exported records. Audit paths inside rows may predate relocation."""
    rows = {}
    for path, expected in summary["audits"].items():
        hashed = {}
        audit = _load(export._mapped(path, roots), hashed)
        _require(list(hashed.values()) == [expected], "Audit digest mismatch")
        _require(audit["verified"] is True and not audit["errors"] and audit["protocol"] == summary["protocol"]
                 and audit["checked"] == audit["planned"] == len(audit["jobs"])*len(audit["seeds"]),
                 "Incomplete or mismatched source audit")
        for job, records in audit["jobs"].items():
            _require([r["seed"] for r in records] == audit["seeds"], "Misordered audit")
            for item in records:
                key = job, item["seed"]
                _require(key not in rows and key in trials and trials[key]["audit"] == path
                         and item["verified"] is True and item["status"] == "verified" and item["job"] == job
                         and Path(item["directory"]).name == f"{job}-{item['seed']}"
                         and item["success"] is trials[key]["success"] and item["outcome"] == trials[key]["outcome"],
                         f"Wrong or duplicate audited result {key}")
                if summary["protocol"]["version"].endswith("-v2"):
                    evidence = item["edition_evidence"]
                    _require(evidence == trials[key]["edition_evidence"] and
                             (evidence["edition"], evidence["job"], evidence["seed"]) ==
                             (summary["protocol"]["version"], *key), "Wrong v2 audit evidence")
                rows[key] = item
    _require(rows.keys() == trials.keys(), "Incomplete audit coverage")
    return rows


def _scene(folder, row, audit, version):
    job, seed = row["job"], row["seed"]
    method = VERSIONS[version]
    case, scene, raw = [_load(folder/f"{key}.json") for key in ("case", "scene", "result")]
    _require((case["job"], case["seed"]) == (job, seed) and scene["seed"] == seed
             and raw["method"] == "adaptive_side_expert" and raw["retries"] == 0
             and raw["station_jitter"] is case.get("station_jitter", False) is (job[0] == "I")
             and raw["route_version"] == audit["route_version"] == side_plan.VERSION,
             "Wrong task, method or observation mode")
    if method == "mask":
        _require(raw.get("proposal_method") == paired.BASELINE, "Missing single-candidate marker")
    else:
        _require("proposal_method" not in raw, "Wrong proposal method")
    check_side._check_scene(case, scene, folder)
    if version in v2.benchmark_v2.VERSIONS.values():
        evidence = v2.benchmark_v2._evidence(folder, job, seed, method)
        _require(raw["edition"] == version and evidence == raw["edition_evidence"] ==
                 row["edition_evidence"] == audit["edition_evidence"], "Mismatched v2 scene evidence")
        layer = evidence["layer_sha256"]
    else:
        _require("edition" not in raw and "physics_study" not in raw
                 and all("edition_evidence" not in rec for rec in (row, raw, audit)), "Mixed edition")
        name = f"lamp-v1-{job}-{seed}" if job.startswith("I") else f"{job}_native_{seed}"
        layer = sha256((folder/f"{name}.usda").read_bytes()).hexdigest()
        _require(_load(folder/f"{name}.json") == scene and scene.get("layer_sha256", layer) == layer,
                 "Inconsistent v1 scene")
    return case, scene, raw, layer


def _shared(zone, cases, scenes):
    """Require matched *design* and task identity. Never require two identical whole scenes."""
    left, right = cases
    a, b = scenes
    if zone == "I":
        for key in ("version", "supply", "recycle", "socket", "seat", "axis", "width_m", "tip_offset_m",
                    "mass_kg", "opening_m", "socket_depth_m", "station_jitter"):
            _require(a[key] == b[key] == left[key] == right[key], f"Different lamp {key}")
        _require(a["objects"]["new_lamp"] == b["objects"]["new_lamp"] and "old_lamp" not in a["objects"]
                 and "old_lamp" in b["objects"], "Different supply or missing old lamp")
        return "/World/new_lamp"
    target = left["target"]
    for key in ("layout", "target", "destination", "axis", "tool_offset_m"):
        _require(left[key] == right[key], f"Different common task {key}")
    for key in ("objects", "sizes", "anchors", "rotations", "receiver", "destination"):
        _require(a[key] == b[key], f"Different authored {key}")
    _require(target in a["objects"] and target in a["sizes"], "Missing shared target")
    if zone == "A":
        _require(left["inspection_lanes"][0] == right["inspection_lanes"][0]
                 and left["targets"][0] == right["targets"][0] == target
                 and a["fruit_physics"] == b["fruit_physics"]
                 and a["support_vertices"] == b["support_vertices"], "Different first fruit or station")
        for case, scene in zip(cases, scenes):
            _require(scene["fruit_labels"] == {k:"yellow" if k in case["targets"] else "green"
                                             for k in scene["objects"]}, "Unexpected fruit labels")
    return target


def _refusal(observations):
    """A refusal is terminal. A simultaneous orchard verdict can replace the overall outcome."""
    rejected = [r for r in observations if "refusal" in r]
    if not rejected:
        return None
    # The time-budget guard can reject a proposal after it has already been recorded.
    _require(len(rejected) == 1 and rejected[0] is observations[-1]
             and isinstance(rejected[0]["refusal"], str) and rejected[0]["refusal"].strip(),
             "Invalid or nonterminal refusal")
    return rejected[0]


def _targets(row, score, names, rejected=None):
    """Join by cycle and actual scene identity, not by the first grasp of each episode."""
    spans, job = row["spans"], row["job"]
    grips = paired._grips(row)
    _require(len(names) == row["targets"] and [s["target"] for s in spans] == names[:len(spans)],
             "Unexpected sequence of exposures")
    if rejected is not None:
        _require(spans and rejected["target"] == spans[-1]["target"]
                 and grips.get((len(spans)-1, rejected["target"])) is not True,
                 "Refusal does not match the last exposed target")
    _require(row["outcome"] != "no_grasp" or rejected is not None, "Missing refusal evidence")
    targets = []
    for i, name in enumerate(names):
        span = spans[i] if i < len(spans) else None
        grasp = grips.get((i, name))
        reason = rejected["refusal"] if rejected and name == rejected["target"] else None
        delivered = None
        if span is None:
            status = "not_reached"
        elif grasp is None:
            status = "invalid_start" if span.get("invalid_start") else "unscored"
        else:
            if job.startswith("I"):
                old = name.endswith("/old_lamp")
                prefix, move = ("old_", "recycle") if old else ("new_", "insert")
                delivered = all(score["stages"][k] is True for k in
                                (prefix+"grasp", move, prefix+"release", prefix+"retreat"))
            else:
                cycle = score["cycles"][i]
                _require(cycle["target"] == name and cycle["stages"]["grasp"] is grasp, "Wrong cycle")
                delivered = cycle["success"]
            _require(type(delivered) is bool and not (delivered and not grasp), "Invalid delivery")
            if grasp:
                status = "delivered" if delivered else "delivery_failed"
            else:
                status = "refused" if reason else "grasp_failed"
        targets.append(dict(number=i+1, target=name, status=status, exposed=span is not None,
                            eligible=grasp is not None, grasp=grasp, delivered=delivered,
                            views=span["views"] if span else 0, refusal=reason))
    _require(row["success"] is all(t["delivered"] is True for t in targets), "Incomplete or false delivery")
    return targets


def _pose(folder, model, data, observations, targets, index):
    target = targets[index]
    if not target["exposed"]:
        return None
    record = next(r for r in observations if r["target"] == target["target"])
    tick = record["tick"]
    _require(data["cycle"][tick] == index and data["phase"][tick] == "pick", "Bad exposure tick")
    file = folder/f"wrist_{index+1}.npz"
    frame = check_l1._wrist(file)
    _require(frame["mask"].sum() == record["mask_pixels"], "Wrong wrist image")
    check_l1._check_wrist_pose(file.name, model, frame, np.r_[data["base"][tick], data["arm"][tick]])
    w = frame["camera_to_world"]
    obj = data[side_score.path_key(target["target"])][tick]
    camera = Rotation.from_matrix(w[:3, :3])
    relative = np.r_[camera.inv().apply(obj[:3]-w[:3,3]),
                     (camera.inv()*Rotation.from_quat(obj[3:])).as_quat()]
    return dict(tick=tick, camera=np.r_[w[:3,3], camera.as_quat()], object=obj, relative=relative)


def _episode(folder, model, row, audit, version):
    job = row["job"]
    _require(folder.name == f"{job}-{row['seed']}" and not (folder/"failure.txt").exists(),
             "Wrong episode folder or infrastructure failure")
    case, scene, raw, layer = _scene(folder, row, audit, version)
    rebuilt = export._episode(folder, audit)
    for key in ("directory", "observations", "result", "trajectory", "video"):
        _require(Path(rebuilt.pop(key)).name == Path(row[key]).name, "Wrong source filename")
    check_l1._match("export", row, rebuilt)
    observations = _load(folder/"observations.json")
    for recorded, checked in zip(observations, audit["observations"], strict=True):
        _require(all(checked[k] == recorded[k] for k in ("tick", "target", "mask_pixels")),
                 "Exposure differs from audit")
    with np.load(folder/"states.npz", allow_pickle=False) as archive:
        data = {k:archive[k] for k in archive.files if k not in ("thrust", "compensation")}
    rejected = _refusal(observations)
    _require((rejected is not None) == (data["segment"][-1] == "refused"),
             "Terminal refusal and action trace disagree")
    score = side_score.score(case, scene, data, refusal=rejected["refusal"] if rejected else None)
    check_l1._match("result", raw, score)
    check_l1._match("audit", audit["score"], score)
    targets = _targets(row, score, side_plan.targets(case), rejected)
    common = int(job == "I3")
    pose = _pose(folder, model, data, observations, targets, common)
    entry = dict(job=job, seed=row["seed"], layer_sha256=layer, success=row["success"],
                 failed_stage=row["failed_stage"], failed_cycle=row["failed_cycle"],
                 failed_target=row["failed_target"], outcome=row["outcome"], detail=row["detail"],
                 targets=targets, common=targets[common], tick=pose["tick"] if pose else None)
    return entry, case, scene, pose

def _loss(row):
    if row["success"]:
        return "完成"
    if row["job"] == "K3" and row["failed_stage"] == "access":
        return "开门未过"
    if row["job"] == "I3" and row["failed_cycle"] == 1:
        return "旧灯事后扰动" if row["common"]["exposed"] else "旧灯回收前缀未过"
    if row["job"] == "A3" and row["common"]["delivered"]:
        return f"第{row['failed_cycle']}果所在轮未过"
    return "共同目标" + STATUS[row["common"]["status"]]


def _counts(pairs, field):
    def flag(trial):
        return (trial["success"] if field == "success" else trial["common"][field]) is True
    outcomes = Counter((flag(p["l2"]), flag(p["l3"])) for p in pairs)
    return dict(both=outcomes[True, True], only_l2=outcomes[True, False],
                only_l3=outcomes[False, True], neither=outcomes[False, False])


def _group(pairs):
    counts = {key:_counts(pairs, key) for key in ("exposed", "eligible", "grasp", "delivered", "success")}
    valid = [p for p in pairs if p["l2"]["common"]["eligible"] and p["l3"]["common"]["eligible"]]
    shared = {k:_counts(valid, k) for k in ("grasp", "delivered")}
    additions = []
    for i, item in enumerate(pairs[0]["l3"]["targets"]):
        if item["number"] == pairs[0]["l3"]["common"]["number"]:
            continue
        rows = [p["l3"]["targets"][i] for p in pairs]
        additions.append(dict(number=i+1, target=item["target"], status=dict(Counter(t["status"] for t in rows))))
    seen = [p for p in pairs if p["poses"]]
    max_pose = {name:{unit:max(p["poses"][name][unit] for p in seen) for unit in ("mm", "deg")}
                for name in POSES} if seen else None
    return dict(counts=counts, common_eligible=len(valid), on_common_eligible=shared, additions=additions,
                l3_outcomes=dict(Counter(p["l3_loss"] for p in pairs)), seen_pairs=len(seen),
                max_pose=max_pose, pairs=pairs)


def analyze(path, roots=()):
    source = path/"summary.json" if path.is_dir() else path
    hashed = {}
    summary = _load(source, hashed)
    _require("primary" not in summary and "protocol" in summary, "Expected a single-arm summary.json")
    version = summary["protocol"]["version"]
    seeds = summary["seeds"]
    model = check_l1.X650Model("tilt")
    groups = {}
    with _context(version), v2._grid(seeds):
        desc, trials = v2.difficulty._arm(summary, allow_partial=False)
        _require(list(trials) == list(export.GRID) and desc["statuses"] == {"verified":90},
                 "Expected all nine tasks and ten seeds in order")
        if version.endswith("-v1"):
            _require(seeds == list(range(301, 311)), "Unexpected v1 seeds")
        else:
            _require(summary["physical_replay_performed"] is False and desc["by_job"] == summary["attrition"],
                     "Incomplete v2 verification")
        audits = _audits(summary, trials, roots)
        used = set()
        for zone in LABELS:
            pairs = []
            for seed in seeds:
                entries = []
                for level in "23":
                    key = zone+level, seed
                    folder = export._mapped(trials[key]["directory"], roots)
                    _require(folder not in used, "Repeated physical record")
                    used.add(folder)
                    entries.append(_episode(folder, model, trials[key], audits[key], version))
                (left, right), cases, scenes, poses = zip(*entries)
                target = _shared(zone, cases, scenes)
                _require(left["common"]["target"] == right["common"]["target"] == target,
                         "Different common target")
                deltas = ({k:paired._delta(poses[0][k], poses[1][k]) for k in POSES}
                          if all(poses) else None)
                pairs.append(dict(seed=seed, target=target, l2=left, l3=right, l3_loss=_loss(right), poses=deltas))
            groups[zone] = _group(pairs)
    return dict(version=version, method=desc["method"], seeds=seeds, source_sha256=hashed[str(source)],
                audit_sha256=sorted(summary["audits"].values()), physical_replay=False, groups=groups)


def _failure(row):
    cycle = f"第{row['failed_cycle']}轮 " if row["failed_cycle"] else ""
    if row["success"]:
        return "完成"
    return f"{cycle}{export._stage(row['failed_stage'])} ({row['outcome']})"


def document(data):
    lines = ["# X650 同场景 L2 与 L3 的共同目标", "",
             f"协议 `{data['version']}`，{paired.LABEL[data['method']]}。"
             f"种子 {'、'.join(map(str, data['seeds']))}。"
             "复用完整单组导出，重读对应的 60 条侧向轨迹判分，没有重跑仿真。", "",
             "## 共同目标和新增操作", "",
             "- K2 与 K3 对同一罐子。K3 先推门，开度未达标则无法取罐。K2 按罐位加偏移取景，K3 开门后用固定观察站。",
             "- A2 与 A3 对第一果。A3 追加两轮采收，保护对象发生变化，首果投放参考沿 Y 偏移 −83 mm。"
             "交付按该轮结束时判分，后续移出箱体记在发现它的所在轮。",
             "- I2 与 I3 对新灯。I3 先拔旧灯并回收，要求旧灯稳定至整单结束。"
             "新灯已经观察但因旧灯事后扰动缺少最终判分时，另列未判分。", "",
             "同种子两侧均核对目标设计和对应工位。下表每行分母都是全部十对。"
             "到达指已有该目标的首次曝光，有效机会还要求起点有效且给出抓取判分。"
             "未进入不算抓取失败。拒抓按末次曝光记录识别，另保留邻果移位等并发结果。"
             "交付包括撤离和该轮相关约束。", "",
             "| 任务 | 目标 | 事件 | 双方达到 | 仅 L2 | 仅 L3 | 双方均未达到 |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for zone, group in data["groups"].items():
        for key, label in (("exposed", "到达"), ("eligible", "有效机会"), ("grasp", "抓稳"),
                           ("delivered", "目标交付"), ("success", "整单完成")):
            c = group["counts"][key]
            lines.append(f"| {zone}2 与 {zone}3 | {LABELS[zone]} | {label} | {c['both']} | "
                         f"{c['only_l2']} | {c['only_l3']} | {c['neither']} |")
    lines += ["", "## 两边都有判分时", ""]
    for zone, group in data["groups"].items():
        measures = []
        for k, label in (("grasp", "抓稳"), ("delivered", "交付")):
            c = group["on_common_eligible"][k]
            measures.append(f"{label}分别为 {c['both']+c['only_l2']} 与 {c['both']+c['only_l3']} 次")
        text = "，".join(measures) if group["common_eligible"] else "无共同分母"
        lines.append(f"- {zone}2、{zone}3 共同有效 {group['common_eligible']} 对，{text}。")
    lines += ["", "## L3 在哪里中断", ""]
    for zone, group in data["groups"].items():
        counts = "、".join(f"{k} {v} 次" for k,v in sorted(group["l3_outcomes"].items()))
        lines.append(f"- {zone}3 整单共十次，{counts}。")
        for row in group["additions"]:
            counts = "、".join(f"{STATUS[k]} {v} 次" for k,v in sorted(row["status"].items()))
            lines.append(f"  - 第 {row['number']} 个目标 `{row['target']}`，{counts}。")
    lines += ["", "同一回合只计一次首次失败。下表保留两边任何一边未完成的配对。", "",
              "| 组别 | 种子 | L2 首败 | L3 首败 | L3 所在环节 |", "| --- | ---: | --- | --- | --- |"]
    for zone, group in data["groups"].items():
        for p in group["pairs"]:
            if p["l2"]["success"] and p["l3"]["success"]:
                continue
            lines.append(f"| {zone} | {p['seed']} | {_failure(p['l2'])} | {_failure(p['l3'])} | {p['l3_loss']} |")
    lines += ["", "## 共同目标的第一张腕图", "",
              "各取首次曝光的实际时间步。表内为配对位置差的最大值（毫米）和姿态夹角的最大值（度），"
              "两者可来自不同种子。世界位姿及相机相对位姿均使用目标刚体原点。", "",
              "| 组别 | 均已曝光 | 腕相机 mm，° | 目标刚体 mm，° | 相机中的目标 mm，° |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for zone, group in data["groups"].items():
        maximum = group["max_pose"]
        values = [f"{maximum[k]['mm']:.4f}，{maximum[k]['deg']:.5f}" if maximum else "—" for k in POSES]
        lines.append(f"| {zone} | {group['seen_pairs']} | " + " | ".join(values) + " |")
    lines += ["", "位置或姿态相近不保证图像、控制器内部状态及接触历史相同。同种子对照可以定位结果差异，"
              "无法单独认定开门、返程或拆旧是原因。[逐对记录](pairs.tsv)和[逐目标记录](targets.tsv)保留未进入和未判分。"]
    return "\n".join(lines)+"\n"


def write(data, output):
    episodes, targets = [], []
    for zone, group in data["groups"].items():
        for p in group["pairs"]:
            tag = dict(协议=data["version"], 方法=data["method"], 环境=zone, 种子=p["seed"])
            pair = dict(tag, 共同目标=p["target"], L3所在环节=p["l3_loss"])
            for level in ("L2", "L3"):
                row = p[level.lower()]
                for key, value in (("目标状态", STATUS[row["common"]["status"]]), ("首图步",row["tick"]),
                                   ("整单完成",row["success"]), ("首败轮",row["failed_cycle"]),
                                   ("首败阶段",row["failed_stage"]), ("结果",row["outcome"])):
                    pair[level+key] = value
                for t in row["targets"]:
                    targets.append(dict(tag, 任务=row["job"], 序号=t["number"], 目标=t["target"],
                                        共同目标=t["target"] == p["target"], 状态=STATUS[t["status"]],
                                        曝光数=t["views"], 有效机会=t["eligible"], 抓稳=t["grasp"],
                                        交付=t["delivered"], 拒抓原因=t["refusal"],
                                        整单首败阶段=row["failed_stage"], 整单结果=row["outcome"]))
            for k, label in POSES.items():
                for unit in ("mm", "deg"):
                    pair[label+"_"+unit] = p["poses"][k][unit] if p["poses"] else None
            episodes.append(pair)
    text = document(data)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    output.mkdir(parents=True, exist_ok=False)
    for file, rows in (("pairs.tsv", episodes), ("targets.tsv", targets)):
        with (output/file).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
    (output/"report.md").write_text(text, encoding="utf-8")
    (output/"targets.json").write_text(payload+"\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", type=Path, required=True, help="Single-arm summary.json or directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    parser.add_argument("--map-root", type=Path, nargs=2, action="append", default=[], metavar=("OLD", "NEW"))
    args = parser.parse_args(argv)
    try:
        _require(not args.output.exists() and not args.output.is_symlink(), "Use a fresh output directory")
        roots = sorted(((a, b.resolve()) for a, b in args.map_root), key=lambda pair:-len(pair[0].parts))
        _require(all(a.is_absolute() for a,b in roots) and len({a for a,b in roots}) == len(roots),
                 "Expected distinct absolute source roots")
        write(analyze(args.input, roots), args.output)
        print(args.output/"report.md")
        return 0
    except (OSError, ValueError, TypeError, IndexError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
