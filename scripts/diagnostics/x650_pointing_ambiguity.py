"""A3 post-hoc ambiguity audit. No model, network, physical simulation or relabeling.

--input A3_MAIN_SHARD --output NEW [--model-log POINTING]
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import workcell

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts import x650_pointing as point


benchmark = point.benchmark
require = benchmark._require
PROTOCOL = "x650-a3-pointing-ambiguity-v1"
# Exploratory thresholds for this archive. These never modify the official instance mask.
RULES = {
    "loose": dict(mm=5, min_pixels=64, fraction=.25, center_required=False),
    "reference": dict(mm=3, min_pixels=100, fraction=.50, center_required=True),
    "strict": dict(mm=1, min_pixels=250, fraction=.80, center_required=True),
}


def _episodes(root):
    """Recheck ten complete archived trials, including unsuccessful ones."""
    file = root/"audit.json"
    audit = benchmark._load(file)
    seeds = list(benchmark.SEEDS)
    require(list(audit["jobs"]) == ["A3"] and audit["seeds"] == seeds and audit["verified"] is True
            and len(audit["inputs"]) == 1, "Expected a complete A3 301-310 main shard")
    old = Path(audit["inputs"][0])
    require(old.is_absolute(), "Expected an absolute archived source")
    mapping = [(old, root)]
    digests = {}
    keys, entries, sources = benchmark._read_audit(file, mapping, digests)
    require(keys == [("A3", s) for s in seeds] and len(entries) == len(keys)
            and set(sources) == set(keys), "A3 source matrix differs")
    rows = []
    for key, item in zip(keys, entries):
        folder, fresh = benchmark._recheck(item, sources[key], mapping)
        result = benchmark._load(folder/"result.json")
        require(folder.parent == root and not {"proposal_method","physics_study"}.intersection(result),
                "Unexpected source or study variant")
        rows.append(benchmark._episode(folder, fresh))
    require(sha256(file.read_bytes()).hexdigest() == digests[str(file)], "A3 audit changed")
    return rows, digests[str(file)]


def _project(frame, scene, name, pose):
    """Nearest axial depth on the transformed convex hull, at original pixel centers."""
    T, K = frame["camera_to_world"], frame["K"].astype(float)
    center = workcell.measured_center(scene, name, pose)
    optical = (center - T[:3,3]) @ T[:3,:3]
    nominal = Rotation.from_quat(np.roll(scene["rotations"][name], -1))
    relative = Rotation.from_quat(pose[3:]) * nominal.inv()
    vertices = np.asarray(scene["support_vertices"][name], float)
    points = relative.apply(vertices) @ T[:3,:3] + optical
    depth = np.zeros(frame["depth"].shape)
    info = dict(center_world_m=center.tolist(), center_z_m=float(optical[2]), center_xy=None, center_in_view=False)
    if points[:,2].max() <= .01:
        return info, depth
    require(points[:,2].min() > .01, "Fruit hull crosses the camera near plane")
    # Image index (x, y) corresponds to the pinhole sample (x+.5, y+.5).
    h, w = depth.shape
    uv = (K @ optical)[:2]/optical[2] - .5
    info.update(center_xy=uv.tolist(), center_in_view=bool(np.all((uv >= -.5) & (uv < [w-.5,h-.5]))))
    q = (points @ K.T)[:,:2]/points[:,2,None] - .5
    lo = np.maximum(0, np.ceil(q.min(axis=0)).astype(int))
    hi = np.minimum([w-1,h-1], np.floor(q.max(axis=0)).astype(int))
    if np.any(hi < lo):
        return info, depth
    y, x = np.mgrid[lo[1]:hi[1]+1, lo[0]:hi[0]+1].reshape(2,-1)
    rays = np.linalg.inv(K) @ np.vstack([x+.5, y+.5, np.ones(len(x))])
    # A hull plane n.p+d <= 0 at p=z*ray constrains inverse depth by n.ray+d/z <= 0.
    planes = ConvexHull(points).equations
    front, back = planes[planes[:,3] > 0], planes[planes[:,3] < 0]
    require(len(front) and len(back) and len(front)+len(back) == len(planes), "Degenerate hull projection")
    for start in range(0, len(x), 1024):
        part = slice(start,start+1024)
        high = np.min((-front[:,:3]/front[:,3,None]) @ rays[:,part], axis=0)
        low = np.max((-back[:,:3]/back[:,3,None]) @ rays[:,part], axis=0)
        valid = (high > 0) & (high >= low)
        depth[y[part][valid],x[part][valid]] = 1/high[valid]
    return info, depth


def _yellow(rgb):
    r, g, b = rgb.astype(float).transpose(2,0,1)
    return ((np.minimum(r,g) >= 40) & (r >= .90*g) & (r <= 1.40*g) & (r > 1.40*b) & (g > 1.30*b))


def _assess(frame, info, hull, role, yellow, pixel):
    inside = hull > 0
    area = int(inside.sum())
    d = frame["depth"]
    observed = inside & np.isfinite(d) & (d > 0)
    error = np.abs(hull-d)*1000
    overlap = int((inside & frame["mask"]).sum())
    # Other-fruit evidence can never include an officially positive pixel.
    visible = observed & yellow & (frame["mask"] if role == "target" else ~frame["mask"])
    passes, counts, points = {}, {}, {}
    for key, rule in RULES.items():
        supported = visible & (error <= rule["mm"])
        counts[key] = int(supported.sum())
        passes[key] = (counts[key] >= max(rule["min_pixels"],rule["fraction"]*area)
                       and (info["center_in_view"] or not rule["center_required"]))
        points[key] = None if pixel is None else bool(supported[pixel[1],pixel[0]])
    residuals = np.percentile(error[observed],[50,95]).tolist() if observed.any() else [None,None]
    result = dict(info, role=role, hull_pixels=area, valid_depth_pixels=int(observed.sum()),
                  depth_match_pixels=int((observed & (error <= RULES["reference"]["mm"])).sum()),
                  yellow_pixels=int((inside & yellow).sum()), designated_overlap=overlap,
                  depth_median_error_mm=residuals[0], depth_p95_error_mm=residuals[1],
                  support_pixels=counts, supported=passes, point_on_support=points)
    if pixel is not None and info["center_xy"] is not None:
        x, y = pixel
        result.update(point_to_center_px=float(np.linalg.norm(np.subtract(info["center_xy"], pixel))),
                      point_in_hull=bool(inside[y,x]), point_rgb=frame["rgb"][y,x].tolist(),
                      point_depth_error_mm=float(error[y,x]) if observed[y,x] else None)
    if role == "target":
        mask = frame["mask"]
        result.update(mask_iou=overlap/max(1,int((inside | mask).sum())))
        require(result["mask_iou"] >= .90 and passes["reference"], "Designated fruit projection failed validation")
        result["centroid_error_px"] = float(np.linalg.norm(np.argwhere(mask).mean(0)-np.argwhere(inside).mean(0)))
    return result


def _receipts(log, root, slots, missing, digest):
    """Rejudge original A3 receipts only. Do not rely on the reported pixel or hit."""
    if log.is_file() and log.name == "report.json":
        log = log.parent
    plan = benchmark._load(log/"plan.json")
    report = benchmark._load(log/"report.json")
    require(plan["protocol"] == report["protocol"] == point.PROTOCOL and report["physical_execution"] is False
            and report["plan_sha256"] == point._hash(plan), "Unexpected pointing protocol or plan")
    point._model(plan["model"])
    answers = {}
    for i, row in enumerate(report["predictions"]):
        if row["job"] != "A3":
            continue
        seed, j = row["seed"], row["target_index"]
        key = seed,j
        require(key in slots and key not in answers, "Unexpected or duplicate A3 pointing key")
        q = dict(job="A3", seed=seed, target_index=j, file=f"wrist_{j}.npz",
                 prompt=point.PROMPT.format(target=point.TARGETS["A3"][j-1]))
        file = root/f"A3-{seed}"/q["file"]
        checked = point._judge(q, file, benchmark._load(log/"answers"/f"{i:04d}.json"))
        require(point._hash(checked) == point._hash(row), "A3 prediction or mask differs")
        answers[key] = checked
    require(list(answers) == slots and [r for r in report["unobserved"] if r["job"] == "A3"] == missing,
            "A3 exposures or unobserved slots differ")
    metrics = point._metrics(list(answers.values()), len(slots)+len(missing))
    require(point._hash(metrics) == point._hash(report["by_job"]["A3"]), "Pointing A3 scores changed")
    return answers, dict(model=plan["model"]["model"], report_sha256=point._hash(report),
                         a3_audit_in_plan=digest in plan["audit_sha256"], original_a3=metrics)


def _frame(folder, case, scene, states, observations, j, span, prediction):
    name = case["targets"][j-1]
    captures = [o for o in observations if o["target"] == name]
    require(span["target"] == name and len(captures) == span["views"] and len(captures) in (1,2),
            "Wrong target or observation count")
    first = captures[0]
    tick = first["tick"]
    require(type(tick) is int and span["start"] <= tick < span["stop"] and states["cycle"][tick] == j-1
            and states["phase"][tick] == "pick" and abs(states["t"][tick]-tick/120) < 1e-8,
            "Exposure outside synchronized pick")
    path = folder/f"wrist_{j}.npz"
    require(path.is_file() and not path.is_symlink(), "Missing or linked first view")
    frame = benchmark.batch.check_l1._wrist(path)
    frame["rgb"] = point._rgb(path)
    require(frame["mask"].shape == (384,384) and int(frame["mask"].sum()) == first["mask_pixels"],
            "Image and mask differ")
    yellow = _yellow(frame["rgb"])
    pixel = prediction["pixel_xy"] if prediction else None
    items = []
    targets = case["targets"]
    for fruit in targets+case["protected_fruit"]:
        role = ("target" if fruit == name else "protected" if fruit not in targets else
                "collected" if fruit in targets[:j-1] else "remaining")
        pose = states[fruit.rsplit("/",1)[1]][tick]
        info, hull = _project(frame, scene, fruit, pose)
        items.append(dict(name=fruit, **_assess(frame, info, hull, role, yellow, pixel)))
    flags = {key:[r["name"] for r in items if r["role"] == "remaining" and r["supported"][key]]
             for key in RULES}
    row = dict(seed=case["seed"], target_index=j, target=name, tick=tick, sensor_frame=frame["frame"],
               file=folder.name+"/"+path.name, wrist_sha256=sha256(path.read_bytes()).hexdigest(),
               alternatives=flags, fruit=items)
    if prediction is not None:
        matches = {k:[r["name"] for r in items if r["name"] in flags[k] and r["point_on_support"][k]]
                   for k in RULES}
        row.update(answer=prediction["answer"], pixel_xy=pixel, designated_hit=prediction["hit"],
                   point_on_possible_alternative=matches)
    return row


def _summarize(rows, paired):
    def metrics(items, rule):
        n = len(items)
        result = dict(observed=n, seeds=len({r["seed"] for r in items}))
        if paired:
            hits = sum(r["designated_hit"] for r in items)
            result.update(designated_hits=hits, hit_per_observation=hits/n if n else None,
                          points_on_possible_alternative=sum(bool(r["point_on_possible_alternative"][rule])
                                                             for r in items))
        return result

    table = {}
    for rule in RULES:
        flagged = [r for r in rows if r["alternatives"][rule]]
        seeds = {r["seed"] for r in flagged}
        table[rule] = dict(all=metrics(rows,rule), flagged=metrics(flagged,rule),
                           excluding_frames=metrics([r for r in rows if not r["alternatives"][rule]],rule),
                           excluding_seeds=metrics([r for r in rows if r["seed"] not in seeds],rule))
    return table


def analyze(root, model_log=None):
    root = root.resolve()
    episodes, digest = _episodes(root)
    slots, missing, images = [], [], []
    for ep in episodes:
        for j in range(1,4):
            if j <= len(ep["spans"]):
                slots.append((ep["seed"],j))
            else:
                missing.append(dict(job="A3", seed=ep["seed"], target_index=j))
    answers, meta = ({}, None) if model_log is None else _receipts(model_log, root, slots, missing, digest)
    for ep in episodes:
        folder = Path(ep["directory"])
        case, scene, obs = [benchmark._load(folder/name) for name in ("case.json","scene.json","observations.json")]
        labels = dict.fromkeys(case["targets"],"yellow") | dict.fromkeys(case["protected_fruit"],"green")
        require(len(case["targets"]) == 3 and len(labels) == 9 and scene["fruit_labels"] == labels,
                "Fruit roles do not match the archived scene")
        with np.load(folder/"states.npz", allow_pickle=False) as data:
            states = {k:data[k] for k in ("t","phase","cycle",*(f.rsplit("/",1)[1] for f in labels))}
        for j, span in enumerate(ep["spans"],1):
            images.append(_frame(folder, case, scene, states, obs, j, span, answers.get((ep["seed"],j))))
    designated = [r for image in images for r in image["fruit"] if r["role"] == "target"]
    green = [r for image in images for r in image["fruit"] if r["role"] == "protected" and r["hull_pixels"] >= 100]
    calibration = dict(min_mask_iou=min(r["mask_iou"] for r in designated),
                       max_centroid_error_px=max(r["centroid_error_px"] for r in designated),
                       green_projected_100px=len(green),
                       green_passing_reference=sum(r["supported"]["reference"] for r in green))
    return dict(protocol=PROTOCOL, inference=False, physical_execution=False, exploratory=True,
                audit_sha256=digest, planned=len(slots)+len(missing), unobserved=missing, model_log=meta,
                rules=RULES, validation=calibration, summary=_summarize(images,meta is not None), images=images)


def _document(report):
    v = report["validation"]
    totals = report["summary"]["reference"]
    paired = report["model_log"] is not None
    lines = ["# A3 首帧指点歧义复核", "",
             f"计划 {report['planned']} 个目标，实际首帧 {totals['all']['observed']} 张，"
             f"未到达 {len(report['unobserved'])} 个。每次取果只取第一次曝光。"
             "正式问题要求指出树上的任意一颗成熟黄柠檬，原计分只接受当次指定实例。", "",
             f"指定果投影和原掩码最小 IoU 为 {v['min_mask_iou']:.4f}，"
             f"质心偏差最大 {v['max_centroid_error_px']:.3f} 像素。"
             f"投影面积至少 100 像素的 {v['green_projected_100px']} 个绿果观测中，"
             f"{v['green_passing_reference']} 个满足参考色深条件。", ""]
    if paired:
        lines += ["仅复核 A3 原始模型回执，按原图和原掩码重判。其他果投影不计入命中。"
                  "未指出坐标的回答也留在分母内。", ""]
        if not report["model_log"]["a3_audit_in_plan"]:
            lines += ["模型计划未单列本分片的审计摘要。A3 的问题、图像、掩码、回执和得分逐项吻合，"
                      "不能据此证明其他任务的来源。", ""]
    else:
        lines += ["本次未提供模型日志，仅统计图像歧义和各策略的剩余样本数。", ""]
    lines += ["| 首帧 | 步 | 其他黄果 | 中心像素 | 投影面积 | 色深支持 | 模型像素 | 指定命中 | 落在其他果支持区 |",
              "| --- | ---: | --- | --- | ---: | ---: | --- | --- | --- |"]
    for row in report["images"]:
        for fruit in row["fruit"]:
            if fruit["name"] not in row["alternatives"]["reference"]:
                continue
            xy = ", ".join(f"{x:.1f}" for x in fruit["center_xy"])
            other = fruit["name"] in row["point_on_possible_alternative"]["reference"] if paired else None
            lines.append(f"| {row['file']} | {row['tick']} | {fruit['name']} | ({xy}) | {fruit['hull_pixels']} | "
                         f"{fruit['support_pixels']['reference']} | {row.get('pixel_xy') or '—'} | "
                         f"{row.get('designated_hit','—')} | {other if paired else '—'} |")
    lines += ["", "| 条件 | 统计范围 | 种子数 | 首帧 | 指定命中 | 指定命中率 | 其他果支持区落点数 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for rule,label in [("reference","参考"),("loose","宽"),("strict","严")]:
        for key,title in [("all","原始全部"),("flagged","潜在歧义"),("excluding_frames","移除歧义帧"),
                          ("excluding_seeds","移除含歧义的完整回合")]:
            r = report["summary"][rule][key]
            lines.append(f"| {label} | {title} | {r['seeds']} | {r['observed']} | {r.get('designated_hits','—')} | "
                         f"{benchmark._pct(r.get('hit_per_observation'))} | {r.get('points_on_possible_alternative','—')} |")
    lines += ["", "离线使用同步位姿、碰撞网格凸包和相机内外参，在指定掩码之外寻找与剩余成熟果一致的黄色轴深像素。"
              "参考条件要求中心在画面内、深度误差不超过 3 毫米、支持至少 100 像素且覆盖投影的 50%。"
              "宽严两组条件见 ambiguity.json。其他果没有原始实例掩码，投影只能提示歧义，不能确定模型意图或可抓性。"
              "这是事后敏感性分析，删帧和删回合都改变了样本组成。多果观测来自同一回合，不能视作独立重复。"
              "本次没有推理、重跑仿真或改变正式得分。"]
    return "\n".join(lines)+"\n"


def write(report, output):
    output.mkdir(parents=True, exist_ok=False)
    point._write(output/"ambiguity.json",report)
    (output/"report.md").write_text(_document(report), encoding="utf8")
    header = ["seed","target_index","file","tick","target","alternatives","pixel_xy","designated_hit",
              "point_on_possible_alternative","fruit","role","center_xy","hull_pixels","depth_match_pixels",
              "yellow_pixels","support_pixels","depth_median_error_mm","depth_p95_error_mm","mask_iou",
              "centroid_error_px","point_to_center_px","point_depth_error_mm","point_on_support"]
    def cells():
        for image in report["images"]:
            for fruit in image["fruit"]:
                merged = dict(image, **fruit, fruit=fruit["name"])
                for key in header:
                    if isinstance(merged.get(key),dict):
                        merged[key] = merged[key]["reference"]
                yield [merged[k] if merged.get(k) is not None else "" for k in header]
    benchmark._tsv(output/"fruit.tsv","A3 事后敏感性",header,cells())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-log", type=Path)
    args = parser.parse_args(argv)
    if args.model_log and args.model_log.is_file() and args.model_log.name == "report.json":
        args.model_log = args.model_log.parent
    if (args.output.exists() or args.output.is_symlink() or args.output.resolve().is_relative_to(args.input.resolve())
            or (args.model_log and args.output.resolve().is_relative_to(args.model_log.resolve()))):
        parser.error("Choose a new directory outside the source archives")
    report = analyze(args.input, args.model_log)
    write(report, args.output)
    print(json.dumps(report["summary"]["reference"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
