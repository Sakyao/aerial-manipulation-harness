"""Re-audit two complete nine-task X650 batches before paired comparisons."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import beta

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import export_x650_benchmark as export
from ambench_harness.x650 import calibration, mask_study

PRIMARY, BASELINE = "depth_evidence_v4", "mask_midpoint_v1"
LABEL = {PRIMARY: "几何搜索主组", BASELINE: "掩码中点基线"}
METRICS = dict(tsr="完整 TSR", shared_gsr="共同进入 GSR", coverage="机会覆盖率", yield_rate="成功覆盖率")
DRAWS, RNG_SEED = 20000, 301310
# Exploratory grid, not a preregistered equivalence margin.
GRID_PP = (5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100)
_load, _require = export._load, export._require


def _initial(folder, job):
    case = _load(folder/"case.json")
    scene = _load(folder/(case["scene"]+".json" if export.batch.top_entry(job) else "scene.json"))
    settled = _load(folder/"settle.json")
    raw = _load(folder/"result.json")
    if export.batch.top_entry(job):
        wrist = folder/("wrist_initial.npz" if raw["observation_count"] == 2 else "wrist.npz")
        robot = None
        if (folder/"flight.csv").is_file():
            flight = np.loadtxt(folder/"flight.csv", skiprows=1, max_rows=1, delimiter=",")
            state = np.loadtxt(folder/"states.csv", skiprows=1, max_rows=1, delimiter=",")
            robot = np.r_[flight[2:16], state[-2:]]
    else:
        wrist = folder/"wrist_1.npz"
        with np.load(folder/"states.npz", allow_pickle=False) as data:
            robot = np.r_[data["base"][0], data["arm"][0], data["tilt"][0], data["fingers"][0]]
    frame = None
    if wrist.is_file():
        frame = export.batch.check_l1._wrist(wrist)
    return case, scene, settled, raw, robot, frame


def _delta(a, b):
    """Largest measured translational and orientation discrepancy over aligned bodies."""
    if isinstance(a, dict):
        _require(a.keys() == b.keys() and a, "Different settled bodies")
        a, b = [a[k] for k in sorted(a)], [b[k] for k in sorted(b)]
    a, b = (np.atleast_2d(np.asarray(x, float)) for x in (a, b))
    _require(a.shape == b.shape and a.shape[1] == 7 and np.isfinite([a, b]).all(), "Invalid matching poses")
    turn = Rotation.from_quat(a[:, 3:]).inv()*Rotation.from_quat(b[:, 3:])
    return dict(mm=float(1000*np.max(np.linalg.norm(a[:, :3]-b[:, :3], axis=1))),
                deg=float(np.rad2deg(turn.magnitude()).max()), exact=bool(np.array_equal(a, b)))


_TEXTURES = Path(__file__).resolve().parents[1]/"src"/"ambench_harness"/"unified"/"textures"
_TEXTURE_URI = re.compile(
    rb"(?m)^([ \t]*asset inputs:file = @)(/[^@\r\n]+/)([^/@\r\n]+)"
    rb"(/src/ambench_harness/unified/textures/)([A-Za-z0-9_.\-]+\.jpg)(@[ \t]*)$"
)


def _layer_pair(folders, case, s, t, proof):
    """Keep both raw hashes. Permit only a verified texture snapshot directory change."""
    keys = s.keys() | t.keys()
    _require({k: s[k] for k in s if k != "layer_sha256"} ==
             {k: t[k] for k in t if k != "layer_sha256"}, "Nominal scene mismatch")
    if "layer_sha256" not in keys and case.get("version") == "lamp-v1":
        # Procedural lamp scenes did not originally bind a hash in scene.json.
        # Demand the actual pair and compare its complete USDA byte streams.
        _require(case["job"] in ("I2", "I3") and type(case["seed"]) is int, "Unknown lamp scene")
        files = [p/f"lamp-v1-{case['job']}-{case['seed']}.usda" for p in folders]
        _require(all(p.is_file() and not p.is_symlink() for p in files), "Missing lamp layer")
        layers = [p.read_bytes() for p in files]
        _require(layers[0].startswith(b"#usda ") and layers[0] == layers[1], "Different lamp layers")
        value = sha256(layers[0]).hexdigest()
        return dict(raw=[value, value], normalized=value, textures=[], recorded_at_creation=False)
    if "layer_sha256" not in keys:
        return None
    name = case["scene"]+".usda"
    _require(name == Path(name).name, "Unsafe scene name")
    layers = []
    for folder, scene in zip(folders, (s,t)):
        path = folder/name
        _require(not path.is_symlink(), "Unexpected scene link")
        raw = path.read_bytes()
        _require(sha256(raw).hexdigest() == scene["layer_sha256"], "Scene checksum mismatch")
        layers.append(raw)
    hashes = [s["layer_sha256"], t["layer_sha256"]]
    if layers[0] == layers[1]:
        return dict(raw=hashes, normalized=hashes[0], textures=[])
    _require(proof is not None and proof["version"] == "x650-texture-proof-v1",
             "Different scene bytes require a texture proof")
    references = []

    def normalize(match):
        before, prefix, snapshot, suffix, basename, after = match.groups()
        path_hash = sha256(prefix+snapshot+suffix+basename).hexdigest()
        record = proof["files"].get(path_hash)
        filename = basename.decode("ascii")
        _require(record and record["snapshot"] == snapshot.decode("ascii") and record["name"] == filename,
                 "Unverified texture URI")
        asset = _TEXTURES/filename
        _require(asset.is_file() and not asset.is_symlink() and sha256(asset.read_bytes()).hexdigest() ==
                 record["sha256"], "Texture content mismatch")
        references.append(dict(path_hash=path_hash, **record))
        return before+prefix+b"{snapshot}"+suffix+basename+after

    left, right = (_TEXTURE_URI.sub(normalize, raw) for raw in layers)
    _require(references and left == right, "Non-texture difference between scene layers")
    return dict(raw=hashes, normalized=sha256(left).hexdigest(), textures=references)


def _match(left, right, proof=None):
    """Require identical nominal conditions. Report actual differences instead of erasing them."""
    job = left["job"]
    folders = [Path(row["directory"]).resolve() for row in (left, right)]
    _require(folders[0] != folders[1], "Same evidence directory for both methods")
    (a, b), (s, t), (x, y), (r, q), (u, v), (f, g) = zip(*[_initial(p, job) for p in folders])
    _require(a == b, f"Nominal case mismatch for {job}-{left['seed']}")
    layer = _layer_pair(folders, a, s, t, proof)
    if PRIMARY == "observed_geometry_v1":
        _require(r["proposal_method"] == PRIMARY and q["proposal_method"] == BASELINE
                 and r["safety_rule"] == q["safety_rule"] == "measured_gripper_sweep_v1",
                 "Measured policies or safety rules mismatch")
    else:
        _require("proposal_method" not in r and q["proposal_method"] == BASELINE, "Method labels mismatch")
    shared = ("job", "seed", "platform", "engine", "controller", "hz", "fast_control", "retries", "perception")
    _require(all(r[k] == q[k] for k in shared), "Different observation permissions or simulation protocol")
    if not export.batch.top_entry(job):
        _require(r["task_version"] == q["task_version"] and
                 r.get("station_jitter", False) == q.get("station_jitter", False), "Changed side conditions")
    result = dict(job=job, seed=left["seed"], initial=_delta(x["initial"], y["initial"]),
                  settled=_delta(x["settled"], y["settled"]), first_frame="unavailable",
                  case_scene_hash=sha256(json.dumps([a, s], sort_keys=True).encode()).hexdigest(),
                  layer=layer, perception=r["perception"], first_robot_state=None)
    if u is not None and v is not None:
        result["first_robot_state"] = dict(**_delta(u[:7], v[:7]),
            joint_max_rad=float(np.max(abs(u[7:14]-v[7:14]))),
            finger_max_mm=float(1000*np.max(abs(u[14:]-v[14:]))))
    for frame, row in ((f, left), (g, right)):
        _require(frame is not None or (job == "K3" and row["outcome"] == "door_not_open"),
                 "Missing initial wrist image")
    if f is not None and g is not None:
        _require(f["depth"].shape == g["depth"].shape and np.array_equal(f["K"], g["K"]),
                 "Different calibrated camera")
        exact = all(np.array_equal(f[k], g[k], equal_nan=True) for k in ("depth", "mask", "camera_to_world"))
        A, B = f["camera_to_world"], g["camera_to_world"]
        result.update(first_frame="identical" if exact else "different",
                      first_camera_mm=float(1000*np.linalg.norm(A[:3, 3]-B[:3, 3])),
                      first_camera_deg=float(np.rad2deg(Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude())),
                      mask_disagreements=int(np.count_nonzero(f["mask"] != g["mask"])))
    return result


def _grips(row):
    targets = [(i, span["target"]) for i, span in enumerate(row["spans"]) if export.scored_pick(span)]
    values = [value for stage, value in row["stages"] if stage == "grasp"]
    _require(len(targets) == len(values) == row["entered"] and sum(values) == row["grasped"],
             "Opportunity and verdict counts disagree")
    return dict(zip(targets, values))


def _pair(left, right):
    _require((left["job"], left["seed"], left["targets"]) == (right["job"], right["seed"], right["targets"]),
             "Unpaired evidence")
    a, b = _grips(left), _grips(right)
    common = a.keys() & b.keys()
    _require(len(common) == min(len(a), len(b)), "Different target order or identity")
    ag, bg = {k for k in a if a[k]}, {k for k in b if b[k]}

    def counts(x, y, total):
        return [len(x), len(y), total, len(x-y), len(y-x)]

    return dict(tsr=counts({0} if left["success"] else set(), {0} if right["success"] else set(), 1),
                shared_gsr=counts(ag & common, bg & common, len(common)),
                coverage=counts(a.keys(), b.keys(), left["targets"]),
                yield_rate=counts(ag, bg, left["targets"]))


def _bounds(rows, cap, random_denom, alpha=.05):
    """Simultaneous CP bounds on seed-level tail probabilities, then ratio projection.

    E[N] = sum_{k=1}^cap Pr(N >= k). No independence across targets is assumed.
    """
    if not rows[:, 2].sum():
        return None
    tail = alpha/(2*cap*(3 if random_denom else 2))

    def average(x):
        counts = (x[:, None] >= np.arange(1, cap+1)).sum(axis=0)
        n = len(x)
        low = sum(float(beta.ppf(tail, k, n-k+1)) for k in counts if k)
        high = sum(float(beta.ppf(1-tail, k+1, n-k)) if k < n else 1. for k in counts)
        return low, high

    win, loss = average(rows[:, 3]), average(rows[:, 4])
    low, high = average(rows[:, 2]) if random_denom else (cap, cap)
    if low <= 0.:
        return [-1., 1.]
    extrema = [d/den for d in (win[0]-loss[1], win[1]-loss[0]) for den in (low, high)]
    return [max(-1., min(extrema)), min(1., max(extrema))]


def _resample(samples, draws):
    totals = samples[draws].sum(axis=1)
    delta = totals[:, 0]-totals[:, 1]
    return np.divide(delta, totals[:, 2], where=totals[:, 2] != 0, out=np.full(len(totals), np.nan))


def _interval(draws):
    defined = draws[np.isfinite(draws)]
    interval = np.quantile(defined, [.025, .975]).tolist() if len(defined) else None
    return dict(bootstrap=interval, valid_draws=len(defined),
                degenerate=interval is not None and interval[0] == interval[1])


def compare(primary, baseline):
    """Pair independent audits before computing any contrast, retaining each seed as one block."""
    lookup = []
    for report in (primary, baseline):
        rows = report["records"]
        _require(Counter((r["job"], r["seed"]) for r in rows) == Counter(export.GRID)
                 and all(r["status"] == "verified" for r in rows), "Need two complete independent audits")
        lookup.append({(r["job"], r["seed"]): r for r in rows})
    arms = (PRIMARY, BASELINE)
    samples = {(arm, job): {s: lookup[i][job, s]["success"] for s in export.SEEDS}
               for i, arm in enumerate(arms) for job in export.JOBS}
    study = calibration.compare_rates(samples, methods=arms, seeds=export.SEEDS)
    margins = []
    for level in "123":
        same = [c for c in study["contrasts"] if c["kind"] == "same_level" and c["pair"][0][1] == level]
        envelope = max(abs(bound) for c in same for bound in c["interval"])
        saturated = [m+"/"+j for m, j in study["floor_or_ceiling"] if j[1] == level]
        sensitivity = []
        for pp in GRID_PP:
            outside = any(lo > pp/100 or hi < -pp/100 for lo, hi in (c["interval"] for c in same))
            sensitivity.append(dict(pp=pp, all_inside=envelope <= pp/100, any_outside=outside))
        margins.append(dict(level=level, envelope=envelope, saturated=saturated, sensitivity=sensitivity))

    # One seed block is drawn for both arms, all targets and all jobs together.
    size = len(export.SEEDS)
    draws = np.random.default_rng(RNG_SEED).integers(0, size, (DRAWS, size))
    metrics, macro, per_seed, arm_intervals = [], {}, [], {}
    for job in export.JOBS:
        for method, index in zip(arms, lookup):
            arm = [index[job, seed] for seed in export.SEEDS]
            counts = np.array([[int(r["success"]), r["grasped"], r["entered"], r["targets"]] for r in arm])
            done, grasped, entered, planned = counts[draws].sum(axis=1).T
            rates = dict(tsr=done/size, coverage=entered/planned, yield_rate=grasped/planned,
                         gsr=np.divide(grasped, entered, where=entered != 0, out=np.full(DRAWS, np.nan)))
            arm_intervals.setdefault(method, {})[job] = {k: _interval(v) for k,v in rates.items()}
        for seed in export.SEEDS:
            a, b = (index[job, seed] for index in lookup)
            per_seed.append(dict(job=job, seed=seed, counts=_pair(a, b)))
    for key in METRICS:
        blocks, bounds, rates = [], [], []
        for job in export.JOBS:
            data = np.array([r["counts"][key] for r in per_seed if r["job"] == job], int)
            x, y, n, wins, losses = map(int, data.sum(axis=0))
            boot = _resample(data, draws)
            cap = 1 if key == "tsr" else export.TARGETS[job]
            low_high = _bounds(data, cap, key == "shared_gsr")
            bounds.append(_bounds(data, cap, key == "shared_gsr", .05/len(export.JOBS)))
            metric = dict(job=job, metric=key, primary=x, baseline=y, denominator=n,
                          wins=wins, losses=losses, sampled_seeds=int(np.count_nonzero(data[:, 2])),
                          delta=(x-y)/n if n else None, conservative=low_high, **_interval(boot))
            metrics.append(metric)
            rates.append(metric["delta"])
            blocks.append(boot)
        defined = all(v is not None for v in rates)
        macro[key] = dict(delta=float(np.mean(rates)) if defined else None,
                          conservative=np.mean(bounds, axis=0).tolist() if defined else None,
                          **_interval(np.mean(blocks, axis=0)))
    return dict(metrics=metrics, macro=macro, seed_counts=per_seed, calibration=study, arm_intervals=arm_intervals,
                margins=margins, bootstrap_draws=DRAWS, bootstrap_rng=RNG_SEED)


def _run(primary, baseline, mappings, texture_proof=None):
    digests = {}
    proof = _load(texture_proof, digests) if texture_proof else None

    def audited(paths, method):
        _require(export.batch.PROTOCOL["observation_policy"] == method, "Wrong active verification protocol")
        records = export.collect(paths, mappings, digests=digests)
        return export.summarize(records, partial=False)

    first = audited(primary, PRIMARY)
    with mask_study.audit_context() as active:
        _require(active is export.batch, "Baseline and main checker loaded under different module names")
        second = audited(baseline, BASELINE)
    _require(export.batch.PROTOCOL == first["protocol"], "Verifier did not restore the main protocol")
    matching = [_match(a, b, proof) for a, b in zip(first["records"], second["records"])]
    return dict(primary=first, baseline=second, matching=matching, audits=digests, **compare(first, second))


def _pp(x):
    return "—" if x is None else f"{x*100:.2f}"


def _halfwidth(x):
    # The displayed margin must still enclose all the unrounded intervals.
    return f"{np.ceil(x*10000)/100:.2f}"


def _range(pair):
    return "—" if pair is None else "["+", ".join(_pp(x) for x in pair)+"]"


def _text(summary):
    rows = summary["matching"]
    exact = Counter(r["first_frame"] for r in rows)
    saturated = summary["calibration"]["floor_or_ceiling"]
    ordered = Counter(c["status"] for c in summary["calibration"]["contrasts"]
                      if c["kind"] == "easier_minus_harder")
    relocated = sum(bool(r.get("layer") and r["layer"]["textures"]) for r in rows)
    permissions = ("两组都只用一次腕部深度观测、指定目标掩码和标定生成抓姿，共享夹爪路径检查。"
                   "两组使用相同的任务脚本、原生 ARC NMPC 和时间限制，不允许重抓。"
                   if PRIMARY == "observed_geometry_v1" else
                   "两组都接收腕部深度、指定目标掩码与相机标定，侧抓还知道公开物体类型。"
                   "共享任务脚本、原生 ARC NMPC、时间限制及补拍权限，不允许失败后重抓。")
    lines = [
        "# X650 九任务双方法配对复核", "",
        "主组使用几何搜索，基线使用掩码中点候选。两组分别复核 90 个连续回合，按任务和种子 301 至 310 配对。"
        + permissions,
        "",
        f"名义场景与初始配置通过匹配。第一张腕图的深度、掩码和外参逐值相同的有 {exact['identical']} 对，"
        f"存在差异的有 {exact['different']} 对，缺少共同首帧的有 {exact['unavailable']} 对。"
        f"稳定后记录的物体根位姿在两组间最大位置差为 {max(r['settled']['mm'] for r in rows):.4f} mm，"
        f"最大角度差为 {max(r['settled']['deg'] for r in rows):.4f}°。同种子不保证经历相同的物理状态。",
        f"其中 {relocated} 对场景层的静态纹理路径包含不同部署目录名。已比对原始文件哈希、"
        "服务器纹理清单与本地纹理内容，只有这些路径中的目录名可不同。原始与归一化摘要见 comparison.json。"
        if relocated else "各组场景清单逐项相同。",
        "",
        "## 任务结果", "",
        "下表差值为主组减基线，单位为百分点。共同 GSR 只比较两组都进入的同一轮目标。"
        "各自进入后统计的 GSR 与共同子集可能不同，见[单组分母](arms.tsv)。",
        "",
        "| 任务 | 主组 TSR | 基线 TSR | TSR 差 | TSR 差保守 95% 区间 | 共同目标 | 共同 GSR 差 | 机会覆盖率差 | 成功覆盖率差 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for job in export.JOBS:
        metrics = {r["metric"]: r for r in summary["metrics"] if r["job"] == job}
        t, g = metrics["tsr"], metrics["shared_gsr"]
        lines.append(f"| {job} {export.NAMES[job]} | {export._pct(t['primary']/t['denominator'])} | "
                     f"{export._pct(t['baseline']/t['denominator'])} | {_pp(t['delta'])} | {_range(t['conservative'])} | "
                     f"{g['denominator']} | {_pp(g['delta'])} | {_pp(metrics['coverage']['delta'])} | "
                     f"{_pp(metrics['yield_rate']['delta'])} |")
    a, b = (summary[key]["macro"] for key in ("primary", "baseline"))
    m = summary["macro"]
    lines.extend([
        f"| 九任务等权平均 | {export._pct(a['tsr'])} | {export._pct(b['tsr'])} | {_pp(m['tsr']['delta'])} | "
        f"{_range(m['tsr']['conservative'])} | | {_pp(m['shared_gsr']['delta'])} | "
        f"{_pp(m['coverage']['delta'])} | {_pp(m['yield_rate']['delta'])} |",
        "",
        "A3 三颗果实和 I3 两盏灯分别属于同一个随机种子回合。前一目标失败导致后续目标未进入时，"
        "共同 GSR 不把缺失目标补为抓取失败，覆盖率和完整 TSR 会反映提前结束。"
        "共同子集受两种策略共同影响，不能据此推断独立抓取的因果效果。",
        "",
        "每个指标另报 20,000 次整回合配对重采样的百分位区间。每次同时抽取两组相同的种子块，保留全部目标和九项任务。"
        "若样本全成或全败，经验区间可能退化成一个点。表中的保守区间按种子级计数的精确二项区间合成，"
        "假设不同种子独立同分布。各项差值区间只针对相应指标，未作全表同时推断。",
        "",
        "## 同级与相邻等级", "",
        "未预先规定等效容差。以下是 18 个方法与任务单元的 95% 同时区间相减后，"
        "包住同级六组差值区间所需的最小对称半宽。这个数是事后精度描述，不能代替预注册标准。", "",
    ])
    for level in summary["margins"]:
        saturated_text = "、".join(level["saturated"]) or "无"
        half = _halfwidth(level["envelope"])
        lines.append(f"- L{level['level']} 的最小半宽向上取整到 0.01 个百分点为 ±{half}。全成或全败单元为 {saturated_text}。")
    lines.extend(["", f"同一环境的 12 个相邻等级对照中，支持随等级下降的有 {ordered['ordered']} 个，"
                  f"观察到反向顺序的有 {ordered['reversed']} 个，其余 {ordered['inconclusive']} 个无法判定。"
                  f"18 个单元中有 {len(saturated)} 个全成或全败。本批次不作同级等难认定。",
                  "", "## 失败定位", ""])
    for key, label in (("primary", "主组"), ("baseline", "基线")):
        causes = Counter(export._stage(r["failed_stage"]) for r in summary[key]["records"] if not r["success"])
        lines.append(f"- {label}"+("未记录任务失败。" if not causes else "首个未通过阶段包括"+
                     "、".join(f"{k} {n} 次" for k, n in causes.most_common())+"。"))
    lines += ["", "可复核[配对差值](paired.tsv)、[初态与证据](matching.tsv)、[逐种子计数](blocks.tsv)、"
              "[失败明细](failures.tsv)、[同级与相邻对照](difficulty.tsv)、[容差敏感性](sensitivity.tsv)"
              "和[完整记录](comparison.json)。本报告离线复算既有轨迹，不提供接触力或新的仿真结果。"]
    return "\n".join(lines)+"\n"


def write(summary, output):
    text = _text(summary)
    payload = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+"\n"
    output.mkdir(parents=True, exist_ok=False)
    (output/"comparison.json").write_text(payload, encoding="utf-8")
    (output/"report.md").write_text(text, encoding="utf-8")

    def table(name, headers, values):
        export._tsv(output/(name+".tsv"), "双组已复核", headers, values)

    arms = ((PRIMARY, summary["primary"]), (BASELINE, summary["baseline"]))
    table("arms", ["方法", "任务", "回合", "全程成功", "目标", "进入", "抓稳", *export.RATES.values(), "补拍",
                   *[label+"重采样95%区间（%）" for label in export.RATES.values()]],
          ([method, t["job"], t["episodes"], t["successes"], t["targets"], t["entered"], t["grasped"],
            *[export._pct(t[k]) for k in export.RATES], t["reframes"],
            *[_range(summary["arm_intervals"][method][t["job"]][k]["bootstrap"]) for k in export.RATES]]
           for method, arm in arms for t in arm["tasks"]))
    table("paired", ["任务", "指标", "贡献种子", "共同分母", "主组通过", "基线通过", "主组独过", "基线独过",
                     "差值百分点", "保守下界", "保守上界", "重采样下界", "重采样上界", "有效抽样次数", "经验区间退化"],
          ([r.get("job", "九项等权平均"), METRICS[r["metric"]],
            *[r.get(k, "") for k in ("sampled_seeds", "denominator", "primary", "baseline", "wins", "losses")],
            _pp(r["delta"]), *[_pp(v) for key in ("conservative", "bootstrap") for v in r[key] or [None, None]],
            r["valid_draws"], r["degenerate"]] for r in summary["metrics"]+
           [dict(metric=k, **v) for k, v in summary["macro"].items()]))
    table("blocks", ["任务", "种子", "指标", "主组通过", "基线通过", "共同分母", "主组独过", "基线独过"],
          ([r["job"], r["seed"], METRICS[k], *v] for r in summary["seed_counts"] for k,v in r["counts"].items()))
    table("matching", ["任务", "种子", "输入", "初始物体差mm", "初始物体差度", "稳定后物体差mm", "稳定后物体差度",
                       "首条机体差mm", "首条机体差度", "首条关节差rad", "首条夹指差mm", "首帧", "相机差mm", "相机差度",
                       "掩码差异像素", "主组目录", "基线目录"],
          ([r["job"], r["seed"], r["perception"], r["initial"]["mm"], r["initial"]["deg"],
            r["settled"]["mm"], r["settled"]["deg"],
            *[(r["first_robot_state"] or {}).get(k, "") for k in ("mm", "deg", "joint_max_rad", "finger_max_mm")],
            r["first_frame"], *[r.get(k, "") for k in ("first_camera_mm", "first_camera_deg", "mask_disagreements")],
            a["directory"], b["directory"]] for r, a, b in zip(summary["matching"], *(s["records"] for _,s in arms))))
    table("failures", ["方法", "任务", "种子", "目标序号", "目标", "阶段", "结果", "说明", "诊断", "目录"],
          ([m, r["job"], r["seed"], r["failed_cycle"], r["failed_target"], export._stage(r["failed_stage"]),
            r["outcome"], r["detail"], " | ".join(r["warnings"]), r["directory"]]
           for m, arm in arms for r in arm["records"] if not r["success"] or r["warnings"]))
    table("difficulty", ["方法", "对照", "前项", "后项", "TSR差百分点", "同时下界", "同时上界", "状态"],
          ([c["method"], c["kind"], *c["pair"], _pp(c["delta"]), *map(_pp, c["interval"]), c["status"]]
           for c in summary["calibration"]["contrasts"]))
    table("sensitivity", ["级别", "探索容差百分点", "全部区间落入", "有区间完全越界", "最小包络半宽百分点", "全成或全败"],
          (["L"+d["level"], s["pp"], s["all_inside"], s["any_outside"], _halfwidth(d["envelope"]), " ".join(d["saturated"])]
           for d in summary["margins"] for s in d["sensitivity"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("primary", "baseline"):
        parser.add_argument("--"+flag, nargs="+", type=Path, required=True, action="extend")
    parser.add_argument("--map-root", type=Path, nargs=2, action="append", default=[], metavar=("OLD", "LOCAL"))
    parser.add_argument("--texture-proof", type=Path, help="Verified snapshot texture digests for relocated USDA layers")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    mappings = [(a, b.resolve()) for a,b in args.map_root]
    if len(set(k for k,_ in mappings)) != len(mappings) or any(not k.is_absolute() for k,_ in mappings):
        parser.error("Expected unique absolute source roots")
    mappings.sort(key=lambda pair: -len(pair[0].parts))
    try:
        summary = _run(args.primary, args.baseline, mappings, args.texture_proof)
        write(summary, args.output)
        print(args.output/"report.md")
        return 0
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
