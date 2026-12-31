"""Read-only 120 Hz adjacent-pose diagnostics for verified X650 geometry or mask shards.

python scripts/x650_continuity.py --input K A A3 I --output NEW
Requires Python and NumPy. No simulator or project imports. Never rescales or changes scores.
"""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


HZ = 120
JOBS = tuple(f"{zone}{level}" for zone in "KAI" for level in "123")
VERSIONS = {f"x650-nine-{prefix}{edition}": (edition, method)
            for prefix, method in (("", "geometry"), ("mask-", "mask")) for edition in ("v1", "v2", "v3", "v4", "v5")}
ACTORS = {"base":"机体", "tcp":"夹爪中心", "target":"作业目标", "protected":"保护果", "door":"柜门"}
L1_TARGET = {"K1":"meat_can", "I1":"stock", "A1":"lemon"}
STATES = "t,x,y,z,qx,qy,qz,qw,tcp_x,tcp_y,tcp_z,tcp_qx,tcp_qy,tcp_qz,tcp_qw,left,right"
FLIGHT = ("t,phase,base_x,base_y,base_z,qx,qy,qz,qw,j1,j2,j3,tilt0,tilt1,tilt2,tilt3,"
          "ref_x,ref_y,ref_z,ref_yaw,ref_grip,skid_z,thrust0,thrust1,thrust2,thrust3,fz,mx,my")
PHASES = np.asarray(["pick", "carry", "lower", "open", "retreat"])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _load(path, hashes):
    def unique(items):
        data = dict(items)
        require(len(data) == len(items), f"Duplicate key in {path}")
        return data

    raw = path.read_bytes()
    hashes[path.name] = sha256(raw).hexdigest()
    data = json.loads(raw, object_pairs_hook=unique)
    json.dumps(data, allow_nan=False)
    return data


def _protocol(protocol):
    version = protocol["version"]
    require(version in VERSIONS, "Unknown edition")
    edition, method = VERSIONS[version]
    policy = "depth_evidence_v4" if method == "geometry" else "mask_midpoint_v1"
    selector, marker = "adaptive", policy if method == "mask" else None
    if edition == "v5":
        policy = marker = "observed_geometry_v1" if method == "geometry" else "observed_midpoint_v1"
        selector = "cloud" if method == "geometry" else "midpoint"
        require(protocol.get("safety_rule") == "measured_gripper_sweep_v1"
                and protocol.get("perception") == "masked_wrist_depth_calibration_only"
                and protocol.get("viewpoint_mode") == "single", "Unexpected v5 input or safety rule")
    require(protocol["observation_policy"] == policy and protocol["controller"] == "arc_nmpc"
            and protocol["solver_interface"] == "native" and protocol["fast_control"] is True
            and protocol["selector"] == selector and protocol["retries"] == 0
            and protocol.get("proposal_method") == marker,
            "Unexpected X650 method or control protocol")
    if edition == "v2":
        require(protocol["can_inertia"] == "cylinder" and protocol["fruit_receiver"] == "mesh_xy_v1",
                "Unexpected v2 physical protocol")
    if edition in ("v3", "v4", "v5"):
        layout = "v4" if edition == "v5" else edition
        require(protocol.get("kitchen") == "meat_can_mid_counter_"+layout
                and protocol.get("industry") == "lamp_workstation_"+layout
                and protocol.get("fruit_receiver") == "mesh_xy_v1"
                and protocol.get("station_jitter") == ["I1","I2","I3"]
                and protocol.get("require_exit") is True, f"Unexpected {edition} protocol")
    return edition, method


def _top(job, edition):
    return job in L1_TARGET and not (job == "I1" and edition in ("v3", "v4", "v5"))


def _actors(case, edition="v1"):
    job = case["job"]
    actors = {"base":"base", "tcp":"tcp"}
    if _top(job, edition):
        require(case["target"] == "/World/"+L1_TARGET[job], "Wrong L1 target")
        actors[L1_TARGET[job]] = "target"
    elif job.startswith("K"):
        can = "meat_can" if edition in ("v3", "v4", "v5") else "cabinet_can"
        require(case["target"] == "/World/"+can, "Wrong kitchen target")
        actors[can] = "target"
        if job == "K3":
            actors["SlidingDoor"] = "door"
    elif job.startswith("A"):
        targets, protected = case["targets"], case["protected_fruit"]
        fruit = {"/World/lemon"} | {f"/World/lemon_{i}" for i in range(2,10)}
        require(len(targets) == (1 if job == "A2" else 3) and len(targets)+len(protected) == 9
                and set(targets + protected) == fruit, "Wrong orchard layout")
        for key in targets + protected:
            actors[key.split("/")[-1]] = "target" if key in targets else "protected"
    else:
        lamps = {"new_lamp", "old_lamp"} if job == "I3" else {"new_lamp"}
        require(case["version"] == ("lamp-v4" if edition == "v5" else "lamp-"+edition if edition in ("v3", "v4") else "lamp-v1")
                and set(case["objects"]) == lamps, "Wrong lamp layout")
        actors.update(dict.fromkeys(sorted(lamps), "target"))
    return actors


def _check_clock(times, n):
    require(times.shape == (n,) and np.allclose(times, np.arange(n)/HZ, atol=1e-8, rtol=0),
            "Shifted or missing action samples")


def _csv(path, header, n):
    with path.open() as source:
        require(source.readline().lstrip("# ").strip() == header, f"Unexpected columns in {path}")
        data = np.loadtxt(source, delimiter=",", ndmin=2)
    require(data.shape == (n, len(header.split(","))) and np.isfinite(data).all(), f"Invalid {path}")
    _check_clock(data[:,0], n)
    return data


def _trajectory(folder, job, n, actors, hashes, edition="v1"):
    if _top(job, edition):
        files = [folder/"states.csv", folder/"flight.csv"]
        states, flight = [_csv(p, h, n) for p,h in zip(files, (STATES, FLIGHT))]
        index = flight[:,1]
        require(np.isin(index, np.arange(len(PHASES))).all(), "Invalid L1 phase")
        phase = PHASES[index.astype(int)]
        poses = dict(base=flight[:,2:9], tcp=states[:,8:15], **{L1_TARGET[job]:states[:,1:8]})
    else:
        files = [folder/"states.npz"]
        with np.load(files[0], allow_pickle=False) as data:
            _check_clock(data["t"], n)
            phase = data["phase"]
            require(phase.shape == (n,) and phase.dtype.kind == "U", "Invalid side phase")
            poses = {name:data[name] for name in actors}
    for path in files:
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
    return poses, phase


def _peaks(poses, phase):
    """Shortest angle on SO(3), unaffected by a quaternion sign flip."""
    a = np.asarray(poses, dtype=float)
    require(a.shape == (len(phase), 7) and len(a) >= 2 and np.isfinite(a).all(), "Invalid XYZ/XYZW trajectory")
    q = a[:,3:]
    norm = np.linalg.norm(q, axis=1)
    require(np.max(np.abs(norm-1)) <= 1e-4, "Non-unit quaternion")
    q = q / norm[:,None]
    first, second = q[:-1], q[1:]
    second = np.where(np.sum(first*second, axis=1)[:,None] < 0, -second, second)
    rotation = np.rad2deg(4*np.arctan2(np.linalg.norm(first-second, axis=1),
                                      np.linalg.norm(first+second, axis=1)))
    position = 1000*np.linalg.norm(np.diff(a[:,:3], axis=0), axis=1)

    def peak(values):
        require(np.isfinite(values).all(), "Non-finite pose difference")
        i = int(np.argmax(values))
        return dict(value=float(values[i]), tick0=i, tick1=i+1, phase0=str(phase[i]), phase1=str(phase[i+1]))

    return dict(mm=peak(position), deg=peak(rotation))


def _episode(folder, row, protocol):
    job, seed = row["job"], row["seed"]
    edition, method = _protocol(protocol)
    hashes = {}
    case, raw = [_load(folder/name, hashes) for name in ("case.json", "result.json")]
    require(all((item["job"], item["seed"]) == (job, seed) for item in (case, raw))
            and raw["success"] is row["success"] and type(row["success"]) is bool
            and raw["outcome"] == row["outcome"] and raw["hz"] == HZ and raw["retries"] == 0
            and raw["platform"] == "x650_tilt" and raw["engine"] == "isaac_lab_physx"
            and raw["controller"] == "arc_nmpc" and raw["fast_control"] is True
            and raw["nmpc"]["interface"] == "native" and not (folder/"failure.txt").exists(),
            f"Episode disagrees with audit: {folder}")
    require(row.get("proposal_method") == raw.get("proposal_method") == protocol.get("proposal_method"),
            "Wrong proposal marker")
    if edition in ("v2","v3","v4","v5"):
        e = raw["edition_evidence"]
        require(e == row["edition_evidence"] and raw["edition"] == protocol["version"]
                and (e["edition"], e["job"], e["seed"]) == (protocol["version"], job, seed)
                and e["case_sha256"] == hashes["case.json"], f"Changed {edition} episode or case")
    else:
        require("edition" not in raw and "edition_evidence" not in row and "physics_study" not in raw,
                "Mixed editions or physical variant")
    if edition == "v5":
        require(raw.get("safety_rule") == row.get("safety_rule") == protocol["safety_rule"]
                and raw.get("perception") == protocol["perception"], "Wrong measured safety or perception")
    n = raw.get("ticks", 0)
    require(type(n) is int and n >= 0 and raw["nmpc"]["solves"] == row["nmpc"]["solves"] == HZ+n,
            "Wrong sample count")
    if _top(job, edition):
        require(raw["observation_policy"] == row["observation_policy"] == protocol["observation_policy"],
                "Wrong L1 policy")
        expected = (0 if row["viewpoint_tick"] is None else 630) if row["outcome"] == "no_grasp" else 5040
        require(n == expected, "Incomplete L1 recording")
    else:
        require(raw["route_version"] == row["route_version"] == protocol["route_version"]
                and raw["method"] == protocol["selector"]+"_side_expert" and n >= 2, "Wrong side policy or duration")
    actors = _actors(case, edition)
    records = []
    if n:
        poses, phase = _trajectory(folder, job, n, actors, hashes, edition)
        for name, role in actors.items():
            records.append(dict(name=name, role=role, **_peaks(poses[name], phase)))
    else:
        require(not any((folder/name).exists() for name in ("states.csv","flight.csv","states.npz")),
                "Unexpected motion after initial rejection")
        records = [dict(name=name, role=role, mm=None, deg=None) for name,role in actors.items()]
    return dict(job=job, seed=seed, success=row["success"], outcome=row["outcome"], samples=n,
                unavailable=None if n else "rejected_before_motion", bodies=records, files=hashes)

def _source(original, audit, inputs, roots):
    """Support original runs, moved standalone shards, and explicitly relocated merged audits."""
    old = Path(original)
    require(old.is_absolute() and old.parent in inputs, "Episode outside the audited sources")
    for source, destination in roots:
        if old.is_relative_to(source):
            return (destination/old.relative_to(source)).resolve()
    if len(inputs) == 1 and old.parent.name == audit.parent.name and (audit.parent/"manifest.json").is_file():
        return (audit.parent/old.name).resolve()
    return old.resolve()


def analyze(paths, *, roots=(), subset=False):
    roots = sorted(((old, new.resolve()) for old,new in roots), key=lambda pair:-len(pair[0].parts))
    require(all(old.is_absolute() for old,new in roots) and len(set(old for old,new in roots)) == len(roots),
            "Use distinct absolute source roots")
    protocol, rows, manifests, audit_hashes = None, {}, {}, []
    for path in paths:
        audit = (path/"audit.json" if path.is_dir() else path).resolve(strict=True)
        hashes = {}
        data = _load(audit, hashes)
        audit_hashes.append(hashes[audit.name])
        if protocol is None:
            protocol = data["protocol"]
            edition, method = _protocol(protocol)
        jobs, seeds = data["jobs"], data["seeds"]
        require(protocol == data["protocol"] and data["verified"] is True and not data["errors"]
                and jobs and set(jobs) <= set(JOBS) and seeds and all(type(x) is int and x>=0 for x in seeds)
                and len(seeds) == len(set(seeds)) and data["checked"] == data["planned"] == len(jobs)*len(seeds),
                f"Expected a complete, matching audit: {audit}")
        inputs = {Path(source) for source in data["inputs"]}
        for job, entries in jobs.items():
            require([item["seed"] for item in entries] == seeds, "Wrong audit seed order")
            for item in entries:
                seed = item["seed"]
                key = job, seed
                require(key not in rows and item["verified"] is True and item["status"] == "verified"
                        and item["job"] == job, f"Duplicate or unverified episode {key}")
                folder = _source(item["directory"], audit, inputs, roots)
                if folder.parent not in manifests:
                    manifests[folder.parent] = _load(folder.parent/"manifest.json", {})
                manifest = manifests[folder.parent]
                require(folder.name == f"{job}-{seed}" and manifest["protocol"] == protocol
                        and job in manifest["jobs"] and seed in manifest["seeds"], "Wrong source manifest")
                rows[key] = (folder, item)
    seeds = sorted({s for _,s in rows})
    full = set(rows) == set(product(JOBS, seeds))
    require(rows and (full or subset), "Expected all nine jobs on the same seeds. Use --subset for complete shards.")
    episodes = [_episode(*rows[key], protocol) for key in sorted(rows)]
    return dict(version=protocol["version"], edition=edition, method=method, all_nine=full, hz=HZ,
                audit_sha256=audit_hashes, inputs_rescored=False, physics_executed=False,
                seeds=seeds, episodes=episodes)


def _rows(data):
    for episode in data["episodes"]:
        for body in episode["bodies"]:
            record = dict(version=data["version"], method=data["method"], job=episode["job"],
                          seed=episode["seed"], success=episode["success"], outcome=episode["outcome"],
                          samples=episode["samples"], adjacent_pairs=max(episode["samples"]-1, 0),
                          role=body["role"], name=body["name"], unavailable=episode["unavailable"])
            for unit in ("mm","deg"):
                peak = body[unit]
                for key in ("value","tick0","tick1","phase0","phase1"):
                    record[f"{unit}_{key}"] = peak[key] if peak else None
            yield record


def _maximum(rows, unit):
    if not rows:
        return "—"
    row = max(rows, key=lambda r:r[unit+"_value"])
    return (f"{row[unit+'_value']:.6f}（{row['job']}-{row['seed']}，{row['name']}，"
            f"{row[unit+'_tick0']}→{row[unit+'_tick1']}）")


def document(data):
    records = list(_rows(data))
    episodes = data["episodes"]
    missing = [f"{e['job']}-{e['seed']}" for e in episodes if e["unavailable"]]
    coverage = "九项采用相同种子" if data["all_nine"] else "仅所列已核验分片"
    lines = ["# X650 相邻物理步位姿检查", "",
             f"协议 `{data['version']}`，{coverage}。共 {len(episodes)} 回合，"
             f"{len(episodes)-len(missing)} 回合有动作轨迹。保留原始成败，未重新判分或仿真。", "",
             "位置取世界坐标系中刚体原点或夹爪中心的三维距离，姿态取最短相对转角。"
             "相邻样本相隔 1/120 秒。位置和姿态峰值分别定位，括号内为回合、对象及相邻步。", "",
             "| 范围 | 对象 | 可测记录 | 最大位移 mm | 最大转角 ° |",
             "| --- | --- | ---: | --- | --- |"]
    for job in ("合计", *JOBS):
        for role, title in ACTORS.items():
            selected = [r for r in records if r["role"] == role and (job == "合计" or r["job"] == job)]
            if selected:
                valid = [r for r in selected if not r["unavailable"]]
                lines.append(f"| {job} | {title} | {len(valid)} | {_maximum(valid,'mm')} | {_maximum(valid,'deg')} |")
    lines += ["", "可测记录按回合和对象计数。每颗果实、每盏灯各计一条，即使没有进入该目标的抓取阶段。"
              "各回合分开计算，不跳过转场、补拍或轮次边界。"
              "各项全部对象详见 [bodies.tsv](bodies.tsv)。", "",
              "闭爪前首帧拒绝且未执行动作，无法计算相邻位姿的回合为 " + ("、".join(missing) or "无") + "。"
              "未覆盖预热、最后一次动作执行后的终态、未记录的刚体及真实接触力。", "",
              "本表只供定位异常。侧向原核验的 20 mm 约束只用于机体和夹爪中心，未套用于载荷、邻果或柜门。"
              "峰值小无法证明每帧像素与状态一一对应，峰值大也要结合释放、自由落体和接触过程判断。"]
    return "\n".join(lines)+"\n"


def write(data, output):
    text = document(data)
    encoded = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    records = list(_rows(data))
    output.mkdir(parents=True, exist_ok=False)
    (output/"report.md").write_text(text, encoding="utf-8")
    (output/"continuity.json").write_text(encoded+"\n", encoding="utf-8")
    with (output/"bodies.tsv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", nargs="+", action="extend", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--subset", action="store_true", help="Allow complete audits of a subset of jobs")
    parser.add_argument("--map-root", nargs=2, action="append", type=Path, default=[], metavar=("OLD","NEW"))
    args = parser.parse_args(argv)
    try:
        require(not args.output.exists() and not args.output.is_symlink(), "Use a fresh output directory")
        write(analyze(args.input, roots=args.map_root, subset=args.subset), args.output)
        print(args.output/"report.md")
        return 0
    except (OSError, ValueError, TypeError, KeyError, IndexError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
