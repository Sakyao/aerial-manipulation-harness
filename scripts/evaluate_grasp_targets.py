"""V5 single-attempt Geometry Search, with an independent reset for every target."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import random
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in
                ("src", "platforms/amg", "benchmarks/ambench/source/ambench",
                 "benchmarks/ambench/source/ambench_learn", "external/native-policy-deps")]

from ambench_harness import gpu_session, grasp_eval, unified
from ambench_harness.cli import _load_config
from ambench_harness.tools.backends import DEFAULT_GEOMETRY_PROFILE
from ambench_harness.unified import assembly, missions
from ambench_harness.unified.scene import build

PROFILE = DEFAULT_GEOMETRY_PROFILE
JOBS = tuple(missions.JOBS)
NAMES = ("岛台搬罐", "开架取罐", "推门取罐", "分拣台搬果", "单果采摘", "三果采摘",
         "毛坯搬运", "抓定位销", "抓工件和定位销")
ORDER = ("A3", "I3", "K1", "A1", "I1", "K2", "A2", "I2", "K3")
STAGE = dict(stages=["grasp"], motion={}, grasp_retries=0, source=None)


def targets(case):
    """Each task uses its own full layout, not an A2 or I2 substitute."""
    paths = case.get("assembly_steps", case.get("targets", [case["target"]]))
    for i, path in enumerate(paths):
        c = dict(case, id=f"{case['id']}-t{i+1}", target=path, target_index=i+1,
                 group_id=case["id"])
        if case["job"] == "A3":
            station = missions.observation_station(case["inspection_lanes"][i])
            xyz = case["layout"][path.split("/")[-1]][:3]
            c["tool_offset_m"] = [v - x for v, x in zip(station, xyz, strict=True)]
        elif case["job"] == "I3" and path == assembly.PIN:
            c["task"] = "pin"
            order = missions.order_for(c)
            c.update(operation=order.operation, instruction=order.instruction)
            c.update(assembly.pin_start())
        yield c


def plan(master):
    # Draw before observing any grasp scores. No reuse of V5 development seeds.
    draws = iter(random.Random(master).sample(range(100_000, 1_000_000_000), 10 * len(JOBS)))
    return [unified.build_cases(dict(mission="work_order", jobs=[job], seeds=[next(draws)]))[0]
            for _ in range(10) for job in ORDER]


def save_text(path, text):
    tmp = path.with_suffix(".part")
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(path)


def report(root, cases, scores):
    finished = len(scores) == sum(len(list(targets(c))) for c in cases)
    valid = [s for s in scores if s["valid"]]
    rows = {s["id"]: s for s in valid}
    complete = finished and len(valid) == len(scores)
    status = "全部完成" if complete else "已结束，有无效样本" if finished else "运行中"
    lines = [f"V5 新版 Geometry Search | Isaac Lab | {status}",
             f"仅抓取，每个目标一次，重试关闭。已处理 {len(scores)}/120 个目标，有效 {len(valid)} 个。",
             "按规定方向取出至少 10 cm 并连续夹稳至少 0.5 s 才通过。每组所有目标分别通过才算整组通过。",
             "各目标独立复位，共用该组原始布局。A3 三颗黄果、I3 工件与销均逐个实测。未测运输、放置、撤离或装配。",
             "K3 先执行推门。I2 和 I3 的供销位置固定，不同种子不代表不同的销抓取位姿。", ""]
    total = passed = 0
    for job, name in zip(JOBS, NAMES, strict=True):
        sets = [list(targets(c)) for c in cases if c["job"] == job]
        groups = [g for g in sets if all(c["id"] in rows for c in g)]
        wins = sum(all(rows[c["id"]]["success"] for c in g) for g in groups)
        total += len(groups)
        passed += wins
        by_job = [s for s in valid if s["job"] == job]
        suffix = ""
        labels = {"A3": ["第一果", "第二果", "第三果"], "I3": ["工件", "定位销"]}
        for i, label in enumerate(labels.get(job, []), 1):
            batch = [s for s in by_job if s["index"] == i]
            suffix += f"  {label} {sum(s['success'] for s in batch)}/{len(batch)}"
        lines.append(f"{job} {name}  整组 {wins}/{len(groups)}  逐目标 "
                     f"{sum(s['success'] for s in by_job)}/{len(by_job)}{suffix}")
    lines += ["", f"整组通过 {passed}/{total}，逐目标抓稳 {sum(s['success'] for s in valid)}/{len(valid)}。",
              "分母只包含已完成的有效记录。0/0 代表暂无样本。"]
    if complete:
        lines.append(f"整组成功率 {passed/total:.1%}，逐目标成功率 {sum(s['success'] for s in valid)/len(valid):.1%}。")
    lines += ["", "未通过的目标及无效记录"]
    lines += [f"{s['id']}  {s['target']}  {s['outcome']}" + ("" if s["valid"] else "（无效，未计分）")
              for s in scores if not s["valid"] or not s["success"]]
    text = "\n".join(lines)
    gpu_session.save(root / "scores.json", dict(status=status, valid=len(valid), complete=complete,
                     group_pass=passed, group_n=total, scores=scores,
                     outcomes=dict(Counter(s["outcome"] for s in scores))))
    save_text(root / "progress.txt", text)
    if finished:
        save_text(root / "results.txt", text)
    return complete


def run_group(root, case, cfg, args, scores, cases):
    folder = root / case["id"]
    folder.mkdir()
    room = build((ROOT / "benchmarks/air_vla").resolve(), folder, [case])
    config = dict(cfg, unified_root=str(folder))
    pieces = list(targets(case))
    gpu_session.save(folder / "manifest.json", dict(
        cases=pieces, source_case=case, room=room, methods=["geometry"], geometry_profile=PROFILE,
        stage_eval=STAGE, success_protocol=missions.PROTOCOL, benchmark=unified.NAME,
        platform="fa_hexa", controller="mpc", run_type="single_attempt", video=False,
        task_catalogue=args.session["catalogue"], session=args.session, physics_hz=unified.HZ,
        grasp_mpc_hz=unified.HZ, independent_targets=True))
    references, trials = [], []
    for c in pieces:
        print(datetime.now(timezone.utc).isoformat(), "START", c["id"], c["target"], flush=True)
        if gpu_session.ready() != args.session:
            raise RuntimeError("The resident code or session changed")
        directory = folder / c["id"]
        directory.mkdir()
        ref = directory / "reference"
        capture = grasp_eval.run_trial(ref, ref, c, "capture", config, args)
        references.append(capture)
        row = capture
        if capture["outcome"] == "reference_ready":
            row = grasp_eval.run_trial(directory / "geometry", ref, c, "geometry", config, args)
            trials.append(row)
        if row.get("infrastructure_error"):
            raise RuntimeError(f"Simulator error at {c['id']}: {row['outcome']}")
        valid = row["method"] == "geometry" and row["outcome"] not in grasp_eval.INCOMPLETE
        if valid:
            if (row["target"] != c["target"] or row.get("attempts") or row.get("cycles")
                    or row.get("evaluated_stages") != ["grasp"]
                    or row.get("diagnostics", {}).get("geometry_profile") != PROFILE):
                raise RuntimeError(f"Wrong grasp protocol at {c['id']}")
            if row["success"] and not (row["stages"]["grasp"] and row["close_commanded"]
                                       and row["max_extraction_m"] >= .10 and row["continuous_hold_s"] >= .5-1e-9):
                raise RuntimeError("Invalid physical hold")
        scores.append(dict(id=c["id"], job=c["job"], seed=c["seed"], index=c["target_index"],
                           target=c["target"], valid=valid, success=row["success"] if valid else None,
                           outcome=row["outcome"], travel_m=row.get("max_extraction_m"),
                           hold_s=row.get("continuous_hold_s"), trajectory_sha256=row.get("trajectory_sha256")))
        report(root, cases, scores)
        gpu_session.save(folder / "results.json", dict(references=references, trials=trials,
                                                       run_type="single_attempt"))
        print(f"DONE {len(scores)}/120", c["id"], row["outcome"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--master-seed", type=int, default=20261229)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cases = plan(args.master_seed)
    jobs = [t for c in cases for t in targets(c)]
    if len(set(c["seed"] for c in cases)) != 90 or len(set(t["id"] for t in jobs)) != 120:
        raise ValueError("Expected 90 distinct seeds and 120 distinct targets")
    cfg = _load_config(ROOT / "configs/ambench-lemon-grasp.json", None, None, controller="mpc")
    cfg.update(benchmark=unified.NAME, stage_eval=STAGE, plugins=[])
    cfg["backends"]["geometry"]["profile"] = PROFILE
    print(f"master={args.master_seed} profile={PROFILE} retries=0 groups={len(cases)} targets={len(jobs)}",
          Counter(t["job"] for t in jobs), flush=True)
    if args.dry_run:
        return 0
    if args.gpu < 0 or args.output_dir is None:
        parser.error("Expected GPU index and a fresh output directory")
    os.environ["CUDA_VISIBLE_DEVICES"] = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    args.session = gpu_session.ready()
    args.worker_timeout, args.duration, args.resident, args.video = 1800., 18., True, False
    args.policy_url = args.finetuned_policy_url = None
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    scores = []
    gpu_session.save(root / "plan.json", dict(master_seed=args.master_seed, cases=cases, targets=jobs,
                     profile=PROFILE, stages=STAGE, session=args.session,
                     script_sha256=sha256(Path(__file__).read_bytes()).hexdigest()))
    report(root, cases, scores)
    try:
        for case in cases:
            run_group(root, case, cfg, args, scores, cases)
    except Exception:
        save_text(root / "error.txt", traceback.format_exc())
        raise
    complete = report(root, cases, scores)
    print((root / "results.txt").read_text(), flush=True)
    return 0 if complete else 2


if __name__ == "__main__":
    sys.exit(main())
