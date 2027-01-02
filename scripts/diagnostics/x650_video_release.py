"""Release nine unmodified X650 overview MP4s after re-auditing the frozen main matrix.

build --input KITCHEN AGRICULTURE A3 INDUSTRY --output NEW [--map-root OLD LOCAL]
verify --input NEW [--source KITCHEN AGRICULTURE A3 INDUSTRY] [--map-root OLD LOCAL]
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

import numpy as np

if not __package__:
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root/"src"), str(root/"benchmarks/ambench/source/ambench_learn")]

from scripts import export_x650_benchmark as export
from ambench_harness.x650 import benchmark, high_lamp

batch = export.batch
HZ, FPS = batch.check_l1.HZ, batch.check_l1.FPS
VERSION = "x650-success-originals"
SHARD = r"(?:[KAI][123]-[0-9]+|geometry-[KAI]3?-[0-9]+-[0-9]+)"
REQUIRE = export._require
SUCCESS = dict.fromkeys(export.JOBS, "delivery_success")
SUCCESS.update(I1="lamp_recovered", I2="lamp_installed", I3="lamp_exchanged")


def _digest(file):
    REQUIRE(file.is_file() and not file.is_symlink(), f"Missing or linked file: {file.name}")
    with file.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n"


def _mappings(archives, pairs):
    """Infer an exact old-shard to local-shard mapping only for a matching standalone manifest."""
    mapping = {old:new.resolve() for old,new in pairs}
    REQUIRE(len(mapping) == len(pairs) and all(p.is_absolute() for p in mapping), "Invalid map roots")
    for audit in archives:
        data = export._load(audit)
        REQUIRE(data["verified"] is True and data["checked"] == data["planned"] and not data["errors"],
                "Every input audit must be complete")
        if len(data["inputs"]) != 1:
            continue
        old = Path(data["inputs"][0])
        root = audit.parent
        if (old.name == root.name and old.is_absolute() and (root/"manifest.json").is_file()
                and not any(old.is_relative_to(k) for k in mapping)):
            plan = batch._manifest(root)
            REQUIRE(plan["jobs"] == list(data["jobs"]) and plan["seeds"] == data["seeds"],
                    "Auto mapping requires an exact shard plan")
            mapping[old] = root
    return sorted(mapping.items(), key=lambda item:-len(item[0].parts))


def _archive(path):
    path = Path(path)
    return (path/"audit.json" if path.is_dir() else path).resolve(strict=True)


def _main_result(folder, job, seed):
    # Check this even for unsuccessful rows. A variant could otherwise change the selected seed.
    data = export._load(folder/"result.json")
    REQUIRE(data["edition"] == data["edition_evidence"]["edition"] == benchmark.VERSIONS["geometry"]
            and all(data.get(k) == v for k, v in benchmark._labels("geometry").items())
            and data.get("perception") == benchmark.cloud_execution.PERCEPTION
            and "handoff" not in data, "Expected measured geometry")
    REQUIRE("physics_study" not in data and "physics_sha256" not in data
            and data["engine"] == "isaac_lab_physx" and data["controller"] == "arc_nmpc"
            and data["fast_control"] is True and data["nmpc"]["interface"] == "native"
            and data["retries"] == 0 and data["job"] == job and data["seed"] == seed,
            "Unexpected control or study variant")
    return data


def _sources(inputs, pairs):
    archives = [_archive(path) for path in inputs]
    maps = _mappings(archives,pairs)
    digests = {}
    rows = export.collect(archives, maps, partial=False, digests=digests)
    export.summarize(rows, partial=False)
    REQUIRE(batch.PROTOCOL == benchmark.protocol(), "Expected the active X650 main protocol")
    # Derive shard labels from the recorded source, never the local name after relocation.
    roots = {}
    for audit in archives:
        for raw in export._load(audit)["inputs"]:
            key = audit, export._mapped(raw, maps)
            REQUIRE(key not in roots, "Ambiguous archived source")
            roots[key] = Path(raw).name
    ledger, selected = [], {}
    for row in rows:
        job, seed = row["job"], row["seed"]
        folder = Path(row["directory"])
        REQUIRE(folder.name == f"{job}-{seed}" and folder.resolve() == folder and row["status"] == "verified"
                and type(row["success"]) is bool, "Invalid source episode")
        REQUIRE(_main_result(folder, job, seed)["success"] is row["success"], "Changed source result")
        audit = Path(row["audit"])
        plan = folder.parent/"manifest.json"
        REQUIRE(_digest(audit) == digests[str(audit)], "Source audit changed during verification")
        # Use the protocol and provenance digests instead of exposing absolute machine paths.
        source = dict(audit_sha256=digests[str(audit)], manifest_sha256=_digest(plan))
        label = roots[audit,folder.parent]
        if re.fullmatch(SHARD, label):
            source["shard"] = label
        ledger.append(dict(job=job,seed=seed,success=row["success"],source=source))
        if row["success"] and (job not in selected or seed < selected[job]["seed"]):
            selected[job] = row
    missing = {j:dict(Counter(r["outcome"] for r in rows if r["job"] == j))
               for j in export.JOBS if j not in selected}
    REQUIRE(not missing, f"No successful full delivery in seeds {export.SEEDS[0]}–{export.SEEDS[-1]}. Outcomes by job: {missing}")
    _selection(ledger)
    return ledger, selected


def _selection(ledger):
    REQUIRE(Counter((r["job"],r["seed"]) for r in ledger) == Counter(export.GRID),
            "Expected exactly one main-arm record per job and seed")
    chosen = {}
    for r in ledger:
        source = r["source"]
        REQUIRE(set(r) == {"job","seed","success","source"} and type(r["seed"]) is int
                and type(r["success"]) is bool and set(source) <= {"audit_sha256","manifest_sha256","shard"}
                and all(re.fullmatch(r"[a-f0-9]{64}",source[k]) for k in ("audit_sha256","manifest_sha256"))
                and ("shard" not in source or re.fullmatch(SHARD,source["shard"])),
                "Invalid provenance")
        job = r["job"]
        if r["success"] and (job not in chosen or r["seed"] < chosen[job]["seed"]):
            chosen[job] = r
    REQUIRE(set(chosen) == set(export.JOBS), "At least one task lacks a successful full delivery")
    return chosen


def _evidence(folder, job, seed):
    names = {"case.json","result.json","video_ticks.csv","settle.json","nmpc.csv"}
    layer = f"{high_lamp.VERSION}-{job}-{seed}" if job in batch.LAMPS else f"{job}_native_{seed}"
    names.update({layer+".json", layer+".usda"})
    if batch.top_entry(job):
        names.update({f"{job}_native_{seed}.json","states.csv","flight.csv","wrist.npz","grasp.json"})
        REQUIRE(export._load(folder/"result.json")["observation_count"] == 1,
                "Expected one exposure per grasp")
        if (folder/"control_inputs.npz").exists():
            names.add("control_inputs.npz")
    else:
        names.update({"scene.json","states.npz","observations.json"})
        for i in range(1,export.TARGETS[job]+1):
            names.add(f"wrist_{i}.npz")
            REQUIRE(not (folder/f"wrist_{i}_second.npz").exists(), "Unexpected second exposure")
    return sorted(names)


def _clock(folder, data):
    """Check the time axes in addition to the original replay's full FFmpeg frame/PTS audit."""
    n = data["ticks"]
    REQUIRE(type(n) is int and n > 0 and data["hz"] == HZ == 120 and data["video_fps"] == FPS == 24
            and data["seconds"] == n/HZ and data["nmpc"]["solves"] == HZ+n
            and data["nmpc"]["failures"] == 0, "Unexpected control timeline")
    ticks = np.arange(0,n,HZ//FPS)
    REQUIRE(data["video_frames"] == len(ticks), "Frame count mismatch")
    stamps = batch.check_l1._csv(folder/"video_ticks.csv","physics_tick",len(ticks))
    REQUIRE(np.array_equal(stamps[:,0],ticks), "Missing or shifted video tick")
    if batch.top_entry(data["job"]):
        clocks = [np.loadtxt(folder/name, delimiter=",",skiprows=1,usecols=0,ndmin=1)
                  for name in ("states.csv","flight.csv")]
    else:
        with np.load(folder/"states.npz",allow_pickle=False) as series:
            clocks = [series["t"]]
    for times in clocks:
        batch.check_l1._timeline("action sample time",times,np.arange(n)/HZ,1.e-8)
    last = int(ticks[-1])
    return dict(action_ticks=n, control_hz=HZ, action_seconds=n/HZ, pre_video_settle_ticks=HZ,
                first_action_tick=0, last_action_tick=n-1, last_state_s=(n-1)/HZ,
                video_frames=len(ticks), fps=FPS, first_frame_tick=0, last_frame_tick=last,
                last_frame_s=last/HZ, action_ticks_after_last_frame=n-1-last,
                nominal_playback_s=len(ticks)/FPS)


def _entry(folder, row, source):
    """Build the same record from a full source or one reassembled local clip."""
    job, seed = row["job"],row["seed"]
    data = _main_result(folder, job, seed)
    message = "Selected success has incomplete evidence"
    message += f": {job}-{seed}, video={row['video_status']}, warnings={row['warnings']}"
    expected = SUCCESS[job]
    REQUIRE(row["success"] is True and data["success"] is True and row["outcome"] == data["outcome"] == expected
            and row["video_requested"] is True and row["video_status"] == "verified" and not row["warnings"]
            and row["entered"] == row["grasped"] == row["targets"] == export.TARGETS[job], message)
    tag = f"{job}-{seed}"
    video = folder/"overview.mp4"
    evidence = {f"evidence/{tag}/{name}":_digest(folder/name) for name in _evidence(folder,job,seed)}
    return dict(job=job,seed=seed,source=source,source_video=tag+"/overview.mp4",
                success=True,outcome=row["outcome"],targets=row["targets"],file=tag+".mp4",
                sha256=_digest(video),bytes=video.stat().st_size,evidence=evidence,**_clock(folder,data))


def _plan(inputs,pairs):
    ledger,selected = _sources(inputs,pairs)
    chosen = _selection(ledger)
    folders = {j:Path(r["directory"]) for j,r in selected.items()}
    clips = [_entry(folders[j],selected[j],chosen[j]["source"]) for j in export.JOBS]
    return dict(format=VERSION,protocol=batch.PROTOCOL,selection="minimum_successful_seed",
                ledger=ledger,clips=clips),folders


def _readme(clips):
    seeds = f"{export.SEEDS[0]} 至 {export.SEEDS[-1]}"
    command = 'python -m scripts.diagnostics.x650_video_release verify'
    lines = ["# X650 九项连续任务成功原片", "",
             f"九个 MP4 可直接播放。每项固定取主组 {seeds} 中完整任务成功的最小种子。"
             "原始 overview.mp4 仅改文件名，逐字节复制，不拼接、不转码、不补帧。精选成功示例不能代表成功率。", "",
             "服务器 Isaac Lab 与 PhysX 仿真，X650 倾转机型，原生 ARC 类非线性控制，"
             "使用腕部深度、指定实例掩码与几何抓取，后续动作为任务专家技能。没有失败重抓。"
             "K3 包括推门，A3 连续采三果，I3 拆旧灯并换新灯。", "",
             "| 任务 | 原片 | 动作步数 | 动作时长（秒） | 帧数 | 末帧时刻（秒） | 名义播放时长（秒） |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for c in clips:
        name = c["file"]
        lines.append(f"| {c['job']} {export.NAMES[c['job']]} | [{name}]({name}) | {c['action_ticks']} | "
                     f"{c['action_seconds']:.6f} | {c['video_frames']} | {c['last_frame_s']:.6f} | "
                     f"{c['nominal_playback_s']:.6f} |")
    lines += ["", "## 原片覆盖范围", "",
              "每段从动作第 0 步开始。开头 120 步、一秒的稳定过程和启动加载未录入。"
              "控制和物理为 120 Hz，概览录像为 24 fps，每 5 个控制步取一次动作执行前的图像。"
              "若动作步数为 N，日志时刻从 0 到 (N−1)/120 秒，动作时长为 N/120 秒。"
              "末帧之后还可能有 0 至 4 行状态样本，最后一次物理步之后没有额外终态帧。"
              "名义播放时长是帧数除以 24，可能略长于动作时长。", "",
              "逐帧核验了帧序号、显示时间戳与 video_ticks.csv，复算了轨迹、控制时钟、阶段及全程判据。"
              "这些检查可以发现缺帧和时间跳跃。它们无法单独证明每帧像素对应的物理状态、"
              "排除原始归档形成前的等时长替换，也不测量真实接触力或真机能力。", "",
              "## 复验", "",
              "在具备项目源码、离线依赖和 FFmpeg 的复核环境，从项目根目录执行。"
              "VIDEO_DIR 指向本目录。", "",
              "```bash", command+' --input "$VIDEO_DIR"', "```", "",
              "manifest.json 列出完整成功布尔表、原始审计和分片清单摘要、片源相对路径、各文件摘要与时间范围。"
              "evidence 保留精选回合的必要原始数据。SHA256SUMS 覆盖除自身外的所有文件。"
              "校验和用于发现改动，不提供签名认证。独立复验重判九条精选回合，其余回合按清单核对选样。"
              "如需重判全批次并逐字节比对片源，可在命令后追加 --source 和各主组分片目录。"]
    lines[2:2] = ["厨房使用肉罐，工业共用卷帘门上方的高位灯座。I1 拆旧回收，I2 装新，I3 连续换灯。", ""]
    return "\n".join(lines)+"\n"


def _inventory(root):
    names = []
    for path in root.rglob("*"):
        REQUIRE(not path.is_symlink(), "Links are not permitted in the video package")
        if path.is_dir():
            continue
        REQUIRE(path.is_file(), "Unexpected non-file member")
        names.append(path.relative_to(root).as_posix())
    return set(names)


def _sums(root,names):
    return "".join(f"{_digest(root/n)}  {n}\n" for n in sorted(names))


def verify(root, sources=None, pairs=()):
    with benchmark.audit_context("geometry"):
        return _verify(root, sources, pairs)


def _verify(root, sources, pairs):
    """Reconstruct each original episode privately and invoke the canonical physical and video checks."""
    REQUIRE(root.is_dir() and not root.is_symlink(), "Expected a regular package directory")
    names = _inventory(root)
    REQUIRE({"manifest.json","README.md","SHA256SUMS"} <= names, "Incomplete video package")
    REQUIRE((root/"SHA256SUMS").read_bytes() == _sums(root,names-{"SHA256SUMS"}).encode(),
            "Package checksum mismatch")
    meta = export._load(root/"manifest.json")
    REQUIRE(meta["format"] == VERSION and meta["protocol"] == batch.PROTOCOL
            and batch.PROTOCOL["version"] == benchmark.VERSIONS["geometry"] and meta["selection"] == "minimum_successful_seed",
            "Unexpected video package version")
    chosen = _selection(meta["ledger"])
    accepted = {"manifest.json","README.md","SHA256SUMS"}
    rebuilt = []
    with TemporaryDirectory(prefix="x650-verify-") as temp:
        for job in export.JOBS:
            sample = chosen[job]
            seed = sample["seed"]
            tag = f"{job}-{seed}"
            dest = Path(temp)/tag
            dest.mkdir()
            evidence = root/"evidence"/tag
            for name in _evidence(evidence,job,seed):
                key = f"evidence/{tag}/{name}"
                REQUIRE(key in names,"Missing episode evidence")
                accepted.add(key)
                copyfile(root/key,dest/name)
            REQUIRE(tag+".mp4" in names,"Missing selected video")
            accepted.add(tag+".mp4")
            copyfile(root/(tag+".mp4"),dest/"overview.mp4")
            replay = batch._replay(dest,job,seed,True)
            row = export._episode(dest,dict(replay,video_requested=True))
            rebuilt.append(_entry(dest,row,sample["source"]))
    REQUIRE(accepted == names, "Unlisted files in package")
    REQUIRE(_json(dict(format=VERSION,protocol=batch.PROTOCOL,selection="minimum_successful_seed",
                       ledger=meta["ledger"],clips=rebuilt)) == _json(meta), "Replayed clip metadata differs")
    REQUIRE((root/"README.md").read_bytes() == _readme(rebuilt).encode(), "Changed coverage documentation")
    if sources:
        source_plan,_ = _plan(sources,pairs)
        REQUIRE(_json(source_plan) == _json(meta), "Original main matrix or bytes differ")
    return [r["file"] for r in rebuilt]


def build(inputs,output,pairs=()):
    with benchmark.audit_context("geometry"):
        return _build(inputs,output,pairs)


def _build(inputs,output,pairs):
    REQUIRE(not os.path.lexists(output), "Choose a new video directory")
    plan,folders = _plan(inputs,pairs)
    target = output.resolve()
    REQUIRE(not any(target.is_relative_to(f.parent) for f in folders.values()),
            "Keep deliverables outside the source archives")
    target.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".x650-release-",dir=target.parent) as temp:
        stage = Path(temp)/"release"
        stage.mkdir()
        for c in plan["clips"]:
            folder = folders[c["job"]]
            dest = stage/c["file"]
            copyfile(folder/"overview.mp4",dest)
            REQUIRE(_digest(dest) == c["sha256"],"Source video changed during copy")
            for name,digest in c["evidence"].items():
                dest = stage/name
                dest.parent.mkdir(parents=True,exist_ok=True)
                copyfile(folder/dest.name,dest)
                REQUIRE(_digest(dest) == digest,"Source evidence changed during copy")
        (stage/"manifest.json").write_text(_json(plan),encoding="utf8")
        (stage/"README.md").write_text(_readme(plan["clips"]),encoding="utf8")
        (stage/"SHA256SUMS").write_text(_sums(stage,_inventory(stage)),encoding="ascii")
        files = _verify(stage,None,())
        REQUIRE(not os.path.lexists(target),"Output appeared while building")
        stage.rename(target)
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode",required=True)
    launch,check = modes.add_parser("build"),modes.add_parser("verify")
    launch.add_argument("--input",type=Path,nargs="+",required=True,action="extend")
    launch.add_argument("--output",type=Path,required=True)
    check.add_argument("--input",type=Path,required=True)
    check.add_argument("--source",type=Path,nargs="+",action="extend")
    for sub in (launch,check):
        sub.add_argument("--map-root",type=Path,nargs=2,action="append",default=[],metavar=("OLD","LOCAL"))
    args = parser.parse_args(argv)
    try:
        if args.mode == "build":
            files = build(args.input,args.output,args.map_root)
        else:
            REQUIRE(not args.map_root or args.source, "Mapping is only used with source archives")
            files = verify(args.input,args.source,args.map_root)
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(verified=True,files=files),indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
