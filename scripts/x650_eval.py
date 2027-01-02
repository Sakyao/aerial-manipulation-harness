"""Single entry point for X650 evaluation, monitoring and evidence review."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PATHS = [str(ROOT), str(ROOT/"src"), str(ROOT/"benchmarks/ambench/source/ambench_learn")]
sys.path[:0] = [p for p in PATHS if p not in sys.path]

from ambench_harness.x650.evaluation import plan


def parser():
    cli = argparse.ArgumentParser(description="X650 统一空中操作评测")
    modes = cli.add_subparsers(dest="action", required=True)
    modes.add_parser("list", help="查看评测类型和输入条件")
    for name, help_text in (("plan", "预览工作量，不写文件"), ("run", "在新目录运行一次评测")):
        p = modes.add_parser(name, help=help_text)
        p.add_argument("--suite", choices=[*plan.SUITES, "all"], required=True)
        p.add_argument("--jobs", choices=plan.JOBS, nargs="+")
        p.add_argument("--seed", type=int, nargs="+", required=True)
        p.add_argument("--full-methods", choices=("geometry", "mask"), nargs="+")
        p.add_argument("--stages", choices=plan.PHASES, nargs="+", help="用 list 查看五阶段独立评测支持范围")
        p.add_argument("--perception", choices=plan.PERCEPTION, nargs="+", help="近景指点，或附加分割")
        p.add_argument("--stage-methods", choices=plan.STAGE_METHODS, nargs="+", help="独立操作的抓取方法")
        p.add_argument("--grounding", choices=plan.CALLS, nargs="+")
        p.add_argument("--industrial-layout", choices=("seeded", "fixed"))
        p.add_argument("--recovery-modes", choices=("depth", "vlm"), nargs="+")
        p.add_argument("--physics-device", choices=plan.physics_device.WORKER_DEVICES, default=plan.physics_device.DEFAULT)
        if name == "plan":
            continue
        p.add_argument("--output", required=True, type=Path)
        p.add_argument("--gpu", type=int, nargs="+", required=True)
        p.add_argument("--per-gpu", type=int, default=4, help="单卡并发上限，实际根据余量确定")
        p.add_argument("--kit-roots", type=Path, nargs="+", help="独立 Kit 缓存，默认按并发上限在输出目录下创建")
        p.add_argument("--arc-solver", type=Path, default=os.getenv("X650_ARC_BUILD"))
        p.add_argument("--min-disk-gib", type=float, default=12.)
        p.add_argument("--model", type=Path, default=os.getenv("QWEN"))
        p.add_argument("--sam", type=Path)
        p.add_argument("--model-gpu", type=int)
        p.add_argument("--allow-model-swap", action="store_true", help="仅自主评测，起飞前允许交换模型和仿真卡")
        p.add_argument("--resource-wait-s", type=float, default=180., help="每次启动模型前等待资源的秒数")
        p.add_argument("--share-idle-model-gpu", action="store_true",
                       help="纯仿真步骤可使用已释放的模型卡，仍受跨队列资源检查")
        p.add_argument("--video", action="store_true", help="为自主评测和受扰恢复保留视频")
    for name, help_text in (("status", "只读查看进度"), ("verify", "使用原裁判离线复核"),
                            ("report", "检查完整性并汇总各任务")):
        p = modes.add_parser(name, help=help_text)
        p.add_argument("--input", type=Path, required=True)
        if name == "report":
            p.add_argument("--output", type=Path, help="可选，写入新目录")
            p.add_argument("--pair", type=Path, help="与同种子、同任务的另一份辅助整单或独立抓取批次配对")
    return cli


def save(file, data):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(file)


def invoke(cmd, log=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([*PATHS, *filter(None, [env.get("PYTHONPATH")])])
    subprocess.run([sys.executable, "-uB", "-m", *cmd], env=env, cwd=ROOT, check=True,
                   stdout=log, stderr=subprocess.STDOUT if log else None)


def model_reservation(root, step, opts):
    """The autonomy runner handles its own pre-flight reservation and optional swap."""
    kind = step["kind"]
    if kind not in ("points", "masks") and not (kind == "recovery" and plan.needs_vlm(step)):
        return nullcontext()
    from scripts.x650_parallel import model_slot
    return model_slot(root, opts["model_gpu"], opts["gpu"],
                      min_free_mib=21800 if kind == "masks" else 19500,
                      min_ram_gib={"points":20, "masks":22, "recovery":30}[kind],
                      min_disk_gib=max(8, opts["min_disk_gib"]), wait_s=opts["resource_wait_s"])


def show_plan(steps, device):
    print("PhysX", device, flush=True)
    for step in steps:
        unit = "目标" if step["kind"] in ("prepare", "stage", "points", "masks") else "单"
        print(step["name"], str(step["count"])+unit, ",".join(step["jobs"]), ",".join(step["methods"]),
              step.get("layout", ""), "seeds", *step["seeds"], flush=True)


def execute(args, selection, steps):
    root = args.output.resolve()
    plan.require(not root.exists() and not args.output.is_symlink(), "请使用新目录，禁止覆盖或重复启动")
    opts = plan.runtime(args, steps, root)
    root.mkdir(parents=True, exist_ok=False)
    (root/"logs").mkdir()
    save(root/"evaluation.json", dict(selection=selection, runtime=opts, steps=steps))

    def state(status, current=None, code=None):
        save(root/"state.json", dict(status=status, current=current, completed=completed, pid=os.getpid(),
                                    updated=datetime.now(timezone.utc).isoformat(), exit_code=code))

    completed = []
    for step in steps:
        name = step["name"]
        state("starting", name)
        log = root/"logs"/(name+".log")
        print("启动", name, log, flush=True)
        try:
            with log.open("x") as stream, model_reservation(root, step, opts):
                state("running", name)
                invoke(plan.launch(root, step, opts), stream)
        except (KeyboardInterrupt, Exception) as exc:
            state("stopped", name, getattr(exc, "returncode", 1))
            print("已停止，未重试。请检查", log, file=sys.stderr)
            raise
        completed.append(name)
    state("finished", code=0)
    print("所有执行步骤已结束", root, flush=True)


def review(args):
    from ambench_harness.x650.evaluation import results
    root = args.input.resolve()
    steps, device = results.registration(root)
    if args.action == "status":
        return results.status(root, steps)
    report = results.collect(root, steps, device)
    if args.action == "verify":
        with TemporaryDirectory(prefix="x650-review-") as scratch:
            for step in steps:
                for cmd in plan.verification(root, step, Path(scratch)):
                    invoke(cmd)
                results.check_recomputed(root, step, Path(scratch))
        print("离线复核通过", root)
    else:
        if args.pair:
            results.attach_pair(report, args.pair.resolve())
        results.publish(report, args.output)
    return 0


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.action == "list":
            for name, description in plan.SUITES.items():
                print(name, description)
            print("all 运行已接入的专项及两类完整任务，分开计分")
            for n, (key, stage) in enumerate(plan.PHASES.items(), 1):
                print(n, key, stage.title, "已接入", stage.available or "无", "待接入", stage.missing)
        elif args.action in ("plan", "run"):
            selection = plan.selection(args)
            steps = plan.matrix(**selection)
            show_plan(steps, args.physics_device)
            if args.action == "run":
                execute(args, selection, steps)
        else:
            return review(args)
    except (ValueError, OSError, TypeError, KeyError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
