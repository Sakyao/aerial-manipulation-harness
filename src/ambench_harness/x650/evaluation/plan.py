"""Public X650 evaluation matrix. No simulator, policy or model imports."""
from itertools import product
from math import isfinite
from pathlib import Path

from .. import agent_tools, physics_device
from . import frozen_perception
from .phases import PHASES, unavailable

JOBS = tuple(scene + str(i) for scene in "KAI" for i in range(1, 4))
RECOVERY_JOBS = ("K1", "A1")
SUITES = {
    "full": "九任务完整流程 · 辅助输入，抓姿工具可选",
    "stage": "按 Harness 五阶段选测 · 具体支持范围见下表",
    "autonomy": "九任务自主决策 · 工单与腕部观测，VLM + Harness",
    "recovery": "K1、A1 受扰恢复 · 正常/受扰 × 单次/反馈",
}
STAGE_METHODS = ("stable", "midpoint", "cloud", "surface", "pointed", "segmented")
PERCEPTION = ("pointing", "segmentation")
RGB = {"surface", "pointed", "segmented"}
CALLS = {"joint": 6, "roles": 10, "dynamic": agent_tools.MAX_CALLS}
VIEW_METHODS = {"search": tuple(m+suffix for suffix in ("", "@mirror")
                                 for m in ("frontier", "sweep", "arc_frontier", "dynamic")),
                "navigation": tuple(m+suffix for suffix in ("", "@30", "@60")
                                    for m in ("nominal", "cautious", "arc_astar", "arc_spline", "dynamic"))}
MODEL_LIMIT = 512
RECOVERY_BUDGETS = {"depth": 0, "vlm": 1, "dynamic": agent_tools.MAX_CALLS}
RESPONSES = ("single", "feedback")
CONDITIONS = ("nominal", "interrupted")


def uses_arc_planner(methods):
    return any(m.partition("@")[0].startswith("arc_") for m in methods)


def dynamic_view(method):
    return method.partition("@")[0] == "dynamic"


def targets(job):
    """Public work-order cardinality. This never reaches the tested policy."""
    return {"A3": 3, "I3": 2}.get(job, 1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(values, allowed=None):
    return (values and len(values) == len(set(values))
            and (allowed is None or set(values) <= set(allowed)))


def matrix(suite, jobs, seeds, full_methods=("geometry",), stage_methods=None,
           grounding=("joint", "roles"), recovery_modes=("depth",), layout="seeded",
           stages=None, perception=("pointing",), transport=None, search_methods=None, navigation_methods=None):
    """Build the registered evaluation steps, including non-scoring dependencies."""
    require(suite in (*SUITES, "all"), "未知评测类型")
    if stages is None:
        require(suite != "stage", "请用 --stages 指定阶段。使用 list 查看支持范围")
        stages = ("perception", "operation", "recovery") if suite == "all" else (
            ("recovery",) if suite == "recovery" else ())
    else:
        require(suite in ("stage", "all") and unique(stages, PHASES), "阶段名无效或重复")
    missing = unavailable(stages)
    require(not missing, "以下阶段尚未接入独立评测，未启动任何实验：" + "、".join(missing))
    only_recovery = suite != "all" and set(stages) == {"recovery"}
    jobs = list(jobs if jobs is not None else RECOVERY_JOBS if only_recovery else JOBS)
    if stage_methods is None:
        stage_methods = ("stable",)
        if {"operation", "perception"} <= set(stages):
            stage_methods += ("surface",)
            if "segmentation" in perception:
                stage_methods += ("segmented",)
    require(unique(jobs, JOBS), "任务名无效或重复")
    require(unique(seeds) and all(type(s) is int and s >= 0 for s in seeds), "种子须为不重复的非负整数")
    require(unique(full_methods, {"geometry", "mask"}) and unique(stage_methods, STAGE_METHODS)
            and unique(perception, PERCEPTION)
            and unique(grounding, CALLS) and unique(recovery_modes, RECOVERY_BUDGETS)
            and layout in ("seeded", "fixed"), "方法或工位设置无效或重复")
    for phase, choices in (("search", search_methods), ("navigation", navigation_methods)):
        require(choices is None or phase in stages and unique(choices, VIEW_METHODS[phase]),
                f"{phase} 方法与阶段不匹配")
    steps = []

    def add(kind, name, methods, tasks=jobs, batch=seeds, **extra):
        count = sum(targets(j) for j in tasks) if kind in ("stage", "prepare", "points", "masks", "view") else len(tasks)
        steps.append(dict(kind=kind, name=name, jobs=list(tasks), seeds=list(batch),
                          methods=list(methods), count=count*len(batch)*len(methods), **extra))

    if suite in ("full", "all"):
        add("full", "full", full_methods)
    for phase, methods in (("search", search_methods or ["frontier"]),
                           ("navigation", navigation_methods or ["nominal"])):
        if phase in stages:
            # One independent tool decision per dynamic policy and target.
            calls = sum(map(dynamic_view, methods))*sum(map(targets, jobs))
            size = MODEL_LIMIT // calls if calls else len(seeds)
            for i in range(0, len(seeds), size):
                name = phase if size >= len(seeds) else f"{phase}-{i//size+1:03}"
                add("view", name, methods, batch=seeds[i:i+size], phase=phase, layout=layout)
    if set(stages) & {"perception", "operation"}:
        add("prepare", "inputs", ["expert"])
        if "perception" in stages or RGB.intersection(stage_methods):
            add("points", "points", ["pointing"])
        if "segmentation" in perception or "segmented" in stage_methods:
            add("masks", "masks", ["segmentation"])
        if "operation" in stages:
            add("stage", "grasp", stage_methods)
    if suite in ("autonomy", "all"):
        # Paired policies receive identical seed blocks even if their call budgets differ.
        size = MODEL_LIMIT // (len(jobs)*max(CALLS[m] for m in grounding))
        for i in range(0, len(seeds), size):
            for method in grounding:
                add("autonomy", f"{method}-{i//size+1:03}", [method],
                    batch=seeds[i:i+size], layout=layout)
    if "recovery" in stages:
        tasks = [j for j in jobs if j in RECOVERY_JOBS]
        require(tasks and (not only_recovery or tasks == jobs), "受扰恢复仅支持 K1、A1")
        methods = ["-".join(x) for x in product(recovery_modes, RESPONSES, CONDITIONS)]
        budget = sum(RECOVERY_BUDGETS[m] for m in recovery_modes)
        size = MODEL_LIMIT // (len(tasks)*4*budget) if budget else len(seeds)
        for i in range(0, len(seeds), size):
            add("recovery", f"recovery-{i//size+1:03}", methods, tasks,
                seeds[i:i+size], modes=list(recovery_modes))
    if any(uses_arc_planner(s["methods"]) for s in steps):
        require(transport != "direct", "ARC 规划需要 ROS 2")
        transport = "ros2"
    if transport is not None:
        supported = [s for s in steps if s["kind"] not in ("points", "masks")]
        require(transport in ("ros2", "direct") and supported, "请选择有效的飞行控制链路")
        for step in supported:
            step["transport"] = transport
    return steps


def selection(args):
    options = dict(suite=args.suite, jobs=args.jobs, seeds=args.seed)
    if args.suite == "all" and not args.stages:
        options["stages"] = list(PHASES)
    for option in ("search_methods", "navigation_methods"):
        if getattr(args, option):
            options[option] = getattr(args, option)
    for option, phase in (("stage_methods", "operation"), ("perception", "perception"), ("recovery_modes", "recovery")):
        if getattr(args, option) and args.stages:
            require(phase in args.stages, f"--{option.replace('_', '-')} 需要在 --stages 中选择 {phase}")
    for dest, suite, key in (("full_methods", "full", "full_methods"), ("stage_methods", "stage", "stage_methods"),
                             ("stages", "stage", "stages"), ("perception", "stage", "perception"),
                             ("grounding", "autonomy", "grounding"), ("industrial_layout", "autonomy", "layout"),
                             ("recovery_modes", "recovery", "recovery_modes")):
        value = getattr(args, dest)
        if value is not None:
            view_layout = dest == "industrial_layout" and args.suite == "stage" and args.stages and set(args.stages) & VIEW_METHODS.keys()
            require(view_layout or args.suite in ("all", suite) or suite == "recovery" and args.suite == "stage",
                    f"--{dest.replace('_', '-')} 只适用于 {suite}")
            options[key] = value
    if args.suite == "autonomy" and not args.grounding:
        options["grounding"] = ["dynamic"]
    if args.suite == "all" and not args.grounding:
        options["grounding"] = ["dynamic", "joint", "roles"]
    # The public entry point uses one transport across every physical step.
    # Stored selections without this key still describe earlier direct runs.
    options["transport"] = args.transport or "ros2"
    return options


def needs_vlm(step):
    return (step["kind"] in ("points", "autonomy")
            or step["kind"] == "view" and any(map(dynamic_view, step["methods"]))
            or any(RECOVERY_BUDGETS[m] for m in step.get("modes", [])))


def runtime(args, steps, root):
    """Validate real resources only on launch. Plan/status/report work on a laptop."""
    require(unique(args.gpu) and min(args.gpu) >= 0 and args.per_gpu > 0, "需要独立的非负 GPU 编号和正并发上限")
    require(isfinite(args.min_disk_gib) and args.min_disk_gib > 0
            and isfinite(args.resource_wait_s) and args.resource_wait_s >= 0, "资源阈值无效")
    require(not args.allow_model_swap or any(s["kind"] == "autonomy" for s in steps),
            "--allow-model-swap 仅用于自主评测")
    require(args.arc_solver and args.arc_solver.is_dir(), "请提供 --arc-solver 或设置 X650_ARC_BUILD")
    if any(step.get("transport") == "ros2" for step in steps):
        from .. import ros_control
        ros_control.settings()
    paths = {"solver": str(args.arc_solver.resolve())}
    if getattr(args, "prepared_inputs", None):
        source = args.prepared_inputs.resolve()
        require(any(s["kind"] == "prepare" for s in steps) and (source/"plan.json").is_file()
                and not args.prepared_inputs.is_symlink(), "复用观测需要感知或操作阶段及完整 inputs 目录")
        paths["prepared_inputs"] = str(source)
    from .. import arc_planning
    if any(uses_arc_planner(s["methods"]) or
           any(map(dynamic_view, s.get("modes", s["methods"]))) and s.get("transport") == "ros2" and arc_planning.configured()
           for s in steps):
        paths["arc_planner"] = str(arc_planning.executable())
    frozen = None
    if getattr(args, "prepared_perception", None):
        require("prepared_inputs" in paths, "复用感知结果必须同时提供 --prepared-inputs")
        frozen = frozen_perception.register(args.prepared_perception, steps)
    if any(needs_vlm(s) and (not frozen or s["kind"] != "points") for s in steps):
        require(args.model and (args.model/"config.json").is_file(), "需要本地 VLM 目录 --model 或 QWEN")
        require(args.model_gpu is not None and args.model_gpu >= 0 and args.model_gpu not in args.gpu,
                "请用 --model-gpu 另选一张模型卡，不能与 --gpu 重复")
        paths.update(model=str(args.model.resolve()))
    if not frozen and any(s["kind"] == "masks" for s in steps):
        require(args.sam and args.sam.is_dir(), "segmented 需要本地 --sam 目录")
        paths.update(sam=str(args.sam.resolve()))
    require(not args.share_idle_model_gpu or "model" in paths, "--share-idle-model-gpu 需要已登记的模型卡")
    n_workers = (len(args.gpu)+int(args.share_idle_model_gpu))*args.per_gpu
    kits = [p.resolve() for p in (args.kit_roots or [
        root/"kit"/str(i) for i in range(n_workers)])]
    require(unique(kits), "Kit 缓存目录不能重复")
    protected = [Path(s) for s in paths.values()]
    if frozen:
        protected.append(Path(frozen["source"]))
        paths["frozen_perception"] = frozen
    require(not any(a.is_relative_to(b) or b.is_relative_to(a)
                    for a in [root, *kits] for b in protected), "输出、Kit 和模型/求解器目录须分离")
    if args.kit_roots:
        require(not any(k.is_relative_to(root) or root.is_relative_to(k) for k in kits),
                "外部 Kit 缓存不能和批次目录嵌套")
    return dict(**paths, gpu=args.gpu, model_gpu=args.model_gpu, kit_roots=list(map(str, kits)),
                per_gpu=args.per_gpu, min_disk_gib=args.min_disk_gib, physics_device=args.physics_device,
                video=args.video, allow_model_swap=args.allow_model_swap, resource_wait_s=args.resource_wait_s,
                share_idle_model_gpu=args.share_idle_model_gpu)


def launch(root, step, opts):
    """Build argv, never a shell fragment. Child protocols own all scoring and safety."""
    kind, methods = step["kind"], step["methods"]
    if frozen_perception.enabled(step, opts):
        return next(verification(root, step, None))
    out = root/step["name"]
    axes = ["--jobs", *step["jobs"], "--seed", *step["seeds"]]
    model = ["--model", opts["model"], "--model-gpu", opts["model_gpu"]] if needs_vlm(step) else []
    video = ["--video"] if opts["video"] else []
    gpus = list(opts["gpu"])
    if opts.get("share_idle_model_gpu") and not needs_vlm(step) and kind != "masks":
        gpus.append(opts["model_gpu"])
    sim = ["--gpu", *gpus, "--per-gpu", opts["per_gpu"], "--kit-roots", *opts["kit_roots"],
           "--arc-solver", opts["solver"], "--physics-device", opts["physics_device"],
           "--min-disk-gib", opts["min_disk_gib"]]
    if kind == "full":
        cmd = ["scripts.x650_parallel", "--track", "aligned", "--methods", *methods, *axes, *sim]
    elif kind == "view":
        cmd = ["ambench_harness.x650.evaluation.inspection_runner", "run", "--phase", step["phase"],
               "--methods", *methods, "--industrial-layout", step["layout"], *axes, *sim, *model]
    elif kind == "prepare":
        cmd = ["scripts.x650_grasp_stage", "prepare", *axes, *sim]
        if opts.get("prepared_inputs"):
            cmd.extend(["--prepared-inputs", opts["prepared_inputs"]])
    elif kind == "stage":
        cmd = ["scripts.x650_grasp_stage", "run", "--input", root/"inputs", "--methods", *methods, *sim]
        if RGB.intersection(methods):
            cmd.extend(["--pointing", root/"points/responses.json"])
        if "segmented" in methods:
            cmd.extend(["--segmentation", root/"masks/predictions.json"])
    elif kind == "points":
        cmd = ["scripts.x650_stage_pointing", "run", "--input", root/"inputs", *model]
    elif kind == "masks":
        cmd = ["scripts.x650_stage_masks", "run", "--input", root/"inputs",
               "--pointing", root/"points/responses.json", "--model", opts["sam"], "--model-gpu", opts["model_gpu"]]
    elif kind == "autonomy":
        cmd = ["scripts.x650_visual_harness", "run", *axes, "--grounding", methods[0],
               "--industrial-layout", step["layout"], *sim, *model, *video,
               "--resource-wait-s", opts["resource_wait_s"]]
        if opts["allow_model_swap"]:
            cmd.append("--allow-model-swap")
    elif kind == "recovery":
        cmd = ["scripts.x650_tabletop", "run", *axes, "--modes", *step["modes"],
               "--responses", *RESPONSES, "--conditions", *CONDITIONS, *sim, *model, *video]
    else:
        raise ValueError("未登记的评测类型")
    if "transport" in step:
        cmd.extend(["--transport", step["transport"]])
    return list(map(str, [*cmd, "--output", out]))


def verification(root, step, scratch):
    """Re-derive trusted verifier invocations. Never execute commands stored in results."""
    kind, path = step["kind"], root/step["name"]
    if kind == "full":
        for method in step["methods"]:
            shards = [path/method/f"{j}-{s}" for j, s in product(step["jobs"], step["seeds"])]
            yield ["ambench_harness.x650.benchmark_assembly", method, "verify",
                   "--input", *map(str, shards), "--output", str(scratch/method),
                   "--jobs", *step["jobs"], "--seed", *map(str, step["seeds"])]
    elif kind == "view":
        yield ["ambench_harness.x650.evaluation.inspection_runner", "verify", "--input", str(path)]
    elif kind in ("prepare", "stage"):
        return  # Imported once in check_recomputed to compare every stored score.
    elif kind in ("points", "masks"):
        extra = ["--pointing", str(root/"points/responses.json")] if kind == "masks" else []
        module = "x650_stage_masks" if kind == "masks" else "x650_stage_pointing"
        yield ["scripts."+module, "verify", "--input", str(root/"inputs"), *extra, "--output", str(path)]
    else:
        module = {"autonomy": "x650_visual_harness", "recovery": "x650_tabletop"}[kind]
        yield ["scripts."+module, "verify", "--input", str(path)]
