"""Build a deterministic, local-only V5 source review ZIP from the working tree.

python scripts/package_v5_review.py --output NEW.zip [--include-cabinet-can]
python scripts/package_v5_review.py --verify NEW.zip
"""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import stat
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "aerial-manipulation-harness-v5/"
AM = "benchmarks/ambench"
LEARN = AM+"/source/ambench_learn/ambench_learn"
CAN = AM+"/source/ambench/ambench/assets/objects/cabinet_can"
WOOD = AM+"/source/ambench/ambench/assets/objects/configuration/materials/light-wood.png"
AMG = "platforms/amg/amg"
URDFS = ("platforms/x650/urdf/x650_standard_tilt.urdf", "platforms/x650/urdf/x650_standard_quad.urdf")
REQUIRED = (
    "README.md", "pyproject.toml", "configs/work-orders.json", "configs/work-orders-geometry.json",
    "scripts/verify_x650_calibration.py", "scripts/pilot_statistics.py", "scripts/package_v5_review.py",
    "scripts/x650_benchmark.py", "scripts/export_x650_benchmark.py", "scripts/compare_x650_benchmark.py",
    "scripts/x650_recover.py", "scripts/x650_recover_vlm.py", "scripts/compare_x650_recovery.py",
    "scripts/x650_pointing.py", "docs/X650_NINE.md", "docs/NATIVE_BENCHMARKS.md",
    "scripts/export_work_order_pilot.py", "scripts/evaluate-grasps.sh", "scripts/build-parallel-acados.sh",
    "scripts/link-air-vla-assets.sh", "src/ambench_harness/x650/arc_native.c",
    "src/ambench_harness/unified/textures/SOURCES.md", "integrations/arc_x650/package.xml",
    "integrations/arc_x650/resource/arc_x650", "integrations/arc_x650/setup.cfg",
    AM+"/LICENSE", AM+"/THIRD_PARTY_NOTICES.md", AM+"/CITATION.cff",
    LEARN+"/policies/dp/universal_manipulation_interface/LICENSE",
    LEARN+"/__init__.py", LEARN+"/policies/__init__.py",
    LEARN+"/policies/vlm_tools/skills.py", LEARN+"/policies/vlm_tools/vision.py",
    AMG+"/__init__.py", AMG+"/core/__init__.py", AMG+"/core/model/gripper.py",
    AMG+"/core/planning/__init__.py", AMG+"/core/planning/references.py",
    AMG+"/runtime/__init__.py", AMG+"/runtime/layout.py", AMG+"/platform/__init__.py",
    AMG+"/platform/base.py", AMG+"/platform/px4_transform.py", AMG+"/platform/px4_rotor_backend.py",
    AMG+"/platform/px4_udp_transport.py",
    "benchmarks/air_vla/scripts/amg_airvla/__init__.py", "benchmarks/air_vla/scripts/amg_airvla/scoring_io.py",
    "scripts/x650_demo.py", "scripts/x650_doctor.py", "docs/X650_INSTALL.md",
    "scripts/x650_parallel.py", "tests/test_x650_parallel.py", "docs/X650_PARALLEL.md",
    "src/ambench_harness/x650/benchmark_v4.py", "scripts/x650_v4_report.py", "docs/X650_V4.md",
    "src/ambench_harness/x650/shelf_v4.py", "src/ambench_harness/x650/lamp_v4.py",
    "src/ambench_harness/x650/recovery_decision.py", "src/ambench_harness/x650/handoff_v4.py",
    "docs/X650_SHELF_V4.md", "docs/X650_LAMP_V4.md", "docs/X650_RECOVERY_DECISION.md", "docs/X650_HANDOFF_V4.md",
    "tests/test_x650_benchmark_v4.py", "tests/test_x650_shelf_v4.py", "tests/test_x650_lamp_v4.py",
    "tests/test_x650_recovery_decision.py", "tests/test_x650_handoff_v4.py",
    "src/ambench_harness/x650/benchmark_v3.py", "scripts/x650_v3_report.py", "scripts/x650_v3_diagnostics.py",
    "src/ambench_harness/x650/shelf_v3.py", "src/ambench_harness/x650/lamp_v3.py",
    "src/ambench_harness/x650/recovery_challenge.py", "docs/X650_V3.md",
    "docs/X650_SHELF_V3.md", "docs/X650_LAMP_V3.md", "docs/X650_RECOVERY_CHALLENGE.md",
    "tests/test_x650_benchmark_v3.py", "tests/test_x650_shelf_v3.py", "tests/test_x650_lamp_v3.py",
    "tests/test_x650_recovery_challenge.py",
    "src/ambench_harness/x650/benchmark_v2.py", "scripts/x650_v2_report.py", "docs/X650_V2.md",
    "scripts/x650_video_release.py", "scripts/x650_difficulty.py", "scripts/x650_fruit_geometry.py",
    "scripts/x650_v2_difficulty.py", "docs/X650_DIFFICULTY.md", "docs/X650_VIDEO_RELEASE.md",
    "scripts/x650_pool_difficulty.py", "tests/test_x650_pool_difficulty.py", "docs/X650_POOL_DIFFICULTY.md",
    "scripts/x650_condensing.py", "docs/X650_CONDENSING.md", "docs/X650_COMPACT_TRIAL.md",
    "scripts/x650_point_trial.py", "src/ambench_harness/x650/point_region.py", "docs/X650_POINT_TRIAL.md",
    "scripts/x650_agent_trial.py", "docs/X650_AGENT_TRIAL.md", "tests/test_x650_agent_trial.py",
    "src/ambench_harness/x650/carry_limits.py", "tests/test_x650_carry_limits.py",
    "tests/test_x650_vlm_worker_failure.py",
    "scripts/x650_clocked_recovery.py", "tests/test_x650_clocked_recovery.py", "docs/X650_CLOCKED_RECOVERY.md",
    "scripts/x650_recovery_robustness.py", "tests/test_x650_recovery_robustness.py", "docs/X650_RECOVERY_ROBUSTNESS.md",
    "scripts/x650_continuity.py", "tests/test_x650_continuity.py", "docs/X650_CONTINUITY.md",
    "scripts/x650_release_height.py", "tests/test_x650_release_height.py", "docs/X650_RELEASE_HEIGHT.md",
    "tests/test_x650_recovery_prefix.py", "docs/X650_RECOVERY_PREFIX.md",
    "scripts/x650_ros_timing.py", "tests/test_x650_ros_timing.py", "docs/X650_ROS_TIMING.md",
    "scripts/x650_paired_targets.py", "tests/test_x650_paired_targets.py", "docs/X650_PAIRED_TARGETS.md",
    "scripts/x650_lamp_height.py", "tests/test_x650_lamp_height.py", "docs/X650_LAMP_HEIGHT.md",
    "src/ambench_harness/x650/fruit_reobserve.py", "docs/X650_FRUIT_REOBSERVE.md",
    "scripts/x650_calibration_power.py", "docs/X650_CALIBRATION_POWER.md",
    "src/ambench_harness/x650/condensed_trial.py", "docs/X650_CONDENSED_TRIAL.md",
    "scripts/x650_cross_report.py", "scripts/x650_handoff_matrix.py", "scripts/compare_x650_can.py",
    *URDFS, *(f"scripts/experts/x650/{zone}{level}.sh"
              for zone in "KAI" for level in (1, 2, 3)),
)
# Narrow selection. Do not follow directory links, copy a repository wholesale,
# or derive inclusion from git: the current worktree includes new research files.
PATTERNS = (
    "src/ambench_harness/**/*.py", "src/ambench_harness/skills/*/SKILL.md",
    "src/ambench_harness/skills/*/workflow.yaml", "src/ambench_harness/unified/textures/*.jpg",
    # Only the X650/ARC suite and the pilot reporting helpers have their inputs
    # here. Legacy FA-Hexa and training tests need the full external worktree.
    "scripts/*.py", "tests/test_*x650*.py", "tests/test_*pilot*.py",
    "tests/conftest.py", "configs/work-orders*.json",
    "integrations/arc_x650/**/*.py", "integrations/arc_x650/README.md",
    "docs/X650*.md", "docs/V5*.md", "docs/WORK_ORDERS.md", "docs/STAGE_*.md",
    "docs/RECOVERY_*.md", "docs/BENCHMARK*.md", "docs/GPU_SESSION.md", "docs/REPOSITORY_STRUCTURE.md",
    AM+"/source/ambench/ambench/**/*.py", LEARN+"/policies/vlm_tools/*.py",
    LEARN+"/data/*.py", LEARN+"/eval/*.py", LEARN+"/policies/pi/*.py", LEARN+"/utils/*.py",
    AMG+"/core/model/*.py", AMG+"/core/control/**/*.py", AMG+"/benchmark/*.py", AMG+"/config/*.py",
    *(base+doc+ext for base in ("", "platforms/amg/", "platforms/x650/")
      for doc in ("LICENSE", "NOTICE") for ext in ("", ".md", ".txt")),
)
PATH_COPIES = {"docs/WORK_ORDERS.md", "docs/X650_K1_NMPC.md", "docs/NATIVE_BENCHMARKS.md", "scripts/build-parallel-acados.sh",
               "scripts/evaluate-grasps.sh", "scripts/link-air-vla-assets.sh"}
BIN = {".jpg", ".png", ".stl"}
EXCLUDED = {"build", "dist", "runs", "outputs", "logs", "tmp", "private", "secrets", "weights", "checkpoints"}
PERSONAL = re.compile(rb"/(?:Users|home|root|private/tmp|private/var/folders|var/folders|mnt)/[^\s\"'\x60}]+"
                      rb"|[A-Za-z]:[\\/]Users[\\/]", re.I)
SENSITIVE = re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:sk-[a-zA-Z0-9_-]{22,}|gh[pousr]_[\w]{26,}|"
                       rb"AKIA[A-Z0-9]{16})\b|(?:https?|ssh)://[^\s/]+:[^\s/]+@|"
                       rb"(?i:\b(?:password|secret|api[_-]?key|access[_-]?token)\s*[:=]\s*['\"][^'\"]{10,}['\"])")
PRIVATE_NAME = re.compile(r"(?:^|[._-])(?:credentials?|secret|password|id_rsa|id_ed25519|apikey|private_key)(?:[._-]|$)", re.I)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe(name):
    p = PurePosixPath(name)
    return (p.parts and not p.is_absolute() and p.as_posix() == name and "\\" not in name
            and not any(part.startswith(".") or part in EXCLUDED or PRIVATE_NAME.search(part)
                        for part in p.parts) and all(ch.isprintable() for ch in name))


def sources(cabinet):
    names = set(REQUIRED)
    for pattern in PATTERNS:
        for path in ROOT.glob(pattern):
            name = path.relative_to(ROOT).as_posix()
            if safe(name) and path.is_file():
                names.add(name)
    meshes = set()
    for name in URDFS:
        path = ROOT/name
        require(path.resolve() == path, f"Refusing linked URDF {name}")
        for elem in ET.parse(path).iter("mesh"):
            filename = elem.attrib["filename"]
            require(re.fullmatch(r"\.\./meshes/[a-zA-Z0-9_]+\.stl", filename), "Unexpected URDF mesh path")
            meshes.add("platforms/x650/meshes/"+PurePosixPath(filename).name)
    require(len(meshes) == 9, f"Expected nine unique X650 meshes, found {len(meshes)}")
    names.update(meshes)
    if cabinet:
        names.update((CAN+"/can.usd", CAN+"/materials/soda.png", WOOD))
    return names


def content(name):
    path = ROOT/name
    require(safe(name) and path.resolve(strict=True) == path and path.is_file(), f"Unsafe file: {name}")
    data = path.read_bytes()
    if path.suffix in BIN:
        if path.suffix == ".stl":
            require(len(data) >= 84 and len(data) == 84+50*int.from_bytes(data[80:84], "little"),
                    f"Bad binary STL {name}")
        else:
            require(data.startswith(b"\xff\xd8" if path.suffix == ".jpg" else b"\x89PNG\r\n\x1a\n"),
                    f"Bad texture {name}")
        return data, False
    text = data.decode("utf-8")
    require("\x00" not in text, f"Unexpected binary {name}")
    if path.suffix == ".sh":
        text = re.sub(r"\$\{(\w+):-/(?:home)/[^}]+\}", r"${\1:?set \1}", text)
    if path.suffix == ".md":
        text = re.sub(r"/(?:home)/[^\s`]+/bin/python\b", '"$ISAACLAB_PYTHON"', text)
        text = re.sub(r"/(?:home)/[^\s`]+", "$RUN_ROOT", text)
        text = re.sub(r"/tmp/\w+-orders-", "/tmp/work-orders-", text)
        # Historical links to material that isn't distributed with the X650 subset.
        text = re.sub(r"\[([^\]\n]+)\]\(((?:POLICY_EVALUATION|GRASP_FINAL|GRASP_METHODS|VLA_TRAINING)\.md"
                      r"|EVALUATION_GUIDE\.zh-CN\.docx|\.\./scripts/evaluate\.sh|\.\./integrations/gpd/"
                      r"|\.\./tests/test_work_orders\.py)"
                      r"(?:#[^)]*)?\)", r"\1（完整项目中的 `\2`）", text)
    processed = text.encode("utf-8")
    return processed, processed != data


def check_privacy(name, data):
    require(not PERSONAL.search(data) and not SENSITIVE.search(data), f"Sensitive content, refusing {name}")


def guide(cabinet):
    return ("""# V5 研究源码复核

这是本地工作树快照，包含未跟踪的研究代码。审计数据须另备。包内没有实验结果、训练权重、运行日志、环境文件、Git 元数据、预编译求解器或仿真器。目录中的历史记录说明不代表复核者重新完成了实验。

## 当前版本

先读[安装与自检](docs/X650_INSTALL.md)，用工业 I1 验证本机运行环境。X650 的九个入口在 `scripts/experts/x650/`。运行[新版维修车间和阶段对照](docs/X650_V4.md)请指定 `--edition v4`。[决策恢复](docs/X650_RECOVERY_DECISION.md)单独使用策略接口。运行[同款肉罐和统一维修台](docs/X650_V3.md)请指定 `--edition v3`。[开门恢复测试](docs/X650_RECOVERY_CHALLENGE.md)无需大模型。复现[修订版双组实验](docs/X650_V2.md)时指定 `--edition v2`。演示默认使用 v4。复核[首轮实验](docs/X650_NINE.md)需指定 `--edition v1`。选择任务时请同时核对编号、机型和版本。

包内保留了用于复核旧实验的源码和说明。历史说明中标为“完整项目”的文件不随本包分发。随包测试覆盖 X650、ARC 适配与先导报告工具。FA-Hexa、旧抓取器及训练框架的完整回归测试需要完整仓库和另备的外部模型资产。下方三项 L1 验收命令仅适用于已有相应先导数据的用户。

## 在 Mac 复验

在解压后的项目根目录，用 Python 3.11 或更新版本，安装 NumPy、SciPy、Pillow、PyYAML、imageio-ffmpeg。后者须能找到可执行的 FFmpeg。选跑单元测试还需 pytest。使用经过验证的现有环境即可。以下命令在新目录写入复验输出，保留原始记录。

```bash
shasum -a 256 -c SHA256SUMS
export PYTHONPATH="$PWD:$PWD/src:$PWD/integrations/arc_x650:$PWD/benchmarks/ambench/source/ambench:$PWD/benchmarks/ambench/source/ambench_learn:$PWD/platforms/amg:${PYTHONPATH:-}"
D=$(mktemp -d)
python scripts/verify_x650_calibration.py "$X650_PRIMARY" --repeat "$X650_REPEAT" --seed 201 202 203 > "$D/x650.json"
mkdir "$D/pilot"
cp "$PILOT_EXPORT/audit.json" "$PILOT_EXPORT/episodes.tsv" "$D/pilot/"
python scripts/pilot_statistics.py "$D/pilot"
python -m pytest -q tests/test_pilot_statistics.py tests/test_x650_calibration.py
```

`X650_PRIMARY` 和 `X650_REPEAT` 分别指向独立的 X650 L1 正常路线批次，每份须有 summary.json、三任务原始分目录、相机数据、飞行与物体轨迹、求解记录及已录视频。省略重复批次时程序无法确认复现，退出码 1 不代表任务全失败。
`PILOT_EXPORT` 指向 FA-Hexa 两方法全程导出目录。配对统计只读取已审计的两张表，不重新判定物理有效性。完整复核需将原始目录传给 scripts/export_work_order_pilot.py。不要混入独立抓取、专家影片或 X650 数据。统计工具只在新目录创建 statistics.json 和 comparisons.md。

## 完整仿真另需

- Isaac Sim、Isaac Lab、对应的 Python/CUDA 与驱动环境、AM-Bench 本体资产、AIR-VLA 厨房及水果等外部资源。按 docs/WORK_ORDERS.md 配置各资源目录。
- FA-Hexa 和 X650 分别使用各自的控制器和资产。X650 的 URDF 与九个网格已收录。ARC NMPC 需要 acados、CasADi、编译工具及按 docs/X650_ARC_PORT.md 本机构建的求解器。ROS 2 桥接还需 ROS 2 与 ARC 消息。GG-CNN 另需上游源码和权重。
- 这是复核用源码子集。部分通用基准、仿真插件、训练与硬件适配所需的第三方工程、系统库和配置不在包内。副本中已替换本机路径并标注未附带的引用，脚本需显式设置 ISAACLAB_PYTHON、ACADOS_SOURCE_DIR 等变量。

## 许可与完整性

AM-Bench 许可与第三方说明见 benchmarks/ambench/LICENSE 和 THIRD_PARTY_NOTICES.md。贴图来源见 src/ambench_harness/unified/textures/SOURCES.md。保留源码许可头。AMG 与 X650 如无额外许可文件，本包不代为授予其分发权。ROS 桥接的许可声明见 integrations/arc_x650/package.xml。仅供内部研究复核。
SHA256SUMS 覆盖除自身外的全部文件。外部 ZIP 摘要应单独保存，用于核对传输前后的文件一致性。
""" + ("本包附柜罐静态 USD、罐体纹理和木纹贴图。\n" if cabinet else "本包未附柜罐静态 USD、罐体纹理和木纹贴图。\n")).encode()


def verify(data):
    with ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        require(len(set(n.casefold() for n in names)) == len(names), "Duplicate archive member")
        for info in z.infolist():
            require(info.filename.startswith(PREFIX) and safe(info.filename[len(PREFIX):])
                    and stat.S_ISREG(info.external_attr >> 16), "Unexpected archive member")
        entries = {}
        for line in z.read(PREFIX+"SHA256SUMS").decode().splitlines():
            checksum, name = line.split("  ", 1)
            require(name not in entries, "Duplicate checksum entry")
            entries[name] = checksum
        require(set(names) == {PREFIX+n for n in (*entries, "SHA256SUMS")}, "Checksum list differs from ZIP")
        require(set(REQUIRED) <= set(entries) and sum(n.endswith(".stl") for n in entries) == 9,
                "Missing required sources or X650 meshes")
        for name, expected in entries.items():
            payload = z.read(PREFIX+name)
            check_privacy(name, payload)
            require(sha(payload) == expected, f"Bad checksum {name}")
    return dict(sha256=sha(data), bytes=len(data), files=len(entries)+1)


def build(cabinet=False):
    files, edited = {}, []
    for name in sorted(sources(cabinet)):
        files[name], changed = content(name)
        if changed or name in PATH_COPIES:
            edited.append(name)
    files["REVIEW.md"] = guide(cabinet)
    files["REVIEW.json"] = (json.dumps(dict(format=1, source="working_tree", cabinet_can=cabinet,
        sanitized_copies=edited, x650_urdf=2, x650_stl=9), indent=2)+"\n").encode()
    files["SHA256SUMS"] = "".join(f"{sha(files[n])}  {n}\n" for n in sorted(files)).encode()
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, data in sorted(files.items()):
            info = ZipInfo(PREFIX+name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | (0o755 if name.endswith(".sh") else 0o644)) << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)
    return stream.getvalue()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--include-cabinet-can", action="store_true")
    args = parser.parse_args(argv)
    if args.verify:
        if args.include_cabinet_can:
            parser.error("Cabinet option applies only to --output")
        result = verify(args.verify.read_bytes())
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        data = build(args.include_cabinet_can)
        result = verify(data)
        with args.output.open("xb") as stream:
            stream.write(data)
        require(args.output.read_bytes() == data, "Written archive changed")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
