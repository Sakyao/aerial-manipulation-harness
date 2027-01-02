"""Build a deterministic, local-only X650 source review ZIP from the working tree.

python scripts/package_review.py --output NEW.zip [--include-cabinet-can]
python scripts/package_review.py --verify NEW.zip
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
PREFIX = "aerial-manipulation-harness/"
AM = "benchmarks/ambench"
LEARN = AM+"/source/ambench_learn/ambench_learn"
CAN = AM+"/source/ambench/ambench/assets/objects/cabinet_can"
WOOD = AM+"/source/ambench/ambench/assets/objects/configuration/materials/light-wood.png"
AMG = "platforms/amg/amg"
URDFS = ("platforms/x650/urdf/x650_standard_tilt.urdf", "platforms/x650/urdf/x650_standard_quad.urdf")
REQUIRED = (
    "README.md",
    "benchmarks/air_vla/scripts/amg_airvla/__init__.py",
    "benchmarks/air_vla/scripts/amg_airvla/scoring_io.py",
    "benchmarks/ambench/CITATION.cff",
    "benchmarks/ambench/LICENSE",
    "benchmarks/ambench/THIRD_PARTY_NOTICES.md",
    "benchmarks/ambench/source/ambench_learn/ambench_learn/__init__.py",
    "benchmarks/ambench/source/ambench_learn/ambench_learn/policies/__init__.py",
    "benchmarks/ambench/source/ambench_learn/ambench_learn/policies/dp/universal_manipulation_interface/LICENSE",
    "benchmarks/ambench/source/ambench_learn/ambench_learn/policies/vlm_tools/skills.py",
    "benchmarks/ambench/source/ambench_learn/ambench_learn/policies/vlm_tools/vision.py",
    "configs/work-orders-geometry.json",
    "configs/work-orders.json",
    "docs/NATIVE_BENCHMARKS.md",
    "docs/X650_ARCHITECTURE.md",
    "docs/X650_BENCHMARK.md",
    "docs/X650_CALIBRATION_POWER.md",
    "docs/X650_COMPACT_TRIAL.md",
    "docs/X650_CONDENSED_TRIAL.md",
    "docs/X650_CONDENSING.md",
    "docs/X650_CONTINUITY.md",
    "docs/X650_GRASP_STAGE.md",
    "docs/X650_INSTALL.md",
    "docs/X650_PARALLEL.md",
    "docs/X650_RECOVERY_DECISION.md",
    "docs/X650_RECOVERY_PREFIX.md",
    "docs/X650_ROS_TIMING.md",
    "docs/X650_VIDEO_RELEASE.md",
    "integrations/arc_x650/package.xml",
    "integrations/arc_x650_planning/CMakeLists.txt",
    "integrations/arc_x650_planning/package.xml",
    "integrations/arc_x650_planning/src/arc_local.cpp",
    "src/ambench_harness/agent/harness.py",
    "src/ambench_harness/x650/agent_tools.py",
    "src/ambench_harness/x650/stages/__init__.py",
    "src/ambench_harness/x650/stages/search.py",
    "src/ambench_harness/x650/stages/perception.py",
    "src/ambench_harness/x650/stages/navigation.py",
    "src/ambench_harness/x650/stages/operation.py",
    "src/ambench_harness/x650/stages/recovery.py",
    "src/ambench_harness/x650/evaluation/inspection_runner.py",
    "integrations/arc_x650/arc_x650/lockstep.py",
    "integrations/arc_x650/arc_x650/planning.py",
    "integrations/arc_x650/resource/arc_x650",
    "integrations/arc_x650/setup.cfg",
    "platforms/amg/amg/__init__.py",
    "platforms/amg/amg/core/__init__.py",
    "platforms/amg/amg/core/model/gripper.py",
    "platforms/amg/amg/core/planning/__init__.py",
    "platforms/amg/amg/core/planning/references.py",
    "platforms/amg/amg/platform/__init__.py",
    "platforms/amg/amg/platform/base.py",
    "platforms/amg/amg/platform/px4_rotor_backend.py",
    "platforms/amg/amg/platform/px4_transform.py",
    "platforms/amg/amg/platform/px4_udp_transport.py",
    "platforms/amg/amg/runtime/__init__.py",
    "platforms/amg/amg/runtime/layout.py",
    "platforms/x650/urdf/x650_standard_quad.urdf",
    "platforms/x650/urdf/x650_standard_tilt.urdf",
    "pyproject.toml",
    "scripts/build-parallel-acados.sh",
    "scripts/compare_x650_benchmark.py",
    "scripts/compare_x650_recovery.py",
    "scripts/evaluate-grasps.sh",
    "scripts/experts/x650/A1.sh",
    "scripts/experts/x650/A2.sh",
    "scripts/experts/x650/A3.sh",
    "scripts/experts/x650/I1.sh",
    "scripts/experts/x650/I2.sh",
    "scripts/experts/x650/I3.sh",
    "scripts/experts/x650/K1.sh",
    "scripts/experts/x650/K2.sh",
    "scripts/experts/x650/K3.sh",
    "scripts/export_work_order_pilot.py",
    "scripts/export_x650_benchmark.py",
    "scripts/link-air-vla-assets.sh",
    "scripts/package_review.py",
    "scripts/pilot_statistics.py",
    "scripts/verify_x650_calibration.py",
    "scripts/x650_agent_trial.py",
    "scripts/x650_benchmark.py",
    "scripts/diagnostics/x650_calibration_power.py",
    "scripts/x650_clocked_recovery.py",
    "scripts/x650_condensing.py",
    "scripts/diagnostics/x650_continuity.py",
    "scripts/diagnostics/x650_cross_report.py",
    "scripts/x650_demo.py",
    "scripts/x650_difficulty.py",
    "scripts/x650_doctor.py",
    "scripts/diagnostics/x650_fruit_geometry.py",
    "scripts/x650_grasp_stage.py",
    "scripts/diagnostics/x650_handoff_matrix.py",
    "scripts/diagnostics/x650_paired_difficulty.py",
    "scripts/diagnostics/x650_paired_targets.py",
    "scripts/x650_parallel.py",
    "scripts/x650_point_trial.py",
    "scripts/x650_pointing.py",
    "scripts/diagnostics/x650_pool_difficulty.py",
    "scripts/x650_recover.py",
    "scripts/x650_recover_vlm.py",
    "scripts/x650_recovery_robustness.py",
    "scripts/diagnostics/x650_release_height.py",
    "scripts/x650_report.py",
    "scripts/x650_ros_timing.py",
    "scripts/diagnostics/x650_video_release.py",
    "src/ambench_harness/skills/acquire-and-place/SKILL.md",
    "src/ambench_harness/skills/acquire-and-place/workflow.yaml",
    "src/ambench_harness/skills/contact-manipulation/SKILL.md",
    "src/ambench_harness/skills/contact-manipulation/workflow.yaml",
    "src/ambench_harness/unified/textures/SOURCES.md",
    "src/ambench_harness/x650/arc_native.c",
    "src/ambench_harness/x650/benchmark.py",
    "src/ambench_harness/x650/benchmark_insert_probe.py",
    "src/ambench_harness/x650/carry_limits.py",
    "src/ambench_harness/x650/cloud_execution.py",
    "src/ambench_harness/x650/cloud_grasp.py",
    "src/ambench_harness/x650/cloud_strips.py",
    "src/ambench_harness/x650/condensed_trial.py",
    "src/ambench_harness/x650/entry_bank.py",
    "src/ambench_harness/x650/expert_view.py",
    "src/ambench_harness/x650/feedback_observation.py",
    "src/ambench_harness/x650/grasp_safety.py",
    "src/ambench_harness/x650/grasp_stage.py",
    "src/ambench_harness/x650/grasp_stage_audit.py",
    "src/ambench_harness/x650/handoff.py",
    "src/ambench_harness/x650/high_lamp.py",
    "src/ambench_harness/x650/high_score.py",
    "src/ambench_harness/x650/insertion.py",
    "src/ambench_harness/x650/lamp_preview.py",
    "src/ambench_harness/x650/point_region.py",
    "src/ambench_harness/x650/recovery_challenge.py",
    "src/ambench_harness/x650/recovery_decision.py",
    "src/ambench_harness/x650/scene_evidence.py",
    "src/ambench_harness/x650/shelf.py",
    "src/ambench_harness/x650/wall_keyframes.json",
    "tests/side_depth.py",
    "tests/test_x650_agent_trial.py",
    "tests/test_x650_carry_limits.py",
    "tests/test_x650_clocked_recovery.py",
    "tests/test_x650_continuity.py",
    "tests/test_x650_measured_protocol.py",
    "tests/test_x650_paired_targets.py",
    "tests/test_x650_parallel.py",
    "tests/test_x650_pool_difficulty.py",
    "tests/test_x650_recovery_challenge.py",
    "tests/test_x650_recovery_decision.py",
    "tests/test_x650_recovery_prefix.py",
    "tests/test_x650_recovery_robustness.py",
    "tests/test_x650_release_height.py",
    "tests/test_x650_report.py",
    "tests/test_x650_ros_timing.py",
    "tests/test_x650_vlm_worker_failure.py",
)
# Narrow selection. Do not follow directory links, copy a repository wholesale,
# or derive inclusion from git: the current worktree includes new research files.
PATTERNS = (
    "src/ambench_harness/**/*.py", "src/ambench_harness/skills/*/SKILL.md",
    "src/ambench_harness/skills/*/workflow.yaml", "src/ambench_harness/unified/textures/*.jpg",
    # Only the X650/ARC suite and the pilot reporting helpers have their inputs
    # here. Legacy FA-Hexa and training tests need the full external worktree.
    "scripts/*.py", "scripts/diagnostics/*.py", "tests/test_*x650*.py", "tests/test_*pilot*.py",
    "tests/conftest.py", "configs/work-orders*.json",
    "integrations/arc_x650/**/*.py", "integrations/arc_x650/README.md",
    "docs/X650*.md", "docs/WORK_ORDERS.md", "docs/STAGE_*.md",
    "docs/NATIVE_BENCHMARKS.md", "docs/RECOVERY_*.md", "docs/BENCHMARK*.md", "docs/GPU_SESSION.md", "docs/REPOSITORY_STRUCTURE.md",
    AM+"/source/ambench/ambench/**/*.py", LEARN+"/policies/vlm_tools/*.py",
    LEARN+"/data/*.py", LEARN+"/eval/*.py", LEARN+"/policies/pi/*.py", LEARN+"/utils/*.py",
    AMG+"/core/model/*.py", AMG+"/core/control/**/*.py", AMG+"/benchmark/*.py", AMG+"/config/*.py",
    *(base+doc+ext for base in ("", "platforms/amg/", "platforms/x650/")
      for doc in ("LICENSE", "NOTICE") for ext in ("", ".md", ".txt")),
)
PATH_COPIES = {"docs/WORK_ORDERS.md", "docs/NATIVE_BENCHMARKS.md", "scripts/build-parallel-acados.sh",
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
    scope = "包含可选的原生柜罐资产。" if cabinet else "未打包可选的原生柜罐资产。"
    return ("# X650 源码复核\n\n"
            "先读 [项目入口](README.md) 和[自检](docs/X650_INSTALL.md)。"
            "本包包含当前九任务、控制、评测、离线复核代码和所列测试。"
            "复核运行还需要对应的原始记录，模拟器、模型权重和外部场景需单独准备。"
            + scope + "\n\nSHA256SUMS 校验各文件内容，REVIEW.json 列出脱敏副本。\n").encode()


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
