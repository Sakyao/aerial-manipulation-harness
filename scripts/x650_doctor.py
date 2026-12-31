"""Read-only static X650 preflight. No third-party imports, subprocesses or path values in output."""
import argparse
import hashlib
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("audit", "tests", "arc", "sim", "clearance", "ros", "vlm")
JOBS = tuple(zone+level for zone in "KAI" for level in "123")
OBJECTS = "benchmarks/ambench/source/ambench/ambench/assets/objects"
LEARN = "benchmarks/ambench/source/ambench_learn/ambench_learn"
SIMREADY = "isaac/omniverse-content-staging.s3.us-west-2.amazonaws.com/Assets/simready_content"
LEMON_DIR = SIMREADY+"/common_assets/props/lemon_01"
# Keep preflight runnable without importing the scientific stack. A regression
# test checks these pins against benchmark_v2 and can_study.
V2_SHA256 = {
    "cabinet_can/can.usd": "dba9bc6871a05dd0b5b4522999a2def03efecf7b9b816afb39491539331316f1",
    LEMON_DIR+"/lemon_01.usd": "ccef07d8bf203e3ee40c964fbacad8d5a33eedb946c6c7c7d71c3f49969c690a",
    LEMON_DIR+"/lemon_01_base.usd": "e68d9ba37c5c57edc99e523137adf1c6e05aa0396e6ae9d625295d2c97487f02",
    LEMON_DIR+"/lemon_01_inst.usd": "f9dd3761f1ef1a7415dbc690fa6f9e9d135c29734fede7113f9c960d23ed83ab",
    LEMON_DIR+"/lemon_01_inst_base.usd": "5d3702e2afb9177dbf32d2c20033a4cefe1d3cf05e0f422ab2936316d7c54a13",
}
CORE = (
    "scripts/x650_benchmark.py", "scripts/export_x650_benchmark.py", "scripts/compare_x650_benchmark.py",
    "src/ambench_harness/x650/check_side.py", "src/ambench_harness/x650/check_l1.py",
    "src/ambench_harness/x650/mask_study.py", "src/ambench_harness/x650/l1.py",
    "src/ambench_harness/x650/side_trial.py", "src/ambench_harness/unified/missions.py",
    "src/ambench_harness/x650/benchmark_v2.py", "src/ambench_harness/x650/can_study.py",
    LEARN+"/policies/vlm_tools/skills.py", LEARN+"/policies/vlm_tools/vision.py",
)


def _file(path):
    return path.is_file() and path.stat().st_size > 0


def _integrity(root):
    """Validate a review archive's manifest without following any link outside the release."""
    sums = root/"SHA256SUMS"
    if sums.is_symlink() or not _file(sums) or sums.stat().st_size > 2_000_000:
        return False
    seen = set()
    for line in sums.read_text(encoding="utf8").splitlines():
        sha, name = line.split("  ", 1)
        parts = PurePosixPath(name)
        if (not re.fullmatch("[a-f0-9]{64}", sha) or not name or name.casefold() in seen
                or parts.is_absolute() or parts.as_posix() != name or "\\" in name
                or not name.isprintable() or any(s.startswith(".") for s in parts.parts)):
            return False
        seen.add(name.casefold())
        item = root
        for part in parts.parts:
            item /= part
            if item.is_symlink():
                return False
        if not item.is_file():
            return False
        with item.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != sha:
                return False
    return {"review.md", "review.json", *[s.casefold() for s in CORE]} <= seen


def _meshes(root):
    base = root/"platforms/x650"
    names = set()
    for variant in ("tilt", "quad"):
        source = base/"urdf"/f"x650_standard_{variant}.urdf"
        if source.resolve(strict=True) != source or not _file(source) or source.stat().st_size > 1_000_000:
            return False
        tree = ElementTree.parse(source)
        if not tree.findall(".//mesh"):
            return False
        for mesh in tree.iter("mesh"):
            name = mesh.attrib["filename"]
            if not re.fullmatch(r"\.\./meshes/\w+\.stl", name, re.ASCII):
                return False
            names.add(Path(name).name)
    if len(names) != 9:
        return False
    for name in names:
        path = base/"meshes"/name
        if path.resolve(strict=True) != path or not path.is_file():
            return False
        with path.open("rb") as f:
            count = int.from_bytes(f.read(84)[80:], "little")
        if not count or path.stat().st_size != 84 + 50*count:
            return False
    return True


def _local_package(name, directory):
    spec = PathFinder.find_spec(name)
    return bool(spec and spec.origin and Path(spec.origin).resolve() == directory/"__init__.py")


def _local_batch(root):
    # A regular third-party "scripts" package can shadow our namespace package.
    spec = PathFinder.find_spec("scripts")
    if not spec or not spec.submodule_search_locations:
        return False
    batch = PathFinder.find_spec("scripts.x650_benchmark", spec.submodule_search_locations)
    return bool(batch and batch.origin and Path(batch.origin).resolve() == root/"scripts/x650_benchmark.py")


def _ffmpeg(env, *, cwd=None):
    """Only locate an executable candidate. Do not run a bundled or user-supplied binary."""
    cwd = Path.cwd() if cwd is None else cwd
    search = env.get("PATH", "")
    if search:
        search = os.pathsep.join(str(cwd/p) for p in search.split(os.pathsep))
    request = env.get("IMAGEIO_FFMPEG_EXE")
    if request:
        if os.path.dirname(request):
            request = str(cwd/request)
        return bool(shutil.which(request, path=search))
    spec = PathFinder.find_spec("imageio_ffmpeg")
    candidates = [Path(sys.prefix)/"bin/ffmpeg"]
    if spec and spec.origin:
        candidates.extend((Path(spec.origin).parent/"binaries").glob("ffmpeg-*"))
    return (any(p.is_file() and os.access(p, os.X_OK) for p in candidates)
            or bool(shutil.which("ffmpeg", path=search)))


def _arc(path):
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    cfg = path/"x650_arc.json"
    if not _file(cfg) or cfg.stat().st_size > 16_000_000:
        return False
    config = json.loads(cfg.read_text())
    dims, opts = config["dims"], config["solver_options"]
    return (config["model"]["name"] == "x650_arc"
            and [dims[key] for key in ("N", "nx", "nu", "np")] == [32, 13, 6, 26]
            and opts["nlp_solver_type"] == "SQP_RTI" and opts["tf"] == .64
            and opts["qp_solver"] == "PARTIAL_CONDENSING_HPIPM"
            and _file(path/("libx650_step"+ext))
            and _file(path/"c_generated_code"/("libacados_ocp_solver_x650_arc"+ext)))


def _assets(job, edition="v1"):
    if job.startswith("K"):
        yield "AMBENCH_OBJECTS", "configuration/materials/light-wood.png"
        if job == "K1" or edition in ("v3","v4","v5"):
            yield "AIRVLA_ROOT", "amg_generated/manipulation_room.usda"
            yield "AIRVLA_ROOT", "environments/manipulation_room.usd"
        else:
            yield "AMBENCH_OBJECTS", "cabinet_can/can.usd"
            yield "AMBENCH_OBJECTS", "cabinet_can/materials/soda.png"
    if job.startswith("A"):
        if edition in ("v2", "v3", "v4", "v5"):
            for rel in V2_SHA256:
                if rel.startswith(LEMON_DIR+"/"):
                    yield "AMBENCH_ASSET_CACHE", rel
        else:
            yield "AMBENCH_ASSET_CACHE", LEMON_DIR+"/lemon_01.usd"
        yield "AMBENCH_ASSET_CACHE", SIMREADY+"/materials/physics/physics_organic.usda"


def _matches(path, digest):
    if not _file(path):
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == digest


def _textures(root):
    # Mirrors the material channels used in unified/surfaces.py.
    three = ("concrete_wall_004", "brown_planks_03", "corrugated_iron")
    two = ("concrete_floor_02", "red_brick_03", "plastered_wall_02")
    one = ("cardboard_box_01", "brown_mud_leaves_01")
    folder = root/"src/ambench_harness/unified/textures"
    return all(_file(folder/f"{name}_{channel}_1k.jpg")
               for channel, names in (("diff", three+two+one), ("nor_gl", three+two), ("rough", three))
               for name in names)


def check(profile="audit", jobs=JOBS, *, root=ROOT, env=None, edition="v1", demo=False):
    if (profile not in PROFILES or not jobs or not set(jobs) <= set(JOBS)
            or edition not in ("v1", "v2", "v3", "v4", "v5") or (profile != "sim" and (edition != "v1" or demo))):
        raise ValueError("Invalid profile, jobs or simulation edition")
    env = os.environ if env is None else env
    root = Path(root).resolve()
    # x650_demo resolves the solver argument before starting the worker at
    # the project root. Direct benchmark calls keep the caller's directory.
    worker_dir = root if demo else Path.cwd()
    results = {}

    def test(label, fn):
        try:
            results[label] = bool(fn())
        except (OSError, ValueError, UnicodeError, TypeError, KeyError, ImportError, RuntimeError, ElementTree.ParseError):
            results[label] = False

    review = any(os.path.lexists(root/n) for n in ("REVIEW.json", "SHA256SUMS", "REVIEW.md"))
    test("python>=3.11", lambda: sys.version_info >= (3, 11))
    if review:
        test("SHA256SUMS", lambda: results["python>=3.11"] and _integrity(root))
    test("X650 sources", lambda: all(_file(root/n) for n in CORE))
    test("URDF + 9 STL", lambda: _meshes(root))
    modules = []
    if profile not in ("ros", "vlm"):
        modules.extend(("numpy", "scipy", "PIL", "yaml", "imageio_ffmpeg"))
        test("PYTHONPATH ambench_harness", lambda: _local_package("ambench_harness", root/"src/ambench_harness"))
        test("PYTHONPATH ambench_learn", lambda: _local_package("ambench_learn", root/LEARN))
        test("PYTHONPATH scripts.x650_benchmark", lambda: _local_batch(root))
        test("FFmpeg executable", lambda: _ffmpeg(env, cwd=worker_dir))
    if profile == "tests":
        modules.append("pytest")
    if profile in ("arc", "sim"):
        modules.extend(("casadi", "acados_template"))
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        test("ACADOS_SOURCE_DIR absolute path", lambda: Path(env["ACADOS_SOURCE_DIR"]).is_absolute())
        test("ACADOS_SOURCE_DIR libraries", lambda: all(
            _file(worker_dir/env["ACADOS_SOURCE_DIR"]/"lib"/("lib"+lib+ext)) for lib in ("acados", "blasfeo", "hpipm")))
        test("X650_ARC_BUILD directory", lambda: Path(env["X650_ARC_BUILD"]).is_dir())
        test("X650_ARC_BUILD native SQP_RTI", lambda: _arc(Path(env["X650_ARC_BUILD"]).resolve()))
    if profile == "sim":
        test("Linux", lambda: sys.platform == "linux")
        if edition == "v5":
            test("v5 sources", lambda: all(_file(root/f"src/ambench_harness/x650/{name}.py")
                                            for name in ("benchmark_v5", "cloud_grasp", "cloud_execution",
                                                         "grasp_safety", "wrist_geometry")))
        if edition in ("v4", "v5"):
            test("v4 sources", lambda: all(_file(root/f"src/ambench_harness/x650/{name}.py")
                                            for name in ("benchmark_v4", "shelf_v4", "lamp_v4")))
        if edition in ("v3", "v4", "v5"):
            test("v3 sources", lambda: all(_file(root/f"src/ambench_harness/x650/{name}.py")
                                            for name in ("benchmark_v3", "shelf_v3", "lamp_v3")))
        modules.extend(("isaaclab", "isaaclab_physx", "torch"))
        defaults = {"AMBENCH_OBJECTS":root/OBJECTS, "AIRVLA_ROOT":root/"benchmarks/air_vla",
                    "AMBENCH_ASSET_CACHE":"~/ambench_assets"}

        def asset_dir(key):
            return worker_dir/Path(env.get(key, defaults[key])).expanduser()

        assets = {pair for j in jobs for pair in _assets(j, edition)}
        for key in sorted({key for key, _ in assets}):
            test(f"{key} directory", lambda: asset_dir(key).is_dir())
        for key, rel in sorted(assets):
            label = f"{key}/{rel}"
            test(label, lambda: _file(asset_dir(key)/rel))
            if edition in ("v2", "v3", "v4", "v5") and rel in V2_SHA256:
                test(label+" SHA256", lambda: _matches(asset_dir(key)/rel, V2_SHA256[rel]))
        if edition in ("v4", "v5") or set(jobs)-({"I1","I2","I3"} if edition=="v3" else {"I2","I3"}):
            test("scene textures", lambda: _textures(root))
    if profile == "clearance":
        modules.extend(("mujoco", "pxr"))
    if profile == "ros":
        modules.extend(("rclpy", "geometry_msgs", "nav_msgs", "sensor_msgs", "arcmsgs"))
        test("PYTHONPATH arc_x650", lambda: _local_package("arc_x650", root/"integrations/arc_x650/arc_x650"))
    if profile == "vlm":
        modules.extend(("torch", "transformers", "PIL"))
        def checkpoint():
            folder = Path(env.get("X650_VLM_MODEL", "models/Qwen3-VL-8B-Instruct"))
            return (all(_file(folder/n) for n in ("config.json","tokenizer.json","preprocessor_config.json"))
                    and any(_file(p) for p in folder.glob("*.safetensors")))
        test("X650_VLM_MODEL configuration and weights", checkpoint)
    for name in modules:
        test(name, lambda: PathFinder.find_spec(name) is not None)
    report = dict(profile=profile, review=review, static_only=True, ok=all(results.values()), checks=results)
    if profile == "sim":
        report["edition"] = edition
        report["demo"] = demo
    return report


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # Even invalid arguments can contain a path or other private setting.
        self.exit(2, "Invalid preflight arguments. See --help.\n")


def main(argv=None):
    parser = _Parser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="audit")
    parser.add_argument("--jobs", nargs="+", choices=JOBS, default=JOBS, help="Select scene assets in sim mode")
    parser.add_argument("--edition", choices=("v1", "v2", "v3", "v4", "v5"), help="Simulation assets to check (default v5)")
    parser.add_argument("--demo", action="store_true",
                        help="Resolve simulation assets as in scripts/experts/x650/*.sh and x650_demo.py")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if (args.edition or args.demo) and args.profile != "sim":
        parser.error("--edition and --demo require --profile sim")
    report = check(args.profile, args.jobs, edition=args.edition or ("v5" if args.profile == "sim" else "v1"), demo=args.demo)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        label = f"sim {report['edition']}" if args.profile == "sim" else args.profile
        if args.demo:
            label += " demo"
        print(f"X650 {label} static checks only. See docs/X650_INSTALL.md")
        for label, ok in report["checks"].items():
            print("OK  " if ok else "FAIL", label)
        if not report["review"]:
            print("Source tree without review manifest")
    return int(not report["ok"])


if __name__ == "__main__":
    sys.exit(main())
