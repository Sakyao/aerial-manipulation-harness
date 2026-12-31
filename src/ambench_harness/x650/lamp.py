"""Independent wall-mounted inspection lamp prototype. Never changes the V5 pin suite."""
import argparse
import json
from pathlib import Path

VERSION = "lamp-v1"
JOBS = ("I2", "I3")
BODY = (.042, .044, .042)
PLUG = (.039, .024, .012)
TIP = BODY[0]/2 + PLUG[0]
OPENING = (.038, .028)
DEPTH = .035
MASS = .085
SOCKET = (0., 0., 2.400)
SEAT = (-.030, 0., 2.400)
SUPPLY = (-.100, -.550, 1.180)
RECYCLE = (-.100, .550, 1.180)


def make_case(job="I2", seed=101):
    """World XYZ in metres. Seeds label repeated trials of this one geometry."""
    if job not in JOBS or type(seed) is not int or seed < 0:
        raise ValueError("Expected lamp I2 or I3 and a nonnegative integer seed")
    return _case(VERSION, job, seed, SUPPLY, RECYCLE,
                 dict(eye=[-2.88, 1.62, 2.20], focus=[-.37, 0., 1.77]))


def _case(version, job, seed, supply, recycle, overview):
    objects = {"new_lamp": list(supply)}
    if job == "I3":
        objects["old_lamp"] = list(SEAT)
    for xyz in objects.values():
        xyz[2] += .001  # Only the initial drop onto the open support.
    return dict(version=version, job=job, seed=seed, randomized=False, objects=objects,
                supply=list(supply), recycle=list(recycle), socket=list(SOCKET), seat=list(SEAT),
                axis=[1., 0., 0.], width_m=BODY[1], tip_offset_m=TIP, mass_kg=MASS,
                opening_m=list(OPENING), socket_depth_m=DEPTH,
                overview=overview)


def _check(case):
    if any(case.get(k) != v for k, v in make_case(case["job"], case["seed"]).items()):
        raise ValueError("Lamp geometry or version does not match the prototype")


def compose(case, output_dir):
    """Write a portable, self-contained USDA and its JSON manifest."""
    from .lamp_asset import build

    _check(case)
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{VERSION}-{case['job']}-{case['seed']}.usda"
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    stage = build(case)
    if not stage.GetRootLayer().Export(str(path)):
        raise OSError(f"Cannot export {path}")
    path.with_suffix(".json").write_text(json.dumps(case, indent=2, allow_nan=False) + "\n")
    return path, case


def add_scene(cfg, sim_utils, case, output_dir, *, prepared=None):
    """For IsaacPlant.setup_scene. No grip constraints or per-step pose writes."""
    from isaaclab.assets import RigidObjectCfg
    from pxr import UsdGeom

    _check(case)
    path, report = prepared if prepared is not None else compose(case, output_dir)
    if report != case:
        raise ValueError("Mismatched lamp stage and trial")
    world = UsdGeom.Xform.Define(sim_utils.get_current_stage(), "/World").GetPrim()
    if not world.GetReferences().AddReference(str(path), "/World"):
        raise RuntimeError(f"Cannot reference {path}")
    for name, xyz in report["objects"].items():
        if not world.GetChild(name):
            raise ValueError(f"Missing lamp {name}")
        setattr(cfg, name, RigidObjectCfg(prim_path="/World/" + name, spawn=None,
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(xyz), rot=(0., 0., 0., 1.))))
    return report


def score(case, t, tcp, fingers, new_lamp, old_lamp=None):
    """Score measured world positions and XYZW rotations. Finger travel is in metres."""
    from .lamp_score import evaluate

    _check(case)
    return evaluate(case, t, tcp, fingers, new_lamp, old_lamp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", choices=JOBS, required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(compose(make_case(args.job, args.seed), args.output)[0])
