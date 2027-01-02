"""Stationary rigid-body diagnostic. No aircraft, action, rendering or task score."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import high_lamp, high_layout, physics_device
from ambench_harness.x650.kit_runtime import prepare, confirm_reporting_off


def probe_shapes(stage, sides, rounded):
    """Compare rigid contact representations before the first physics step."""
    from pxr import Gf, UsdGeom, UsdPhysics
    shapes = []
    for prim in list(stage.Traverse()):
        if not prim.IsA(UsdGeom.Cylinder) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        tube = UsdGeom.Cylinder(prim)
        radius = tube.GetRadiusAttr().Get()
        height = tube.GetHeightAttr().Get()
        if sides and tube.GetAxisAttr().Get() == "X" and radius == .02:
            prim.SetTypeName("Mesh")
            shell = UsdGeom.Mesh(prim)
            pts = [Gf.Vec3f(x, radius*np.cos(t), radius*np.sin(t))
                   for x in (-height/2, height/2) for t in np.arange(sides)*2*np.pi/sides]
            shell.CreatePointsAttr(pts)
            faces = [list(reversed(range(sides))), list(range(sides, sides*2))]
            for i in range(sides):
                j = (i+1) % sides
                faces.append([i, j, j+sides, i+sides])
            shell.CreateFaceVertexCountsAttr(list(map(len, faces)))
            shell.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
            shell.CreateSubdivisionSchemeAttr("none")
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        else:
            continue
        shapes.append(str(prim.GetPath()))
    if not rounded:
        for prim in list(stage.Traverse()):
            if prim.IsA(UsdGeom.Capsule) and prim.HasAPI(UsdPhysics.CollisionAPI):
                height = UsdGeom.Capsule(prim).GetHeightAttr().Get()
                radius = UsdGeom.Capsule(prim).GetRadiusAttr().Get()
                prim.SetTypeName("Cylinder")
                UsdGeom.Cylinder(prim).CreateHeightAttr(height+2*radius)
                shapes.append(str(prim.GetPath()))
    if len(shapes) != (0 if rounded else 6)+(2 if sides else 0):
        raise ValueError(f"Unexpected diagnostic geometry: {shapes}")
    return shapes


def summarize(trace):
    trace = np.asarray(trace, dtype=float)
    if (trace.ndim != 2 or trace.shape[1] != 7 or len(trace) < 2 or not np.isfinite(trace).all()
            or not np.allclose(np.linalg.norm(trace[:, 3:], axis=1), 1., atol=1.e-4, rtol=0)):
        raise ValueError("Expected a finite series of positions and unit quaternions")
    r = Rotation.from_quat(trace[:, 3:])
    angle = np.rad2deg((r[0].inv()*r).magnitude())
    return dict(max_deg=float(angle.max()), final_deg=float(angle[-1]),
                max_mm=float(1000*np.linalg.norm(trace[:, :3]-trace[0, :3], axis=1).max()),
                max_step_deg=float(np.rad2deg((r[:-1].inv()*r[1:]).magnitude().max())),
                peak_tick=int(np.argmax(angle)))


def run(a):
    # Kit must be launched before the Isaac and USD imports.
    prepare(a.kit_root)
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=False, physics="physx", device=a.device,
                      visualizer=["none"], visualizer_explicit=True, multi_gpu=False).app
    sim = None
    try:
        import carb.settings
        from isaaclab import sim as sim_utils
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab_physx.physics import PhysxCfg
        from ambench_harness.x650.isaac_plant import _read

        confirm_reporting_off(carb.settings.get_settings())
        dt = 1./a.hz
        cfg = PhysxCfg(**json.loads(a.physics))
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            dt=dt, device=a.device, physics=cfg, gravity=(0., 0., -9.81),
            enable_scene_query_support=True, use_fabric=True))
        case = high_lamp.make_case("I3", a.seed, layout=a.industrial_layout)
        scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=5.)
        report = high_lamp.add_scene(scene_cfg, sim_utils, case, a.output)
        shapes = probe_shapes(sim.stage, a.sides, a.rounded)
        if a.contact_offset is not None:
            from pxr import PhysxSchema, UsdPhysics
            for prim in sim.stage.Traverse():
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(a.contact_offset)
        scene = InteractiveScene(scene_cfg)
        sim.reset()
        scene.reset()
        scene.update(dt)
        data = {name: scene[name].data for name in case["objects"]}
        sample = next(iter(data.values())).root_link_pos_w
        physx = physics_device.inspect_scene(sim, getattr(sample, "torch", sample), a.device)
        traces = {name: [] for name in data}
        steps = a.seconds*a.hz
        start = time.perf_counter()
        for i in range(steps+1):
            for name, obj in data.items():
                traces[name].append(np.r_[_read(obj.root_link_pos_w), _read(obj.root_link_quat_w)])
            if i == steps:
                break
            sim.step(render=False)
            scene.update(dt)
        duration = time.perf_counter()-start
        np.savez_compressed(a.output/"states.npz", **traces)
        result = dict(diagnostic="passive_fixture", device=a.device, physx=physx, hz=a.hz, steps=steps,
                      seed=a.seed, industrial_layout=a.industrial_layout,
                      sides=a.sides, rounded=a.rounded, changed_shapes=shapes,
                      layer_sha256=report["layer_sha256"], physics=json.loads(a.physics),
                      contact_offset=a.contact_offset, wall_s=duration,
                      objects={k:summarize(np.asarray(v)) for k,v in traces.items()})
        (a.output/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        print(json.dumps(result), flush=True)
    finally:
        if sim is not None:
            sim.stop()
            sim.clear_instance()
        app.close(exit_code=1 if sys.exc_info()[0] is not None else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", choices=physics_device.WORKER_DEVICES, default=physics_device.DEFAULT)
    parser.add_argument("--kit-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2903)
    parser.add_argument("--industrial-layout", choices=high_layout.PROFILES, default="fixed")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--hz", type=int, default=120)
    parser.add_argument("--physics", default="{}", help="JSON overrides for diagnostic PhysxCfg")
    parser.add_argument("--contact-offset", type=float)
    parser.add_argument("--sides", type=int, choices=[0, 12, 16, 20, 24, 28, 30, 32], default=0)
    parser.add_argument("--flat-ends", dest="rounded", action="store_false",
                        help="Compare flat cylinders at unchanged total length and radius")
    args = parser.parse_args()
    if (not isinstance(json.loads(args.physics), dict) or args.hz <= 0 or args.seconds <= 0
            or args.contact_offset is not None and not 0 < args.contact_offset < .1):
        parser.error("Invalid physics options")
    args.kit_root.mkdir(parents=True, exist_ok=True)
    with (args.kit_root/".x650-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.output.mkdir(parents=True)
        run(args)


if __name__ == "__main__":
    main()
