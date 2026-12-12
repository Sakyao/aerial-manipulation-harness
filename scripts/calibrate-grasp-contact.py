"""Standalone Isaac Lab / PhysX contact calibration. No benchmark asset or score."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np


def measure(dt):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_physx.physics import PhysxCfg

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device="cuda:0", physics=PhysxCfg()))
    cfg = InteractiveSceneCfg(num_envs=1, env_spacing=2.)
    cfg.ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
    mass = .1
    speeds = [0., .01, .02, .04, .08]
    for i, speed in enumerate(speeds):
        path = f"/World/envs/env_0/Probe{i}"
        cfg_body = RigidObjectCfg(
            prim_path=path,
            spawn=sim_utils.CuboidCfg(size=(.04, .04, .04), activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=bool(speed)),
                mass_props=sim_utils.MassCfg(mass=mass),
                collision_props=sim_utils.UsdPhysicsCollisionCfg()),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(.15*i, 0., .02 if not speed else .03),
                                                       lin_vel=(0., 0., -speed)))
        setattr(cfg, f"probe{i}", cfg_body)
        setattr(cfg, f"load{i}", ContactSensorCfg(prim_path=path, update_period=0.))
    scene = InteractiveScene(cfg)
    sim.reset()
    scene.reset()
    for i in range(len(speeds)):
        obj = scene[f"probe{i}"]
        obj.write_root_velocity_to_sim_index(root_velocity=obj.data.default_root_vel.torch.clone())
    records = []
    for _ in range(round(1.3/dt)):
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt)
        records.append([float(scene[f"load{i}"].data.net_normal_forces_w.torch.norm().item())
                        for i in range(len(speeds))])
    data = np.asarray(records)
    static = float(np.median(data[-20:, 0]))
    noise = float(data[:max(1, int(.05/dt)), 1:].max())
    peaks = data[:, 1:].max(axis=0)
    if abs(static - mass*9.81) > .05 or not np.all(peaks > noise):
        raise RuntimeError(f"Reference check failed: {static}, {noise}, {peaks}")
    return dict(dt_s=dt, static_n=static, mass_kg=mass, noise_n=noise,
                speeds_m_s=speeds[1:], peak_n=peaks.tolist(), samples_n=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--dt", type=float, required=True)
    args = parser.parse_args()
    from isaaclab.app import AppLauncher
    sys.argv[:] = [sys.argv[0], "--portable-root", str(Path.home()/".cache/ambench-harness/grasp-kit")]
    app = AppLauncher(headless=True, enable_cameras=False, require_kit=True, physics="physx",
                      device="cuda:0", visualizer=["none"], visualizer_explicit=True, multi_gpu=False).app
    try:
        result = measure(args.dt)
        args.output.write_text(json.dumps(result, allow_nan=False))
        print({k:v for k,v in result.items() if k != "samples_n"}, flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        import os
        os._exit(1)  # Kit close can otherwise mask an exception
    finally:
        app.close()
