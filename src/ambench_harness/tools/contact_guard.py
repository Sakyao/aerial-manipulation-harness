"""Guard the final approach using Isaac Lab 3 normal forces, never object state."""
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

# Archived reproduction only. Magnitudes of the Kinova and Baxter scripts' negative Z force limits.
# Simulated finger normals are a proxy for the tool wrench, not a hardware limit.
PLANAR_STOP_N = {"ggcnn": 2., "grconvnet_v2": 8.}
# 100 g free probe, dt = 4 ms and 1/120 s. See scripts/calibrate-grasp-contact.py.
DOCK_SPEED = .020  # fastest tested speed with both peaks below half the static load
# Shared by every method in current guarded execution.
TOUCH = .10  # below the smallest measured impact (0.114 N), above the unloaded floor
OVERLOAD = .981  # one reference load, not a certified hardware limit
PERSISTENCE = .040  # two 50 Hz controller intervals
LINKS = {
    "fa_hexa": ("manipulation_lfinger_link", "manipulation_rfinger_link", "ee_link", "arm_link4_roll_link"),
    "quad_panda": ("panda_leftfinger", "panda_rightfinger", "panda_hand", "panda_link7"),
}


def contact_thresholds(methods, execution):
    """Use the same guard as the controller, even if a trial never reaches docking."""
    return {method: guard.touch_n for method in methods
            if (guard := ContactGuard.for_execution(method, execution)) is not None}


def install(scene_cfg, asset, platform, history):
    from isaaclab.sensors import ContactSensorCfg
    asset.spawn.activate_contact_sensors = True
    root = asset.prim_path + ("/Geometry" if platform == "quad_panda" else "")
    for i, link in enumerate(LINKS[platform]):
        setattr(scene_cfg, "grasp_load_" + str(i), ContactSensorCfg(
            prim_path=f"{root}/{link}", update_period=0., history_length=history))


def forces(scene):
    """Newest first, one sample per physics step, shape (history, four links, xyz)."""
    import torch
    values = [scene.sensors[f"grasp_load_{i}"].data.net_normal_forces_w_history.torch
              for i in range(4)]
    if any(x.ndim != 4 or x.shape[0] != 1 or x.shape[2:] != (1, 3) for x in values):
        raise RuntimeError("Expected one instrumented robot with one rigid body per sensor")
    return torch.cat(values, dim=2)[0].detach().cpu().numpy().copy()


class ContactGuard:
    @classmethod
    def for_execution(cls, method, execution):
        if execution.get("approach") != "force_guarded":
            return None
        if (execution.get("historical") is True and execution.get("closure_check") == "position_or_contact"
                and method in PLANAR_STOP_N):
            return cls(planar_method=method)
        return cls()

    def __init__(self, *, planar_method=None):
        self.planar = planar_method is not None
        self.touch_n = PLANAR_STOP_N[planar_method] if self.planar else TOUCH
        self.close_delay = .1 if planar_method == "ggcnn" else 0.
        self.close_after = None
        self.frozen = None
        self.overload_start = None

    def finish_dock(self, t, log):
        """End approach once, without a second continuous pose-settling test."""
        log.update(dock_stop="contact" if self.frozen is not None else "position",
                   dock_end_s=float(t))
        self.close_after = t + self.close_delay

    def update(self, samples, pose, steps, t, log, closing=False):
        if (samples is None or samples.ndim != 3 or samples.shape[1:] != (4, 3) or not len(samples)
                or np.shape(pose) not in ((7,), (8,)) or not np.isfinite(samples).all()
                or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:7])-1.) > 1.e-4):
            return "invalid_contact_sensor"
        axis = Rotation.from_quat(np.roll(pose[3:7], -1)).as_matrix()[:, 0]
        finger = samples[:, :2]
        projection = finger @ axis
        if self.planar:
            # Combine simultaneous forces before taking the interval peak.
            resistance = float(np.maximum(-(finger.sum(axis=1) @ axis), 0.).max())
        else:
            resistance = float(np.maximum(-projection, 0.).sum(axis=1).max())
        side = float(np.linalg.norm(finger - projection[..., None]*axis, axis=-1).max())
        palm, wrist = np.linalg.norm(samples[:, 2:], axis=-1).max(axis=0).tolist()
        state = log.setdefault("contact_guard", dict(speed_m_s=DOCK_SPEED, touch_n=self.touch_n, samples=[]))
        state["samples"].append([float(t), resistance, side, palm, wrist])
        for key, value in zip(("axial_n", "side_n", "palm_n", "wrist_n"), (resistance,side,palm,wrist)):
            state[key] = max(value, state.get(key, 0.))
        if not closing:
            for key, value in (("preclose_axial_n", resistance), ("preclose_side_n", side)):
                state[key] = max(value, state.get(key, 0.))
        if self.planar:
            # Only axial force during descent ends the approach. Keep logging
            # throughout the post-stop delay and closure without changing the goal.
            if closing or self.close_after is not None or resistance <= self.touch_n:
                return None
        else:
            state.update(overload_n=OVERLOAD, persistence_s=PERSISTENCE)
            if max(palm, wrist) >= TOUCH:
                return "wrist_contact" if wrist > palm else "palm_contact"
            if not closing and side >= TOUCH:
                return "lateral_collision"
            if resistance >= OVERLOAD:
                if self.overload_start is None:
                    self.overload_start = t
                if t-self.overload_start >= PERSISTENCE-1e-9:
                    return "axial_overload"
            else:
                self.overload_start = None
            if resistance < TOUCH:
                return None
        if self.frozen is None:
            self.frozen = np.array(pose[:7], copy=True)
            state.update(stop_s=float(t), stop_phase="closing" if closing else "preclose",
                         stop_pose=self.frozen.tolist(), stop_normal_forces_w=samples.tolist())
            for i, step in enumerate(steps):
                if getattr(step, "phase", None) in ("dock", "close"):
                    steps[i] = replace(step, goal=np.r_[self.frozen, step.goal[-1]])
        return None
