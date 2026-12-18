"""AMG ContinuousReference adapted to the Harness waypoint clock and local frame."""
import numpy as np
from scipy.spatial.transform import Rotation

from ..grasp import quintic_blend


class GraspPosture:
    """Optional MPC soft targets. The common executor still owns the TCP and jaw."""

    def __init__(self, state, diagnostics):
        pose, joints = state
        self.initial = np.r_[pose[:3], Rotation.from_quat(np.roll(pose[3:7], -1)).as_euler("xyz"), joints]
        win = diagnostics["gpd_amg"]["selected"]
        base = np.asarray(win["base"])
        self.target = np.r_[base[:3, 3], Rotation.from_matrix(base[:3, :3]).as_euler("xyz"), win["q"]]
        self.tcp = np.asarray(win["goal"])[:3, 3]
        if self.initial.shape != self.target.shape or not np.isfinite([self.initial, self.target]).all():
            raise ValueError("Invalid selected whole-body posture")
        self.audit = diagnostics["whole_body_reference"] = dict(
            mode="amg_soft", initial=self.initial.tolist(), selected=self.target.tolist(),
            hard_corridor=False, segments=[], mpc_updates=0)
        self.t = 0.

    def at_tcp(self, xyz):
        # After transit the arm and base attitude stay at the IK solution.
        posture = self.target.copy()
        posture[:3] += np.asarray(xyz) - self.tcp
        return posture

    def begin(self, start, goal, duration):
        self.start = self.initial if not self.audit["segments"] else self.at_tcp(start[:3])
        self.end = self.at_tcp(goal[:3])
        self.t = 0.
        self.duration = float(duration)
        self.audit["segments"].append(dict(end=self.end.tolist(), duration_s=self.duration))

    def sample(self, offsets):
        times = self.t + np.asarray(offsets, dtype=float)
        s = np.clip(times / self.duration, 0., 1.) if self.duration > 0 else np.ones_like(times)
        w = quintic_blend(s)
        return self.start + w[:, None] * (self.end - self.start)

    def applied(self, series):
        self.audit["mpc_updates"] += 1
        self.audit["last"] = series[0].tolist()
        self.audit["horizon_nodes"] = len(series)


def configure_hexa(cfg):
    """Enable the extra position residual only on the AMG control profile."""
    profile = cfg.robot_profile
    ctrl = profile.control.controller
    # Last three Q entries of amg/core/control/mpc/ee_mpc.py.
    params = dict(ctrl.params["mpc_params"], base_position_weight=5.)
    ctrl = ctrl.replace(params=dict(ctrl.params, mpc_params=params))
    cfg.robot_profile = profile.replace(control=profile.control.replace(controller=ctrl))
