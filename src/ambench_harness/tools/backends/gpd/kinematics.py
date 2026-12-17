"""Level base, free XYZ. IKFast solves the independent rotational equations."""
from ctypes import CDLL, c_int
from functools import lru_cache
from itertools import product

import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .model import tf


@lru_cache(maxsize=2)
def library(path):
    fn = CDLL(str(path)).solutions
    array = ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [array, array, c_int]
    fn.restype = c_int
    return fn


def rotations(root, axes, matrix):
    R = np.ascontiguousarray(matrix, dtype=np.float64)
    if R.shape != (3, 3) or not np.isfinite(R).all():
        raise ValueError("Invalid target rotation")
    out = np.empty((256, 3))
    count = library(root / (axes + ".so"))(R, out, len(out))
    if not 0 <= count <= len(out) or not np.isfinite(out[:count]).all():
        raise RuntimeError(f"IKFast {axes} status {count}")
    result = out[:count]
    # When the first and third axes align only their signed sum is fixed.
    if len(result) == 1:
        a, b, c = result[0]
        alignment = -np.sin(b) if axes == "ZYX" else np.cos(b)
        if abs(abs(alignment) - 1.) < 1e-12:
            t = np.arange(-8, 8) * (np.pi/8)
            result = np.column_stack((a - np.sign(alignment)*t, np.full_like(t, b), c+t))
            result = np.arctan2(np.sin(result), np.cos(result))
    return result


def periodic(angle, bounds):
    lo, hi = bounds
    return [x for x in (angle - 2*np.pi, angle, angle + 2*np.pi) if lo <= x <= hi]


def free_samples(reference, bounds):
    yield reference
    # Fixed, unseeded grid over redundant DOFs. Not a grasp score or a retry.
    for u in qmc.Sobol(len(bounds), scramble=False).random_base2(4)[1:]:
        yield bounds[:, 0] + u * (bounds[:, 1] - bounds[:, 0])


def pitch_solutions(pitch, qref, bounds):
    # FA has three parallel axes. Project onto q1-q2+q3=pitch mod 2pi
    # using only the paper's joint distance, then include free joint samples.
    u = np.array([1., -1., 1.])
    for branch in range(-2, 3):
        target = pitch + branch * 2*np.pi
        lo, hi = -2*np.pi, 2*np.pi
        for _ in range(42):
            mid = (lo + hi) / 2
            q = np.clip(qref + mid*u, *bounds.T)
            if q @ u < target:
                lo = mid
            else:
                hi = mid
        if abs(q @ u - target) < 1e-8:
            yield q
    for a, b in free_samples(qref[:2], bounds[:2]):
        c = np.arctan2(np.sin(pitch-a+b), np.cos(pitch-a+b))
        for z in periodic(c, bounds[2]):
            yield np.array([a, b, z])


def rz(yaw):
    return Rotation.from_rotvec([0., 0., yaw]).as_matrix()


class Inverse:
    def __init__(self, root, bot, qref, base, cfg):
        self.bot, self.root, self.cfg, self.ref = bot, root, cfg, qref
        self.prefixes = []
        if bot.hexa:
            return
        # Flight yaw has no term in Eq. (1). Solve it continuously with
        # q2 and q3 as well, instead of forcing every solution to use a
        # grid heading. q1 and q4..7 stay at the measured reference here.
        tool, links = bot.fk(np.r_[qref[0], 0., 0., qref[3:]])
        axes = [(links[par] @ a)[:3, :3] @ v
                for _, par, a, _, v, _ in bot.chain if v is not None]
        z, y = np.array([0., 0., 1.]), axes[1]
        if abs(z @ y) > 1e-6 or np.linalg.norm(axes[2] + z) > 1e-6:
            raise ValueError("Unexpected Panda shoulder axes")
        self.shoulder = Rotation.from_matrix(np.column_stack((np.cross(y, z), y, z))).as_matrix()
        self.tail = tool[:3, :3].T @ self.shoulder

        # Use joints 3/4/5. Joint 4 is strictly inside (-pi, 0) by USD
        # limits, so these axes never align in a valid configuration.
        # Joints 1,2,6,7 and flight yaw are the free parameters.
        if not -np.pi < bot.limits[3, 0] < bot.limits[3, 1] < 0.:
            raise ValueError("Unexpected Panda elbow limits")
        free = [0, 1, 5, 6]
        yaw = np.arctan2(base[1, 0], base[0, 0])
        bounds = np.vstack(([yaw-np.pi, yaw+np.pi], bot.limits[free]))
        for p in free_samples(np.r_[yaw, qref[free]], bounds):
            tool, links = bot.fk(np.r_[p[1:3], 0., 0., 0., p[3:]])
            axes = [(links[par] @ a)[:3, :3] @ v
                    for _, par, a, _, v, _ in bot.chain if v is not None]
            z, y, last = axes[2:5]
            if abs(z @ y) > 1e-6 or np.linalg.norm(last - z) > 1e-6:
                raise ValueError("Unexpected Panda elbow axes")
            basis = Rotation.from_matrix(np.column_stack((np.cross(y, z), y, z))).as_matrix()
            self.prefixes.append((p, rz(p[0]) @ basis, tool[:3, :3].T @ basis))

    def branches(self, rotation):
        bounds = self.bot.limits
        if self.bot.hexa:
            for yaw, pitch, roll in rotations(self.root, "ZYX", rotation):
                for q in pitch_solutions(pitch, self.ref[:3], bounds[:3]):
                    for a in periodic(roll, bounds[3]):
                        yield yaw, np.r_[q, a]
        else:
            for yaw, b, c in rotations(self.root, "ZYZ", self.shoulder.T @ rotation @ self.tail):
                for q2, q3 in product(periodic(b, bounds[1]), periodic(-c, bounds[2])):
                    yield yaw, np.r_[self.ref[0], q2, q3, self.ref[3:]]
            for p, left, right in self.prefixes:
                for a, b, c in rotations(self.root, "ZYZ", left.T @ rotation @ right):
                    for arm in product(*(periodic(x, l) for x, l in zip((a, b, c), bounds[2:5]))):
                        yield p[0], np.r_[p[1:3], arm, p[3:]]

    def solve(self, goal):
        for yaw, q in self.branches(goal[:3, :3]):
            if np.any(q < self.bot.limits[:, 0]) or np.any(q > self.bot.limits[:, 1]):
                continue
            tool, links = self.bot.fk(q)
            r = rz(yaw)
            x = goal[:3, 3] - r @ tool[:3, 3]
            if "position_min" in self.cfg and (
                np.any(x < self.cfg["position_min"]) or np.any(x > self.cfg["position_max"])
            ):
                continue
            base = tf(r, x)
            if not np.allclose(base @ tool, goal, rtol=0, atol=2e-5):
                raise ValueError("IKFast branch fails USD forward kinematics")
            yield q, base, links
