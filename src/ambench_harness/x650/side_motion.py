"""Horizontal arm kinematics and smooth reference motion using robot geometry only."""
from dataclasses import dataclass

import numpy as np

from .flight import HZ
from .model import ARM_JOINTS


OPEN = .031
CLOSE = 0.


def solve(model, tcp):
    """Positive-elbow IK for horizontal +X, in the level base frame, metres."""
    tcp = np.asarray(tcp, float)
    if (tcp.ndim not in (1, 2) or tcp.shape[-1] != 3 or not tcp.size
            or not np.isfinite(tcp).all() or np.any(np.abs(tcp[..., 1]) > 1.e-9)):
        raise ValueError("Expected finite TCP points in the base XZ plane")
    neutral = model.fk(arm=np.zeros(3))
    shoulder, elbow, wrist, pad = (neutral[k][:3, 3] for k in
        ("arm_link1", "arm_link2", "arm_wrist_link", "gripper_tcp_link"))
    a, b = elbow[0] - shoulder[0], wrist[0] - elbow[0]
    x, _, z = np.moveaxis(tcp - shoulder - (pad - wrist), -1, 0)
    cosine = (x*x + z*z - a*a - b*b) / (2*a*b)
    if np.any(np.abs(cosine) > 1. + 1.e-12):
        raise ValueError("Outside two-link radial reach at horizontal pitch")
    q2 = np.arccos(np.clip(cosine, -1., 1.))
    q1 = np.arctan2(z, x) - np.arctan2(b * np.sin(q2), a + b * np.cos(q2))
    q = np.stack([q1, q2, -q1 - q2], axis=-1)
    for name, angle in zip(ARM_JOINTS, np.moveaxis(q, -1, 0)):
        stop = model.limits[name]
        if np.any((angle < stop.lower - 1.e-12) | (angle > stop.upper + 1.e-12)):
            raise ValueError(f"Positive-elbow solution exceeds {name} limits")
    return q


def _dock(model):
    # Fixed horizontal reference measured from the robot base.
    return model.fk(arm=np.deg2rad([-50., 70., -20.]))["gripper_tcp_link"][:3, 3] + [.05, 0., 0.]


def posture(model):
    """Level arm for forward contact with a vertical surface."""
    offset = _dock(model) + [.015, 0., 0.]
    return offset, solve(model, offset)


@dataclass(frozen=True)
class Schedule:
    tcp: np.ndarray
    grip: np.ndarray
    phases: np.ndarray
    segments: np.ndarray
    heading: np.ndarray

    def __len__(self):
        return len(self.tcp)

    @property
    def velocity(self):
        return np.gradient(self.tcp, axis=0) * HZ

    def base(self, offset):
        # Turning around the pads requires translating the vehicle.
        if np.ndim(offset)==2:
            # The TCP moves during a posture change even with the aircraft
            # motionless. Differentiate the base path after subtracting FK.
            if np.shape(offset)!=self.tcp.shape or not np.isfinite(offset).all():
                raise ValueError("One finite arm offset per tick is required")
            c,s=np.cos(self.heading),np.sin(self.heading)
            x,y,z=np.asarray(offset).T
            p=self.tcp-np.column_stack((c*x-s*y,s*x+c*y,z))
            return p,np.gradient(p,axis=0)*HZ
        if not np.any(self.heading):
            return self.tcp-offset, self.velocity
        x, y, z = offset
        c, s = np.cos(self.heading), np.sin(self.heading)
        pos = self.tcp - np.column_stack((c*x-s*y, s*x+c*y, np.full(len(c), z)))
        return pos, np.gradient(pos, axis=0)*HZ


class Route:
    """120 Hz translation with half-cosine velocity ramps, zero end speeds."""
    def __init__(self, point, grip=OPEN, yaw=0.):
        self.point = np.array(point, float)
        self.grip = grip
        self.yaw = float(yaw)
        self.parts = []

    def move(self, phase, label, dest, speed=.10, *, hold=.25, ramp=1.):
        dest = np.array(dest, float)
        delta = dest - self.point
        distance = np.linalg.norm(delta)
        if dest.shape != (3,) or not np.isfinite(distance) or min(speed, ramp) <= 0:
            raise ValueError("Invalid motion")
        if distance > 1e-9:
            r = min(ramp, max(.45, distance/speed))
            n = int(np.ceil(HZ * max(2*r, distance/speed+r)))
            duration = n/HZ
            t = np.arange(n)/HZ
            def tail(u):
                return .5 * (u - r/np.pi*np.sin(np.pi*u/r))
            path = np.where(t < r, tail(t), np.where(t > duration-r,
                duration-r-tail(duration-t), t-r/2)) / (duration-r)
            self._part(phase, label, self.point + path[:, None]*delta, np.full(n, self.grip))
            self.point = dest
        self.wait(phase, label, hold)

    def wait(self, phase, label, seconds, grip=None):
        n = round(seconds*HZ)
        if not n:
            return
        value = self.grip if grip is None else grip
        u = np.clip(np.arange(n)/(.50*HZ), 0., 1.)
        fingers = self.grip + (value-self.grip)*u**3*(10+u*(-15.+6.*u))
        self._part(phase, label, np.tile(self.point, (n, 1)), fingers)
        self.grip = value

    def _part(self, phase, label, points, fingers):
        self.parts.append((points, fingers, np.repeat(phase, len(points)), np.repeat(label, len(points)),
                           np.full(len(points), self.yaw)))

    def turn(self, phase, label, yaw, *, hold=.5):
        delta = yaw-self.yaw
        if abs(delta) < 1.e-9:
            return
        n = int(np.ceil(HZ*max(.6, abs(delta)*1.875/.55)))
        self.wait(phase, label, n/HZ)
        x = np.arange(n)/n
        self.parts[-1][-1][:] += delta*x**3*(10+x*(-15+6*x))
        self.yaw = yaw
        self.wait(phase, label, hold)

    def finish(self):
        path = Schedule(*(np.concatenate(items) for items in zip(*self.parts)))
        if (not np.isfinite(path.heading).all() or np.max(abs(path.heading)) > np.deg2rad(40)+1.e-8
                or np.max(abs(np.diff(path.heading)))*HZ > .60+1.e-8):
            raise ValueError("Invalid side motion heading")
        return path
