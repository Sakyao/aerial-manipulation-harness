"""Kinematics and locked-joint inertial properties of the supplied X650 URDFs.

All transforms map link coordinates to base_link (FLU). Angles use radians.
One gripper coordinate is the travel in metres of each mirrored finger.
"""
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ARM_JOINTS = tuple(f"arm_j{i}_joint" for i in range(1, 4))
TILT_JOINTS = tuple(f"tilt_{i}_joint" for i in range(4))
GRIPPER_JOINTS = ("gripper_left_joint", "gripper_right_joint")
ROTOR_JOINTS = tuple(f"rotor_{i}_joint" for i in range(4))
WORK_ARM = np.array([-0.4363, 0.4363, 0.0])
WORK_ARM.setflags(write=False)
URDF_DIR = Path(__file__).resolve().parents[3] / "platforms" / "x650" / "urdf"


@dataclass(frozen=True)
class Limit:
    lower: float
    upper: float
    effort: float
    velocity: float


def _vector(value, size, label):
    value = np.asarray(value, dtype=float)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"{label} requires {size} finite coordinates")
    return value


def _origin(node):
    origin = node.find("origin")
    frame = np.eye(4)
    if origin is not None:
        frame[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        frame[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    return frame


class X650Model:
    """Parse one X650 model once, then evaluate its measured joint state."""

    def __init__(self, variant):
        if variant not in ("quad", "tilt"):
            raise ValueError("X650 variant must be quad or tilt")
        self.variant = variant
        self.path = URDF_DIR / f"x650_standard_{variant}.urdf"
        robot = ET.parse(self.path).getroot()
        self.limits = {}
        self._chain = []
        signs = {}
        for joint in robot.findall("joint"):
            name, kind = joint.get("name"), joint.get("type")
            parent, child = (joint.find(key).get("link") for key in ("parent", "child"))
            axis = None
            if kind != "fixed":
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            if name in ROTOR_JOINTS:
                signs[name] = axis[2]
            limit = joint.find("limit")
            if limit is not None:
                self.limits[name] = Limit(*(float(limit.get(k)) for k in
                                           ("lower", "upper", "effort", "velocity")))
            mimic = joint.find("mimic")
            if mimic is not None and (name != GRIPPER_JOINTS[1] or mimic.get("joint") != GRIPPER_JOINTS[0]
                                      or float(mimic.get("multiplier", 1)) != 1
                                      or float(mimic.get("offset", 0)) != 0):
                raise ValueError("Expected symmetric X650 gripper mimic joint")
            self._chain.append((name, parent, child, _origin(joint), kind, axis))
        self.spin_signs = np.array([signs[name] for name in ROTOR_JOINTS])

        links = {link.get("name"): link for link in robot.findall("link")}
        self._mass_links = []
        masses, origins, tensors = [], [], []
        for name, link in links.items():
            inertial = link.find("inertial")
            if inertial is None:
                continue
            self._mass_links.append(name)
            masses.append(float(inertial.find("mass").get("value")))
            origins.append(_origin(inertial))
            tensor = inertial.find("inertia")
            xx, xy, xz, yy, yz, zz = (float(tensor.get("i"+k)) for k in
                                      ("xx", "xy", "xz", "yy", "yz", "zz"))
            tensors.append([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        self._masses = np.array(masses)
        self.mass = float(self._masses.sum())
        self._origins = np.array(origins)
        self._tensors = np.array(tensors)

        # Measure the actual inner faces of the URDF collision pads along wrist Y.
        frames = self.fk(arm=np.zeros(3), grip=0.)
        gap = 0.
        for side, sign in (("left", 1.), ("right", -1.)):
            link = "gripper_finger_" + side
            pad = links[link].find("collision")
            box = np.fromstring(pad.find("geometry/box").get("size"), sep=" ")
            pose = frames[link] @ _origin(pad)
            gap += sign * pose[1, 3] - np.abs(pose[1, :3]) @ box / 2
        self._closed_gap = gap

    def opening(self, grip):
        """Physical pad gap at a commanded single-finger travel, in metres."""
        limit = self.limits[GRIPPER_JOINTS[0]]
        if not limit.lower <= grip <= limit.upper:
            raise ValueError("Finger travel outside X650 limits")
        return float(self._closed_gap + 2 * grip)

    def fk(self, arm=WORK_ARM, grip=0.0156, tilt=None, rotor=None):
        """Evaluate all frames, retaining fixed TCP, sensor and optical frames.

        Measured joint values are not clipped to command limits.
        """
        q = dict(zip(ARM_JOINTS, _vector(arm, 3, "arm")))
        if not np.isscalar(grip) or not np.isfinite(grip):
            raise ValueError("Expected a finite finger travel")
        q.update(dict.fromkeys(GRIPPER_JOINTS, grip))
        angles = np.zeros(4) if tilt is None else _vector(tilt, 4, "tilt")
        if self.variant == "quad" and np.any(angles):
            raise ValueError("The fixed-rotor quad has no tilt joints")
        q.update(zip(TILT_JOINTS, angles))
        q.update(zip(ROTOR_JOINTS, np.zeros(4) if rotor is None else _vector(rotor, 4, "rotor")))
        frames = {"base_link": np.eye(4)}
        for name, parent, child, origin, kind, axis in self._chain:
            frame = frames[parent] @ origin
            if kind == "prismatic":
                frame[:3, 3] += frame[:3, :3] @ axis * q[name]
            elif kind in ("revolute", "continuous") and q[name]:
                frame[:3, :3] = frame[:3, :3] @ Rotation.from_rotvec(axis * q[name]).as_matrix()
            frames[child] = frame
        return frames

    def rotors(self, tilt=None):
        """Return hubs and local +Z thrust axes in FR, RL, FL, RR order.

        Spin signs only affect drag torque, never the thrust direction.
        """
        frames = self.fk(tilt=tilt)
        hubs = np.stack([frames[f"rotor_{i}"] for i in range(4)])
        return hubs[:, :3, 3], hubs[:, :3, 2]

    def inertial(self, arm=WORK_ARM, grip=0.0156, tilt=None, rotor=None):
        """Return total mass, COM, and inertia about that COM in base axes."""
        return self.inertia_from_frames(self.fk(arm, grip, tilt, rotor))

    def inertia_from_frames(self, frames):
        """Compute locked dynamics from a single measured FK, also used for the TCP."""
        poses = np.array([frames[key] for key in self._mass_links]) @ self._origins
        centers = poses[:, :3, 3]
        com = self._masses @ centers / self.mass
        rotations = poses[:, :3, :3]
        local = rotations @ self._tensors @ rotations.transpose(0, 2, 1)
        offset = centers - com
        second = (offset.T * self._masses) @ offset
        tensor = local.sum(axis=0) + np.eye(3) * np.trace(second) - second
        return self.mass, com, tensor
