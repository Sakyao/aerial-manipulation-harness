"""Task names, command conventions, and sensor-only data for the AM-Bench adapter."""

from dataclasses import dataclass
import json
from math import sqrt
from pathlib import Path

import numpy as np

from amg.core.model.gripper import GripperConfig


UPSTREAM_REVISION = "60bf5b73041df4eab571f7d9f0a297aeecbf2e0d"
# The language channel is part of the benchmark, not something to paraphrase: the official file
# names the discriminating attributes ("the yellow lemon", "the red can", "the red stain") and the
# direction of motion ("upwards", "to the right", "clockwise"). Our own rewritten sentences dropped
# all of that - measured, "Pick the lemon..." made the detector return the six red limes on the same
# wall, while the official wording excludes them by itself.
_INSTRUCTION_FILE = (Path(__file__).resolve().parents[3]
                     / "third_party/ambench/scripts/data/am_bench_language_instructions.json")

# Tasks the official file does not cover, plus the fallback if it cannot be read.
_FALLBACK_INSTRUCTIONS = {
    "CabinetPickPlace": "open the cabinet sliding door, pick up the red can, and place it on top of the cabinet",
    "FrameAssembly": "pick up the frame and install it on the four posts",
    "LemonHarvesting": "pick the yellow lemon and place it in the bin",
    "NDT": "Reach the inspection marker and hold the end effector at the inspection pose.",
    "OpenDoor": "open the door",
    "PegInHole": "insert the peg into the hole",
    "PressButton": "press the button",
    "PullLever": "pull the lever upwards",
    "PushSlider": "push the slider to the right",
    "RotateValve": "rotate the valve clockwise",
    "TossBall": "toss the ball into the bin",
    "WipeWindow": "clear the red stain on the window",
}


def _load_instructions() -> dict[str, str]:
    """Official instruction per task, keyed without the robot/action suffix."""
    table = dict(_FALLBACK_INSTRUCTIONS)
    try:
        raw = json.loads(_INSTRUCTION_FILE.read_text())
    except (OSError, ValueError):
        return table
    for key, sentence in raw.items():
        task = key.replace("EEAbsPID", "").strip()
        if task in table and isinstance(sentence, str) and sentence.strip():
            table[task] = sentence.strip()
    return table


TASK_INSTRUCTIONS = _load_instructions()

ARM_JOINT_NAMES = (
    "arm_link1_pitch_joint",
    "arm_link2_pitch_joint",
    "arm_link3_pitch_joint",
    "arm_link4_roll_joint",
)
FINGER_JOINT_NAMES = ("arm_lfinger_joint", "arm_rfinger_joint")
BASE_LINK = "base_link"
END_EFFECTOR_LINK = "manipulation_link4_roll_link"
# Both wrist pivots have the same position at zero joint angles. The AMG USD
# authors the wrist frame with a +90 degree rotation about its local tool axis.
COMMAND_TO_LINK_WXYZ = (sqrt(0.5), sqrt(0.5), 0.0, 0.0)
ARM_RESET_SIGNS = (1.0, 1.0, -1.0, -1.0)

PROPRIOCEPTION_FIELDS = (
    "ee_pos", "ee_quat", "ee_lin_vel", "ee_ang_vel", "base_pos", "base_quat",
    "base_lin_vel", "base_ang_vel", "arm_joint_pos", "arm_joint_vel", "gripper_width",
)


def upstream_id(task: str) -> str:
    """Use the upstream underactuated four-joint hexarotor variant as the template."""
    if task not in TASK_INSTRUCTIONS:
        raise ValueError(f"Unknown AM-Bench task {task!r}")
    return f"{task}-Am-UAHexa-Abs-PID-Direct-v0"


def amg_id(task: str) -> str:
    if task not in TASK_INSTRUCTIONS:
        raise ValueError(f"Unknown AM-Bench task {task!r}")
    return f"{task}-Am-AMGHexa-Abs-MPC-Direct-v0"


def reset_joint_positions(upstream_positions: dict[str, float]) -> dict[str, float]:
    """Translate the upstream reset posture into the AMG joint-axis conventions."""
    positions = {
        name: sign * upstream_positions[name]
        for name, sign in zip(ARM_JOINT_NAMES, ARM_RESET_SIGNS, strict=True)
    }
    for name in FINGER_JOINT_NAMES:
        positions[name] = float(np.clip(upstream_positions[name], GripperConfig.closeValue, GripperConfig.openValue))
    return positions


def finger_position_for_width(width_m: float) -> float:
    """The measured aperture is the sum of two symmetrical finger travels."""
    if not 0 < width_m <= 2 * GripperConfig.openValue:
        raise ValueError(f"Object width {width_m} m is outside the AMG gripper range.")
    return max(width_m / 2, GripperConfig.closeValue)


def gripper_action_for_position(finger_m: float) -> float:
    fraction = (finger_m - GripperConfig.closeValue) / (GripperConfig.openValue - GripperConfig.closeValue)
    return float(np.clip(2.0 * fraction - 1.0, -1.0, 1.0))


def as_numpy(value) -> np.ndarray:
    """Copy policy data out of the simulator's mutable buffers."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.array(value, copy=True)


def validate_action(value) -> np.ndarray:
    """Return one normalized [xyz, quaternion WXYZ, jaw] benchmark action."""
    action = as_numpy(value).astype(np.float32)
    if action.shape == (1, 8):
        action = action[0]
    if action.shape != (8,) or not np.isfinite(action).all():
        raise ValueError("Expected a finite 8-D EE action [x,y,z,w,qx,qy,qz,jaw].")
    norm = np.linalg.norm(action[3:7].astype(np.float64))
    if norm < 1e-6:
        raise ValueError("The EE quaternion must be nonzero.")
    action[3:7] /= norm
    action[7] = np.clip(action[7], -1.0, 1.0)
    return action


def select_proprioception(raw_observation: dict) -> dict[str, np.ndarray]:
    """Allowlist robot values before passing observations to a visual policy."""
    state = raw_observation["policy"][0]
    return {name: as_numpy(state[name]) for name in PROPRIOCEPTION_FIELDS if name in state}


@dataclass(frozen=True)
class RotorCalibration:
    """Optional measured rotor data in the AMG base-link body frame."""

    positions_b: np.ndarray
    thrust_axes_b: np.ndarray
    spin_directions: np.ndarray
    thrust_limits: tuple[float, float]
    reaction_torque_ratio: float
    propeller_radius: float
    fully_actuated: bool
    response_time_constant_s: float | None
    normalized_acceleration_limit_per_s: float | None
    aerodynamics: dict | None

    @classmethod
    def from_file(cls, path: Path) -> "RotorCalibration":
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
        if not isinstance(data, dict):
            raise ValueError("Rotor calibration must contain a JSON object.")
        positions = np.asarray(data["positions_b_m"], dtype=float)
        axes = np.asarray(data["thrust_axes_b"], dtype=float)
        spin = np.asarray(data["spin_directions"], dtype=float)
        if positions.shape != (6, 3) or axes.shape != (6, 3) or spin.shape != (6,):
            raise ValueError("Specify six 3D rotor positions, six unit thrust axes and six spin signs.")
        if not np.isfinite(positions).all() or not np.allclose(np.linalg.norm(axes, axis=1), 1.0, atol=1e-6):
            raise ValueError("Rotor positions must be finite and thrust axes must have unit length.")
        if not np.isin(spin, (-1.0, 1.0)).all():
            raise ValueError("Each rotor spin direction must be +1 or -1.")
        limits = tuple(float(value) for value in data["thrust_limits_n"])
        ratio = float(data["reaction_torque_ratio"])
        radius = float(data["propeller_radius_m"])
        if (len(limits) != 2 or not np.isfinite((*limits, ratio, radius)).all()
                or not 0.0 <= limits[0] < limits[1] or ratio < 0.0 or radius <= 0.0):
            raise ValueError("Invalid rotor thrust limits, reaction torque ratio or propeller radius.")
        fully_actuated = data["fully_actuated"]
        if not isinstance(fully_actuated, bool):
            raise ValueError("fully_actuated must be a JSON boolean.")
        dynamics = [data.get(key) for key in ("response_time_constant_s", "normalized_acceleration_limit_per_s")]
        if any(value is not None and (not np.isfinite(value) or value <= 0.0) for value in dynamics):
            raise ValueError("Provided rotor dynamics must be finite and positive.")
        aero = data.get("aerodynamics")
        if aero is not None and not isinstance(aero, dict):
            raise ValueError("aerodynamics must be a JSON object when supplied.")
        return cls(positions, axes, spin, limits, ratio, radius, fully_actuated, *dynamics, aero)
