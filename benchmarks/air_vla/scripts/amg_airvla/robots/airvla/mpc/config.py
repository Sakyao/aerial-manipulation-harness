"""Explicit, serializable full-body NMPC tuning."""
from dataclasses import dataclass, asdict
import json

@dataclass
class MpcConfig:
    horizon_steps: int = 12
    horizon_step_seconds: float = .05
    control_seconds: float = .02
    position_weight: float = 3000.
    orientation_weight: float = 250.
    tool_velocity_weight: float = 8.
    arm_posture_weight: float = 2.
    base_position_weight: float = .5
    level_weight: float = 40.
    yaw_weight: float = 12.
    base_velocity_weight: float = 1.
    angular_velocity_weight: float = 3.
    arm_velocity_weight: float = 4.
    effort_weight: float = .05
    input_change_weight: float = .1
    terminal_multiplier: float = 3.
    motor_force_rate_n_s: float = 1000.
    shoulder_torque_rate_nm_s: float = 150.
    wrist_torque_rate_nm_s: float = 75.
    joint_velocity_limit_rad_s: float = .65
    tilt_limit_rad: float = .45
    disturbance_time_constant_s: float = .2
    disturbance_enabled: bool = True
    constraint_slack_weight: float = 100000.

    @classmethod
    def load(cls, path=None):
        if path is None:
            return cls()
        values = json.loads(path.read_text())
        # Archived controller presets may still contain the retired post-solve settings.
        for key in ("residual_log_stride", "nonlinear_feasibility_tolerance",
                    "maximum_rti_iterations", "maximum_recovery_iterations"):
            values.pop(key, None)
        result = cls(**values)
        if result.horizon_steps<2 or result.horizon_step_seconds<=0 or result.control_seconds<=0:
            raise ValueError('Invalid MPC time grid')
        return result

    def dictionary(self):
        return asdict(self)
