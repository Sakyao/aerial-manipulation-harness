"""Copied sensor input shared by independent visual inspection policies."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Observation:
    """A single calibrated exposure and robot odometry, copied by the adapter."""
    instruction: str
    rgb: object
    depth: object
    intrinsics: object
    camera_pose: object
    proprioception: object
    remaining_s: float
