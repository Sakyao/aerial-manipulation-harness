# SPDX-License-Identifier: Apache-2.0
# Adapted for Isaac Lab 3.0 in the AMG distribution.

"""Expose Isaac Lab math in the WXYZ convention used by AM-Bench."""

import torch
from isaaclab.utils import math as xyzw_math
from isaaclab.utils.math import matrix_from_euler, normalize, sample_gaussian, sample_uniform, skew_symmetric_matrix

from ambench.lab3_io import wxyz_to_xyzw, xyzw_to_wxyz


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return xyzw_math.quat_apply(wxyz_to_xyzw(q), v)


def quat_apply_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return xyzw_math.quat_apply_inverse(wxyz_to_xyzw(q), v)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    return xyzw_to_wxyz(xyzw_math.quat_mul(wxyz_to_xyzw(q1), wxyz_to_xyzw(q2)))


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    return xyzw_to_wxyz(xyzw_math.quat_conjugate(wxyz_to_xyzw(q)))


def quat_unique(q: torch.Tensor) -> torch.Tensor:
    return xyzw_to_wxyz(xyzw_math.quat_unique(wxyz_to_xyzw(q)))


def quat_from_euler_xyz(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    return xyzw_to_wxyz(xyzw_math.quat_from_euler_xyz(roll, pitch, yaw))


def euler_xyz_from_quat(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return xyzw_math.euler_xyz_from_quat(wxyz_to_xyzw(q))


def quat_from_angle_axis(angle: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    return xyzw_to_wxyz(xyzw_math.quat_from_angle_axis(angle, axis))


def matrix_from_quat(q: torch.Tensor) -> torch.Tensor:
    return xyzw_math.matrix_from_quat(wxyz_to_xyzw(q))


def quat_from_matrix(matrix: torch.Tensor) -> torch.Tensor:
    return xyzw_to_wxyz(xyzw_math.quat_from_matrix(matrix))


def quat_slerp(q1: torch.Tensor, q2: torch.Tensor, tau: float) -> torch.Tensor:
    return xyzw_to_wxyz(xyzw_math.quat_slerp(wxyz_to_xyzw(q1), wxyz_to_xyzw(q2), tau))


def apply_delta_pose(
    position: torch.Tensor, rotation: torch.Tensor, delta: torch.Tensor, eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    position, rotation_xyzw = xyzw_math.apply_delta_pose(position, wxyz_to_xyzw(rotation), delta, eps)
    return position, xyzw_to_wxyz(rotation_xyzw)
