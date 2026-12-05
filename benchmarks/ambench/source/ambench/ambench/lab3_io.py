# SPDX-License-Identifier: Apache-2.0
# Adapted for Isaac Lab 3.0 in the AMG distribution.

"""Isaac Lab 3.0 I/O for AM-Bench's WXYZ observations and task logic."""

import torch
import warp as wp


_QUATERNION_FIELDS = {"body_quat_w", "root_quat_w", "root_link_quat_w"}
_POSE_FIELDS = {"body_link_state_w", "default_root_state", "root_pose_w", "root_state_w"}


def xyzw_to_wxyz(quaternion: torch.Tensor) -> torch.Tensor:
    return quaternion.roll(1, dims=-1)


def wxyz_to_xyzw(quaternion: torch.Tensor) -> torch.Tensor:
    return quaternion.roll(-1, dims=-1)


def xyzw_rotation(rotation: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Convert a WXYZ configuration tuple for Isaac Lab's spawners."""
    w, x, y, z = rotation
    return x, y, z, w


def as_tensor(data) -> torch.Tensor:
    """Read Torch, Isaac Lab ProxyArray, and raw PhysX Warp array values."""
    if isinstance(data, torch.Tensor):
        return data
    if isinstance(data, wp.array):
        return wp.to_torch(data)
    return data.torch


def asset_data(asset, field: str) -> torch.Tensor:
    """Read asset data and preserve the quaternion convention used in the tasks."""
    value = as_tensor(getattr(asset.data, field))
    if field in _QUATERNION_FIELDS:
        return xyzw_to_wxyz(value)
    if field in _POSE_FIELDS:
        return torch.cat((value[..., :3], xyzw_to_wxyz(value[..., 3:7]), value[..., 7:]), dim=-1)
    return value


def write_root_pose(asset, root_pose: torch.Tensor, env_ids=None) -> None:
    pose = torch.cat((root_pose[..., :3], wxyz_to_xyzw(root_pose[..., 3:7])), dim=-1)
    asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)


def write_root_velocity(asset, root_velocity: torch.Tensor, env_ids=None) -> None:
    asset.write_root_velocity_to_sim_index(root_velocity=root_velocity.contiguous(), env_ids=env_ids)


def write_root_state(asset, root_state: torch.Tensor, env_ids=None) -> None:
    write_root_pose(asset, root_state[..., :7], env_ids)
    write_root_velocity(asset, root_state[..., 7:], env_ids)


def write_joint_state(asset, position: torch.Tensor, velocity: torch.Tensor, joint_ids=None, env_ids=None) -> None:
    asset.write_joint_state_to_sim_index(position=position, velocity=velocity, joint_ids=joint_ids, env_ids=env_ids)
