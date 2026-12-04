# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0
# Adapted for Isaac Lab 3.0 in the AMG distribution.

from typing import TYPE_CHECKING, cast
from .base import BasePolicy, Waypoint

if TYPE_CHECKING:
    from ambench.tasks.wipe_window.wipe_window_env import WipeWindow


class WipeWindowPolicy(BasePolicy):
    """Scripted policy for wipe-window task."""

    def _get_visible_dots(self, env_id: int = 0):
        """Return visible dot indices and positions for one environment."""
        env = cast("WipeWindow", self.env)
        positions, visibility = env._get_stain_state_w()
        env_origin = env.scene.env_origins[env_id]
        dot_ids = visibility[env_id].nonzero().flatten().cpu().tolist()
        return [(dot_idx, positions[env_id, dot_idx] - env_origin) for dot_idx in dot_ids]

    def generate_trajectory(self, obs, env_id: int = 0):
        """Generate waypoint trajectory for wipe-window task."""
        obs_dict = obs["policy"][env_id]
        ee_pos = obs_dict["ee_pos"]

        init_ee_pose = ee_pos.clone()

        identity_quat = self.identity_quat()

        visible_dots = self._get_visible_dots(env_id=env_id)

        waypoints: list[Waypoint] = []

        waypoints.append(Waypoint(t=0, xyz=init_ee_pose, quat=identity_quat, gripper=-1.0))

        if len(visible_dots) == 0:
            self.waypoints = waypoints
            self._log_trajectory_summary()
            return

        # Visit each visible stain with a short local wipe stroke. Sorting the dots
        # keeps the path stable instead of hopping around the window randomly.
        visible_dots = sorted(visible_dots, key=lambda dot: (dot[1][2].item(), dot[1][1].item()))
        aim_time = 100
        forward_time = 300
        making_contact_time = 100
        pause_time = 40
        sweep_time = 180
        retreat_time = 100

        dot_positions = [dot_pos for _, dot_pos in visible_dots]
        first_pos = dot_positions[0]
        init_far_pos = first_pos.clone()
        init_far_pos[0] = 0.0
        init_far_pos[1] = 0.0
        init_far_pos[2] = 0.7
        waypoints.append(Waypoint(t=100, xyz=init_far_pos, quat=identity_quat, gripper=-1.0))

        current_time = 100

        # Stand off from the stain itself. The window pose is randomised, so an
        # absolute x put the approach in the wrong place whenever it moved.
        hover_offset_x = 0.40

        for dot_pos in dot_positions:
            far = dot_pos.clone()
            far[0] = dot_pos[0] - hover_offset_x
            far[2] -= 0.1

            close = far.clone()
            close[0] = dot_pos[0] - 0.25
            close[1] += 0.01
            close[2] += 0.1

            contact = close.clone()
            contact[0] = dot_pos[0] - 0.215

            sweep = contact.clone()
            sweep[1] -= 0.04

            current_time += aim_time
            waypoints.append(Waypoint(t=current_time, xyz=far, quat=identity_quat, gripper=-1.0))
            current_time += forward_time
            waypoints.append(Waypoint(t=current_time, xyz=close, quat=identity_quat, gripper=-1.0))
            current_time += making_contact_time
            waypoints.append(Waypoint(t=current_time, xyz=contact, quat=identity_quat, gripper=-1.0))
            current_time += pause_time
            waypoints.append(Waypoint(t=current_time, xyz=contact, quat=identity_quat, gripper=-1.0))
            current_time += sweep_time
            waypoints.append(Waypoint(t=current_time, xyz=sweep, quat=identity_quat, gripper=-1.0))
            current_time += pause_time
            waypoints.append(Waypoint(t=current_time, xyz=sweep, quat=identity_quat, gripper=-1.0))
            current_time += retreat_time
            waypoints.append(Waypoint(t=current_time, xyz=far, quat=identity_quat, gripper=-1.0))

        # The base environment increments its counter before checking its time limit.
        last_action_step = max(0, self.env.max_episode_length - 2)
        if current_time > last_action_step:
            for waypoint in waypoints:
                waypoint.t = round(waypoint.t * last_action_step / current_time)

        self.waypoints = waypoints
        self._log_trajectory_summary(f"visible_dots={len(visible_dots)}")
