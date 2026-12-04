"""Minimal external-policy example; consumes only sensor/proprioceptive observations."""
import numpy as np


def hold(scene, instruction):
    """Factory for --policy amg_airvla.examples:hold (no model server required)."""
    command = None
    def policy(observation):
        nonlocal command
        if command is None:
            robot = observation['robot']
            command = np.r_[robot['tool_pos'], robot['tool_quat_wxyz'], 1.]
        return command.copy()
    return policy
