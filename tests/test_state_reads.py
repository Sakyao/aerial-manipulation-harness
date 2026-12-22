"""Same-step sharing must never reuse a previous step or reset."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from ambench_harness.grasp_eval import ROOT


def test_airvla_control_sample_uses_one_joint_read(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks/air_vla/scripts"))
    monkeypatch.syspath_prepend(str(ROOT / "platforms/amg"))
    from amg_airvla.policy import sensor_observation
    from amg_airvla.robot_io import AmgRobotIO

    io = AmgRobotIO.__new__(AmgRobotIO)
    io.armJointIndices, io.gripperJointIndices = [1, 3], [0, 2]
    io.kin = SimpleNamespace(toolOffset=.065, forwardKinematics=lambda p, q, arm, offset: (p, q, None))
    io.getBasePose = Mock(return_value=(np.zeros(3), np.array([1., 0., 0., 0.])))
    io.getArmJointVelocities = Mock(return_value=np.zeros(2))
    joints = np.array([.01, 1., .03, 2.])
    io.getJointPositions = Mock(return_value=joints)
    robot, fingers = io.read_control_state()
    obs = sensor_observation(io, {}, "pick up", 0., robot=robot)
    io.getBasePose.assert_called_once()
    io.getJointPositions.assert_called_once()
    np.testing.assert_array_equal(obs["robot"]["arm_joint_pos"], [1., 2.])
    assert obs["robot"]["gripper_finger_m"] == pytest.approx(.02)
    joints[:] = 0.
    np.testing.assert_array_equal(fingers, [.01, .03])
    assert io.observation()["gripper_finger_m"] == 0.


def test_lemon_observation_reads_each_field_once_after_reset(monkeypatch):
    pytest.importorskip("isaaclab")
    from ambench.tasks.lemon_harvesting import lemon_harvesting_env as lemon

    links = torch.zeros(1, 2, 13)
    joints = torch.tensor([[1., 2., .01, .03]])
    env = SimpleNamespace(
        robot=dict(body_link_state_w=links, joint_pos=joints, joint_vel=torch.zeros_like(joints)),
        lemon_object=dict(root_pos_w=torch.zeros(1, 3)), container=dict(root_pos_w=torch.ones(1, 3)),
        scene=SimpleNamespace(env_origins=torch.zeros(1, 3)), robot_io=SimpleNamespace(has_arm=True),
        num_envs=1, ee_link_idx=1, base_link_idx=0, arm_joint_ids=[0, 1], gripper_joint_ids=[2, 3])
    read = Mock(side_effect=lambda obj, key: obj[key])
    monkeypatch.setattr(lemon, "asset_data", read)
    for value in (1., 2.):
        links[0, 1, 0] = value
        joints[0, 0] = value
        read.reset_mock()
        state = lemon.LemonHarvesting._get_observations(env)["policy"][0]
        fields = [call.args[1] for call in read.call_args_list]
        assert fields.count("body_link_state_w") == fields.count("joint_pos") == 1
        assert state["ee_pos"][0] == state["arm_joint_pos"][0] == value
        assert state["gripper_width"].item() == pytest.approx(.04)
