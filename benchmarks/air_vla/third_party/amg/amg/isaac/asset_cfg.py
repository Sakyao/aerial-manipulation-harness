"""ArticulationCfg builder for the hexa_scorpion UAM asset."""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

ASSET_USD = (
    Path(__file__).resolve().parents[2]
    / "assets"
    / "converted_kit"
    / "hexa_scorpion_4dofarm_nofreemotor"
    / "hexa_scorpion_4dofarm_nofreemotor.usda"
)


class UamAssetCfg:
    defaultPrimPath = "/World/Robot"
    defaultInitPos = (0.0, 0.0, 0.0)
    gripperOpenPos = 0.06
    armStiffness = 100.0
    armDamping = 5.0
    armature = 0.0
    effortLimit = 20.0
    gripperStiffness = 1500.0
    gripperDamping = 15.0
    gripperEffortLimit = 200.0

    def build(self, primPath=None):
        primPath = primPath or self.defaultPrimPath
        return ArticulationCfg(
            prim_path=primPath,
            spawn=sim_utils.UsdFileCfg(usd_path=str(ASSET_USD)),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=self.defaultInitPos,
                joint_pos={
                    "arm_lfinger_joint": self.gripperOpenPos,
                    "arm_rfinger_joint": self.gripperOpenPos,
                },
            ),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=["arm_link.*"],
                    stiffness=self.armStiffness,
                    damping=self.armDamping,
                    armature=self.armature,
                    joint_effort_limit=self.effortLimit,
                ),
                "gripper": ImplicitActuatorCfg(
                    joint_names_expr=["arm_.finger_joint"],
                    stiffness=self.gripperStiffness,
                    damping=self.gripperDamping,
                    armature=self.armature,
                    joint_effort_limit=self.gripperEffortLimit,
                ),
            },
        )