"""OpenPI transforms for the aerial grasp dataset.

These live in their own importable module because the dataset loader pickles them into worker
processes: a class defined inside a script's main() cannot be looked up there.

OpenPI is imported defensively. The simulation side (which only needs action_hz and the schema
string) must be able to import this module without the training environment installed.
"""

import dataclasses

import numpy as np

try:  # training environment
    from openpi import transforms
    from openpi.training import config as _openpi_config

    _TransformBase = transforms.DataTransformFn
    _DataConfigBase = _openpi_config.LeRobotLiberoDataConfig
    _HAVE_OPENPI = True
except ImportError:  # simulation environment: names are only used for isinstance/typing
    transforms = None
    _openpi_config = None
    _TransformBase = object
    _DataConfigBase = object
    _HAVE_OPENPI = False


@dataclasses.dataclass(frozen=True)
class GraspOutput(_TransformBase):
    """The policy emits world-frame xyz and a close flag; nothing else leaves the model."""

    def __call__(self, data):
        return {"actions": np.asarray(data["actions"])[..., :4]}


@dataclasses.dataclass(frozen=True)
class GraspRepack(_TransformBase):
    """Match this dataset's keys to the Libero inference keys.

    The current LeRobot refuses slash-separated columns while the stock Libero repack still
    expects them. This mapping is idempotent because both the dataset loader and the statistics
    script apply the repack, so a second pass must not fail.
    """

    def __call__(self, data):
        # LiberoInputs reads these exact keys, so remap the dataset's dotted column names onto
        # them rather than onto the short names the stock Libero repack produces.
        if "observation/image" in data:
            return data
        return {
            "observation/image": data["observation.images.front"],
            "observation/wrist_image": data["observation.images.wrist"],
            "observation/state": data["observation.state"],
            "actions": data["actions"],
            "prompt": data["prompt"] if "prompt" in data else data["task"],
        }


if _HAVE_OPENPI:

    @dataclasses.dataclass(frozen=True)
    class GraspDataConfig(_DataConfigBase):
        def create(self, assets_dirs, model_config):
            data = super().create(assets_dirs, model_config)
            # Train on xyz relative to the first observation, then decode back to world-frame
            # xyz for the MPC. The fourth value stays a close command.
            mask = (True, True, True, False)
            group = transforms.Group(
                inputs=[*data.data_transforms.inputs, transforms.DeltaActions(mask)],
                outputs=[transforms.AbsoluteActions(mask), GraspOutput()],
            )
            return dataclasses.replace(
                data,
                repack_transforms=transforms.Group(inputs=[GraspRepack()]),
                data_transforms=group,
                action_sequence_keys=("actions",),
            )

else:  # simulation environment: the training config never gets constructed here
    GraspDataConfig = None
