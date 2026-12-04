# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0
# Adapted for Isaac Lab 3.0 in the AMG distribution.

"""Bind FrameAssembly fixtures to their authored PhysX rigid bodies."""

from collections.abc import Callable

from isaaclab.assets import RigidObjectCfg
from isaaclab.assets.rigid_object.base_rigid_object import BaseRigidObject
from isaaclab.sim import get_current_stage
from pxr import Usd


def rigid_body_path(stage: Usd.Stage, mount_path: str) -> str:
    """Resolve the rigid body within the mounted asset on the composed USD stage."""
    mount = stage.GetPrimAtPath(mount_path)
    if not mount.IsValid():
        raise RuntimeError(f"FrameAssembly asset mount does not exist: {mount_path}")

    bodies = [
        prim.GetPath().pathString
        for prim in Usd.PrimRange(mount, Usd.TraverseInstanceProxies())
        if "PhysicsRigidBodyAPI" in prim.GetAppliedSchemas()
    ]
    if len(bodies) != 1:
        raise RuntimeError(f"Expected one authored rigid body under {mount_path}, found {len(bodies)}: {bodies}")
    return bodies[0]


def fixture_spawner(env_path: str) -> Callable[[RigidObjectCfg], BaseRigidObject]:
    """Create a spawner for the single AMG environment once Kit is running."""
    from isaaclab_physx.assets.rigid_object.rigid_object import RigidObject
    from isaaclab_physx.assets.rigid_object.rigid_object_data import RigidObjectData
    from isaaclab_physx.physics import PhysxManager

    class FrameFixture(RigidObject):
        """Single-environment fixture with an exact physics view path."""

        def _initialize_impl(self) -> None:
            body_path = rigid_body_path(get_current_stage(), self.cfg.prim_path)
            self._physics_sim_view = PhysxManager.get_physics_sim_view()
            self._root_view = self._physics_sim_view.create_rigid_body_view(body_path)
            if self.root_view._backend is None or self.root_view.count != 1:
                raise RuntimeError(f"Failed to bind the FrameAssembly rigid body at {body_path}.")

            self._data = RigidObjectData(self.root_view, self.device)
            self._create_buffers()
            self._process_cfg()
            self.update(0.0)
            self.data.is_primed = True

    def spawn(cfg: RigidObjectCfg) -> RigidObject:
        name = cfg.prim_path.rsplit("/", 1)[-1]
        return FrameFixture(cfg.replace(prim_path=f"{env_path}/{name}"))

    return spawn
