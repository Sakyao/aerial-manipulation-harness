"""Isaac geometry, rigid bodies and episode resets for the shelf task."""

import numpy as np

from amg.cfgops.grasp.shelf import (
    BACK_X,
    BOARD_THICKNESS,
    BOWL_BOTTOM_THICKNESS,
    BOWL_INNER_RADIUS,
    BOWL_SUPPORT_Z,
    BOWL_WALL_HEIGHT,
    FRONT_X,
    HALF_WIDTH,
    ITEMS,
    LOWER_SURFACE_Z,
    PICK_SURFACE_Z,
    UPPER_UNDERSIDE_Z,
)
from amg.isaac.scene import AmgScene
from amg.isaac.scene_cfg import SceneCfgBuilder

TABLE_SURFACE_Z = 1.10
TABLE_HOME_Y = (-0.37, 0.0, 0.37)


class ShelfSceneCfgBuilder(SceneCfgBuilder):
    def build(self, cfg, plan, withTaskObjects=True):
        from isaaclab import sim as simUtils
        from isaaclab.assets import AssetBaseCfg, RigidObjectCfg

        sceneCfg = super().build(cfg, plan, withTaskObjects=False)
        material = self.materialCfg(simUtils, plan)
        collision = simUtils.UsdPhysicsCollisionCfg(collision_enabled=True)
        frameColor = simUtils.PreviewSurfaceCfg(diffuse_color=(0.28, 0.32, 0.36))
        depth = BACK_X - FRONT_X
        centerX = 0.5 * (FRONT_X + BACK_X)
        upperSurface = UPPER_UNDERSIDE_Z + BOARD_THICKNESS
        floorZ = -0.50  # Top of the ground slab built by SceneCfgBuilder.
        rackHeight = upperSurface - floorZ
        rackCenterZ = floorZ + 0.5 * rackHeight

        def addStatic(name, group, spawn, pos, rot=(0.0, 0.0, 0.0, 1.0)):
            setattr(sceneCfg, name, AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{group}/{name}",
                spawn=spawn,
                init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot),
            ))

        def addBox(name, group, size, pos, color=frameColor, yaw=0.0):
            addStatic(name, group, simUtils.CuboidCfg(
                size=size, collision_props=collision, physics_material=material,
                visual_material=color,
            ), pos, self.yawQuaternion(yaw))

        tabletop = getattr(cfg, "activeScene", None) == "table"
        if tabletop:
            addBox("tabletop", "Worktable", (0.56, 1.40, 0.04),
                   (0.24, 0.0, TABLE_SURFACE_Z - 0.02))
            for i, y in enumerate((-0.57, 0.57)):
                height = TABLE_SURFACE_Z - 0.04 - floorZ
                addBox(f"table_leg_{i}", "Worktable", (0.065, 0.065, height),
                       (0.44, y, floorZ + height / 2))
            addBox("occluder", "Worktable", (0.11, 0.19, 0.19),
                   (0.09, -0.28, TABLE_SURFACE_Z + 0.095))
        else:
            for name, surface in (
                ("lower", LOWER_SURFACE_Z), ("middle", PICK_SURFACE_Z), ("upper", upperSurface),
            ):
                addBox(name, "Shelf", (depth, 2 * HALF_WIDTH, BOARD_THICKNESS),
                       (centerX, 0.0, surface - 0.5 * BOARD_THICKNESS))
            postSize = 0.035
            for row, x in enumerate((FRONT_X, BACK_X)):
                for side, y in enumerate((-HALF_WIDTH, HALF_WIDTH)):
                    addBox(f"post_{row}_{side}", "Shelf", (postSize, postSize, rackHeight),
                           (x, y, rackCenterZ))
            addBox("back", "Shelf", (BOARD_THICKNESS, 2 * HALF_WIDTH, rackHeight),
                   (BACK_X + 0.5 * BOARD_THICKNESS, 0.0, rackCenterZ))

        bowlX, bowlY, bowlFloor = cfg.shelfBowlCenter
        station = "PlacementStation"
        # Cantilever the deck toward the gripper. The upright stays on the far side,
        # away from the nominal base and rotors during release.
        deckThickness = 0.035
        addBox("bowl_deck", station, (0.51, 0.34, deckThickness),
               (bowlX + 0.08, bowlY, BOWL_SUPPORT_Z - 0.5 * deckThickness))
        postHeight = BOWL_SUPPORT_Z - deckThickness - floorZ
        addBox("bowl_post", station, (0.07, 0.07, postHeight),
               (bowlX + 0.28, bowlY, floorZ + 0.5 * postHeight))

        # Separate collision primitives preserve the hollow interior on all PhysX
        # backends. A single convex hull of the bowl would cap the opening.
        bowlColor = simUtils.PreviewSurfaceCfg(diffuse_color=(0.06, 0.63, 0.48))
        wallCount, wallThickness = 16, 0.012
        outerRadius = BOWL_INNER_RADIUS + wallThickness
        addStatic("bowl_bottom", station, simUtils.CylinderCfg(
            radius=float(outerRadius / np.cos(np.pi / wallCount)),
            height=BOWL_BOTTOM_THICKNESS, collision_props=collision,
            physics_material=material, visual_material=bowlColor,
        ), (bowlX, bowlY, bowlFloor - 0.5 * BOWL_BOTTOM_THICKNESS))
        wallRadius = BOWL_INNER_RADIUS + 0.5 * wallThickness
        wallLength = float(2 * outerRadius * np.tan(np.pi / wallCount))
        for i in range(wallCount):
            yaw = 2 * np.pi * i / wallCount
            addBox(f"bowl_wall_{i}", station, (wallThickness, wallLength, BOWL_WALL_HEIGHT),
                   (bowlX + wallRadius * float(np.cos(yaw)),
                    bowlY + wallRadius * float(np.sin(yaw)),
                    bowlFloor + 0.5 * BOWL_WALL_HEIGHT), bowlColor, yaw)

        for i, (name, item) in enumerate(ITEMS.items()):
            spawnArgs = dict(
                rigid_props=simUtils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
                mass_props=simUtils.MassCfg(mass=0.20),
                collision_props=collision,
                physics_material=material,
                visual_material=simUtils.PreviewSurfaceCfg(diffuse_color=item.color),
            )
            if item.shape == "cylinder":
                spawn = simUtils.CylinderCfg(radius=item.size[0] / 2, height=item.size[2], **spawnArgs)
            else:
                spawn = simUtils.CuboidCfg(size=item.size, **spawnArgs)
            setattr(sceneCfg, name, RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/ShelfGoods/{name}",
                spawn=spawn,
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(0.23, TABLE_HOME_Y[i], TABLE_SURFACE_Z + item.size[2] / 2)
                    if tabletop else item.home),
            ))
        return sceneCfg

    def buildOverviewCamera(self, sceneCfg, cfg, simUtils):
        from isaaclab.sensors import TiledCameraCfg

        view = cfg.view
        sceneCfg.overview = self.cameraCfg(
            TiledCameraCfg, simUtils, cfg, "{ENV_REGEX_NS}/CameraOverview",
            view.overviewWidth, view.overviewHeight, ["rgb", "depth"],
            list(view.cameraEye), view.overviewFocalLength,
            rot=self.lookAtRot(view.cameraEye, view.cameraTarget),
        )


class ShelfScene(AmgScene):
    """Scene interface for future teachers or policies. Poses are in world coordinates."""

    def __init__(self, cfg):
        super().__init__(cfg, withTaskObjects=False, sceneBuilder=ShelfSceneCfgBuilder())
        self.setTarget(cfg.shelfTarget)

    def setTarget(self, target):
        self.target = target
        self.instruction = f"Take the {ITEMS[target].label} from the shelf and put it in the green bowl."

    def reset(self):
        super().reset()
        self.resetObjects()

    def resetEpisode(self, plan, placements):
        super().resetEpisode(plan)
        self.resetObjects(placements)

    def resetObjects(self, placements=None):
        for name, item in ITEMS.items():
            pos = item.home if placements is None else placements[name]
            self.writePose(self.scene[name], pos)

    def getBowlPose(self):
        return np.asarray(self.cfg.shelfBowlCenter), np.array([1.0, 0.0, 0.0, 0.0])

    def getGoodsPoses(self):
        return {name: self.poseOf(name) for name in ITEMS}

    def getTargetPose(self):
        return self.poseOf(self.target)
