"""Three-level shelf, grasp layout, and placement station geometry."""

from dataclasses import dataclass
import os


FRONT_X = 0.12
BACK_X = 0.62
HALF_WIDTH = 0.86
BOARD_THICKNESS = 0.035
LOWER_SURFACE_Z = 0.68
PICK_SURFACE_Z = 1.25
UPPER_UNDERSIDE_Z = 1.54
UPPER_SURFACE_Z = UPPER_UNDERSIDE_Z + BOARD_THICKNESS

# The target may stand on any of the three boards. The drone keeps a fixed start pose,
# so only the reach up/down to the chosen tier changes between episodes.
TIER_SURFACES = (LOWER_SURFACE_Z, PICK_SURFACE_Z, UPPER_SURFACE_Z)
TIER_NAMES = ("lower", "middle", "upper")
# Underside of the board directly above each tier. The top tier is open, so its clearance
# is unbounded; using one constant for every tier made a top-tier lift command a descent.
TIER_CEILINGS = (PICK_SURFACE_Z - BOARD_THICKNESS, UPPER_UNDERSIDE_Z, float("inf"))

# Placement window on a tier: clear of the front posts (x=FRONT_X) and the back panel,
# and between the posts laterally.
PLACE_X_RANGE = (FRONT_X + 0.10, BACK_X - 0.10)
PLACE_Y_RANGE = (-0.42, 0.42)
# Half-width of the straight insertion/withdrawal corridor, including open fingers
# and a tracking margin. Add the neighbouring object's footprint to this envelope.
PICK_CORRIDOR_HALF_WIDTH = 0.12

SHELF_DATASET = "shelf_pick_place_v1"
BOWL_X = FRONT_X - 0.60
BOWL_DEFAULT_Y = 1.20
BOWL_Y_RANGE = (1.15, 1.35)
BOWL_SUPPORT_Z = 0.95
BOWL_BOTTOM_THICKNESS = 0.012
BOWL_FLOOR_Z = BOWL_SUPPORT_Z + BOWL_BOTTOM_THICKNESS
BOWL_INNER_RADIUS = 0.115
BOWL_WALL_HEIGHT = 0.055


@dataclass(frozen=True)
class ShelfItem:
    label: str
    shape: str
    size: tuple[float, float, float]
    xy: tuple[float, float]
    color: tuple[float, float, float]

    def homeOn(self, surfaceZ: float) -> tuple[float, float, float]:
        """Centre of the item standing on a board whose top face is ``surfaceZ``."""
        return (*self.xy, surfaceZ + 0.5 * self.size[2])

    @property
    def home(self):
        return self.homeOn(PICK_SURFACE_Z)

    @property
    def footprintRadius(self):
        if self.shape == "cylinder":
            return 0.5 * self.size[0]
        return 0.5 * (self.size[0] ** 2 + self.size[1] ** 2) ** 0.5


# The cylinder dimensions are diameter, diameter and height. Keep every item inside
# the jaw span while varying the shape, depth and lateral position of the grasp.
ITEMS = {
    "red_can": ShelfItem("red can", "cylinder", (0.052, 0.052, 0.080), (0.30, -0.31), (0.72, 0.10, 0.08)),
    "blue_box": ShelfItem("blue box", "box", (0.055, 0.050, 0.084), (0.37, 0.0), (0.08, 0.28, 0.70)),
    "yellow_can": ShelfItem("yellow can", "cylinder", (0.050, 0.050, 0.090), (0.40, 0.31), (0.85, 0.55, 0.07)),
}


def mcfg(tags):
    from amg.cfgops.base import graspConfig

    target = os.environ.get("AMG_SHELF_TARGET", "blue_box")
    if target not in ITEMS:
        raise ValueError(f"AMG_SHELF_TARGET={target!r}. Choose one of {', '.join(ITEMS)}.")

    cfg = graspConfig("shelf")
    cfg.shelfTarget = target
    modes = [tag for tag in tags if tag in ("expert", "vla")]
    if len(modes) > 1:
        raise ValueError("Choose either grasp.shelf.expert or grasp.shelf.vla.")
    cfg.shelfMode = modes[0] if modes else "preview"
    cfg.shelfSplit = os.environ.get("AMG_SHELF_SPLIT", "eval")
    if cfg.shelfSplit not in ("train", "eval"):
        raise ValueError("AMG_SHELF_SPLIT must be train or eval.")
    cfg.shelfLayoutIndex = int(os.environ.get("AMG_SHELF_LAYOUT_INDEX", "0"))
    if cfg.shelfLayoutIndex < 0:
        raise ValueError("AMG_SHELF_LAYOUT_INDEX must be nonnegative.")
    bowlY = float(os.environ.get("AMG_SHELF_BOWL_Y", BOWL_DEFAULT_Y))
    if not BOWL_Y_RANGE[0] <= abs(bowlY) <= BOWL_Y_RANGE[1]:
        raise ValueError(f"AMG_SHELF_BOWL_Y must have magnitude in {BOWL_Y_RANGE} metres.")
    cfg.shelfBowlCenter = (BOWL_X, bowlY, BOWL_FLOOR_Z)
    if cfg.shelfMode == "vla":
        cfg.vlaUrl = os.environ.get("AMG_VLA_URL", "ws://127.0.0.1:8000")
        cfg.vlaAsync = os.environ.get("AMG_VLA_ASYNC", "0") == "1"
    cfg.scene.spawnTable = False
    # Arm compensation stays off, but not because the arm does not need it.
    # L1Adaptive.compensateArm feeds the observer the *compensated* command (l1.py:156) and
    # stores the result for the next call, so the reference the observer compares against
    # moves with every correction. Measured effect on the shelf grasp: with this off the
    # joint settles 23 deg above the reference, with it on it settles 20 deg below - both
    # about the size of the observer's own 0.3 rad clip, i.e. the estimate ratchets to the
    # limit instead of converging. A mis-signed compensator is worse than none, so the fix
    # belongs in that loop; until then the servo itself carries the load.
    cfg.l1.enableArm = False
    cfg.avoidance.useCamera = True
    cfg.avoidance.useLidar = False
    cfg.control.baseInitXy = [-0.80, 0.0]
    cfg.control.duration = 6.0 if cfg.shelfMode == "preview" else 80.0

    cfg.view.enableCameras = True
    cfg.view.overview = True
    cfg.view.record = True
    cfg.view.recordFps = 10
    cfg.camera.fps = 10
    cfg.view.cameraEye = [-3.2, -2.35 if bowlY > 0 else 2.35, 2.5]
    cfg.view.cameraTarget = [-0.05, 0.20 if bowlY > 0 else -0.20, 1.10]
    return cfg
