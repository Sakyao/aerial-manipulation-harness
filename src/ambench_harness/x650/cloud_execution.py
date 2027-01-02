"""Adapter between recorded expert motions and the common measured gripper gate.

Only this adapter constructs an expert reference. Neither the candidate
generator nor the motion checker is given a task, target identity, destination,
scene report, actuator callback or simulator object.
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from . import cloud_grasp, delivery, grasp_safety, side_motion

PERCEPTION = "masked_wrist_depth_calibration_only"
MOTION = "posture_pickup_v1"


@dataclass(frozen=True)
class Pickup:
    tcp: np.ndarray
    rotations: np.ndarray
    closing: int

    @classmethod
    def from_reference(cls, positions, orientation, heading, grip, picking):
        n = int(np.count_nonzero(picking))
        if n < 2 or not picking[:n].all() or picking[n:].any():
            raise ValueError("Expected one continuous acquisition segment")
        fingers = np.asarray(grip[:n])
        changes = np.flatnonzero(np.diff(fingers) < 0)
        if (not len(changes) or np.any(np.diff(fingers) > 0) or
                not np.allclose(fingers[[0, -1]], [side_motion.OPEN, side_motion.CLOSE])):
            raise ValueError("Expected one full closure")
        r = Rotation.from_euler("z", heading[:n, None]).as_matrix() @ orientation
        return cls(positions[:n], r, int(changes[0]))

    def check(self, scene, grasp):
        info = grasp["diagnostics"]
        a, b = np.asarray(info["approach_world"]), np.asarray(info["closing_world"])
        axes = np.column_stack((a, b, np.cross(a, b)))
        return grasp_safety.validate_motion(scene, self.tcp, self.rotations, self.closing,
                                            contact_center=grasp["center"], contact_axes=axes)


def _select(model, frame, method, reference):
    """Search before sending any actions. A rejected pose never becomes a grasp attempt."""
    errors = Counter()
    try:
        scene = cloud_grasp.measure(model, cloud_grasp.Observation.capture(frame))
        for grasp in cloud_grasp.candidates(scene, method=method, reference_yaw=0.):
            try:
                motion = reference(grasp)
                proof = motion.check(scene, grasp)
            except grasp_safety.Refusal as reason:
                errors[str(reason)] += 1
                continue
            grasp["diagnostics"].update(path=proof, path_rejections=dict(errors))
            return grasp, None
    except grasp_safety.Refusal as reason:
        return None, "geometry_search_refused: " + str(reason)
    return None, "geometry_search_no_safe_path: " + str(dict(errors))


@dataclass(frozen=True)
class TopPolicy:
    home: np.ndarray
    method: str

    @property
    def POLICY(self):
        return cloud_grasp.POLICIES[self.method]

    def evaluate(self, model, frame, *, previous=None):
        if previous is not None:
            raise ValueError("Measured policies require one exposure")
        return top(model, frame, self.home, self.method)


def top(model, frame, home, method):
    """The top posture's prefix does not depend on the delivery fixture."""
    offset = model.fk(arm=delivery.ARM)["gripper_tcp_link"]

    def reference(grasp):
        # The placeholder destination is never reached by the pickup prefix.
        _, phase, base, _, yaw, grip = delivery.trajectory(
            model, home, delivery.ARM, grasp, grasp["center"])
        tcp = base + Rotation.from_euler("z", yaw[:, None]).apply(offset[:3, 3])
        return Pickup.from_reference(tcp, offset[:3, :3], yaw, grip, phase == 0)

    grasp, reason = _select(model, frame, method, reference)
    return "measured", grasp, reason


def side_pickup(view, grasp, direction):
    """Same approach, close and extraction profile for every horizontal wrist.

    The work order supplies a unit withdrawal vector only. It cannot
    override grip, stance, distances, speeds or the contact point.
    """
    direction = np.asarray(direction, dtype=float)
    if direction.shape != (3,) or not np.isclose(np.linalg.norm(direction), 1., rtol=0., atol=1.e-8):
        raise ValueError("Expected a unit withdrawal direction")
    point = np.asarray(grasp["center"], dtype=float)
    yaw = float(grasp["yaw"])
    # Approach along the calibrated tool axis, including pitched wrists.
    forward = np.asarray(grasp.get("diagnostics", {}).get(
        "approach_world", [np.cos(yaw), np.sin(yaw), 0.]), float)
    if forward.shape != (3,) or not np.isclose(np.linalg.norm(forward), 1.):
        raise ValueError("Expected a unit approach direction")
    path = side_motion.Route(view)
    path.turn("pick", "align_yaw", yaw)
    path.move("pick", "align", point-.14*forward, .10)
    path.move("pick", "enter", point, .065, hold=.55)
    path.wait("pick", "close", 1.8, side_motion.CLOSE)
    path.move("pick", "extract", point+.14*direction, .085, hold=1.25)
    return path


def side(model, frame, method, view, direction, *, arm=None):
    """Check the motion without requesting a delivery plan or scene information."""
    if arm is None:
        _, arm = side_motion.posture(model)
    frame_rotation = model.fk(arm=arm)["gripper_tcp_link"][:3, :3]

    def reference(grasp):
        grasp_safety.require(abs(grasp["yaw"]) <= np.deg2rad(40), "heading_out_of_range")
        route = side_pickup(view, grasp, direction).finish()
        return Pickup.from_reference(route.tcp, frame_rotation, route.heading,
                                     route.grip, route.phases == "pick")

    return _select(model, frame, method, reference)


def cycle(model, case, report, index, method, move, observe, replay_command):
    """Expert task runner, outside the observation-only proposal interface."""
    from . import side_plan
    view = side_plan.station(case, report, index)
    prefix = side_plan.observation_prefix(case, view)
    if prefix is not None:
        move(prefix)
        view = prefix.tcp[-1]
    frame, receipt = observe(index, side_plan.targets(case)[index], False)
    return after_observation(model, case, report, index, method, move, view, frame, receipt,
                             0 if prefix is None else len(prefix), replay_command)


def after_observation(model, case, report, index, method, move, view, frame, receipt,
                      before, replay_command=None, *, align=False):
    """Shared execution after a single exposure, including time already spent."""
    from . import side_plan
    direction = side_plan.withdrawal_direction(case, index)
    decision, refusal = side(model, frame, method, view, direction)
    if decision is not None:
        delivery_options = {}
        axis = side_plan.assembly_axis(case, index) if align else None
        if axis is not None:
            from . import insertion
            offset, log = insertion.observed_correction(model, frame, decision, axis)
            decision["diagnostics"]["insertion"] = log
            delivery_options["insertion_offset"] = offset
        decision["diagnostics"].update(motion=MOTION, withdrawal_world=direction.tolist())
        receipt["decision"] = decision
        if replay_command is not None:
            decision = replay_command("decision", decision)
        pickup = side_pickup(view, decision, direction)
        expected = pickup.finish()
        if before + len(expected) > 18*side_plan.HZ:
            refusal = "pick_time_budget"
        else:
            try:
                plan = side_plan.transfer(case, view, decision["center"], index,
                                          yaw=decision["yaw"], pickup=pickup, **delivery_options)
            except ValueError as error:
                if str(error) != "Transfer exceeds the time budget":
                    raise
                refusal = "reference_time_budget"
            else:
                n = len(expected)
                if (np.count_nonzero(plan.phases == "pick") != n or
                        any(not np.array_equal(getattr(plan, k)[:n], getattr(expected, k))
                            for k in ("tcp", "heading", "grip", "phases", "segments"))):
                    raise ValueError("Delivery reference modified the checked pickup")
    if refusal is not None:
        receipt["refusal"] = refusal
        hold = side_plan.Route(view)
        hold.wait("pick", "refused", .5)
        move(hold.finish())
        return None, refusal
    move(plan)
    return plan.tcp[-1], None
