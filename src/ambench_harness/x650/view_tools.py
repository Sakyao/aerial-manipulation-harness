"""Local inspection tools. No actor, environment or evaluator imports."""
from hashlib import sha256

import numpy as np

from ..agent.observation import Observation
from . import agent_tools, arc_planning, cloud_grasp, grasp_safety, tabletop_policy as camera

BUDGET_S = 26.
VOXEL_M = .035
SWEEP_M = .46
STEP_M = .24
TOOLS = ("sweep", "frontier", "nominal", "cautious", *arc_planning.METHODS)


def frame(observation):
    if (not isinstance(observation, Observation) or not isinstance(observation.instruction, str)
            or not 0 <= observation.remaining_s <= BUDGET_S
            or np.shape(observation.proprioception) != (3,)
            or not np.isfinite(observation.proprioception).all()):
        raise ValueError("Invalid public inspection data")
    return camera.public_frame(dict(rgb=observation.rgb, depth=observation.depth,
                                    K=observation.intrinsics, camera_to_world=observation.camera_pose))


def map_update(observation, known):
    """Accumulate occupied surface voxels. Do not claim coverage of unknown space."""
    xyz, valid = camera.project(frame(observation))
    occupied = valid & (observation.depth > .30) & (observation.depth < 5.)
    cloud = xyz[::4, ::4][occupied[::4, ::4]]
    keys = np.floor(cloud/VOXEL_M).astype(np.int64)
    previous = len(known)
    known.update(map(tuple, keys.tolist()))
    return dict(occupied=len(known), new=len(known)-previous,
                digest=sha256(np.asarray(sorted(known), dtype="<i8").tobytes()).hexdigest())


def lateral(packet, start, method):
    """A single voluntary change of field before any point, contact or reward."""
    packet = camera.public_frame(packet)
    start = np.asarray(start, float)
    if method not in ("left", "right", "arc_frontier") or start.shape != (3,) or not np.isfinite(start).all():
        raise ValueError("Invalid field request")
    optical_right = packet["camera_to_world"][:3,0].copy()
    optical_right[2] = 0.
    camera.require(np.linalg.norm(optical_right) > .9, "unsupported_search_posture")
    right = optical_right/np.linalg.norm(optical_right)
    evidence = {}
    sign = -1. if method == "left" else 1.
    if method == "arc_frontier":
        _, boundaries, proof = arc_planning.request(packet, start, start, method)
        offsets = (boundaries-packet["camera_to_world"][:3,3]) @ right
        sign = -1. if np.sum(offsets < 0) > np.sum(offsets > 0) else 1.
        evidence["arc"] = proof
    return sign*right, evidence


def view_loss(packet):
    """Predict the fraction of mapped points leaving the image under a side step.

    Pure translation at fixed orientation. This geometric estimate cannot
    predict new occlusions or the contents of the unobserved area.
    """
    frame_data = camera.public_frame(packet)
    xyz, valid = camera.project(frame_data)
    valid &= frame_data["depth"] > .30
    if not valid.any():
        return None
    pose = frame_data["camera_to_world"]
    right = pose[:3, 0].copy()
    right[2] = 0.
    if np.linalg.norm(right) <= .9:
        return None
    step = STEP_M*right/np.linalg.norm(right)
    height, width = valid.shape
    losses = {}
    for name, delta in (("left", -step), ("right", step)):
        xyz_camera = (xyz[valid]-pose[:3, 3]-delta) @ pose[:3,:3]
        u, v, z = (xyz_camera @ frame_data["K"].T).T
        keep = ((z > 0) & (u >= -.5*z) & (u < (width-.5)*z)
                & (v >= -.5*z) & (v < (height-.5)*z))
        losses[name] = int(round(100*(1.-float(keep.mean()))))
    return losses


def survey(model, router, packet, *, arm, base=None):
    """Select and execute the initial search tool, using only a camera and odometry.

    Returns a motion for the existing flight adapter. A stop has no motion and
    an unchanged field consumes no second exposure.
    """
    from . import horizontal_policy
    if set(packet) != camera.FIELDS | ({"tcp"} if base is None else set()):
        raise ValueError("Unregistered survey fields")
    frame_data = camera.public_frame({k:packet[k] for k in camera.FIELDS})
    def move(method):
        if method == "current":
            return dict(skill="current_view"), None
        start = packet["tcp"] if base is None else base
        direction, proof = lateral(frame_data, start, method)
        goal = np.asarray(start)+STEP_M*direction
        if base is None:
            commands, check = horizontal_policy.navigation(model, frame_data, start, goal)
        else:
            obs = Observation(router.harness.instruction, frame_data["rgb"], frame_data["depth"],
                              frame_data["K"], frame_data["camera_to_world"], start, BUDGET_S)
            commands = approach(obs, goal, method="nominal")["commands"]
            check = check_motion(model, obs, commands, arm)
        camera.require(len(commands)/camera.HZ <= 5., "view_budget")
        return dict(skill="change_view", goal=goal.tolist(), safety=check, **proof), commands
    try:
        return router.next_view(frame_data["rgb"], move, loss=view_loss(frame_data))
    except (agent_tools.Declined, camera.Abstain, grasp_safety.Refusal) as exc:
        return dict(skill="stop", reason=str(exc)), None


def next_view(observation, history, *, method):
    """Cover two adjacent fields. Order the first by returns at the current edges."""
    packet = frame(observation)
    if method not in ("sweep", "frontier", "arc_frontier") or len(history) > 2:
        raise ValueError("Invalid search strategy")
    if len(history) == 2:
        return dict(action="submit")
    evidence = {}
    if history:
        first, = history
        start = np.asarray(first["origin"])
        goal = 2*start-np.asarray(first["goal"])
    else:
        start = np.asarray(observation.proprioception)
        direction, evidence = lateral(packet, start, "arc_frontier" if method == "arc_frontier" else "right")
        if method == "frontier":
            depth = packet["depth"]
            # A frontier is scored by sparse nearby structure and the fraction
            # of missing depth. Far returns do not imply inspected near space.
            columns = max(1, depth.shape[1]//5)
            def score(block):
                observed = np.isfinite(block) & (block > .30) & (block < 5.)
                return float(np.mean(np.where(observed, np.clip(block, 0., 2.)/2., 1.)))
            if score(depth[:,:columns]) > score(depth[:,-columns:]):
                direction = -direction
        goal = start+SWEEP_M*direction
    return dict(action="move", origin=start.tolist(), goal=goal.tolist(), **evidence)


def approach(observation, estimate, *, method):
    packet = frame(observation)
    if method not in (*agent_tools.SPEED_FACTORS, *arc_planning.PLANNERS):
        raise ValueError("Unregistered transit tool")
    start, goal = np.asarray(observation.proprioception), np.asarray(estimate, float)
    if goal.shape != (3,) or not np.isfinite(goal).all() or np.linalg.norm(goal-start) > 1.05:
        raise ValueError("Goal outside the local inspection envelope")
    if method in arc_planning.PLANNERS:
        commands, proof = arc_planning.commands(packet, start, goal, method, observation.remaining_s)
        return dict(action="move", commands=commands, arc=proof)
    commands = camera.navigate(start, goal, speed_factor=agent_tools.SPEED_FACTORS[method])
    camera.require(len(commands)/camera.HZ <= observation.remaining_s, "navigation_budget")
    return dict(action="move", commands=commands)


def check_motion(model, observation, commands, arm):
    """Mandatory validator, independent of which policy proposed the trajectory."""
    packet = frame(observation)
    path = np.asarray(commands)
    if (path.ndim != 2 or path.shape[1] != 8 or not 2 <= len(path) <= observation.remaining_s*camera.HZ
            or not np.isfinite(path).all() or not np.all(path[:,7] == camera.OPEN)
            or np.any(path[:,6]) or np.linalg.norm(path[0,:3]-observation.proprioception) > 1.e-6
            or np.max(np.linalg.norm(np.diff(path[:,:3],axis=0),axis=1))*camera.HZ > camera.SPEED
            or not np.allclose(path[:,3:6], np.gradient(path[:,:3],1./camera.HZ,axis=0), atol=1.e-7)):
        raise ValueError("Unsafe or malformed transit")
    valid = np.isfinite(packet["depth"]) & (packet["depth"] > .30) & (packet["depth"] < 5.)
    camera.require(np.count_nonzero(valid) >= 100, "insufficient_navigation_depth")
    scene = cloud_grasp.measure(model, cloud_grasp.Observation.capture(dict(packet, mask=valid)))
    transform = model.fk(arm=arm)["gripper_tcp_link"]
    tcp = path[:,:3]+transform[:3,3]
    orientations = np.broadcast_to(transform[:3,:3], (len(path),3,3))
    return grasp_safety.validate_motion(scene, tcp, orientations, len(path))
