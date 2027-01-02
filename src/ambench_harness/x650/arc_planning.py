"""Sensor-only interface to upstream ARC. No dependency on a trial or simulation."""
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import secrets
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

from . import tabletop_policy as camera

PLANNERS = ("arc_astar", "arc_spline")
METHODS = (*PLANNERS, "arc_frontier")
CONFIG = "X650_ARC_PLANNER"
MODE = dict(arc_astar="astar", arc_spline="spline", arc_frontier="explore")
ERRORS = {1: "insufficient_navigation_depth", 2: "arc_endpoint_occupied", 3: "arc_path_obstructed",
          4: "arc_invalid_spline", 5: "arc_endpoint_error", 6: "arc_no_frontier"}


def configured():
    return bool(os.environ.get(CONFIG))


def executable():
    if not configured():
        raise ValueError("Build arc_x650_planning and provide X650_ARC_PLANNER")
    path = Path(os.environ[CONFIG]).resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError("Invalid ARC planning executable")
    return path


def fingerprint():
    return sha256(executable().read_bytes()).hexdigest()


def geometry(frame, start, goal):
    packet = camera.public_frame(frame)
    transform = packet["camera_to_world"]
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    if (start.shape != (3,) or goal.shape != (3,) or not np.isfinite([start, goal]).all()
            or np.linalg.norm(transform[:3,3]-start) > 2.):
        raise ValueError("Invalid public pose")
    camera.require(np.linalg.norm(goal-start) <= 3., "arc_out_of_range")
    eye = [0., 0., 0., 1.]
    poses = np.array([np.r_[transform[:3,3], Rotation.from_matrix(transform[:3,:3]).as_quat()],
                      np.r_[start, eye], np.r_[goal, eye]])
    return dict(poses=poses, K=packet["K"], depth=np.asarray(packet["depth"], dtype="<f4"))


def exchange(data, method):
    from .ros_control import ros_environment
    program = executable()
    python, env = ros_environment(10+secrets.randbelow(80))
    message = io.BytesIO()
    np.savez(message, **data)
    if message.tell() > 8_000_000:
        raise ValueError("Oversized sensor frame")
    # Fail the experiment on middleware errors. Only valid planner refusals
    # can count as a negative policy result.
    proc = subprocess.run([python, "-B", "-m", "arc_x650.planning", str(program), MODE[method]],
                          input=message.getvalue(), stdout=subprocess.PIPE, env=env,
                          timeout=55, check=True)
    return json.loads(proc.stdout)


def request(frame, start, goal, method):
    if method not in MODE:
        raise ValueError("Unsupported ARC method")
    data = geometry(frame, start, goal)
    response = exchange(data, method)
    counts = response.get("counts")
    if (set(response) != {"counts", "path", "frontiers"} or type(counts) is not list or len(counts) != 5
            or any(type(x) is not int or x < 0 for x in counts) or counts[4] != len(response["frontiers"])
            or counts[1] > data["depth"].size or counts[2]+counts[3] > 140**3):
        raise ValueError("Malformed ARC response")
    status, hits, obstacles, free, clusters = counts
    for name in ("path", "frontiers"):
        points = np.asarray(response[name], float)
        if points.size and (points.shape != (len(points), 3) or not np.isfinite(points).all()):
            raise ValueError("Invalid ARC points")
    if status:
        if response["path"] or status not in (*ERRORS, 11, 12, 13, 14, 21, 22, 23, 24, 25, 26):
            raise ValueError("Unregistered ARC planner result")
        raise camera.Abstain(ERRORS.get(status, f"arc_plan_failed_{status}"))
    if hits < 64 or free+obstacles == 0:
        raise ValueError("Missing map evidence")
    path = np.asarray(response["path"], float)
    if method == "arc_frontier":
        if not clusters or len(path):
            raise ValueError("Missing ARC frontier")
    elif (not 2 <= len(path) <= 512 or (method == "arc_spline" and len(path) != 65)
          or not np.allclose(path[[0,-1]], [start,goal], atol=1.e-8, rtol=0.)):
        raise ValueError("ARC origin, destination or sample count changed")
    evidence = dict(backend=method, returns=hits, occupied=obstacles, free=free, clusters=clusters,
                    path=response["path"], frontier_sha256=sha256(np.asarray(
                    response["frontiers"],dtype="<f8").tobytes()).hexdigest())
    return path, np.asarray(response["frontiers"], float), evidence


def positions(path, method, max_speed, available, settle=.75):
    """Retime the checked geometric path. The same external sweep check follows."""
    if method not in PLANNERS or not 0 < max_speed <= .20 or not 0 < available <= 270:
        raise ValueError("Invalid planner limits")
    if method == "arc_spline":
        from scipy.interpolate import CubicSpline
        curve = CubicSpline(np.linspace(0, 1, len(path)), path, axis=0)
        peak = np.linalg.norm(curve(np.linspace(0, 1, 512), 1), axis=1).max()
        segments = [(curve, peak)]
    else:
        segments = [(lambda u, a=a, b=b: a+u[:, None]*(b-a), np.linalg.norm(b-a))
                    for a, b in zip(path, path[1:])]
    chunks, used = [], 0
    for curve, scale in segments:
        duration = max(1., 1.875*scale/(.98*max_speed))
        ticks = int(np.ceil(duration*camera.HZ))
        used += ticks
        camera.require(used/camera.HZ+settle <= available, "navigation_budget")
        chunks.append(curve(camera._blend(np.arange(ticks)/ticks, 0., 1.)))
    chunks.append(np.repeat(path[-1:], int(np.ceil(settle*camera.HZ)), axis=0))
    samples = np.concatenate(chunks)
    speed = np.linalg.norm(np.diff(samples, axis=0), axis=1)*camera.HZ
    camera.require(speed.max() <= max_speed, "arc_speed_limit")
    return samples


def tcp_path(frame, start, goal, method, speed, available, settle):
    from .side_motion import Schedule, OPEN
    path, _, proof = request(frame, start, goal, method)
    points = positions(path, method, speed, available, settle)
    n = len(points)
    return Schedule(points, np.full(n, OPEN), np.repeat("approach", n),
                    np.repeat("inspect", n), np.zeros(n)), proof


def commands(frame, start, goal, method, available):
    path, _, proof = request(frame, start, goal, method)
    p = positions(path, method, camera.SPEED, available)
    return np.column_stack((p, np.gradient(p, 1./camera.HZ, axis=0),
                            np.zeros(len(p)), np.full(len(p), camera.OPEN))), proof
