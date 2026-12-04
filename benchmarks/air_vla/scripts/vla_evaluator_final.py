#!/usr/bin/env python3
"""AIR-VLA evaluator: four RGB cameras, 8D position state, 12D hybrid actions.

Adapted from https://github.com/SpencerSon2001/AIR-VLA/blob/main/scripts/vla_evaluator.py
Upstream scoring is retained; simulation/control and transport are corrected.
Run --help. inspect/probe/serve-test do not import Isaac Sim.
"""
import argparse
import asyncio
import json
from pathlib import Path
import time

import numpy as np

CAMERAS = {
    "cam_high": ("drone_rgb", "/World/quadcopter/chassis/Camera"),
    "cam_low": ("perspective_rgb", "/World/Camera_Perspective"),
    "cam_left_wrist": ("side_rgb", "/World/Camera_Side"),
    "cam_right_wrist": ("wrist_rgb", "/World/Franka/panda_hand/Camera_Wrist"),
}


def policy_image(rgb, size=224):
    """Match openpi-client's bilinear resize and centered black padding."""
    from PIL import Image
    if size == 224 and rgb.shape[:2] != (224, 224):
        height, width = rgb.shape[:2]
        ratio = max(width / size, height / size)
        resized_width, resized_height = int(width / ratio), int(height / ratio)
        resized = Image.fromarray(rgb).resize(
            (resized_width, resized_height), resample=Image.Resampling.BILINEAR)
        padded = Image.new("RGB", (size, size), 0)
        padded.paste(resized, ((size - resized_width) // 2, (size - resized_height) // 2))
        rgb = np.asarray(padded)
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255


def pack_array(value):
    # Exact ndarray representation used by openpi_client.msgpack_numpy.
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "VOc":
            raise TypeError(f"Unsupported dtype {value.dtype}")
        return {b"__ndarray__": True, b"data": value.tobytes(),
                b"dtype": value.dtype.str, b"shape": value.shape}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def unpack_array(value):
    if value.get(b"__ndarray__", False):
        return np.frombuffer(value[b"data"], dtype=np.dtype(value[b"dtype"])).reshape(value[b"shape"])
    if value.get(b"__npgeneric__", False):
        return np.dtype(value[b"dtype"]).type(value[b"data"])
    return value


def encode(value):
    import msgpack
    return msgpack.packb(value, default=pack_array)


def decode(value):
    import msgpack
    return msgpack.unpackb(value, object_hook=unpack_array)


def validate_actions(value):
    actions = np.asarray(value, dtype=np.float32)
    if actions.ndim == 1 and actions.size and actions.size % 12 == 0:
        actions = actions.reshape(-1, 12)
    if actions.ndim != 2 or actions.shape[1] != 12 or not len(actions):
        raise ValueError(f"Expected nonempty (H,12) actions, got {actions.shape}")
    if not np.isfinite(actions).all():
        raise ValueError("Actions contain NaN/Inf")
    return actions


def validate_observation(obs):
    state = np.asarray(obs["state"])
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError(f"Expected finite state (8,), got {state.shape}")
    if not isinstance(obs["prompt"], str) or not obs["prompt"].strip():
        raise ValueError("Missing language instruction")
    for name in CAMERAS:
        im = np.asarray(obs["images"][name])
        if im.shape not in {(3, 480, 640), (3, 224, 224)} or im.dtype != np.float32:
            raise ValueError(f"{name}: expected float32 CHW (3,480,640) or (3,224,224), got {im.shape}/{im.dtype}")
        if not np.isfinite(im).all() or im.min() < 0 or im.max() > 1:
            raise ValueError(f"{name}: expected RGB in [0,1]")


class _ThreadedPolicyClient:
    def __init__(self, url, timeout=60):
        import websocket
        self.ws = websocket.create_connection(url, timeout=timeout, enable_multithread=True)
        try:
            # openpi sends metadata immediately upon connection, before requests.
            raw = self.ws.recv()
            if isinstance(raw, str):
                raise RuntimeError(raw)
            self.metadata = decode(raw)
            if not isinstance(self.metadata, dict):
                raise ValueError("Expected openpi server metadata dict")
            print("Server metadata:", self.metadata)
            import queue
            import threading
            self.responses = queue.Queue()
            self.timeout = timeout
            self.closed = threading.Event()
            self.reader = threading.Thread(target=self._receive, daemon=True)
            self.reader.start()
        except Exception:
            self.ws.close()
            raise

    def _receive(self):
        import websocket
        try:
            while not self.closed.is_set():
                try:
                    opcode, data = self.ws.recv_data(control_frame=True)
                except websocket.WebSocketTimeoutException:
                    continue
                # recv_data automatically answers Ping frames, including while
                # simulation/rendering is busy between inference requests.
                if opcode == websocket.ABNF.OPCODE_CLOSE:
                    code = int.from_bytes(data[:2], "big") if len(data) >= 2 else None
                    reason = data[2:].decode("utf-8", errors="replace") if len(data) > 2 else ""
                    raise ConnectionError(f"Policy WebSocket closed: code={code}, reason={reason!r}")
                if opcode in (websocket.ABNF.OPCODE_BINARY, websocket.ABNF.OPCODE_TEXT):
                    self.responses.put(data.decode("utf-8") if opcode == websocket.ABNF.OPCODE_TEXT else data)
        except Exception as error:
            if not self.closed.is_set():
                self.responses.put(error)

    def infer(self, obs):
        import queue
        import websocket
        validate_observation(obs)
        payload = encode(obs)
        # Large float32 image messages can take longer than the server's ping
        # timeout to upload. Release the socket send lock between fragments so
        # the receiver can interleave Pong control frames during the upload.
        fragment_size = 64 * 1024
        for offset in range(0, len(payload), fragment_size):
            end = min(offset + fragment_size, len(payload))
            opcode = websocket.ABNF.OPCODE_BINARY if offset == 0 else websocket.ABNF.OPCODE_CONT
            self.ws.send_frame(websocket.ABNF.create_frame(payload[offset:end], opcode, fin=end == len(payload)))
            time.sleep(0)
        try:
            raw = self.responses.get(timeout=self.timeout)
        except queue.Empty:
            raise TimeoutError(f"Policy did not respond within {self.timeout}s") from None
        if isinstance(raw, Exception):
            raise raw
        if isinstance(raw, str):
            raise RuntimeError(f"Policy server error: {raw}")
        result = decode(raw)
        if not isinstance(result, dict):
            raise ValueError("Expected response dict")
        value = result.get("actions")
        if value is None:
            value = result.get(b"actions")
        if value is None:
            raise ValueError("Response is missing actions")
        return validate_actions(value)

    def close(self):
        self.closed.set()
        self.ws.close()
        self.reader.join(timeout=2)


def _policy_process(connection, url, timeout):
    """Keep socket I/O independent of the simulator's Python GIL."""
    client = None
    try:
        client = _ThreadedPolicyClient(url, timeout)
        connection.send(("metadata", client.metadata))
        while True:
            operation, value = connection.recv()
            if operation == "close":
                break
            if operation != "infer":
                raise ValueError(f"Unknown policy operation: {operation}")
            connection.send(("actions", client.infer(value)))
    except Exception as error:
        try:
            connection.send(("error", f"{type(error).__name__}: {error}"))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if client is not None:
            client.close()
        connection.close()


class PolicyClient:
    def __init__(self, url, timeout=60):
        import multiprocessing
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.timeout = timeout
        self.process = context.Process(target=_policy_process, args=(child, url, timeout), daemon=True)
        self.process.start()
        child.close()
        try:
            self.metadata = self._response("metadata")
        except Exception:
            self.close()
            raise

    def _response(self, expected):
        # An inference includes uploading the observation and awaiting its reply.
        # Each socket phase can consume the configured timeout independently.
        wait_timeout = (2 * self.timeout if expected == "actions" else self.timeout) + 5
        if not self.connection.poll(wait_timeout):
            raise TimeoutError(f"Policy worker did not respond within {wait_timeout}s")
        try:
            kind, value = self.connection.recv()
        except EOFError:
            raise ConnectionError(f"Policy worker exited: {self.process.exitcode}") from None
        if kind == "error":
            raise RuntimeError(value)
        if kind != expected:
            raise RuntimeError(f"Expected {expected}, received {kind}")
        return value

    def infer(self, obs):
        validate_observation(obs)
        self.connection.send(("infer", obs))
        return validate_actions(self._response("actions"))

    def close(self):
        if self.process.is_alive():
            try:
                self.connection.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
            self.process.join(timeout=3)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
        self.connection.close()


def load_episode(path):
    import h5py
    with h5py.File(path, "r") as f:
        state = np.asarray(f["observations/state"][:], dtype=np.float32)
        actions = validate_actions(f["action"][:])
        timestamps = np.asarray(f["timestamps"][:], dtype=np.float64)
        task = f["task"][()]
        if isinstance(task, bytes):
            task = task.decode("utf-8")
        if state.shape != (len(actions), 8) or not np.isfinite(state).all():
            raise ValueError("Invalid state shape/values")
        if timestamps.shape != (len(actions),) or not np.allclose(np.diff(timestamps), .05, atol=1e-4, rtol=0):
            raise ValueError("Expected 20 Hz timestamps")
        for _, (source, _) in CAMERAS.items():
            d = f[f"observations/images/{source}"]
            if d.shape != (len(actions), 480, 640, 3) or d.dtype != np.uint8:
                raise ValueError(f"Invalid camera {source}: {d.shape}/{d.dtype}")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("Invalid task instruction")
    return state, actions, timestamps, task


def hdf5_observation(path, frame):
    import h5py
    state, actions, _, task = load_episode(path)
    if not 0 <= frame < len(actions):
        raise ValueError(f"Frame outside [0,{len(actions)-1}]")
    with h5py.File(path, "r") as f:
        images = {key: np.transpose(f[f"observations/images/{source}"][frame], (2, 0, 1)).astype(np.float32) / 255
                  for key, (source, _) in CAMERAS.items()}
    obs = {"images": images, "state": state[frame], "prompt": task}
    validate_observation(obs)
    return obs


def inspect_episode(args):
    state, actions, _, task = load_episode(args.hdf5)
    report = {"file": str(Path(args.hdf5).resolve()), "task": task,
              "frames": len(actions), "duration_seconds": len(actions) / 20,
              "cameras": list(CAMERAS), "state_shape": list(state.shape),
              "action_shape": list(actions.shape), "action_min": actions.min(0).tolist(),
              "action_max": actions.max(0).tolist(),
              "next_joint_target_max_error": float(np.max(np.abs(actions[:-1, 4:] - state[1:]))) if len(actions) > 1 else None,
              "world_delta_sum": actions[:, :3].sum(0).tolist(),
              "yaw_delta_sum_deg": float(actions[:, 3].sum())}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if len(actions) < 20:
        print("WARNING: fewer than 20 frames; inspect whether this episode was interrupted.")


def probe(args):
    obs = hdf5_observation(args.hdf5, args.frame)
    client = PolicyClient(args.server_url, args.timeout)
    try:
        for i in range(args.requests):
            start = time.monotonic()
            actions = client.infer(obs)
            if args.expect_hold:
                expected = np.concatenate([np.zeros(4), obs["state"]])
                if not np.allclose(actions, expected[None, :], atol=1e-6):
                    raise ValueError("Mock hold response differs from input state")
            print(f"request={i+1} shape={actions.shape} latency_ms={(time.monotonic()-start)*1000:.1f}")
            print("first_action:", actions[0].tolist())
    finally:
        client.close()
    print("PASS: metadata handshake, four-camera request and finite 12D response.")


def serve_test(args):
    import websockets

    async def handler(ws, *unused):
        await ws.send(encode({"test_server": True, "action_dim": 12, "state_dim": 8, "cameras": list(CAMERAS)}))
        try:
            async for message in ws:
                obs = decode(message)
                validate_observation(obs)
                # A protocol diagnostic, not a trained policy: hold arm/fingers, no UAV motion.
                action = np.concatenate([np.zeros(4, dtype=np.float32), obs["state"]])
                await ws.send(encode({"actions": np.repeat(action[None], 5, axis=0)}))
        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception as exc:
            await ws.send(str(exc))
            raise

    async def main():
        async with websockets.serve(handler, args.host, args.port, compression=None, max_size=None):
            print(f"Diagnostic hold server: ws://{args.host}:{args.port}", flush=True)
            await asyncio.Future()
    asyncio.run(main())


def initialize_sim(headless, gpu=None):
    global simulation_app, World, XFormPrim, SingleRigidPrim, Franka, ArticulationAction
    global open_stage, rep, omni, R
    from isaacsim import SimulationApp
    config = {"headless": headless, "enable_cameras": True}
    if gpu is not None:
        config.update(active_gpu=gpu, physics_gpu=gpu, multi_gpu=False)
    simulation_app = SimulationApp(config)
    import omni.usd
    import omni.replicator.core as rep
    from isaacsim.core.api import World
    from isaacsim.core.prims import XFormPrim, SingleRigidPrim
    from isaacsim.robot.manipulators.examples.franka import Franka
    from omni.isaac.core.utils.stage import open_stage
    from omni.isaac.core.utils.types import ArticulationAction
    from scipy.spatial.transform import Rotation as R


def action_pose(position, quaternion_wxyz, action, frame):
    """Pure math, also used by simulation and offline coordinate checks."""
    from scipy.spatial.transform import Rotation
    q = np.asarray(quaternion_wxyz)
    rotation = Rotation.from_quat(q[[1, 2, 3, 0]])
    delta = np.asarray(action[:3], dtype=np.float64)
    if frame == "body":
        yaw = rotation.as_euler("xyz")[2]
        delta = Rotation.from_euler("z", yaw).apply(delta)
    # Apply world-z yaw increment while preserving existing roll/pitch.
    new_rotation = Rotation.from_euler("z", float(action[3]), degrees=True) * rotation
    q_xyzw = new_rotation.as_quat()
    return np.asarray(position) + delta, q_xyzw[[3, 0, 1, 2]]


class ContactDiagnostics:
    """Read contact forces and conservative collider bounds without retuning dynamics."""
    def __init__(self, world, stage, target, output):
        from pxr import Usd, UsdGeom, UsdPhysics
        from isaacsim.core.prims import RigidPrim
        self.paths = ["/World/Franka/panda_hand", "/World/Franka/panda_leftfinger",
                      "/World/Franka/panda_rightfinger", target]
        self.view = world.scene.add(RigidPrim(
            prim_paths_expr=self.paths, name="grasp_contact_diagnostics",
            reset_xform_properties=False, track_contact_forces=True,
            contact_filter_prim_paths_expr=[[target] for _ in self.paths], max_contact_count=4096,
            disable_stablization=False))
        self.corners = {}
        metadata = {"target": target, "bodies": {},
                    "bounds_note": "Conservative AABBs from collider geometry; overlap alone does not prove contact"}
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                                 [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy, UsdGeom.Tokens.render])
        for path in self.paths:
            body = stage.GetPrimAtPath(path)
            if not body.IsValid():
                raise ValueError(f"Missing contact diagnostic body: {path}")
            mat = np.asarray(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            scale = np.linalg.norm(mat[:3, :3], axis=1)
            lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
            colliders = []
            for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                bound = cache.ComputeRelativeBound(prim, body).ComputeAlignedRange()
                lo, hi = np.asarray(bound.GetMin()), np.asarray(bound.GetMax())
                lower, upper = np.minimum(lower, lo), np.maximum(upper, hi)
                attrs = {a.GetName(): str(a.Get()) for a in prim.GetAttributes()
                         if a.GetName().startswith(("physics:", "physxCollision:"))}
                colliders.append({"path": str(prim.GetPath()), "attributes": attrs,
                                  "local_min": lo.tolist(), "local_max": hi.tolist()})
            if not colliders:
                raise ValueError(f"No collider found under {path}")
            self.corners[path] = np.asarray([[x, y, z] for x in (lower[0], upper[0])
                                             for y in (lower[1], upper[1])
                                             for z in (lower[2], upper[2])]) * scale
            metadata["bodies"][path] = {"world_scale": scale.tolist(), "colliders": colliders,
                                        "physics_attributes": {a.GetName(): str(a.Get()) for a in body.GetAttributes()
                                                               if a.GetName().startswith(("physics:", "physxRigidBody:"))}}
        (output / "contact_scene.json").write_text(json.dumps(metadata, indent=2))

    def forces(self, dt):
        force = self.view.get_contact_force_matrix(dt=dt)
        if force is None:
            raise RuntimeError("Contact force sensor was not initialized")
        return np.asarray(force).reshape(len(self.paths), -1, 3).sum(axis=1)

    def snapshot(self, dt, peak):
        positions, quaternions = self.view.get_world_poses()
        normal, net = self.forces(dt), np.asarray(self.view.get_net_contact_forces(dt=dt))
        raw_force, points, normals, distances, counts, starts = self.view.get_contact_force_data(dt=dt)
        bodies = {}
        for i, path in enumerate(self.paths):
            q = np.asarray(quaternions[i])
            corners = R.from_quat(q[[1, 2, 3, 0]]).apply(self.corners[path]) + positions[i]
            bodies[path] = {"position": positions[i].tolist(), "quaternion_wxyz": q.tolist(),
                            "aabb_min": corners.min(axis=0).tolist(), "aabb_max": corners.max(axis=0).tolist(),
                            "normal_force_from_target_N": normal[i].tolist(),
                            "peak_normal_force_from_target_N": float(peak[i]),
                            "net_contact_force_N": net[i].tolist()}
            count, start = int(np.asarray(counts)[i, 0]), int(np.asarray(starts)[i, 0])
            bodies[path]["contacts_with_target"] = [
                {"point_world": np.asarray(points)[j].tolist(),
                 "normal_world": np.asarray(normals)[j].tolist(),
                 "normal_force_N": float(np.asarray(raw_force)[j].reshape(-1)[0]),
                 "separation_m": float(np.asarray(distances)[j].reshape(-1)[0])}
                for j in range(start, start + count)]
        target = bodies[self.paths[-1]]
        for path in self.paths[:-1]:
            b = bodies[path]
            separation = np.maximum(np.maximum(np.asarray(target["aabb_min"]) - b["aabb_max"],
                                               np.asarray(b["aabb_min"]) - target["aabb_max"]), 0)
            b["aabb_separation_from_target_m"] = float(np.linalg.norm(separation))
        return bodies


def coordinate_check(args):
    _, actions, _, _ = load_episode(args.hdf5)
    from scipy.spatial.transform import Rotation
    selected = actions[:args.max_steps] if args.max_steps else actions
    summaries = {}
    for frame in ["world", "body"]:
        position = np.zeros(3)
        q = Rotation.from_euler("z", args.initial_yaw_deg, degrees=True).as_quat()[[3, 0, 1, 2]]
        for a in selected:
            position, q = action_pose(position, q, a, frame)
        summaries[frame] = position.tolist()
    expected = selected[:, :3].sum(0, dtype=np.float64)
    if not np.allclose(summaries["world"], expected, atol=1e-8):
        raise AssertionError("World-frame displacement integration failed")
    print(json.dumps({"steps": len(selected), "initial_yaw_deg": args.initial_yaw_deg,
                      "integrated_displacement": summaries, "expected_world_sum": expected.tolist()}, indent=2))
    print("PASS: world deltas are not rotated by yaw. Body result is a comparison, not ground truth.")


# Upstream AIR-VLA scoring; thresholds/weights retained (not paper-validated).
class SceneStateSaver:
    """Saves and restores initial object states to facilitate environment resets."""
    def __init__(self): 
        self.initial_states = {}
        
    def capture_initial_state(self):
        self.initial_states = {}
        stage = omni.usd.get_context().get_stage()
        
        targets = TRACKED_OBJECTS
        for path in targets:
            if stage.GetPrimAtPath(path).IsValid():
                prim = XFormPrim(path)
                pos, quat = prim.get_world_poses()
                try: rigid = SingleRigidPrim(path)
                except: rigid = None
                self.initial_states[path] = {"pos": pos[0], "quat": quat[0], "rigid": rigid}
                
    def reset_objects(self):
        for path, state in self.initial_states.items():
            try:
                XFormPrim(path).set_world_poses(positions=np.array([state["pos"]]), orientations=np.array([state["quat"]]))
                if state["rigid"]: 
                    state["rigid"].set_linear_velocity(np.array([0.,0.,0.]))
                    state["rigid"].set_angular_velocity(np.array([0.,0.,0.]))
            except: pass

# =================================================================================
# 5. Task Evaluator
# =================================================================================
def positioning_quality(distance, interaction=False):
    """Legacy approach diagnostic only; scoring uses the upstream minimum-distance rule."""
    if not 0.5 <= distance <= 0.8:
        return 0.0
    def gaussian(edge_score):
        sigma = 0.15 / np.sqrt(-2 * np.log(edge_score))
        return float(np.exp(-((distance - 0.65) ** 2) / (2 * sigma ** 2)))
    return 0.5 * gaussian(0.2) + (0.5 * gaussian(0.6) if interaction else 0.0)


class Evaluator:
    """Calculates metrics dynamically based on robot-object interactions and goal achievement."""
    def __init__(self, scene_saver, ee_prim_path, safety_objects=(), base_pose_reader=None):
        self.saver = scene_saver
        self.base_pose_reader = base_pose_reader
        self.safety_objects = set(safety_objects)
        self.ee_prim = XFormPrim(ee_prim_path)
        
        self.metrics = {}
        self.subtasks_done = []
        
        self.involved_objects = set() 
        self.object_tracking = {} 
        self.prev_gripper_closed = False

    def reset_task(self, task):
        self.metrics = {
            "uav_score": 0.0,
            "arm_score": 0.0,
            "safety_score": 0.0,
            "completion_score": 0.0,
            "total_score": 0.0
        }
        
        self.involved_objects = set()
        subtasks = task.get('subtasks', [task])
        self.subtasks_done = [False] * len(subtasks)
        
        for sub in subtasks:
            if 'target' in sub: self.involved_objects.add(sub['target'])
        
        self.object_tracking = {}
        for obj in self.involved_objects:
            self.object_tracking[obj] = {
                'min_uav_dist': float('inf'),
                'best_pos_quality': 0.0,
                'best_pos_distance_m': None,
                'acted_in_range': False, 
                'min_arm_dist_on_action': float('inf'), 
                'success': False
            }
        
        self.prev_gripper_closed = False

    def get_uav_pos(self):
        if self.base_pose_reader is not None:
            pos, _ = self.base_pose_reader()
            return pos[0]
        pos, _ = XFormPrim("/World/Franka").get_world_poses()
        return pos[0]

    def check_placement(self, target_path, container_path):
        stage = omni.usd.get_context().get_stage()
        if not stage.GetPrimAtPath(target_path).IsValid() or not stage.GetPrimAtPath(container_path).IsValid(): return False
        t_pos, _ = XFormPrim(target_path).get_world_poses()
        c_pos, _ = XFormPrim(container_path).get_world_poses()
        return np.linalg.norm(t_pos[0] - c_pos[0]) < 0.20

    def check_drawer(self, check_obj_path):
        if check_obj_path not in self.saver.initial_states: return False
        curr_pos, _ = XFormPrim(check_obj_path).get_world_poses()
        init_pos = self.saver.initial_states[check_obj_path]["pos"]
        return abs(curr_pos[0][0] - init_pos[0]) > 0.3

    def check_rotation(self, check_obj_path, angle):
        if check_obj_path not in self.saver.initial_states: return False
        _, curr_quat = XFormPrim(check_obj_path).get_world_poses()
        init_quat = self.saver.initial_states[check_obj_path]["quat"]
        r_curr = R.from_quat([curr_quat[0][1], curr_quat[0][2], curr_quat[0][3], curr_quat[0][0]])
        r_init = R.from_quat([init_quat[1], init_quat[2], init_quat[3], init_quat[0]])
        diff = (r_curr * r_init.inv()).as_euler('xyz', degrees=True)
        return np.max(np.abs(diff)) > angle

    def update(self, task, gripper_closed):
        uav_pos = self.get_uav_pos()
        ee_pos, ee_quat = self.ee_prim.get_world_poses()
        ee_pos = ee_pos[0]
        
        is_action_frame = (gripper_closed != self.prev_gripper_closed)
        self.prev_gripper_closed = gripper_closed

        stage = omni.usd.get_context().get_stage()
        for obj_path in self.involved_objects:
            if not stage.GetPrimAtPath(obj_path).IsValid(): continue
            
            obj_prim = XFormPrim(obj_path)
            o_pos, _ = obj_prim.get_world_poses()
            o_pos = o_pos[0]
            
            dist_uav = np.linalg.norm(uav_pos - o_pos)
            self.object_tracking[obj_path]['min_uav_dist'] = min(self.object_tracking[obj_path]['min_uav_dist'], dist_uav)
            quality = positioning_quality(dist_uav, is_action_frame)
            if quality > self.object_tracking[obj_path]['best_pos_quality']:
                self.object_tracking[obj_path]['best_pos_quality'] = quality
                self.object_tracking[obj_path]['best_pos_distance_m'] = float(dist_uav)
            
            if is_action_frame:
                if 0.5 <= dist_uav <= 0.8:
                    self.object_tracking[obj_path]['acted_in_range'] = True
                
                dist_arm = np.linalg.norm(ee_pos - o_pos)
                self.object_tracking[obj_path]['min_arm_dist_on_action'] = min(
                    self.object_tracking[obj_path]['min_arm_dist_on_action'], dist_arm
                )

        subtasks = task.get('subtasks', [task])
        for i, sub in enumerate(subtasks):
            if not self.subtasks_done[i]:
                done = False
                target = sub.get('target')
                
                if sub['type'] == 'place':
                    done = self.check_placement(target, sub['container'])
                elif sub['type'] == 'drawer':
                    done = self.check_drawer(sub['check_obj'])
                elif sub['type'] == 'rotate':
                    done = self.check_rotation(sub['check_obj'], sub.get('angle', 75))
                
                if done:
                    self.subtasks_done[i] = True
                    if target and target in self.object_tracking:
                        self.object_tracking[target]['success'] = True

    def calculate_scores(self, task):
        n = len(self.involved_objects) if self.involved_objects else 1
        
        # --- 1. UAV Approach Metrics ---
        score_uav = 0.0
        for obj, data in self.object_tracking.items():
            if data['success']:
                score_uav += 25.0 / n
                continue
            
            def get_gauss(d, peak, edge, score_at_edge):
                if d < 0.5 or d > 0.8: return 0.0
                sigma = abs(peak - edge) / np.sqrt(-2 * np.log(score_at_edge))
                return np.exp(-((d - peak)**2) / (2 * sigma**2))

            s1 = get_gauss(data['min_uav_dist'], 0.65, 0.5, 0.2) * 0.5
            s2 = 0.0
            if data['acted_in_range']:
                s2 = get_gauss(data['min_uav_dist'], 0.65, 0.5, 0.6) * 0.5
            
            score_uav += (s1 + s2) * (25.0 / n)
            
        self.metrics['uav_score'] = min(25.0, score_uav) 

        # --- 2. Robotic Arm Metrics ---
        _, ee_quat = self.ee_prim.get_world_poses()
        rot_mat = R.from_quat([ee_quat[0][1], ee_quat[0][2], ee_quat[0][3], ee_quat[0][0]]).as_matrix()
        z_axis = rot_mat[:, 2] 
        
        is_drawer = any(sub['type'] == 'drawer' for sub in task.get('subtasks', [task]))
        orientation_score = 0.0
        
        if is_drawer:
            if abs(z_axis[2]) < 0.3: orientation_score = 5.0
        else:
            if z_axis[2] < -0.7: orientation_score = 5.0
            
        score_interact = 0.0
        for obj, data in self.object_tracking.items():
            if data['success']:
                score_interact += 20.0 / n
                continue
            
            d_arm = data['min_arm_dist_on_action']
            if d_arm == float('inf'):
                s_arm = 0.0
            elif d_arm < 0.1:
                s_arm = 0.5 
            elif d_arm <= 0.5:
                ratio = (d_arm - 0.1) / (0.4) 
                s_arm = 0.5 - ratio * 0.3 
            else:
                s_arm = 0.0 
            
            score_interact += s_arm * (20.0 / n)
            
        self.metrics['arm_score'] = orientation_score + score_interact

        # --- 3. Environmental Safety ---
        safety_score = 10.0
        total_displacement = 0.0
        stage = omni.usd.get_context().get_stage()
        
        for obj_path, state in self.saver.initial_states.items():
            if obj_path not in self.safety_objects: continue
            if obj_path in self.involved_objects: continue
            if "drawer" in obj_path: continue 
            if not stage.GetPrimAtPath(obj_path).IsValid(): continue
            
            curr_pos, _ = XFormPrim(obj_path).get_world_poses()
            disp = np.linalg.norm(curr_pos[0] - state["pos"])
            total_displacement += disp
            
        if total_displacement <= 0.01:
            safety_score = 10.0
        elif total_displacement >= 2.0:
            safety_score = 0.0
        else:
            sigma = 2.0 / 3.0
            safety_score = 10.0 * np.exp(-(total_displacement**2) / (2 * sigma**2))
            
        self.metrics['safety_score'] = safety_score

        # --- 4. Task Completion Ratio ---
        num_sub = len(self.subtasks_done)
        num_success = sum(self.subtasks_done)
        if num_sub > 0:
            self.metrics['completion_score'] = (num_success / num_sub) * 40.0
        else:
            self.metrics['completion_score'] = 0.0

        # Calculate Final Score
        self.metrics['total_score'] = (
            self.metrics['uav_score'] + 
            self.metrics['arm_score'] + 
            self.metrics['safety_score'] + 
            self.metrics['completion_score']
        )
        return self.metrics

# =================================================================================


def simulation(args):
    global TRACKED_OBJECTS
    physics_only = args.mode == "replay" and args.physics_only_replay
    trials = [{"label": "baseline", "offset": [0., 0., 0.]}]
    if args.mode == "replay" and args.replay_offsets:
        trials = json.loads(Path(args.replay_offsets).read_text())
        if not trials:
            raise ValueError("replay-offsets must contain at least one trial")
        for trial in trials:
            offset = np.asarray(trial["offset"], dtype=float)
            if offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError("Each replay offset must be a finite world XYZ vector")
    if args.mode == "replay":
        if args.episode_npz:
            with np.load(args.episode_npz, allow_pickle=False) as episode:
                states = np.asarray(episode["states"], dtype=np.float32)
                replay_actions = validate_actions(episode["actions"])
                instruction = str(episode["prompt"])
            if states.shape != (len(replay_actions), 8) or not np.isfinite(states).all():
                raise ValueError("Expected finite replay states (N,8)")
        else:
            states, replay_actions, _, instruction = load_episode(args.hdf5)
        tasks = [{"group": "replay", "cmd": instruction, "usd": str(Path(args.usd).resolve())}]
    else:
        tasks = json.loads(Path(args.tasks_json).read_text())
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("tasks-json must contain a nonempty task list")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = vars(args).copy()
    manifest["action_semantics"] = "world xyz deltas, yaw degrees, 7 absolute joints, finger position in meters"
    manifest["scoring"] = "upstream public evaluator; not certified identical to paper"
    (output / "settings.json").write_text(json.dumps(manifest, indent=2))
    initialize_sim(args.headless, args.gpu)
    client = None
    results = []
    try:
        for task_index, task in enumerate(tasks):
            usd = Path(task["usd"])
            if not usd.is_absolute():
                usd = Path(args.usd_root) / usd
            if not usd.is_file():
                raise FileNotFoundError(usd)
            open_stage(str(usd))
            stage = omni.usd.get_context().get_stage()
            for prim_path in ["/World/Franka", *[v[1] for v in CAMERAS.values()]]:
                if not stage.GetPrimAtPath(prim_path).IsValid():
                    raise ValueError(f"Missing scene prim {prim_path}; correct camera paths in CAMERAS if necessary")
            world = World(stage_units_in_meters=1.0)
            physics_hz = args.physics_hz or args.control_hz
            substeps = round(physics_hz / args.control_hz)
            if substeps < 1 or not np.isclose(substeps * args.control_hz, physics_hz):
                raise ValueError("physics-hz must be a positive integer multiple of control-hz")
            world.set_simulation_dt(physics_dt=1/physics_hz, rendering_dt=1/physics_hz)
            franka = world.scene.add(Franka(prim_path="/World/Franka", name="franka"))
            from isaacsim.core.prims import SingleArticulation
            drone = (world.scene.add(SingleArticulation(prim_path="/World/quadcopter", name="drone"))
                     if args.base_control == "coupled" else None)
            contacts = ContactDiagnostics(world, stage, args.contact_target, output) if args.contact_target else None
            world.reset()
            franka.initialize()
            if drone is not None:
                drone.initialize()

            class CoupledBase:
                # Both floating articulations must receive the same rigid transform.
                # Moving the Franka USD parent alone does not move the drone.
                def __init__(self):
                    fp, fq = franka.get_world_pose()
                    dp, dq = drone.get_world_pose()
                    fr = R.from_quat(fq[[1, 2, 3, 0]])
                    self.offset = fr.inv().apply(dp - fp)
                    self.rotation = fr.inv() * R.from_quat(dq[[1, 2, 3, 0]])

                def get_world_poses(self):
                    p, q = franka.get_world_pose()
                    return np.asarray(p)[None], np.asarray(q)[None]

                def set_world_poses(self, positions, orientations):
                    p, q = positions[0], orientations[0]
                    rotation = R.from_quat(q[[1, 2, 3, 0]])
                    dq = (rotation * self.rotation).as_quat()[[3, 0, 1, 2]]
                    franka.set_world_pose(position=p, orientation=q)
                    drone.set_world_pose(position=p + rotation.apply(self.offset), orientation=dq)
                    for robot in (franka, drone):
                        robot.set_linear_velocity(np.zeros(3))
                        robot.set_angular_velocity(np.zeros(3))

                def attachment_error(self):
                    fp, fq = franka.get_world_pose()
                    dp, dq = drone.get_world_pose()
                    fr = R.from_quat(fq[[1, 2, 3, 0]])
                    return float(np.linalg.norm(dp - fp - fr.apply(self.offset)))

            class LegacyUsdBase:
                """Diagnostic reproduction of teleop's USD-parent pose control."""
                def __init__(self):
                    self.arm = XFormPrim("/World/Franka")
                    self.airframe = XFormPrim("/World/quadcopter")
                    fp, fq = self.arm.get_world_poses()
                    dp, _ = self.airframe.get_world_poses()
                    self.offset = R.from_quat(fq[0][[1, 2, 3, 0]]).inv().apply(dp[0] - fp[0])

                def get_world_poses(self):
                    return self.arm.get_world_poses()

                def set_world_poses(self, positions, orientations):
                    self.arm.set_world_poses(positions=positions, orientations=orientations)

                def attachment_error(self):
                    fp, fq = self.arm.get_world_poses()
                    dp, _ = self.airframe.get_world_poses()
                    return float(np.linalg.norm(dp[0] - fp[0] - R.from_quat(fq[0][[1, 2, 3, 0]]).apply(self.offset)))

            base = CoupledBase() if args.base_control == "coupled" else LegacyUsdBase()
            hand = XFormPrim("/World/Franka/panda_hand")
            names = list(franka.dof_names)
            wanted = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
            if any(name not in names for name in wanted):
                raise ValueError(f"Unexpected Franka DOFs: {names}")
            indices = np.asarray([names.index(name) for name in wanted], dtype=np.int32)
            initial_pos, initial_quat = base.get_world_poses()
            if args.initial_yaw_deg is not None:
                q = R.from_quat(initial_quat[0][[1, 2, 3, 0]])
                e = q.as_euler("xyz");e[2] = np.deg2rad(args.initial_yaw_deg)
                initial_quat[0] = R.from_euler("xyz", e).as_quat()[[3, 0, 1, 2]]
            initial_state = states[0] if args.mode == "replay" else np.array([0, -np.pi/4, 0, -3*np.pi/4, 0, np.pi/2, np.pi/4, .04])
            initial_joints = np.concatenate([initial_state[:7], [initial_state[7], initial_state[7]]])
            safety_objects = list(dict.fromkeys(args.safety_objects + task.get("safety_objects", [])))
            TRACKED_OBJECTS = list(dict.fromkeys(safety_objects + [
                sub[key] for sub in task.get("subtasks", [task])
                for key in ["target", "container", "check_obj"] if key in sub]))
            for path in TRACKED_OBJECTS:
                if not stage.GetPrimAtPath(path).IsValid():
                    raise ValueError(f"Missing tracked object {path}")
            saver = SceneStateSaver()
            saver.capture_initial_state()
            evaluator = Evaluator(saver, "/World/Franka/panda_hand", safety_objects,
                                  base_pose_reader=base.get_world_poses) if args.mode == "evaluate" else None
            annotators = {}
            products = []
            if args.mode == "evaluate" or args.video:
                for key, (_, path) in CAMERAS.items():
                    product = rep.create.render_product(path, resolution=(640, 480))
                    anno = rep.AnnotatorRegistry.get_annotator("rgb")
                    anno.attach(product)
                    products.append(product)
                    annotators[key] = anno

            def capture():
                # Render current time without consuming an extra control step.
                rep.orchestrator.step(delta_time=0.0, pause_timeline=False)
                images = {}
                for key, anno in annotators.items():
                    rgb = np.asarray(anno.get_data())[:, :, :3]
                    if rgb.shape != (480, 640, 3):
                        raise ValueError(f"Camera {key} returned {rgb.shape}")
                    images[key] = rgb.copy()
                return images

            count = len(trials) if args.mode == "replay" else args.episodes
            for episode in range(count):
                trial = trials[episode] if args.mode == "replay" else trials[0]
                episode_initial_pos = initial_pos + np.asarray(trial["offset"])[None]
                world.reset()
                saver.reset_objects()
                base.set_world_poses(positions=episode_initial_pos, orientations=initial_quat)
                franka.set_joint_positions(initial_joints, joint_indices=indices)
                for _ in range(args.settle_steps * substeps):
                    world.step(render=not physics_only)
                # Stabilize first, then restore the exact replay initial joint/base state.
                saver.reset_objects()
                base.set_world_poses(positions=episode_initial_pos, orientations=initial_quat)
                franka.set_joint_positions(initial_joints, joint_indices=indices)
                if evaluator:
                    evaluator.reset_task(task)
                    evaluator.prev_gripper_closed = bool(initial_state[7] < args.gripper_threshold)
                stem = f"task_{task_index:02d}_episode_{episode:02d}"
                trace_path = output / f"{stem}_trace.jsonl"
                writer = None
                if args.video:
                    import cv2
                    writer = cv2.VideoWriter(str(output / f"{stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.control_hz, (640, 480))
                    if not writer.isOpened():
                        raise RuntimeError("Failed to open MP4 video writer")
                step = 0
                commanded_gripper_closed = bool(initial_state[7] < args.gripper_close_at)
                max_steps = len(replay_actions) if args.mode == "replay" else int(args.time_limit * args.control_hz)
                if args.max_steps:
                    max_steps = min(max_steps, args.max_steps)
                print(f"{stem}: {task['cmd']} steps<={max_steps}; trace={trace_path}", flush=True)
                physics_start_time = world.current_time
                try:
                    with trace_path.open("w") as log:
                        while step < max_steps:
                            infer_ms = None
                            capture_ms = None
                            observation_step = None
                            observation_physics_time = None
                            physics_during_infer_s = None
                            if args.mode == "replay":
                                chunk = replay_actions[step:step + args.chunk_size]
                            else:
                                capture_started = time.monotonic()
                                images = capture()
                                capture_ms = (time.monotonic() - capture_started) * 1000
                                observation_step = step
                                observation_physics_time = world.current_time
                                joints = np.asarray(franka.get_joint_positions(joint_indices=indices))
                                obs = {"images": {key: policy_image(rgb, args.policy_image_size) for key, rgb in images.items()},
                                       "state": np.concatenate([joints[:7], [joints[7]]]).astype(np.float32),
                                       "prompt": task["cmd"].replace("_", " ")}
                                start = time.monotonic()
                                # Scene loading/render initialization may take longer than
                                # the server's ping timeout. Connect only when ready to infer.
                                if client is None:
                                    client = PolicyClient(args.server_url, args.timeout)
                                chunk = client.infer(obs)[:args.chunk_size]
                                infer_ms = (time.monotonic()-start)*1000
                                physics_during_infer_s = world.current_time - observation_physics_time
                                if abs(physics_during_infer_s) > 1e-5:
                                    raise RuntimeError(
                                        f"Simulation advanced {physics_during_infer_s:.6f}s while awaiting policy; "
                                        "the returned actions would use stale observations")
                            for action in chunk:
                                if step >= max_steps:
                                    break
                                if step in args.diagnostic_frames:
                                    diagnostic_dir = output / "observations"
                                    diagnostic_dir.mkdir(exist_ok=True)
                                    saved_images = capture()
                                    diagnostic = {key: policy_image(rgb, args.policy_image_size)
                                                  for key, rgb in saved_images.items()}
                                    saved_joints = np.asarray(franka.get_joint_positions(joint_indices=indices))
                                    diagnostic["state"] = np.r_[saved_joints[:7], saved_joints[7]]
                                    diagnostic["base_position"], diagnostic["base_quaternion"] = base.get_world_poses()
                                    diagnostic["hand_position"], diagnostic["hand_quaternion"] = hand.get_world_poses()
                                    np.savez_compressed(diagnostic_dir / f"frame_{step:06d}.npz", **diagnostic)
                                before_pos, before_q = base.get_world_poses()
                                observation_age = (world.current_time - observation_physics_time
                                                   if observation_physics_time is not None else None)
                                new_pos, new_q = action_pose(before_pos[0], before_q[0], action, args.delta_frame)
                                base.set_world_poses(positions=new_pos[None], orientations=new_q[None])
                                # Read back immediately, before dynamics, to isolate coordinate math.
                                commanded_pos, _ = base.get_world_poses()
                                model_finger = float(np.clip(action[11], 0, .04))
                                if args.gripper_control == "hysteresis":
                                    if model_finger < args.gripper_close_at:
                                        commanded_gripper_closed = True
                                    elif model_finger > args.gripper_open_at:
                                        commanded_gripper_closed = False
                                    finger = 0.0 if commanded_gripper_closed else .04
                                else:
                                    finger = model_finger
                                full_joints = np.concatenate([action[4:11], [finger, finger]])
                                if args.mode == "replay" and args.replay_control == "positions":
                                    franka.set_joint_positions(full_joints, joint_indices=indices)
                                    franka.set_joint_velocities(np.zeros(9), joint_indices=indices)
                                franka.apply_action(ArticulationAction(joint_positions=full_joints, joint_indices=indices))
                                if not world.is_playing():
                                    raise RuntimeError("Simulation timeline unexpectedly paused")
                                contact_peak = np.zeros(4) if contacts else None
                                for substep in range(substeps):
                                    world.step(render=not physics_only and substep == substeps - 1)
                                    if contacts:
                                        contact_peak = np.maximum(contact_peak, np.linalg.norm(contacts.forces(1/physics_hz), axis=1))
                                after_pos, after_q = base.get_world_poses()
                                actual = np.asarray(franka.get_joint_positions(joint_indices=indices))
                                row = {"step": step, "sim_time": (step+1)/args.control_hz,
                                       "physics_time": world.current_time - physics_start_time,
                                       "observation_step": observation_step,
                                       "observation_physics_time": (observation_physics_time - physics_start_time
                                                                    if observation_physics_time is not None else None),
                                       "observation_age_sim_s_before_action": observation_age,
                                       "physics_during_infer_s": physics_during_infer_s,
                                       "capture_ms": capture_ms,
                                       "action": action.tolist(), "base_before": before_pos[0].tolist(),
                                       "base_command": new_pos.tolist(), "base_readback": commanded_pos[0].tolist(),
                                       "base_after_physics": after_pos[0].tolist(), "quaternion_after_wxyz": after_q[0].tolist(),
                                       "coordinate_error": float(np.max(np.abs(commanded_pos[0]-new_pos))),
                                       "attachment_error_m": base.attachment_error(),
                                       "arm_target_mae": float(np.mean(np.abs(actual[:7]-action[4:11]))),
                                       "finger_target": finger, "finger_model_target": model_finger,
                                       "finger_actual": actual[7:9].tolist(),
                                       "finger_clipped": bool(action[11] < 0 or action[11] > .04), "infer_ms": infer_ms}
                                row["joints_actual"] = actual.tolist()
                                if contacts:
                                    row["contact_diagnostics"] = contacts.snapshot(1/physics_hz, contact_peak)
                                hp, hq = hand.get_world_poses()
                                row["hand_position"] = hp[0].tolist()
                                row["hand_quaternion_wxyz"] = hq[0].tolist()
                                row["objects"] = {}
                                for path in TRACKED_OBJECTS:
                                    if contacts and path in row.get("contact_diagnostics", {}):
                                        body = row["contact_diagnostics"][path]
                                        row["objects"][path] = {"position": body["position"],
                                                                 "quaternion_wxyz": body["quaternion_wxyz"]}
                                        continue
                                    op, oq = XFormPrim(path).get_world_poses()
                                    row["objects"][path] = {"position": op[0].tolist(), "quaternion_wxyz": oq[0].tolist()}
                                if args.mode == "replay":
                                    next_state = states[min(step+1, len(states)-1)]
                                    row["replay_next_state_mae"] = float(np.mean(np.abs(np.r_[actual[:7], actual[7]]-next_state)))
                                log.write(json.dumps(row)+"\n")
                                if writer:
                                    import cv2
                                    writer.write(cv2.cvtColor(capture()["cam_low"], cv2.COLOR_RGB2BGR))
                                if evaluator:
                                    evaluator.update(task, finger < args.gripper_threshold)
                                step += 1
                                if args.realtime:
                                    time.sleep(1/args.control_hz)
                            # Replay all recorded actions; evaluation may stop on task completion.
                            if evaluator and all(evaluator.subtasks_done):
                                break
                finally:
                    if writer:
                        writer.release()
                result = {"task": task["cmd"], "episode": episode, "steps": step, "trace": str(trace_path)}
                if args.mode == "replay":
                    result["diagnostic_trial"] = trial
                if evaluator:
                    result["success"] = bool(all(evaluator.subtasks_done))
                    result["termination_reason"] = (
                        "success" if result["success"] else
                        "max_steps" if args.max_steps and args.max_steps < int(args.time_limit * args.control_hz) else
                        "time_limit"
                    )
                    result["metrics"] = evaluator.calculate_scores(task)
                    result["position_scoring"] = {
                        "version": "upstream_min_distance",
                        "rule": "minimum distance over rollout; interaction flag from gripper transitions within 0.5–0.8m; peak 0.65m",
                        "paper_identical": False,
                        "objects": {path: {
                            "minimum_distance_m": data["min_uav_dist"],
                            "acted_in_range": data["acted_in_range"],
                        } for path, data in evaluator.object_tracking.items()},
                    }
                    result["safety_objects"] = safety_objects
                    result["safety_monitor_configured"] = bool(safety_objects)
                    if not safety_objects:
                        result["metrics"]["safety_score"] = None
                        result["metrics"]["total_score"] = None
                results.append(result)
                (output / "results.json").write_text(json.dumps(results, indent=2))
                print(json.dumps(result), flush=True)
                if client is not None:
                    client.close()
                    client = None
            for anno in annotators.values():
                anno.detach()
            for product in products:
                product.destroy()
            world.stop()
            world.clear()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if client:
            client.close()
        simulation_app.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ["inspect", "coordinates", "probe", "replay"]:
        s = sub.add_parser(mode)
        if mode == "replay":
            source = s.add_mutually_exclusive_group(required=True)
            source.add_argument("--hdf5")
            source.add_argument("--episode-npz", help="Prepared Parquet episode with states/actions/prompt")
        else:
            s.add_argument("--hdf5", required=True)
        if mode == "coordinates":
            s.add_argument("--initial-yaw-deg", type=float, default=90)
            s.add_argument("--max-steps", type=int, default=0)
        if mode == "probe":
            s.add_argument("--server-url", default="ws://127.0.0.1:8000")
            s.add_argument("--timeout", type=float, default=60)
            s.add_argument("--frame", type=int, default=0)
            s.add_argument("--requests", type=int, default=3)
            s.add_argument("--expect-hold", action="store_true")
        if mode == "replay":
            s.add_argument("--usd", required=True, help="Full path to matching manipulation.usd")
            s.add_argument("--physics-only-replay", action="store_true", help="Diagnostic physics-only replay without video or camera capture")
            s.add_argument("--replay-offsets", help="JSON list of diagnostic {label, offset: [x,y,z]} trials")
            s.add_argument("--replay-control", choices=["targets", "positions"], default="targets",
                           help="positions is a diagnostic measured-state replay, not policy evaluation")
            add_sim_args(s)
    s = sub.add_parser("serve-test", help="Protocol-only diagnostic hold server; no model/Isaac required")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s = sub.add_parser("evaluate")
    s.add_argument("--tasks-json", required=True)
    s.add_argument("--usd-root", required=True)
    s.add_argument("--server-url", default="ws://127.0.0.1:8000")
    s.add_argument("--timeout", type=float, default=60)
    s.add_argument("--episodes", type=int, default=10)
    s.add_argument("--time-limit", type=float, default=50)
    add_sim_args(s)
    return p


def add_sim_args(s):
    s.add_argument("--output", required=True, help="Use a fresh directory per run")
    s.add_argument("--headless", action="store_true")
    s.add_argument("--gpu", type=int, help="Use one GPU for rendering and physics; disable multi-GPU rendering")
    s.add_argument("--control-hz", type=float, default=20)
    s.add_argument("--physics-hz", type=float, help="Optional physics substeps; must be an integer multiple of control-hz")
    s.add_argument("--policy-image-size", type=int, choices=[224, 640], default=224,
                   help="224: padded square policy images; 640: original 640x480 images. Video remains 640x480.")
    s.add_argument("--chunk-size", type=int, default=5)
    s.add_argument("--delta-frame", choices=["world", "body"], default="world")
    s.add_argument("--base-control", choices=["coupled", "legacy-usd"], default="coupled",
                   help="legacy-usd is a diagnostic reproduction of teleop's USD-parent control")
    s.add_argument("--initial-yaw-deg", type=float, help="Override USD yaw for diagnostic comparison")
    s.add_argument("--max-steps", type=int, default=0)
    s.add_argument("--settle-steps", type=int, default=20)
    s.add_argument("--gripper-threshold", type=float, default=.03, help="Scoring only: finger position below this is closed")
    s.add_argument("--gripper-control", choices=["position", "hysteresis"], default="position",
                   help="Experimental hysteresis maps predicted contact positions to teleop open/close commands")
    s.add_argument("--gripper-close-at", type=float, default=.035)
    s.add_argument("--gripper-open-at", type=float, default=.038)
    s.add_argument("--safety-objects", nargs="*", default=[], help="Explicit non-target scene prims to monitor for safety scoring")
    s.add_argument("--video", action="store_true", help="Save perspective RGB video; requires opencv-python")
    s.add_argument("--diagnostic-frames", type=int, nargs="*", default=[], help="Save policy images and state before selected actions")
    s.add_argument("--contact-target", help="Diagnostic contact target, e.g. /World/black_mug")
    s.add_argument("--realtime", action="store_true", help="Add wall-clock delay for visual inspection; affects throughput")


def main():
    p = parser()
    args = p.parse_args()
    for name in ["control_hz", "chunk_size", "episodes", "requests", "time_limit", "timeout"]:
        if hasattr(args, name) and getattr(args, name) <= 0:
            p.error(f"{name} must be positive")
    if hasattr(args, "max_steps") and args.max_steps < 0:
        p.error("max_steps must be nonnegative")
    if hasattr(args, "gripper_close_at") and not 0 <= args.gripper_close_at < args.gripper_open_at <= .04:
        p.error("Require 0 <= gripper-close-at < gripper-open-at <= 0.04")
    if args.mode == "replay" and args.physics_only_replay and (args.video or args.diagnostic_frames):
        p.error("physics-only-replay cannot capture video or diagnostic camera frames")
    if args.mode in {"replay", "evaluate"}:
        output = Path(args.output)
        if output.exists() and any(output.iterdir()):
            p.error("output directory is not empty; use a new directory")
    {"inspect": inspect_episode, "coordinates": coordinate_check, "probe": probe,
     "serve-test": serve_test, "replay": simulation, "evaluate": simulation}[args.mode](args)


if __name__ == "__main__":
    main()
