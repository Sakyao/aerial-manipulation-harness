"""OpenPI observation and timestamped reference for the AMG grasp experiment."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from amg.core.model.gripper import GripperConfig
from amg.core.planning.references import EeReference

ACTION_HZ = 10
SCHEMA = "amg_grasp_v1"
DEFAULT_PROMPT = "Pick up the can and hold it above the table."
CLOSE_THRESHOLD = 0.5
GRIPPER_MIDPOINT = (GripperConfig.openValue + GripperConfig.closeValue) / 2.0


def readCameraRgb(scene, name):
    output = scene[name].data.output
    key = "rgba" if "rgba" in output else "rgb"
    tensor = output[key].torch
    frame = tensor[0].detach().cpu().numpy()
    return np.array(frame[..., :3], dtype=np.uint8, order="C", copy=True)


def policyState(eePos, armPos, aperture):
    # First three entries are also the origin for the policy's Cartesian deltas.
    return np.asarray([*eePos, *armPos, aperture], dtype=np.float32)


class OpenPiGraspPolicy:
    def __init__(self, url, timeout=10.0):
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect

        self.packer = msgpack_numpy.Packer()
        self.unpack = msgpack_numpy.unpackb
        self.timeout = timeout
        self.firstInference = True
        self.connection = connect(url, open_timeout=timeout, close_timeout=1, compression=None)
        try:
            metadata = self.unpack(self.connection.recv(timeout=timeout))
            if metadata.get("amg_schema") != SCHEMA or metadata.get("action_hz") != ACTION_HZ:
                raise ValueError("Serve the AMG OpenPI config at 10 Hz (amg_grasp_v1).")
        except BaseException:
            self.close()
            raise

    def infer(self, observation):
        self.connection.send(self.packer.pack(observation))
        response = self.connection.recv(timeout=max(self.timeout, 120.0) if self.firstInference else self.timeout)
        self.firstInference = False
        if isinstance(response, str):
            raise RuntimeError("OpenPI inference failed: " + response)
        return self.unpack(response)["actions"]

    def close(self):
        self.connection.close()


class VLAReference(EeReference):
    """Track policy waypoints in world metres; issue gripper targets on their timestamps."""

    def __init__(self, start, policy, prompt=DEFAULT_PROMPT, asynchronous=False):
        super().__init__(start)
        self.policy = policy
        self.prompt = prompt
        self.dt = 1.0 / ACTION_HZ
        self.asynchronous = asynchronous
        self.executor = None
        self.pending = None
        self.nextRequest = 0.0
        self.times = np.array([0.0])
        self.positions = np.array([start], dtype=np.float64)
        self.grippers = np.array([GripperConfig.openValue])
        self.appliedChunks = 0
        self.staleChunks = 0
        self.latencies = []
        self.failed = None

    def _observation(self, scene, platform):
        eePos = platform.getEEPose(toolOffset=platform.kin.toolOffset)[0]
        return {
            "observation/image": readCameraRgb(scene, "front"),
            "observation/wrist_image": readCameraRgb(scene, "wrist"),
            "observation/state": policyState(
                eePos, platform.getArmJointPositions(), platform.getGripperPosition()
            ),
            "prompt": self.prompt,
        }

    def _apply(self, actions, observedAt, now):
        actions = np.asarray(actions, dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != 4 or len(actions) < 2 or not np.isfinite(actions).all():
            raise ValueError("Expected finite OpenPI actions [x, y, z, close] with at least two rows.")
        times = observedAt + np.arange(len(actions)) * self.dt
        # A completed chunk must still contain a future command. Never enqueue elapsed
        # commands from a late response, including an obsolete gripper transition.
        keep = times >= now - 1e-8
        if times[-1] <= now or not np.any(keep):
            self.staleChunks += 1
            return
        positions = actions[keep, :3]
        grippers = np.where(
            actions[keep, 3] >= CLOSE_THRESHOLD, GripperConfig.closeValue, GripperConfig.openValue
        )
        # Bridge from the previous reference until the first unexpired new command.
        if times[keep][0] > now + 1e-8:
            positions = np.vstack([self.position(now), positions])
            grippers = np.r_[self.gripperAt(now), grippers]
            self.times = np.r_[now, times[keep]]
        else:
            self.times = times[keep]
        self.positions = positions
        self.grippers = grippers
        self.appliedChunks += 1

    def _infer(self, observation):
        start = perf_counter()
        return self.policy.infer(observation), perf_counter() - start

    def update(self, now, scene, platform, lastGripper):
        if self.pending is not None and self.pending[1].done():
            observedAt, future = self.pending
            self.pending = None
            try:
                actions, latency = future.result()
                self.latencies.append(latency)
                self._apply(actions, observedAt, now)
            except Exception as exc:
                self.failed = exc
                # Hold the last issued gripper target, discarding future events.
                holdPos = platform.getEEPose(toolOffset=platform.kin.toolOffset)[0]
                self.times = np.array([now])
                self.positions = np.array([holdPos], dtype=np.float64)
                self.grippers = np.array([lastGripper])
                print(f"[vla] inference stopped at {now:.2f} s: {exc}", flush=True)
        if self.failed is not None or self.pending is not None or now + 1e-8 < self.nextRequest:
            return

        observation = self._observation(scene, platform)
        self.nextRequest = now + self.dt
        if not self.asynchronous or self.appliedChunks == 0:
            actions, latency = self._infer(observation)
            self.latencies.append(latency)
            self._apply(actions, now, now)
        else:
            if self.executor is None:
                self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="amg-vla")
            self.pending = now, self.executor.submit(self._infer, observation)

    def position(self, t):
        return np.array([np.interp(t, self.times, axis) for axis in self.positions.T])

    def gripperAt(self, t):
        index = max(0, np.searchsorted(self.times, t + 1e-8, side="right") - 1)
        return float(self.grippers[index])

    def phaseName(self, t):
        return "vla"

    def close(self):
        try:
            self.policy.close()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True, cancel_futures=True)
