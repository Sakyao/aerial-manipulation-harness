"""Robot-only ROS 2 runtime. A missed response halts simulation, never switches controllers."""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
from scipy.spatial.transform import Rotation

from . import ros_wire as wire
from .allocation import MAX_THRUST, RotorCommand
from .arc_nmpc import ArcNMPC
from .model import ARM_JOINTS, TILT_JOINTS, GRIPPER_JOINTS

ROOT = Path(__file__).resolve().parents[3]
INTEGRATION = ROOT/"integrations"/"arc_x650"
ACTIVE = ContextVar("x650_ros_control", default=None)
PROTOCOL = "x650_arc_lockstep"
MODES = ("direct", "ros2")


def settings():
    """ROS is an independent interpreter. Never load its shared libraries into Kit."""
    prefix = Path(os.environ.get("X650_ROS_PREFIX", "/opt/ros/humble")).resolve()
    overlay = Path(os.environ.get("X650_ROS_OVERLAY", prefix)).resolve()
    python = Path(os.getenv("X650_ROS_PYTHON", prefix/"bin/python3" if
                           (prefix/"bin/python3").exists() else "/usr/bin/python3"))
    if not python.is_file() or not prefix.is_dir() or not overlay.is_dir():
        raise ValueError("Configure X650_ROS_PREFIX, X650_ROS_OVERLAY and X650_ROS_PYTHON for ROS 2 Humble")
    roots = list(dict.fromkeys((overlay, prefix)))
    sites = [p for root in roots for pattern in ("lib/python*/site-packages", "local/lib/python*/dist-packages",
              "lib/python*/dist-packages") for p in sorted(root.glob(pattern))]
    if not all(any((p/name).is_dir() for p in sites) for name in ("rclpy", "arcmsgs")):
        raise ValueError("ROS 2 Humble and compiled arcmsgs are required")
    return str(python), roots, sites


def ros_environment(domain):
    python, roots, sites = settings()
    env = {k:os.environ[k] for k in ("HOME","LANG","LC_ALL","USER","TMPDIR") if k in os.environ}
    env.update(ROS_LOCALHOST_ONLY="1", ROS_DOMAIN_ID=str(domain), ROS_VERSION="2", ROS_DISTRO="humble",
               AMENT_PREFIX_PATH=os.pathsep.join(map(str, roots)), PATH=str(Path(python).parent)+":/usr/bin:/bin",
               LD_LIBRARY_PATH=os.pathsep.join(str(root/p) for root in roots
                                                for p in ("lib","lib/x86_64-linux-gnu")),
               PYTHONPATH=os.pathsep.join(map(str, (ROOT/"src", INTEGRATION, *sites))),
               CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONNOUSERSITE="1", ROS_LOG_DIR=os.environ.get("X650_ROS_LOG_DIR", str(Path.home()/".ros/log")))
    return python, env


def _launch(stack, args, channel, env):
    p = subprocess.Popen([*args, str(channel.fileno())], pass_fds=[channel.fileno()],
                         env=env, stdin=subprocess.DEVNULL, cwd=ROOT)
    def stop():
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    stack.callback(stop)
    return p


def encode(state, target, yaw, arm_goal, grip_goal, velocity):
    from .flight import _inputs
    state, target, arm_goal, velocity = _inputs(state, target, yaw, arm_goal, grip_goal, velocity, tilting=True)
    p, r, v, omega, q, fingers, tilt = state
    if np.max(np.abs(r.T @ r-np.eye(3))) > 1.e-4 or np.linalg.det(r) < .9999:
        raise ValueError("Non-rigid odometry frame")
    return np.concatenate((p, Rotation.from_matrix(r).as_quat(), r.T @ v, omega, q, fingers, tilt,
                           target, [yaw], arm_goal, [grip_goal], np.zeros(3) if velocity is None else velocity))


def command(data, model):
    v = np.asarray(data)
    if (v.shape != (35,) or not np.isfinite(v).all() or v[0] != 0 or v[1] <= 0 or int(v[1]) != v[1]
            or np.min(v[2:6]) < -1.e-8 or np.max(v[2:6]) > MAX_THRUST+1.e-8):
        raise ValueError("Invalid NMPC actuation")
    for joint, value in zip(TILT_JOINTS+ARM_JOINTS+GRIPPER_JOINTS[:1], v[6:14], strict=True):
        limit = model.limits[joint]
        if not limit.lower-1.e-7 <= value <= limit.upper+1.e-7:
            raise ValueError("Out of range actuator "+joint)
    return RotorCommand(v[2:6], v[6:10], v[-6:]), v[10:13], float(v[13])


class RobotLink:
    def __init__(self, stack, solver):
        self.stack, self.solver = stack, Path(solver).resolve()
        self.namespace = "/x650_"+secrets.token_hex(10)
        self.domain = 10+secrets.randbelow(80)
        self.processes, self.tx, self.rx, self.delays = [], [], [], []
        self.started = self.closed = False
        self.samples, self.actuation, self.native = [], [], True
        self.trace_inputs, self.nonlinear = None, True
        self.worker_env = {k:os.environ[k] for k in ("PATH","HOME","LD_LIBRARY_PATH","LANG","LC_ALL",
                           "PYTHONPATH","ACADOS_SOURCE_DIR","CONDA_PREFIX") if k in os.environ}
        self.worker_env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
                               PYTHONDONTWRITEBYTECODE="1")

    @property
    def controller(self):
        return self

    def bind(self, plant, model, compensation, slew_reference):
        from .flight import _ActuatorPort
        if self.started or model.variant != "tilt" or compensation is None or self.closed:
            raise ValueError("Expected one tilt vehicle with load compensation per ROS domain")
        self.model, self.plant = model, _ActuatorPort(plant)
        self.slew_reference, self.compensation = slew_reference, compensation
        python, env = ros_environment(self.domain)
        a, b = socket.socketpair()
        c, d = socket.socketpair()
        for channel in (a, b, c, d):
            self.stack.callback(channel.close)
        self.channel = a
        a.settimeout(90)
        self.processes.append(_launch(self.stack, [sys.executable, "-B", "-m", "ambench_harness.x650.ros_solver",
            str(self.solver), str(float(compensation.limits[0])), str(int(slew_reference))], d, self.worker_env))
        d.close()
        for role, channel in (("control", c), ("bridge", b)):
            self.processes.append(_launch(self.stack, [python, "-B", "-m", "arc_x650.lockstep", role,
                                                        self.namespace], channel, env))
            channel.close()
        if wire.read(a, 4) != wire.READY:
            raise RuntimeError("Missing ROS 2 bridge handshake")
        a.settimeout(20)
        self.started = True
        return self

    def step(self, state, target, yaw, arm_goal, grip_goal, ref_v=None, *, timer=None):
        if not self.started or self.closed or timer is not None:
            raise RuntimeError("Invalid ROS session or unsupported profiling mode")
        tick = len(self.samples)
        values = encode(state, target, yaw, arm_goal, grip_goal, ref_v)
        t = perf_counter_ns()
        self.channel.sendall(wire.REQUEST.pack(tick, *values))
        output = wire.receive(self.channel, wire.RESPONSE, tick)
        self.delays.append(perf_counter_ns()-t)
        cmd, arm, finger = command(output, self.model)
        self.tx.append(values)
        self.rx.append(output)
        self.samples.append((tick, 0, int(output[1])))
        self.actuation.append(output[17:])
        self.compensation.bias[:] = output[14:17]
        if self.trace_inputs is not None:
            from .control_replay import pack
            self.trace_inputs.append(pack(state, target, yaw, arm_goal, grip_goal, ref_v))
        self.plant.step(cmd, arm, finger)
        return cmd

    def finish(self):
        if self.closed:
            return
        wire.close_request(self.channel)
        if wire.read(self.channel, 4) != wire.READY:
            raise RuntimeError("Incomplete ROS command stream")
        for proc in self.processes:
            if proc.wait(timeout=10) != 0:
                raise RuntimeError("ROS 2 runtime exited abnormally")
        self.closed = True

    def save(self, out):
        try:
            self.finish()
        except Exception:
            # Diagnostic only. No exit receipt or score can be derived from this.
            np.savez_compressed(out/"incomplete_control.npz", tick=np.arange(len(self.tx)),
                                requests=self.tx, responses=self.rx, roundtrip_ns=self.delays)
            raise
        info = ArcNMPC.save(self, out)
        np.savez_compressed(out/"ros_control.npz", tick=np.arange(len(self.tx)), requests=self.tx,
                            responses=self.rx, roundtrip_ns=self.delays)
        return dict(info, transport="ros2", ros=dict(protocol=PROTOCOL, namespace=self.namespace,
                    domain=self.domain, topics=list(wire.TOPICS), ticks=len(self.tx),
                    p95_roundtrip_ms=float(np.percentile(self.delays, 95)*1.e-6)))


@contextmanager
def session(mode, solver):
    if mode not in MODES or ACTIVE.get() is not None:
        raise ValueError("Unknown or nested control transport")
    if mode == "direct":
        yield None
        return
    with ExitStack() as stack:
        link = RobotLink(stack, solver)
        token = ACTIVE.set(link)
        try:
            yield link
            if not link.started:
                raise RuntimeError("Requested ROS 2 but no controller was bound")
            link.finish()
        finally:
            ACTIVE.reset(token)


def verify(folder, mode):
    """Check both transport and actuator evidence without starting any nodes."""
    result = json.loads((folder/"result.json").read_text())
    # Direct controllers validate their own numerical evidence in the episode
    # judge. Archived direct records need no ROS envelope.
    nmpc = result.get("nmpc", {})
    file = folder/"ros_control.npz"
    if (folder/"incomplete_control.npz").exists():
        raise ValueError("Control session did not close")
    if mode not in MODES or nmpc.get("transport", "direct") != mode:
        raise ValueError("Unregistered control transport")
    if mode == "direct":
        if file.exists() or "ros" in nmpc:
            raise ValueError("Unexpected ROS 2 evidence")
        return
    if "ticks" not in result and result.get("outcome") != "no_grasp":
        raise ValueError("Missing motion duration")
    n = result.get("ticks", 0)+wire.HZ
    ros = nmpc["ros"]
    with np.load(file, allow_pickle=False) as data:
        tx, rx = data["requests"], data["responses"]
        latency = data["roundtrip_ns"]
        if (ros["protocol"] != PROTOCOL or ros["ticks"] != n or ros["topics"] != list(wire.TOPICS)
                or not ros["namespace"].startswith("/x650_") or not 10 <= ros["domain"] < 90
                or not np.array_equal(data["tick"], np.arange(n)) or latency.shape != (n,)
                or not np.all(latency > 0) or not np.isclose(ros["p95_roundtrip_ms"], np.percentile(latency,95)*1.e-6)
                or tx.shape != (n,33) or rx.shape != (n,35) or not np.isfinite(tx).all()
                or not np.isfinite(rx).all() or np.any(rx[:,0]) or (rx[:,1] <= 0).any()):
            raise ValueError("Incomplete ROS 2 evidence")
    timing = np.loadtxt(folder/"nmpc.csv", delimiter=",", skiprows=1)
    force = np.loadtxt(folder/"allocation.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(rx[:,:2], timing[:,1:])
    np.testing.assert_allclose(rx[:,17:], force, atol=1.e-12, rtol=0.)
    if (folder/"flight.csv").is_file():
        # Assisted overhead transfers record poses and control in delivery's CSV.
        rows = np.loadtxt(folder/"flight.csv", delimiter=",", skiprows=1, ndmin=2)
        active = tx[wire.HZ:]
        if rows.shape != (len(active), 29) or not len(rows) or not np.isfinite(rows).all():
            raise ValueError("Inconsistent assisted delivery evidence")
        np.testing.assert_allclose(rows[:, 2:5], active[:, :3], atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(np.abs(np.sum(rows[:, 5:9]*active[:, 3:7], axis=1)), 1., atol=1.e-6)
        np.testing.assert_allclose(rows[:, 9:12], active[:, 13:16], atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(rows[:, 12:16], active[:, 18:22], atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(rows[:, 16:21], active[:, [22,23,24,25,29]], atol=1.e-7, rtol=0.)
        np.testing.assert_array_equal(rows[:, 22:26], rx[wire.HZ:, 2:6])
        np.testing.assert_array_equal(rows[:, 26:29], rx[wire.HZ:, 14:17])
        return
    top = (folder/"flight.npz").is_file()
    if (not top and not (folder/"states.npz").exists() and n == wire.HZ
            and (result.get("stage") == "grasp" or result.get("outcome") == "no_grasp")):
        # A frozen overhead exposure or a refusal may have settling ticks only.
        return
    with np.load(folder/("flight.npz" if top else "states.npz"), allow_pickle=False) as states:
        active = tx[wire.HZ:]
        if not len(active) and not top:
            # Reading len(recorder.rows["t"]) to timestamp a stationary
            # observation creates an empty time vector in the defaultdict.
            # No samples or other columns are admissible here.
            if states.files and (states.files != ["t"] or states["t"].shape != (0,)):
                raise ValueError("Unexpected motion following a zero-tick decision")
            return
        np.testing.assert_array_equal(rx[wire.HZ:,2:6], states["thrust"].reshape(-1,4))
        if not len(active):
            return
        base = states["vehicle"] if top else states["base"]
        np.testing.assert_allclose(active[:,:3], base[:,:3], atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(np.abs(np.sum(active[:,3:7]*base[:,3:7], axis=1)), 1., atol=1.e-6)
        if top:
            np.testing.assert_allclose(active[:,[22,23,24,30,31,32,25,29]], states["reference"], atol=1.e-7)
        else:
            np.testing.assert_allclose(active[:,30:33], states["base_velocity"], atol=1.e-7)
            np.testing.assert_allclose(active[:,25], states["heading"], atol=1.e-7)
            np.testing.assert_allclose(active[:,29], states["reference"][:,3], atol=1.e-7)
