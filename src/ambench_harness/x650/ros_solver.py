"""Isolated X650 native numerical worker serving the ROS 2 control node."""
from itertools import count
import socket
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from . import ros_wire as wire


def unpack(values):
    v = np.asarray(values, dtype=float)
    if v.shape != (33,) or not np.isfinite(v).all() or abs(np.linalg.norm(v[3:7])-1.) > 1.e-5:
        raise ValueError("Invalid ROS odometry or reference")
    rotation = Rotation.from_quat(v[3:7]).as_matrix()
    state = (v[:3], rotation, rotation @ v[7:10], v[10:13], v[13:16], v[16:18], v[18:22])
    return state, v[22:25], v[25], v[26:29], v[29], v[30:33]


class Sink:
    def step(self, command, arm, finger):
        self.out = command, arm, finger


def serve(connection, solver, limit, slew):
    from .arc_native import load_native
    from .fast_control import FastFlightControl
    from .flight import DT
    from .model import X650Model
    from .mpc import LoadCompensation

    sink = Sink()
    control = FastFlightControl(sink, X650Model("tilt"), LoadCompensation(DT, force_limit=limit),
                                slew_reference=slew, arc_solver=load_native(solver))
    connection.sendall(wire.READY)
    for tick in count():
        packet = wire.receive(connection, wire.REQUEST, tick, allow_end=True)
        if packet is None:
            return
        control.step(*unpack(packet))
        cmd, arm, finger = sink.out
        i, status, elapsed = control.controller.samples[-1]
        if i != tick or status:
            raise RuntimeError("Unsuccessful native solve")
        connection.sendall(wire.RESPONSE.pack(i, status, elapsed, *cmd.thrust, *cmd.tilt, *arm, finger,
                                               *control.compensation.bias, *control.controller.actuation[-1]))


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[4])) as channel:
        serve(channel, sys.argv[1], float(sys.argv[2]), bool(int(sys.argv[3])))
