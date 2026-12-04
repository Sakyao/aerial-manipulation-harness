"""UDP IPC transport for the live-PX4 co-simulation.

The Isaac co-simulation runs in the conda Python 3.12 environment, while ROS 2 Humble / rclpy
and ``px4_msgs`` are built for the system Python 3.10, so the Isaac process cannot import rclpy
directly. This transport therefore talks to a small ROS 2 bridge process (``am_bridge`` ->
``px4_alloc_bridge``) over plain UDP on localhost:

    Isaac (this transport)  --setpoint(6 floats)-->  bridge  --DDS-->  PX4
    Isaac (this transport)  <--motors(6 floats)---  bridge  <--DDS--  PX4

A single socket bound to ``recvPort`` is used for both directions, so the bridge can reply to
the same port it received the setpoints from. Only the standard library is used, so it imports
cleanly under both Python 3.10 and 3.12.
"""

import select
import socket
import struct
import time

import numpy as np


class UdpPx4Transport:
    setpointCount = 6
    motorCount = 6
    packetBytes = 4 * motorCount

    def __init__(
        self,
        recvPort,
        sendPort,
        recvHost="127.0.0.1",
        sendHost="127.0.0.1",
        motorTimeout=0.02,
    ):
        self.recvHost = recvHost
        self.recvPort = int(recvPort)
        self.sendHost = sendHost
        self.sendPort = int(sendPort)
        self.motorTimeout = float(motorTimeout)

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.recvHost, self.recvPort))
        self.sock.setblocking(False)

        self.latestMotorValues = None
        self.lastSendTime = 0.0
        self.lastMotorTime = 0.0
        self.sentSetpoints = 0
        self.receivedMotorPackets = 0

    def sendSetpoint(self, setpoint):
        payload = struct.pack("<%df" % self.setpointCount, *[float(v) for v in setpoint[: self.setpointCount]])
        self.pollMotors()
        self.lastSendTime = time.monotonic()
        self.sock.sendto(payload, (self.sendHost, self.sendPort))
        self.sentSetpoints += 1

    def pollMotors(self):
        while True:
            try:
                data, _ = self.sock.recvfrom(256)
            except BlockingIOError:
                break
            except OSError:
                break
            if len(data) == self.packetBytes:
                self.latestMotorValues = np.frombuffer(data, dtype="<f4").astype(np.float64).copy()
                self.lastMotorTime = time.monotonic()
                self.receivedMotorPackets += 1
        return self.latestMotorValues

    def waitForMotors(self, timeout=None):
        if timeout is None:
            timeout = self.motorTimeout
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            ready, _, _ = select.select([self.sock], [], [], remaining)
            if not ready:
                break
            self.pollMotors()
            if self.lastMotorTime >= self.lastSendTime:
                return self.latestMotorValues
        self.pollMotors()
        return self.latestMotorValues

    def close(self):
        self.sock.close()