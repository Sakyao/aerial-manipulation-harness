"""Single-exposure ROS 2 client. This interpreter never loads Kit or acados."""
import io
import json
import secrets
import subprocess
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import Path
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import UInt32MultiArray


def messages(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as packet:
        if set(packet.files) != {"depth", "K", "poses"}:
            raise ValueError("Unexpected planning inputs")
        depth, k, poses = packet["depth"], packet["K"], packet["poses"]
    if (depth.dtype != np.dtype("<f4") or depth.ndim != 2 or k.shape != (3, 3) or poses.shape != (3, 7)
            or not np.isfinite(poses).all() or not np.isfinite(k).all()):
        raise ValueError("Malformed geometry")
    query, image, camera = PoseArray(), Image(), CameraInfo()
    query.header.frame_id, image.header.frame_id = "world", "wrist_camera_optical_link"
    query.header.stamp.sec = image.header.stamp.sec = 1
    camera.header = image.header
    for x, y, z, qx, qy, qz, qw in poses.tolist():
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = x, y, z
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = qx, qy, qz, qw
        query.poses.append(pose)
    image.height, image.width = camera.height, camera.width = depth.shape
    image.encoding, image.step = "32FC1", 4*image.width
    image.data = depth.tobytes()
    camera.k = k.flatten().tolist()
    return image, camera, query


def exchange(node, proc, packet):
    pending = {}
    def receive(name):
        def callback(message):
            if name in pending:
                raise ValueError("Duplicate ARC result")
            pending[name] = message
        return callback
    pubs = [node.create_publisher(type(msg), name, 1)
            for msg, name in zip(packet, ("depth", "camera_info", "query"), strict=True)]
    subs = [node.create_subscription(cls, name, receive(name), 1) for cls, name in
            ((Path, "path"), (PoseArray, "frontiers"), (UInt32MultiArray, "map_counts"))]
    end = time.monotonic()+35.
    def wait(ready):
        while not ready():
            if time.monotonic() >= end or proc.poll() not in (None, 0):
                raise RuntimeError("Missing ARC response or ROS discovery")
            rclpy.spin_once(node, timeout_sec=.02)
    wait(lambda: all(pub.get_subscription_count() == 1 for pub in pubs)
         and all(node.count_publishers(sub.topic_name) == 1 for sub in subs))
    for pub, msg in zip(pubs, packet, strict=True):
        pub.publish(msg)
    wait(lambda: len(pending) == 3)
    path, frontiers = pending["path"], pending["frontiers"]
    header = packet[2].header
    if path.header != header or frontiers.header != header or any(p.header != header for p in path.poses):
        raise ValueError("Mismatched planner frame")
    def xyz(p):
        return [p.position.x, p.position.y, p.position.z]
    return dict(path=[xyz(p.pose) for p in path.poses], frontiers=[xyz(p) for p in frontiers.poses],
                counts=list(pending["map_counts"].data))


def main():
    executable, mode = sys.argv[1:]
    packet = messages(sys.stdin.buffer.read(8_000_001))
    namespace = "/x650_plan_"+secrets.token_hex(10)
    rclpy.init(args=[])
    node = rclpy.create_node("inspection_client", namespace=namespace, enable_rosout=False)
    try:
        with subprocess.Popen([executable, namespace, mode], stdin=subprocess.DEVNULL,
                              stdout=sys.stderr) as child:
            try:
                result = exchange(node, child, packet)
                if child.wait(8):
                    raise RuntimeError("ARC did not finish cleanly")
            finally:
                if child.poll() is None:
                    child.kill()
        print(json.dumps(result, allow_nan=False))
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
