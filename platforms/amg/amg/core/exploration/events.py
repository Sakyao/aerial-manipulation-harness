"""Exploration event bus with pluggable sinks (console, JSONL, optional ROS 2)."""

import json
import os
import time as wallClock


class ExploreEvent:
    def __init__(self, eventType, timeValue, data=None):
        self.type = str(eventType)
        self.time = float(timeValue)
        self.data = dict(data or {})

    def toDict(self):
        result = {"type": self.type, "t": self.time}
        result.update(self.data)
        return result


class ExploreEventSink:
    def emit(self, event):
        raise NotImplementedError

    def close(self):
        pass


class ConsoleExploreSink(ExploreEventSink):
    payloadKeys = ("pos", "conf", "reason", "state", "clusters", "coverage", "snapshot")

    def emit(self, event):
        parts = ["type={}".format(event.type), "t={:.2f}".format(event.time)]
        for key in self.payloadKeys:
            if key not in event.data:
                continue
            value = event.data[key]
            if isinstance(value, float):
                parts.append("{}={:.3f}".format(key, value))
            elif isinstance(value, (list, tuple)):
                parts.append("{}={}".format(key, [round(float(v), 2) for v in value]))
            else:
                parts.append("{}={}".format(key, value))
        print("[explore] " + " ".join(parts), flush=True)


class JsonlExploreSink(ExploreEventSink):
    def __init__(self, path):
        self.path = path
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.file = open(path, "w", encoding="utf-8")

    def emit(self, event):
        self.file.write(json.dumps(event.toDict(), ensure_ascii=False) + "\n")
        self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


class Ros2ExploreSink(ExploreEventSink):
    topicMap = {
        "found_target": "/found_target",
        "exploration_done": "/exploration/done",
        "exploration_interrupted": "/exploration/interrupted",
        "exploration_started": "/exploration/started",
    }

    def __init__(self, nodeName="amg_explore_events"):
        import rclpy
        from std_msgs.msg import String

        self.rclpy = rclpy
        self.String = String
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node(nodeName)
        self.publishers = {}
        for eventType, topic in self.topicMap.items():
            self.publishers[eventType] = self.node.create_publisher(String, topic, 10)

    def emit(self, event):
        publisher = self.publishers.get(event.type)
        if publisher is None:
            return
        message = self.String()
        message.data = json.dumps(event.toDict(), ensure_ascii=False)
        publisher.publish(message)

    def close(self):
        if self.node is not None:
            self.node.destroy_node()
            self.node = None


class ExploreEventBus:
    def __init__(self, sinks=None):
        self.sinks = list(sinks or [])
        self.lastErrorTime = -1e9

    def addSink(self, sink):
        self.sinks.append(sink)

    def emit(self, eventType, timeValue, data=None):
        event = ExploreEvent(eventType, timeValue, data)
        for sink in self.sinks:
            try:
                sink.emit(event)
            except Exception as exc:
                now = wallClock.time()
                if now - self.lastErrorTime > 5.0:
                    self.lastErrorTime = now
                    print("[warn] explore event sink failed: {}".format(exc), flush=True)
        return event

    def close(self):
        for sink in self.sinks:
            try:
                sink.close()
            except Exception:
                pass
        self.sinks = []

    @classmethod
    def buildDefault(cls, jsonlPath=None, rosEnabled=False):
        sinks = [ConsoleExploreSink()]
        if jsonlPath:
            sinks.append(JsonlExploreSink(jsonlPath))
        if rosEnabled:
            try:
                sinks.append(Ros2ExploreSink())
            except Exception as exc:
                print("[warn] ROS 2 event sink disabled: {}".format(exc), flush=True)
        return cls(sinks)