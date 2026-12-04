"""Pluggable target detectors and the asynchronous detection worker.

The worker keeps inference off the control thread: the engine submits the latest RGB-D
frame together with the camera pose captured at that instant, and only consumes the newest
result on the following ticks. Detectors never mutate the frame or touch the simulator.
"""

import os
import threading

import numpy as np


class DetectionFrame:
    def __init__(self, rgb, depth, cameraPos, cameraQuatWxyz, intrinsics, stamp, simTime,
                 frameId=0, targets=None):
        self.rgb = np.ascontiguousarray(rgb)
        self.depth = np.ascontiguousarray(depth)
        self.cameraPos = np.asarray(cameraPos, dtype=np.float64).reshape(3)
        self.cameraQuatWxyz = np.asarray(cameraQuatWxyz, dtype=np.float64).reshape(4)
        self.intrinsics = tuple(float(v) for v in intrinsics)
        self.stamp = float(stamp)
        self.simTime = float(simTime)
        self.frameId = int(frameId)
        self.targets = [] if targets is None else [np.asarray(p, dtype=np.float64) for p in targets]


class Detection:
    def __init__(self, bbox, confidence, label="", pixels=None):
        self.bbox = [float(v) for v in bbox]
        self.confidence = float(confidence)
        self.label = str(label)
        self.pixels = pixels

    def center(self):
        return 0.5 * (self.bbox[0] + self.bbox[2]), 0.5 * (self.bbox[1] + self.bbox[3])

    def pixelCenter(self):
        if self.pixels is not None and len(self.pixels) > 0:
            values = np.asarray(self.pixels, dtype=np.float64)
            return float(values[:, 0].mean()), float(values[:, 1].mean())
        return self.center()

    def toDict(self):
        return {"bbox": self.bbox, "conf": self.confidence, "label": self.label}


class CameraProjection:
    @staticmethod
    def pixelToWorld(u, v, depth, cameraPos, cameraQuatWxyz, intrinsics):
        from scipy.spatial.transform import Rotation

        fu, fv, cu, cv, width, height = intrinsics
        z = float(depth)
        x = (float(u) - cu) / fu * z
        y = (float(v) - cv) / fv * z
        pointCam = np.array([x, y, z], dtype=np.float64)
        quat = cameraQuatWxyz
        rot = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        return rot @ pointCam + np.asarray(cameraPos, dtype=np.float64).reshape(3)

    @staticmethod
    def worldToPixel(position, cameraPos, cameraQuatWxyz, intrinsics):
        from scipy.spatial.transform import Rotation

        fu, fv, cu, cv, width, height = intrinsics
        quat = cameraQuatWxyz
        rot = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        pointCam = rot.T @ (np.asarray(position, dtype=np.float64).reshape(3)
                            - np.asarray(cameraPos, dtype=np.float64).reshape(3))
        if pointCam[2] <= 1e-3:
            return None
        u = fu * pointCam[0] / pointCam[2] + cu
        v = fv * pointCam[1] / pointCam[2] + cv
        return float(u), float(v), float(pointCam[2])

    @staticmethod
    def bboxDepth(depth, bbox, percentile=50.0, maxDepth=20.0):
        height, width = depth.shape[:2]
        x1 = int(max(0, min(width - 1, round(bbox[0]))))
        y1 = int(max(0, min(height - 1, round(bbox[1]))))
        x2 = int(max(0, min(width, round(bbox[2]))))
        y2 = int(max(0, min(height, round(bbox[3]))))
        if x2 <= x1 or y2 <= y1:
            return None
        patch = depth[y1:y2, x1:x2]
        valid = patch[np.isfinite(patch) & (patch > 0.0) & (patch < maxDepth)]
        if valid.size == 0:
            return None
        return float(np.percentile(valid, float(percentile)))

    @staticmethod
    def centerDepth(depth, bbox, fraction=0.40, percentile=50.0, maxDepth=20.0):
        # A YOLO box can include a supporting table or background at its edges. The
        # centre patch is the most reliable depth sample for the object itself.
        height, width = depth.shape[:2]
        cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
        cy = 0.5 * (float(bbox[1]) + float(bbox[3]))
        halfW = max(1.0, 0.5 * fraction * max(1.0, float(bbox[2] - bbox[0])))
        halfH = max(1.0, 0.5 * fraction * max(1.0, float(bbox[3] - bbox[1])))
        patchBox = (cx - halfW, cy - halfH, cx + halfW, cy + halfH)
        return CameraProjection.bboxDepth(
            depth, patchBox, percentile=percentile, maxDepth=maxDepth)

    @staticmethod
    def pixelDepth(depth, pixels, percentile=50.0, maxDepth=20.0):
        if pixels is None or len(pixels) == 0:
            return None
        height, width = depth.shape[:2]
        values = np.asarray(pixels, dtype=np.int64).reshape(-1, 2)
        x = np.clip(values[:, 0], 0, width - 1)
        y = np.clip(values[:, 1], 0, height - 1)
        patch = depth[y, x]
        valid = patch[np.isfinite(patch) & (patch > 0.0) & (patch < maxDepth)]
        if valid.size == 0:
            return None
        return float(np.percentile(valid, float(percentile)))


class BaseDetector:
    kind = "base"

    def available(self):
        return True

    def detect(self, frame):
        return []

    def close(self):
        pass


class NullDetector(BaseDetector):
    kind = "none"

    def available(self):
        return False


class GroundTruthTargetDetector(BaseDetector):
    # Debug-only backend: projects the configured target poses into the image. It never
    # uses depth/colour and must not be used to claim detection performance.
    kind = "groundtruth"

    def __init__(self, cfg=None):
        self.cfg = cfg
        self.targetSize = float(getattr(cfg, "targetSize", 0.4)) if cfg is not None else 0.4

    def detect(self, frame):
        if not frame.targets:
            return []
        detections = []
        height, width = frame.rgb.shape[:2]
        for position in frame.targets:
            projected = CameraProjection.worldToPixel(
                position, frame.cameraPos, frame.cameraQuatWxyz, frame.intrinsics)
            if projected is None:
                continue
            u, v, depth = projected
            halfPixels = 0.5 * self.targetSize * frame.intrinsics[0] / max(depth, 1e-3)
            x1 = max(0.0, u - halfPixels)
            y1 = max(0.0, v - halfPixels)
            x2 = min(float(width - 1), u + halfPixels)
            y2 = min(float(height - 1), v + halfPixels)
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(Detection([x1, y1, x2, y2], 0.95, "target"))
        return detections


class YoloWorldDetector(BaseDetector):
    kind = "yolo"

    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None
        self.classes = list(getattr(cfg, "textQueries", ["wooden crate"]))
        self.weightPath = str(getattr(
            cfg, "yoloWeights",
            "/z5s/drone/data/downloads/yoloworld/yolov8s-worldv2.pt"))
        if not os.path.isabs(self.weightPath):
            root = os.environ.get("AMG_ROOT")
            if root:
                weightDir = os.path.join(root, "weights")
                os.makedirs(weightDir, exist_ok=True)
                self.weightPath = os.path.join(weightDir, self.weightPath)
        self.device = str(getattr(cfg, "device", None) or "cuda:0")
        self.confThreshold = float(getattr(cfg, "detConfidence", 0.25))
        self.maxDepth = float(getattr(cfg, "maxDetectionRange", 20.0))
        self.targetSize = float(getattr(cfg, "targetSize", 0.55))
        self.sizeFilter = bool(getattr(cfg, "targetSizeFilter", True))
        self.sizeMinRatio = float(getattr(cfg, "targetSizeMinRatio", 0.35))
        self.sizeMaxRatio = float(getattr(cfg, "targetSizeMaxRatio", 2.2))
        self.aspectMin = float(getattr(cfg, "targetAspectMin", 0.55))
        self.aspectMax = float(getattr(cfg, "targetAspectMax", 1.8))
        self.error = None
        try:
            from ultralytics import YOLOWorld

            self.model = YOLOWorld(self.weightPath)
            self.model.set_classes(self.classes)
        except Exception as exc:
            self.error = str(exc)
            self.model = None

    def available(self):
        return self.model is not None

    def passesSizeGate(self, frame, bbox):
        if not self.sizeFilter:
            return True
        depth = CameraProjection.centerDepth(
            frame.depth, bbox, fraction=0.40, percentile=50.0,
            maxDepth=max(self.maxDepth, 1e-3))
        if depth is None or depth <= 0.0:
            return False
        width = float(bbox[2] - bbox[0])
        height = float(bbox[3] - bbox[1])
        if width <= 1.0 or height <= 1.0:
            return False
        expected = self.targetSize * float(frame.intrinsics[0]) / depth
        if expected <= 1.0:
            return False
        widthRatio = width / expected
        heightRatio = height / expected
        if (widthRatio < self.sizeMinRatio or widthRatio > self.sizeMaxRatio
                or heightRatio < self.sizeMinRatio or heightRatio > self.sizeMaxRatio):
            return False
        aspect = width / max(height, 1e-6)
        return self.aspectMin <= aspect <= self.aspectMax

    def detect(self, frame):
        if self.model is None:
            return []
        import numpy as np

        image = frame.rgb[:, :, ::-1]
        results = self.model.predict(
            image, conf=self.confThreshold, device=self.device, verbose=False)
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy()
        conf = boxes.conf.detach().cpu().numpy()
        cls = boxes.cls.detach().cpu().numpy()
        names = results[0].names
        detections = []
        for index in range(xyxy.shape[0]):
            bbox = xyxy[index].tolist()
            if not self.passesSizeGate(frame, bbox):
                continue
            label = names.get(int(cls[index]), "object") if isinstance(names, dict) else str(int(cls[index]))
            detections.append(Detection(bbox, float(conf[index]), label))
        return detections

    def close(self):
        self.model = None


class DetectionFactory:
    @staticmethod
    def build(cfg):
        kind = str(getattr(cfg, "detectorKind", "yolo")).strip().lower()
        if kind in ("none", "off", "disabled"):
            return NullDetector()
        if kind == "groundtruth":
            return GroundTruthTargetDetector(cfg)
        if kind in ("yolo", "yoloworld", "yolo-world"):
            detector = YoloWorldDetector(cfg)
            if not detector.available():
                raise RuntimeError(
                    "YOLO-World unavailable at {}: {}".format(
                        detector.weightPath, detector.error))
            return detector
        raise ValueError(
            "Unknown detector kind '{}'; only YOLO-World is supported at runtime".format(kind))


class DetectionWorker:
    # Single background worker with a latest-frame slot: slow inference drops stale frames
    # instead of queueing them, so the control loop never waits.
    def __init__(self, detector, cfg=None):
        self.detector = detector
        self.enabled = detector is not None and detector.available()
        self.pendingFrame = None
        self.latestResult = None
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.stopping = False
        self.thread = None
        self.frameCount = 0
        self.error = None
        if self.enabled:
            self.thread = threading.Thread(target=self.run, name="amg-target-detector", daemon=True)
            self.thread.start()

    def submit(self, frame):
        if not self.enabled:
            return
        with self.lock:
            self.pendingFrame = frame
        self.event.set()

    def latest(self):
        with self.lock:
            result = self.latestResult
            self.latestResult = None
        return result

    def run(self):
        while not self.stopping:
            self.event.wait(timeout=0.2)
            if self.stopping:
                break
            self.event.clear()
            with self.lock:
                frame = self.pendingFrame
                self.pendingFrame = None
            if frame is None:
                continue
            try:
                detections = self.detector.detect(frame)
                self.frameCount += 1
                with self.lock:
                    self.latestResult = (frame, detections)
            except Exception as exc:
                self.error = str(exc)
                print("[warn] target detection failed: {}".format(exc), flush=True)

    def stop(self):
        self.stopping = True
        self.event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
            self.thread = None

    def close(self):
        self.stop()
        if self.detector is not None:
            self.detector.close()


class DetectionSnapshot:
    @staticmethod
    def draw(rgb, detections, color=(0, 255, 0)):
        if rgb is None:
            return None
        image = np.array(rgb, copy=True)
        try:
            import cv2
        except Exception:
            return image
        for detection in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in detection.bbox]
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = "{} {:.2f}".format(detection.label, detection.confidence)
            cv2.putText(image, label, (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return image