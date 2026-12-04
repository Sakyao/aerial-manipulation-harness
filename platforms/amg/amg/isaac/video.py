"""Viewport and sensor frame recording: capture rendered RGB / depth / LiDAR frames to mp4.

Frames are streamed straight to the encoder (memory-safe), and optionally subsampled
(``captureEvery``) so a 250 Hz physics loop can be written as a real-time 50 fps video.
"""

import os

import numpy as np


def toNumpy(value):
    # Unwrap an IsaacLab sensor output (torch tensor or proxy array) into a numpy array.
    if value is None:
        return None
    if hasattr(value, "torch"):
        value = value.torch
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    if arr.ndim == 4:
        arr = arr[0]
    return arr


def getOutput(output, name):
    for key in ((name, "rgba") if name == "rgb" else (name,)):
        try:
            return output[key]
        except (KeyError, TypeError):
            continue
    return None


def forceHeadlessRender():
    # Offscreen RTX frames are only produced when the Kit app loop is pumped; in a headless run
    # the per-step loop is quiet unless the video pump is enabled, so drive it explicitly.
    try:
        from isaaclab.app.settings_manager import get_settings_manager

        get_settings_manager().set("/isaaclab/video/enabled", True)
        from isaaclab.sim import SimulationContext
        from isaaclab_physx.renderers.isaac_rtx_renderer_utils import (
            pump_kit_app_for_headless_video_render_if_needed,
        )

        pump_kit_app_for_headless_video_render_if_needed(SimulationContext.instance())
    except Exception as exc:
        print(f"[warn] headless render pump failed: {exc}")


def depthToRgb(depth, maxDepth=5.0):
    d = np.asarray(depth, dtype=np.float32)
    if d.ndim == 3 and d.shape[-1] == 1:
        d = d[..., 0]
    valid = np.isfinite(d)
    t = np.clip(d / maxDepth, 0.0, 1.0)
    t = np.where(valid, t, 1.0)
    gray = ((1.0 - t) * 255.0).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def lidarToRgb(points, center=(0.0, 0.0, 0.0), size=480, radius=15.0, zMin=-0.2, zMax=3.0):
    # Bird's-eye map of a world-frame point cloud around the sensor: +x right, +y up, coloured by
    # height, with range rings and a sensor marker so the scan is readable.
    img = np.zeros((size, size, 3), dtype=np.uint8)
    mid = size // 2
    yy, xx = np.ogrid[:size, :size]
    for ring in range(1, 4):
        rr = int(mid * ring / 4.0)
        m = np.abs(np.hypot(xx - mid, yy - mid) - rr) < 1.0
        img[m] = (40, 40, 40)
    img[mid - 3:mid + 4, mid - 3:mid + 4] = (0, 255, 0)
    if points is None:
        return img
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if pts.size == 0:
        return img
    pts = pts - np.asarray(center, dtype=np.float32)
    r = np.hypot(pts[:, 0], pts[:, 1])
    mask = np.isfinite(pts).all(axis=1) & (r < radius)
    pts = pts[mask]
    if pts.size == 0:
        return img
    col = np.clip(((pts[:, 0] / radius * 0.5 + 0.5) * size).astype(int), 0, size - 1)
    row = np.clip(((1.0 - (pts[:, 1] / radius * 0.5 + 0.5)) * size).astype(int), 0, size - 1)
    t = np.clip((pts[:, 2] - zMin) / (zMax - zMin), 0.0, 1.0)
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    rr = np.interp(t, stops, [0, 0, 0, 255, 255]).astype(np.uint8)
    gg = np.interp(t, stops, [0, 128, 255, 255, 0]).astype(np.uint8)
    bb = np.interp(t, stops, [255, 255, 0, 0, 0]).astype(np.uint8)
    color = np.stack([rr, gg, bb], axis=-1)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            rrow = np.clip(row + dy, 0, size - 1)
            ccol = np.clip(col + dx, 0, size - 1)
            img[rrow, ccol] = color
    return img


class FrameRecorder:
    # Shared plumbing for the recorders: frame pacing, streaming mp4 writers and cleanup.
    def __init__(self, fps=50, captureEvery=1, maxFrames=200000):
        self.fps = fps
        self.captureEvery = max(1, int(captureEvery))
        self.maxFrames = maxFrames
        self.frameCountValue = 0
        self.callCount = 0
        self.writers = {}

    def frameCount(self):
        return self.frameCountValue

    def due(self):
        if self.frameCountValue >= self.maxFrames:
            return False
        self.callCount += 1
        return self.callCount % self.captureEvery == 0

    def writeFrame(self, path, frame):
        if frame is None or frame.size == 0:
            return
        if path not in self.writers:
            import imageio.v2 as imageio

            self.writers[path] = imageio.get_writer(path, fps=self.fps, macro_block_size=1)
        self.writers[path].append_data(np.ascontiguousarray(frame))

    def closeWriters(self):
        for writer in self.writers.values():
            writer.close()
        paths = [p for p in self.writers if os.path.exists(p) and os.path.getsize(p) > 0]
        self.writers = {}
        return paths


class ViewportRecorder(FrameRecorder):
    # Records the active Kit/livestream viewport to mp4. Needs a capture-capable visualizer.
    def __init__(self, sim, path=None, fps=50, captureEvery=1, maxFrames=200000):
        super().__init__(fps, captureEvery, maxFrames)
        self.sim = sim
        self.path = path if path else None
        self.viz = None
        self.replicatorReady = False

    def enableReplicator(self):
        if self.replicatorReady:
            return
        try:
            import omni.kit.app

            extmgr = omni.kit.app.get_app().get_extension_manager()
            if not extmgr.is_extension_enabled("omni.replicator.core"):
                extmgr.set_extension_enabled_immediate("omni.replicator.core", True)
            self.replicatorReady = True
        except Exception as exc:
            print(f"[warn] could not enable omni.replicator.core: {exc}")

    def resolveVisualizer(self):
        if self.viz is not None:
            return self.viz
        for viz in getattr(self.sim, "visualizers", []):
            if hasattr(viz, "render_rgb_array"):
                self.viz = viz
                return viz
        return None

    def capture(self):
        if self.path is None or not self.due():
            return
        viz = self.resolveVisualizer()
        if viz is None:
            return
        self.enableReplicator()
        try:
            if not self.sim.is_rendering:
                self.sim.forward()
            frame = viz.render_rgb_array()
        except Exception as exc:
            print(f"[warn] frame capture failed, disabling recorder: {exc}")
            self.path = None
            return
        if frame is None:
            return
        frame = np.asarray(frame, dtype=np.uint8)
        if frame.size > 0:
            self.writeFrame(self.path, frame)
            self.frameCountValue += 1

    def save(self):
        self.closeWriters()
        if self.path is None or self.frameCountValue == 0:
            return None
        return self.path


class SensorSuiteRecorder(FrameRecorder):
    # Records every onboard sensor to its own mp4: base front RGB-D, wrist RGB-D and the LiDAR
    # top-down map, plus an optional world-posed overview (follow) camera. All streams run at one rate.
    def __init__(self, scene, resultDir, cameraKeys=("front", "wrist"), lidarKey="lidar",
                 fps=50, captureEvery=1, maxFrames=200000, depthMax=5.0, lidarRadius=15.0, lidarSize=480,
                 follow=False, followSensor="overview", followOffset=(-1.5, 0.0, 0.75), followDamping=0.06,
                 followAimUpDeg=0.0):
        super().__init__(fps, captureEvery, maxFrames)
        self.scene = scene
        self.resultDir = resultDir
        self.cameraKeys = tuple(cameraKeys)
        self.lidarKey = lidarKey
        self.depthMax = depthMax
        self.lidarRadius = lidarRadius
        self.lidarSize = lidarSize
        # World-frame center for the LiDAR bird's-eye view; the engine refreshes it per tick.
        self.lidarCenter = None
        # Cached LiDAR point cloud pushed by the engine (avoids a sensor data access per
        # capture, which would re-run the ray-cast update).
        self.lidarPoints = None
        self.follow = follow
        self.followSensor = followSensor
        self.followOffset = tuple(followOffset)
        self.followDamping = float(followDamping)
        self.followAimUpDeg = float(followAimUpDeg)
        self.camPos = None
        self.camTarget = None

    def pathFor(self, name):
        return os.path.join(self.resultDir, name + ".mp4")

    def append(self, name, frame):
        self.writeFrame(self.pathFor(name), frame)

    def captureCameras(self):
        for key in self.cameraKeys:
            try:
                output = self.scene[key].data.output
            except (KeyError, AttributeError):
                continue
            rgb = getOutput(output, "rgb")
            if rgb is not None:
                self.append(key + "_rgb", np.asarray(toNumpy(rgb), dtype=np.uint8))
            depth = getOutput(output, "depth")
            if depth is not None:
                self.append(key + "_depth", depthToRgb(toNumpy(depth), self.depthMax))

    def captureLidar(self):
        points = self.lidarPoints
        if points is None:
            # Fallback for callers that do not push a cached cloud: read the ray caster
            # directly. The engine pushes the cloud instead, because every sensor data
            # access re-runs the (expensive) ray-cast update.
            try:
                points = self.scene[self.lidarKey].data.ray_hits_w
            except (KeyError, AttributeError):
                return
            if points is None:
                return
            points = toNumpy(points).reshape(-1, 3)
        center = self.lidarCenter if self.lidarCenter is not None else (0.0, 0.0, 0.0)
        self.append("lidar", lidarToRgb(points, center=center, size=self.lidarSize, radius=self.lidarRadius))

    def updateFollow(self):
        # Third-person chase camera: sit behind+above the drone in its body frame. Both the camera
        # position AND the aim point are low-pass filtered so the drone's position/attitude jitter
        # (including per-frame root_quat noise) does not shake the recorded view. The pose is set
        # through IsaacLab's own view API, which resolves the axis conventions internally.
        if not self.follow or self.followSensor not in self.cameraKeys:
            return
        try:
            robot = self.scene["robot"]
            basePos = robot.data.root_pos_w[0].detach().cpu().numpy()
            baseQuatXyzw = robot.data.root_quat_w[0].detach().cpu().numpy()
            from scipy.spatial.transform import Rotation

            offset = Rotation.from_quat(baseQuatXyzw).apply(np.asarray(self.followOffset, dtype=np.float64))
            desired = basePos + offset
            aimUp = np.tan(np.deg2rad(self.followAimUpDeg)) * max(
                float(np.hypot(*self.followOffset[:2])), 1e-6)
            aim = basePos + np.array([0.0, 0.0, 0.05 + aimUp])
            if self.camPos is None:
                self.camPos = desired
                self.camTarget = aim
            else:
                self.camPos = self.camPos + self.followDamping * (desired - self.camPos)
                self.camTarget = self.camTarget + self.followDamping * (aim - self.camTarget)
            sensor = self.scene[self.followSensor]
            import torch

            eye = torch.tensor(self.camPos, dtype=torch.float32, device=sensor.device).view(1, 3)
            target = torch.tensor(self.camTarget, dtype=torch.float32, device=sensor.device).view(1, 3)
            sensor.set_world_poses_from_view(eyes=eye, targets=target)
        except Exception as exc:
            print(f"[warn] follow camera update failed: {exc}")

    def capture(self):
        if not self.due():
            return
        self.updateFollow()
        # The Kit app-loop pump is opt-in (AMG_HEADLESS_PUMP=1). Setting the global
        # /isaaclab/video/enabled flag makes the physics-manager render callback pump Kit on
        # EVERY physics step (~37 ms/step measured in the warehouse scene); headless camera
        # frames are produced on demand when the sensor buffers are read, so the pump is only
        # a fallback.
        if os.environ.get("AMG_HEADLESS_PUMP"):
            forceHeadlessRender()
        self.captureCameras()
        self.captureLidar()
        self.frameCountValue += 1
        if self.frameCountValue % 100 == 0:
            print("[video] recorded {} frames".format(self.frameCountValue))

    def save(self):
        return self.closeWriters()


class GridVideoComposer:
    # Fixed-layout dashboard: fits the per-stream mp4s into a labelled cell grid (row-major)
    # and writes one composite mp4. Streams record at different fps and resolutions (sensor
    # suite 20 fps, ESDF slice 10 fps, 3D map 5 fps), so every stream is resampled onto a
    # shared wall-clock timeline; missing streams stay as labelled blank cells.
    cols = 3
    cellWidth = 640
    cellHeight = 360
    separatorPx = 2
    fontPath = None

    @classmethod
    def getFont(cls):
        if cls.fontPath is None:
            try:
                from matplotlib import font_manager

                cls.fontPath = font_manager.findfont("DejaVu Sans")
            except Exception:
                cls.fontPath = ""
        return cls.fontPath

    @classmethod
    def drawLabel(cls, frame, text):
        fontPath = cls.getFont()
        if not fontPath:
            return frame
        try:
            from PIL import Image, ImageDraw, ImageFont

            image = Image.fromarray(frame)
            draw = ImageDraw.Draw(image)
            font = ImageFont.truetype(fontPath, 22)
            draw.text((10, 6), text, font=font, fill=(255, 255, 255),
                      stroke_width=2, stroke_fill=(0, 0, 0))
            return np.asarray(image)
        except Exception:
            return frame

    @classmethod
    def fitInto(cls, frame, width, height):
        # Aspect-preserving nearest-neighbour fit into the cell (letterboxed), no external
        # image deps beyond numpy.
        arr = np.asarray(frame)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.shape[-1] == 4:
            arr = arr[:, :, :3]
        arr = np.ascontiguousarray(arr.astype(np.uint8, copy=False))
        frameH, frameW = arr.shape[:2]
        scale = min(width / max(frameW, 1), height / max(frameH, 1))
        newW = max(1, min(width, int(round(frameW * scale))))
        newH = max(1, min(height, int(round(frameH * scale))))
        ys = np.clip((np.arange(newH) + 0.5) * frameH / newH, 0, frameH - 1).astype(int)
        xs = np.clip((np.arange(newW) + 0.5) * frameW / newW, 0, frameW - 1).astype(int)
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        offsetY = (height - newH) // 2
        offsetX = (width - newW) // 2
        canvas[offsetY:offsetY + newH, offsetX:offsetX + newW] = arr[ys][:, xs]
        return canvas

    @classmethod
    def loadCellFrames(cls, label, path):
        import imageio.v2 as imageio

        blank = cls.drawLabel(
            np.zeros((cls.cellHeight, cls.cellWidth, 3), dtype=np.uint8), label + " (no video)")
        if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
            return [blank], None
        reader = imageio.get_reader(path)
        try:
            streamFps = float(reader.get_meta_data().get("fps", 20.0))
            frames = [cls.drawLabel(cls.fitInto(frame, cls.cellWidth, cls.cellHeight), label)
                      for frame in reader]
        except Exception as exc:
            print("[warn] composite: cannot read {}: {}".format(path, exc))
            return [blank], None
        finally:
            reader.close()
        if not frames:
            return [blank], None
        return frames, streamFps

    @classmethod
    def compose(cls, streams, outPath, fps=None):
        # streams: ordered (label, path) pairs, row-major across the grid.
        import imageio.v2 as imageio

        loaded = []
        maxFps = 0.0
        for label, path in streams:
            frames, streamFps = cls.loadCellFrames(label, path)
            loaded.append((frames, streamFps))
            if streamFps:
                maxFps = max(maxFps, streamFps)
        outFps = float(fps) if fps else (maxFps if maxFps > 0 else 20.0)
        duration = 0.0
        for frames, streamFps in loaded:
            if streamFps:
                duration = max(duration, len(frames) / streamFps)
        total = max(1, int(round(duration * outFps)))

        rows = max(1, (len(loaded) + cls.cols - 1) // cls.cols)
        height = rows * cls.cellHeight + (rows - 1) * cls.separatorPx
        width = cls.cols * cls.cellWidth + (cls.cols - 1) * cls.separatorPx

        writer = imageio.get_writer(outPath, fps=outFps, macro_block_size=1)
        try:
            for index in range(total):
                canvas = np.zeros((height, width, 3), dtype=np.uint8)
                for slot, (frames, streamFps) in enumerate(loaded):
                    row, col = divmod(slot, cls.cols)
                    if streamFps:
                        source = min(int(round(index / outFps * streamFps)), len(frames) - 1)
                        cell = frames[source]
                    else:
                        cell = frames[0]
                    y = row * (cls.cellHeight + cls.separatorPx)
                    x = col * (cls.cellWidth + cls.separatorPx)
                    canvas[y:y + cls.cellHeight, x:x + cls.cellWidth] = cell
                writer.append_data(canvas)
        finally:
            writer.close()
        print("[video] composite saved {} ({} frames, {}x{})".format(outPath, total, width, height))
        return outPath