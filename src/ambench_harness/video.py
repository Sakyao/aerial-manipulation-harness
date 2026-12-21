"""Write one RGB MP4 per selected AM-Bench camera."""

from contextlib import ExitStack
from pathlib import Path

from imageio_ffmpeg import write_frames
import numpy as np
from ambench.lab3_io import as_tensor

from .async_video import AsyncVideoWriter


class EpisodeVideo:
    """Sample native camera frames without wrapping or advancing the environment."""

    def __init__(self, directory: Path, cameras: dict, step_hz: int, *, async_encode=False):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cameras = cameras
        self.stride = max(1, round(step_hz / 30))
        self.fps = step_hz / self.stride
        self._streams = ExitStack()
        self._writers = {}
        self.async_encode = async_encode

    def capture(self, step: int):
        if step % self.stride:
            return
        for name, camera in self.cameras.items():
            # Accessing data updates lazy sensors, including the recording-only camera.
            rgb = camera.data.output.get("rgb")
            if rgb is None or int(as_tensor(camera.frame)[0]) == 0:
                continue
            image = as_tensor(rgb)[0, ..., :3].detach().cpu().numpy()
            if image.dtype != np.uint8:
                image = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
            if name not in self._writers:
                writer = write_frames(
                    str(self._temporary(name)),
                    size=(image.shape[1], image.shape[0]),
                    fps=self.fps, codec="libx264", macro_block_size=2,
                    ffmpeg_log_level="error", ffmpeg_timeout=20,
                    output_params=["-threads", "1"],
                )
                if self.async_encode:
                    writer = AsyncVideoWriter(writer)
                else:
                    writer.send(None)
                self._streams.callback(writer.close)
                self._writers[name] = writer
            self._writers[name].send(image if self.async_encode else np.ascontiguousarray(image))

    def metrics(self):
        return {name: stream.metrics() for name, stream in self._writers.items()} if self.async_encode else {}

    def finish(self) -> dict[str, str]:
        self.close()
        paths = {}
        for name in self.cameras:
            temporary = self._temporary(name)
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise RuntimeError(f"No MP4 was written for camera {name}")
            final = self.directory / f"harness-{name}-env0-eps0.mp4"
            temporary.replace(final)
            paths[name] = str(final)
        return paths

    def close(self):
        self._streams.close()

    def _temporary(self, name: str) -> Path:
        return self.directory / f".harness-{name}-env0-eps0.partial.mp4"
