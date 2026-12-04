"""Stream AM-Bench camera frames to an MP4 at simulation-time cadence."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from shutil import which
from subprocess import PIPE, Popen
from tempfile import TemporaryDirectory

import numpy as np


def ffmpeg_executable() -> str:
    executable = which("ffmpeg")
    if executable:
        return executable
    if find_spec("imageio_ffmpeg") is not None:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    raise RuntimeError("MP4 recording requires FFmpeg or the imageio-ffmpeg Python package.")


@contextmanager
def video_writer(
    path: Path, shape: tuple[int, int], fps: float
) -> Iterator[Callable[[np.ndarray], None]]:
    """Encode RGB frames as they arrive and publish the MP4 after finalizing it."""
    height, width = shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".ambench-video-") as directory:
        temporary = Path(directory) / "recording.mp4"
        command = [
            ffmpeg_executable(), "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", f"{fps:.9g}", "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(temporary),
        ]
        with Popen(command, stdin=PIPE) as encoder:
            def append(frame: np.ndarray) -> None:
                if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                    raise ValueError(f"Expected {(height, width, 3)} RGB uint8 pixels, got {frame.shape} {frame.dtype}.")
                encoder.stdin.write(frame.tobytes())

            yield append
        if encoder.returncode:
            raise RuntimeError(f"FFmpeg exited with status {encoder.returncode} while writing {path}.")
        temporary.replace(path)
