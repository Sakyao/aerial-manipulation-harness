"""Bounded, ordered handoff of owned CPU frames to one FFmpeg stream."""
from queue import Full, Queue
from threading import Thread
from time import perf_counter


class AsyncVideoWriter:
    """Keep all FFmpeg calls on one thread. Never pass simulator buffers to it."""

    def __init__(self, stream, *, capacity=128):
        if capacity < 1:
            raise ValueError("Video queue capacity must be positive")
        self._queue = Queue(maxsize=capacity)
        self._error = None
        self._closed = False
        self.frames = 0
        self.queue_wait_s = 0.
        self.drain_s = 0.
        self._thread = Thread(target=self._encode, args=(stream,), name="grasp-video", daemon=True)
        self._thread.start()

    def _encode(self, stream):
        try:
            try:
                stream.send(None)
                while True:
                    frame = self._queue.get()
                    if frame is None:
                        break
                    stream.send(frame)
                    self.frames += 1
            finally:
                stream.close()
        except BaseException as error:
            self._error = error

    def _check(self):
        if self._error is not None:
            raise RuntimeError("Background video encoding failed") from self._error

    def _enqueue(self, frame):
        # A failed encoder cannot drain a full queue. Check it while waiting.
        while True:
            self._check()
            try:
                self._queue.put(frame, timeout=.1)
                return
            except Full:
                continue

    def send(self, frame):
        if self._closed:
            raise RuntimeError("Video stream already closed")
        owned = frame.copy(order="C")
        start = perf_counter()
        self._enqueue(owned)
        self.queue_wait_s += perf_counter() - start

    def close(self):
        if self._closed:
            return
        self._closed = True
        start = perf_counter()
        self._enqueue(None)
        self._thread.join()
        self.drain_s = perf_counter() - start
        self._check()

    def metrics(self):
        return dict(frames=self.frames, queue_wait_s=self.queue_wait_s, drain_s=self.drain_s)
