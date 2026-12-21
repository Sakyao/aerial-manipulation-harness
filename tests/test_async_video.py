"""A reused camera buffer must not corrupt queued frames or hide encoding failures."""

from threading import Event
import unittest

import numpy as np

from ambench_harness.async_video import AsyncVideoWriter


class AsyncVideoTest(unittest.TestCase):
    def test_preserves_order_and_owns_frames(self):
        received = []
        release = Event()

        def encode():
            while True:
                image = yield
                self.assertTrue(release.wait(5))
                self.assertTrue(image.flags.c_contiguous)
                received.append(image[0, 0, 0].item())

        writer = AsyncVideoWriter(encode(), capacity=3)
        image = np.zeros((2, 2, 4), dtype=np.uint8)
        try:
            for n in range(3):
                image.fill(n)
                writer.send(image[:, :, :3])
            image.fill(99)
        finally:
            release.set()
            writer.close()
        self.assertEqual(received, [0, 1, 2])
        self.assertEqual(writer.metrics()["frames"], 3)
        writer.close()
        with self.assertRaises(RuntimeError):
            writer.send(image)

    def test_failed_encoder_unblocks_producer_and_raises(self):
        def encode():
            yield
            raise OSError("broken pipe")

        writer = AsyncVideoWriter(encode(), capacity=1)
        with self.assertRaises(RuntimeError) as raised:
            try:
                for _ in range(4):
                    writer.send(np.zeros((2, 2, 3), dtype=np.uint8))
            finally:
                writer.close()
        self.assertIsInstance(raised.exception.__cause__, OSError)

    def test_propagates_finalization_failure(self):
        def encode():
            try:
                yield
            finally:
                raise OSError("flush failed")

        writer = AsyncVideoWriter(encode())
        with self.assertRaises(RuntimeError):
            writer.close()
