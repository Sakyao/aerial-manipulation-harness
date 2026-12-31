"""Separate overhead station diagnostic for the single-exposure grasper.

The expert starts at a calibrated offset before the first physics tick. The
scene, randomized deviations, wrist camera, evaluator and grasper are fixed.
These entries cannot fill any cell in the primary nine-task matrix.
"""
from contextlib import contextmanager
import sys
from unittest.mock import patch

import numpy as np

from . import benchmark_robust as robust, l1

MODULE = "ambench_harness.x650.benchmark_framing"
VERSIONS = {"geometry": "x650-overhead-framing-diagnostic"}
JOBS = tuple(job for job in l1.workcell.JOBS if job not in robust.LAMPS)
SEEDS = robust.SEEDS


def camera_shift(model):
    """Move opposite the camera's horizontal look direction by half a jaw span.

    The inclined lens looks away from the vertical tool axis. A bounded
    translation moves the projected workspace inward without changing tilt
    or using the target position, dimensions, an image, or a random draw.
    """
    optical = model.fk(arm=l1.ARM)["wrist_camera_optical_link"][:3, 2]
    direction = np.array([optical[0], optical[1], 0.])
    norm = np.linalg.norm(direction)
    if norm < 1.e-8:
        return np.zeros(3)
    return -direction * (model.opening(l1.OPEN) / (2*norm))


@contextmanager
def installed():
    start = l1.start_position

    def initial(model, case, report):
        return start(model, case, report) + camera_shift(model)

    with (robust.installed(module=MODULE, versions=VERSIONS),
          patch.object(l1, "start_position", initial)):
        yield


@contextmanager
def audit_context(method):
    if method not in VERSIONS:
        raise ValueError("Expected measured geometry")
    with installed(), robust.high.audit_context(method) as batch:
        batch.PROTOCOL.update(initial_station="optical_half_aperture")
        with patch.object(batch, "JOBS", JOBS):
            yield batch


def main(argv):
    if argv[0] == "_worker":
        if argv[argv.index("--job")+1] not in JOBS:
            raise ValueError("Expected an overhead diagnostic")
        with installed():
            return robust.high.main(argv)
    with audit_context(argv[0]) as batch:
        return batch.main(argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
