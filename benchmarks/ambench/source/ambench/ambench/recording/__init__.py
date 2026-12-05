# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Recording utilities for dataset and video capture."""

from .video import RecordVideo

__all__ = ["DatasetRecorder", "RecordVideo"]


def __getattr__(name):
    # The dataset writer needs LeRobot. Video evaluation does not.
    if name == "DatasetRecorder":
        from .dataset import DatasetRecorder

        return DatasetRecorder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
