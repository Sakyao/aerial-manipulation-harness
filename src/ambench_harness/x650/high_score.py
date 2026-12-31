"""Passive measurements of plug, carrier and tray. No command or segment inputs."""
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from . import lamp_score, high_lamp
from .high_layout import WALL

tool_rotation = Rotation.from_euler("y", np.pi/2)


def geometry(p, r):
    # Outer envelope of the three pins. The plastic plug stops at x = 32 mm.
    mat = r.as_matrix()
    axis = mat[:, :, 0]
    center = p-WALL+.0395*axis
    half = np.abs(mat) @ [.0075, .008, .0025]
    gap = np.min([.014, .0075]-np.abs(center[:, 1:])-half[:, 1:], axis=1)
    depth = p[:, 0]-WALL[0]+.047*axis[:, 0]-.0322
    angle = np.arccos(np.clip(axis[:, 0], -1., 1.))
    channel = ((gap >= -lamp_score.FIT_ALLOWANCE) & (angle <= np.deg2rad(6))
               & (mat[:, 1, 1] >= np.cos(np.deg2rad(8)))
               & (center[:, 0]+half[:, 0] <= .048+lamp_score.FIT_ALLOWANCE))
    inserted = channel & (depth >= .012) & (depth <= .0158+lamp_score.FIT_ALLOWANCE)
    return depth, gap, angle, channel, inserted, np.abs(mat) @ [.022, .020, .020]


def in_tray(p, r, target):
    d = p-target
    # Require the holder in the nest and the whole assembly inside the rails.
    axis = r.as_matrix()[:, :, 0]
    globe, tip = d-.059*axis, d+.047*axis
    return ((abs(d[:, 0]) <= .014) & (abs(d[:, 1]) <= .006)
            & (globe[:, 0]-.0225 >= -.130) & (tip[:, 0]+.008 <= .088)
            & (abs(globe[:, 1])+.0225 <= .086) & (abs(tip[:, 1])+.008 <= .086)
            & (r.magnitude() <= .14))


def evaluate(case, t, tcp, fingers, new_lamp, old_lamp=None):
    high_lamp.lamp_v3._validate(case, high_lamp.make_case(case["job"], case["seed"]))
    steps = []
    for key, trace, action in (("old", old_lamp, "recycle"), ("new", new_lamp, "insert")):
        if (key+"_lamp" in case["objects"]) != (trace is not None):
            raise ValueError("Unexpected or missing high lamp trace")
        if trace is not None:
            steps.append((key, action))
    return lamp_score.judge(case, t, tcp, fingers, new_lamp, old_lamp, steps, fixture=sys.modules[__name__])
