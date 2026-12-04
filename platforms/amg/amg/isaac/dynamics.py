"""Inertial properties and gravity for the UAM model.

The multirotor base link carries most of the mass; the arm links are light. These values
are read at runtime from the IsaacLab articulation so they always match the loaded USD.
"""

import numpy as np


class UamDynamics:
    def __init__(self):
        self.totalMass = None
        self.baseInertia = None

    @classmethod
    def fromArticulation(cls, robot):
        obj = cls()
        masses = robot.data.default_mass[0].cpu().numpy()
        inertias = robot.data.default_inertia[0].cpu().numpy()
        obj.totalMass = float(np.sum(masses))
        baseIdx = robot.body_names.index("base_link")
        inertia = inertias[baseIdx]
        obj.baseInertia = inertia.reshape(3, 3) if inertia.size == 9 else np.diag(inertia)
        return obj