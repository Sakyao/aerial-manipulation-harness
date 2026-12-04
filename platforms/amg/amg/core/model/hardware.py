"""Hardware parameter container for real-vehicle deployment.

Loads mass/inertia and rotor geometry from a YAML file and builds the matching PX4
allocation model. In simulation these values come from the USD; on hardware they come from
identification (see plan2.md R3). Keeping them in one place lets the same controller run on
both.
"""

import numpy as np

from amg.platform import Px4Allocation


class HardwareConfig:
    def __init__(self, mass, inertia, thrustMax, rotorPositions, rotorAxes, rotorCt, rotorKm):
        self.mass = float(mass)
        inertia = np.asarray(inertia, dtype=np.float64)
        self.inertia = np.diag(inertia) if inertia.ndim == 2 else inertia
        self.thrustMax = float(thrustMax)
        self.rotorPositions = np.asarray(rotorPositions, dtype=np.float64)
        self.rotorAxes = np.asarray(rotorAxes, dtype=np.float64)
        self.rotorCt = np.asarray(rotorCt, dtype=np.float64)
        self.rotorKm = np.asarray(rotorKm, dtype=np.float64)

    def buildAllocation(self, reversible=False):
        return Px4Allocation(
            self.rotorPositions,
            self.rotorAxes,
            self.rotorCt,
            self.rotorKm,
            self.thrustMax,
            reversible=reversible,
        )