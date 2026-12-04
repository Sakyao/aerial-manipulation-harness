"""Tracking error metrics for end-effector trajectory tracking.

Collects per-sample errors and reports RMSE, maximum, and final (steady-state) errors,
plus optional plots saved to disk. Quaternions are (w, x, y, z).
"""

import numpy as np
from scipy.spatial.transform import Rotation


class TrackingMetrics:
    def __init__(self, name="tracking"):
        self.name = name
        self.times = []
        self.posError = []
        self.angError = []
        self.refPositions = []
        self.actPositions = []
        self.baseEuler = []

    @staticmethod
    def quatToMatrix(quat):
        w, x, y, z = quat
        return Rotation.from_quat([x, y, z, w]).as_matrix()

    @classmethod
    def orientationError(cls, refQuat, actQuat):
        rotRef = cls.quatToMatrix(refQuat)
        rotAct = cls.quatToMatrix(actQuat)
        return float(np.linalg.norm(Rotation.from_matrix(rotRef.T @ rotAct).as_rotvec()))

    def addSample(self, t, refPos, refQuat, actPos, actQuat, baseEuler=None):
        self.times.append(float(t))
        self.posError.append(float(np.linalg.norm(np.asarray(refPos) - np.asarray(actPos))))
        self.angError.append(self.orientationError(refQuat, actQuat))
        self.refPositions.append(np.asarray(refPos, dtype=np.float64))
        self.actPositions.append(np.asarray(actPos, dtype=np.float64))
        if baseEuler is not None:
            self.baseEuler.append(np.asarray(baseEuler, dtype=np.float64))

    def baseTiltSummary(self):
        if not self.baseEuler:
            return {}
        arr = np.array(self.baseEuler)
        roll, pitch = arr[:, 0], arr[:, 1]
        return {
            "meanRoll": float(np.mean(roll)),
            "meanPitch": float(np.mean(pitch)),
            "rmsRoll": float(np.sqrt(np.mean(roll ** 2))),
            "rmsPitch": float(np.sqrt(np.mean(pitch ** 2))),
            "maxAbsRoll": float(np.max(np.abs(roll))),
            "maxAbsPitch": float(np.max(np.abs(pitch))),
        }

    def positionRmse(self):
        return float(np.sqrt(np.mean(np.square(self.posError)))) if self.posError else 0.0

    def orientationRmse(self):
        return float(np.sqrt(np.mean(np.square(self.angError)))) if self.angError else 0.0

    def maxPositionError(self):
        return float(np.max(self.posError)) if self.posError else 0.0

    def maxOrientationError(self):
        return float(np.max(self.angError)) if self.angError else 0.0

    def steadyStatePositionError(self, tail=0.1):
        if not self.posError:
            return 0.0
        count = max(1, int(len(self.posError) * tail))
        return float(np.mean(self.posError[-count:]))

    def summary(self):
        return {
            "name": self.name,
            "samples": len(self.times),
            "positionRmse": self.positionRmse(),
            "orientationRmse": self.orientationRmse(),
            "maxPositionError": self.maxPositionError(),
            "maxOrientationError": self.maxOrientationError(),
            "steadyStatePositionError": self.steadyStatePositionError(),
            **self.baseTiltSummary(),
        }

    def printSummary(self):
        s = self.summary()
        print("-" * 60)
        print(f"tracking '{s['name']}' over {s['samples']} samples")
        print(f"  position RMSE      = {s['positionRmse']:.6f} m")
        print(f"  orientation RMSE   = {s['orientationRmse']:.6f} rad")
        print(f"  max position error = {s['maxPositionError']:.6f} m")
        print(f"  max orientation    = {s['maxOrientationError']:.6f} rad")
        print(f"  steady-state error = {s['steadyStatePositionError']:.6f} m")
        if "meanPitch" in s:
            print(f"  base tilt mean roll= {s['meanRoll']:.4f} rad pitch= {s['meanPitch']:.4f} rad")
            print(f"  base tilt max  roll= {s['maxAbsRoll']:.4f} rad pitch= {s['maxAbsPitch']:.4f} rad")
        print("-" * 60)

    def save(self, path):
        np.savez(
            path,
            times=np.array(self.times),
            positionError=np.array(self.posError),
            orientationError=np.array(self.angError),
            refPositions=np.array(self.refPositions),
            actPositions=np.array(self.actPositions),
        )
        return path

    def plot(self, path):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        times = np.array(self.times)
        ref = np.array(self.refPositions)
        act = np.array(self.actPositions)
        fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
        labels = ["x", "y", "z"]
        for i in range(3):
            axes[i].plot(times, ref[:, i], label=f"ref {labels[i]}")
            axes[i].plot(times, act[:, i], "--", label=f"act {labels[i]}")
            axes[i].set_ylabel(f"{labels[i]} [m]")
            axes[i].legend(loc="upper right")
        axes[3].plot(times, self.posError, label="position error")
        axes[3].plot(times, self.angError, label="orientation error")
        axes[3].set_ylabel("error")
        axes[3].set_xlabel("time [s]")
        axes[3].legend(loc="upper right")
        fig.suptitle(f"EE tracking: {self.name}")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path