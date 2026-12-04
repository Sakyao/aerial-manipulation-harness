"""Metrics for the pick-and-place task: EE tracking plus grasp/placement success."""

import numpy as np

from amg.core.metrics.tracking import TrackingMetrics


class GraspMetrics(TrackingMetrics):
    def __init__(self, name="pick_place", canHome=None, placeTolerance=0.07, liftThreshold=0.10,
                 graspOnly=False, holdDuration=0.5, saveSuccess=False):
        super().__init__(name)
        self.canHome = None if canHome is None else np.asarray(canHome, dtype=np.float64)
        self.placeTolerance = placeTolerance
        self.liftThreshold = liftThreshold
        self.canPositions = []
        self.bowlPositions = []
        self.phases = []
        self.graspOnly = graspOnly
        self.holdDuration = holdDuration
        self.saveSuccess = saveSuccess
        self.holdStart = None
        self.heldSeconds = 0.0
        self.mpcStatuses = []
        self.gripperClosed = []

    def addGraspSample(self, t, refPos, refQuat, actPos, actQuat, canPos, bowlPos, phase="", baseEuler=None,
                       gripperClosed=False, mpcStatus=None):
        self.addSample(t, refPos, refQuat, actPos, actQuat)
        self.canPositions.append(np.asarray(canPos, dtype=np.float64))
        self.bowlPositions.append(np.asarray(bowlPos, dtype=np.float64))
        self.phases.append(phase)
        if baseEuler is not None:
            self.baseEuler.append(np.asarray(baseEuler, dtype=np.float64))
        if mpcStatus is not None:
            self.mpcStatuses.append(int(mpcStatus))
        if self.graspOnly:
            self.gripperClosed.append(bool(gripperClosed))
            held = (gripperClosed and self.canHome is not None
                    and canPos[2] - self.canHome[2] > self.liftThreshold
                    and np.linalg.norm(np.asarray(canPos) - actPos) < 0.10)
            if held:
                if self.holdStart is None:
                    self.holdStart = float(t)
                self.heldSeconds = float(t) - self.holdStart
            else:
                self.holdStart = None
                self.heldSeconds = 0.0

    def loadedPositionRmse(self):
        loadedPhases = {"lift", "transfer", "place"}
        errors = [e for e, p in zip(self.posError, self.phases) if p in loadedPhases]
        return float(np.sqrt(np.mean(np.square(errors)))) if errors else 0.0

    def maxCanLift(self):
        if not self.canPositions or self.canHome is None:
            return 0.0
        zs = np.array([p[2] for p in self.canPositions])
        return float(np.max(zs) - self.canHome[2])

    def finalCanBowlDistance(self):
        if not self.canPositions:
            return float("inf")
        return float(np.linalg.norm(self.canPositions[-1] - self.bowlPositions[-1]))

    def finalCanBowlHorizontalDistance(self):
        if not self.canPositions:
            return float("inf")
        delta = self.canPositions[-1] - self.bowlPositions[-1]
        return float(np.linalg.norm(delta[:2]))

    def graspSucceeded(self):
        if self.graspOnly:
            return self.heldSeconds + 1e-8 >= self.holdDuration
        return self.maxCanLift() > self.liftThreshold

    def placementSucceeded(self):
        return self.finalCanBowlHorizontalDistance() < self.placeTolerance

    def taskSucceeded(self):
        if self.graspOnly:
            return self.graspSucceeded()
        return self.graspSucceeded() and self.placementSucceeded()

    def summary(self):
        base = super().summary()
        base.update(self.baseTiltSummary())
        if self.graspOnly:
            base.update(maxCanLift=self.maxCanLift(), heldSeconds=self.heldSeconds,
                        graspSucceeded=self.graspSucceeded(), taskSucceeded=self.taskSucceeded())
            return base
        base.update(
            {
                "maxCanLift": self.maxCanLift(),
                "finalCanBowlDistance": self.finalCanBowlDistance(),
                "finalCanBowlHorizontalDistance": self.finalCanBowlHorizontalDistance(),
                "loadedPositionRmse": self.loadedPositionRmse(),
                "graspSucceeded": self.graspSucceeded(),
                "placementSucceeded": self.placementSucceeded(),
                "taskSucceeded": self.taskSucceeded(),
            }
        )
        return base

    def printSummary(self):
        s = self.summary()
        if self.graspOnly:
            print(f"grasp '{s['name']}' over {s['samples']} samples: "
                  f"max lift={s['maxCanLift']:.3f} m, final hold={s['heldSeconds']:.2f} s, "
                  f"EE RMSE={s['positionRmse']:.4f} m, success={s['taskSucceeded']}")
            return
        print("-" * 60)
        print(f"pick-and-place '{s['name']}' over {s['samples']} samples")
        print(f"  position RMSE        = {s['positionRmse']:.6f} m")
        print(f"  orientation RMSE     = {s['orientationRmse']:.6f} rad")
        print(f"  max can lift         = {s['maxCanLift']:.4f} m")
        print(f"  loaded position RMSE = {s['loadedPositionRmse']:.6f} m")
        print(f"  final can-bowl dist  = {s['finalCanBowlDistance']:.4f} m (horiz {s['finalCanBowlHorizontalDistance']:.4f})")
        print(f"  base tilt mean roll  = {s.get('meanRoll', 0.0):.4f} rad, pitch = {s.get('meanPitch', 0.0):.4f} rad")
        print(f"  base tilt rms  roll  = {s.get('rmsRoll', 0.0):.4f} rad, pitch = {s.get('rmsPitch', 0.0):.4f} rad")
        print(f"  base tilt max  roll  = {s.get('maxAbsRoll', 0.0):.4f} rad, pitch = {s.get('maxAbsPitch', 0.0):.4f} rad")
        print(f"  grasp succeeded      = {s['graspSucceeded']}")
        print(f"  placement succeeded  = {s['placementSucceeded']}")
        print(f"  task succeeded       = {s['taskSucceeded']}")
        print("-" * 60)

    def save(self, path):
        extra = {"success": self.taskSucceeded()} if self.saveSuccess else {}
        if self.graspOnly:
            extra = dict(heldSeconds=self.heldSeconds, success=self.taskSucceeded(),
                         mpcStatus=np.asarray(self.mpcStatuses, dtype=int),
                         gripperClosed=np.asarray(self.gripperClosed, dtype=bool))
        np.savez(
            path,
            times=np.array(self.times),
            positionError=np.array(self.posError),
            orientationError=np.array(self.angError),
            refPositions=np.array(self.refPositions),
            actPositions=np.array(self.actPositions),
            canPositions=np.array(self.canPositions),
            bowlPositions=np.array(self.bowlPositions),
            baseEuler=np.array(self.baseEuler) if self.baseEuler else np.zeros((0, 3)),
            **extra,
        )
        return path

    def plot(self, path):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        times = np.array(self.times)
        ref = np.array(self.refPositions)
        act = np.array(self.actPositions)
        can = np.array(self.canPositions)
        bowl = np.array(self.bowlPositions)
        fig, axes = plt.subplots(5, 1, figsize=(9, 13), sharex=True)
        labels = ["x", "y", "z"]
        for i in range(3):
            axes[i].plot(times, ref[:, i], label=f"ee ref {labels[i]}")
            axes[i].plot(times, act[:, i], "--", label=f"ee act {labels[i]}")
            axes[i].set_ylabel(f"{labels[i]} [m]")
            axes[i].legend(loc="upper right")
        axes[3].plot(times, self.posError, label="ee position error")
        axes[3].set_ylabel("error [m]")
        axes[3].legend(loc="upper right")
        axes[4].plot(times, can[:, 2], label="can z")
        axes[4].plot(times, bowl[:, 2], label="bowl z")
        axes[4].set_ylabel("object z [m]")
        axes[4].set_xlabel("time [s]")
        axes[4].legend(loc="upper right")
        task = "Lift and hold" if self.graspOnly else "Pick-and-place"
        fig.suptitle(f"{task} ({self.name})")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
