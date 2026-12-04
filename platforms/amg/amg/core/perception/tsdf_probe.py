"""Offline fusion forensics: TSDF statistics of a world-space region over time.

The erosion of thin structures happens inside the nvblox fusion backend (free-space
carving votes flipping voxels whose weight is small or contested), so the diagnostic of
record is the raw TSDF state: distance and weight per voxel. This probe samples a fixed
lattice each few perception ticks and appends one JSON line per sample:

  t          simulation time (s)
  n          number of lattice points
  known      points inside allocated blocks with weight > 0
  surface    known points with distance < 0 (inside-truncation of a surface)
  wSum       total weight over known points
  flipFree   known points that crossed negative -> non-negative since the last sample
             (the voxel was "seen through" and its surface reading vanished)
  flipSolid  known points that crossed non-negative -> negative (rebuilt)
  surfBins   surface counts per 1 m z-bin over the lattice (bottom-up): the per-height
             development of the mapped structure -- the column top is the highest
             non-empty bin
  zTop       highest z among surface points, i.e. the mapped top of the structure
             (clipped by the lattice z-range)

A column being eaten shows up as sustained flipFree bursts that are not repaired; a
healthy pass keeps surface counts flat with flipSolid ~ flipFree churn.
"""

import json

import numpy as np


class TsdfProbe:
    def __init__(self, center, half, step=0.1, every=5, path="tsdf_probe.jsonl"):
        self.center = np.asarray(center, dtype=np.float64).reshape(3)
        self.half = np.asarray(half, dtype=np.float64).reshape(3)
        self.step = float(step)
        self.every = max(1, int(every))
        self.path = path
        self.points = self.buildLattice()
        self.zBins = max(1, int(round(float(self.half[2]) * 2.0)))
        self.prevDist = None
        self.prevKnown = None
        self.count = 0

    def buildLattice(self):
        axes = []
        for center, half in zip(self.center, self.half):
            count = int(round(2.0 * half / self.step)) + 1
            axes.append(np.linspace(center - half, center + half, count))
        gx, gy, gz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        return np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    def sample(self, esdf, simTime):
        self.count += 1
        if self.count % self.every != 0:
            return
        dist, weight = esdf.probeTsdf(self.points)
        known = weight > 0.0
        surface = known & (dist < 0.0)
        z = self.points[:, 2]
        zmin = float(z.min())
        bins = np.clip(((z - zmin) / 1.0).astype(np.int64), 0, self.zBins - 1)
        surfBins = [0] * self.zBins
        for b in bins[surface]:
            surfBins[int(b)] += 1
        record = {
            "t": round(float(simTime), 3),
            "n": int(self.points.shape[0]),
            "known": int(known.sum()),
            "surface": int(surface.sum()),
            "wSum": round(float(weight.sum()), 3),
            "surfBins": surfBins,
            "zTop": round(float(z[surface].max()), 3) if surface.any() else None,
        }
        if self.prevDist is not None:
            both = known & self.prevKnown
            record["flipFree"] = int((both & (self.prevDist < 0.0) & (dist >= 0.0)).sum())
            record["flipSolid"] = int((both & (self.prevDist >= 0.0) & (dist < 0.0)).sum())
        self.prevDist = dist
        self.prevKnown = known
        with open(self.path, "a") as stream:
            stream.write(json.dumps(record) + "\n")