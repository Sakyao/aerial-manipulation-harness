"""Target candidate management: spatial association, EMA smoothing and confirmation.

A single detection is never enough to interrupt exploration. Observations within
``dedupRadius`` are associated with one candidate; a candidate is confirmed once its
confidence reaches ``confThreshold`` and ``confirmHits`` observations arrive inside
``confirmWindow`` seconds.
"""

import numpy as np


class TargetConfig:
    dedupRadius = 0.3
    confThreshold = 0.7
    confirmHits = 3
    confirmWindow = 1.5
    confirmRange = 1e9
    confirmSpread = 1e9
    positionAlpha = 0.4
    candidateTimeout = 10.0


class TargetObservation:
    def __init__(self, position, confidence, bbox=None, label="", frameId=0, snapshot=None,
                 distance=None):
        self.position = np.asarray(position, dtype=np.float64).reshape(3)
        self.confidence = float(confidence)
        self.bbox = list(bbox) if bbox is not None else None
        self.label = str(label)
        self.frameId = int(frameId)
        self.snapshot = snapshot
        self.distance = None if distance is None else float(distance)


class TargetCandidate:
    def __init__(self, index, observation, time):
        self.id = int(index)
        self.position = observation.position.copy()
        self.confidence = float(observation.confidence)
        self.bbox = list(observation.bbox) if observation.bbox is not None else None
        self.label = observation.label
        self.hitTimes = [float(time)]
        self.lastSeen = float(time)
        self.firstSeen = float(time)
        self.observations = 1
        self.confirmed = False
        self.confirmedTime = None
        self.snapshot = observation.snapshot
        self.history = [observation.position.copy()]
        self.distances = [observation.distance]

    def update(self, observation, time, alpha):
        self.position = (1.0 - alpha) * self.position + alpha * observation.position
        self.confidence = max(self.confidence, float(observation.confidence))
        self.bbox = list(observation.bbox) if observation.bbox is not None else self.bbox
        self.label = observation.label or self.label
        self.hitTimes.append(float(time))
        self.lastSeen = float(time)
        self.observations += 1
        if observation.snapshot is not None:
            self.snapshot = observation.snapshot
        self.history.append(observation.position.copy())
        self.distances.append(observation.distance)
        if len(self.history) > 64:
            self.history = self.history[-64:]
            self.hitTimes = self.hitTimes[-64:]
            self.distances = self.distances[-64:]


class TargetCandidateManager:
    def __init__(self, cfg):
        self.cfg = cfg
        self.candidates = []
        self.nextId = 1
        self.lastFrameId = -1
        self.newlyConfirmed = []

    def reset(self):
        self.candidates = []
        self.nextId = 1
        self.lastFrameId = -1
        self.newlyConfirmed = []

    def associate(self, position):
        best = None
        bestDistance = None
        for candidate in self.candidates:
            distance = float(np.linalg.norm(candidate.position - position))
            if distance <= float(self.cfg.dedupRadius):
                if bestDistance is None or distance < bestDistance:
                    best = candidate
                    bestDistance = distance
        return best

    def addObservations(self, observations, time, frameId=0):
        self.newlyConfirmed = []
        if not observations:
            return self.newlyConfirmed
        if frameId == self.lastFrameId:
            return self.newlyConfirmed
        self.lastFrameId = int(frameId)

        seen = set()
        for observation in observations:
            candidate = self.associate(observation.position)
            if candidate is None:
                candidate = TargetCandidate(self.nextId, observation, time)
                self.nextId += 1
                self.candidates.append(candidate)
                seen.add(candidate.id)
            else:
                if candidate.id in seen:
                    continue
                if not candidate.confirmed:
                    # Confirmation freezes the reported position. Later partial views can
                    # see the same object through a different depth median; letting them
                    # move a confirmed candidate invalidates the target error metric.
                    candidate.update(observation, time, float(self.cfg.positionAlpha))
                seen.add(candidate.id)
            if not candidate.confirmed:
                self.checkConfirm(candidate, time)

        self.expire(time)
        return self.newlyConfirmed

    def checkConfirm(self, candidate, time):
        window = float(self.cfg.confirmWindow)
        recent = [hit for hit in candidate.hitTimes if time - hit <= window]
        if candidate.confidence < float(self.cfg.confThreshold):
            return
        if len(recent) < int(self.cfg.confirmHits):
            return
        recentIndex = [index for index, hit in enumerate(candidate.hitTimes)
                       if time - hit <= window]
        recentDistances = [candidate.distances[index] for index in recentIndex
                           if candidate.distances[index] is not None]
        if recentDistances and float(self.cfg.confirmRange) < 1e8 \
                and min(recentDistances) > float(self.cfg.confirmRange):
            return
        recentPositions = [candidate.history[index] for index in recentIndex
                           if index < len(candidate.history)]
        if len(recentPositions) >= 2:
            center = np.median(np.asarray(recentPositions), axis=0)
            spread = max(float(np.linalg.norm(point - center)) for point in recentPositions)
            if spread > float(self.cfg.confirmSpread):
                return
        candidate.confirmed = True
        candidate.confirmedTime = float(time)
        self.newlyConfirmed.append(candidate)
        print("[target] confirmed id={} pos={} conf={:.2f} hits={}".format(
            candidate.id, np.round(candidate.position, 2), candidate.confidence, len(recent)),
            flush=True)

    def expire(self, time):
        keep = []
        for candidate in self.candidates:
            if candidate.confirmed:
                keep.append(candidate)
            elif time - candidate.lastSeen <= float(self.cfg.candidateTimeout):
                keep.append(candidate)
        self.candidates = keep

    def confirmed(self):
        return [candidate for candidate in self.candidates if candidate.confirmed]

    def summary(self):
        return {
            "candidates": len(self.candidates),
            "confirmed": len(self.confirmed()),
            "positions": [candidate.position.tolist() for candidate in self.confirmed()],
        }