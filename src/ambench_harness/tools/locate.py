"""Fit targets from detector boxes, masks, and aligned depth."""
from dataclasses import dataclass, replace
from time import monotonic

import numpy as np
from ambench_learn.policies.vlm_tools.vision import measure

from .contracts import Detection, Landmark, TargetObservation, ToolUnavailable


@dataclass(frozen=True)
class Located:
    landmark: Landmark
    observation: TargetObservation

    @property
    def mask(self):
        return self.observation.mask


def locate(registry, args, views, detector, segmenter, trace=None):
    target = args["target"]
    preferred = ("front", "wrist") if args["name"] == "destination" else ("wrist", "front")
    proposals = {}
    for camera in dict.fromkeys((*preferred, *views)):
        if camera not in views:
            continue
        view = views[camera]
        proposal = {"backend": detector, "boxes": [], "scores": []}
        masks = []
        started = monotonic()
        try:
            raw = registry.detect(detector, view, camera, target)
        except ToolUnavailable as error:
            raw = []
            proposal["error"] = str(error)
        proposal["detection_seconds"] = monotonic() - started
        detections = [item if isinstance(item, Detection) else Detection(item) for item in raw]
        proposal.update(boxes=[item.box for item in detections], scores=[item.score for item in detections])
        selected = None
        for index, item in enumerate(detections):
            try:
                mask = registry.segment(segmenter, view, item.box) if segmenter != "none" else item.mask
            except ToolUnavailable as error:
                proposal["segmentation_error"] = str(error)
                continue
            if mask is not None and mask.shape != view.depth.shape:
                continue
            if mask is not None:
                masks.append((index, mask))
            masked = replace(view, depth=np.where(mask, view.depth, 0)) if mask is not None else view
            landmark = measure(masked, item.box, camera)
            if landmark is not None:
                selected = Located(landmark, TargetObservation(view, mask, target))
                break
        if trace is not None:
            proposal["visualization"] = trace(view, camera, target, proposal, masks, selected).as_posix()
        proposals[camera] = proposal
        if selected is not None:
            return selected, proposals
    return None, proposals
