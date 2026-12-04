"""Save detector proposals and the exact masks used by the localization tool."""

from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw

_COLORS = ((66, 150, 249), (230, 176, 63), (221, 100, 131), (164, 117, 235))


class PerceptionTrace:
    def __init__(self, directory: Path):
        self.directory = directory
        self.index = 0

    def __call__(self, view, camera, target, proposal, masks, selected=None):
        self.index += 1
        directory = self.directory / f"{self.index:04d}"
        directory.mkdir(parents=True)
        Image.fromarray(view.rgb).save(directory / "rgb.png")
        mask_files = {}
        pixels = view.rgb.copy()
        for index, mask in masks:
            color = _COLORS[index % len(_COLORS)]
            pixels[mask] = (0.55 * pixels[mask] + 0.45 * np.asarray(color)).astype(np.uint8)
            path = directory / f"mask-{index + 1}.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(path)
            mask_files[str(index + 1)] = path.name
        if selected is not None and selected.mask is not None:
            mask = selected.mask
            pixels[mask] = (0.55 * pixels[mask] + 0.45 * np.array([65, 240, 120])).astype(np.uint8)
            Image.fromarray(mask.astype(np.uint8) * 255).save(directory / "selected-mask.png")
        overlay = Image.fromarray(pixels)
        draw = ImageDraw.Draw(overlay)
        for index, (box, score) in enumerate(zip(proposal.get("boxes", []), proposal.get("scores", [])), 1):
            if len(box) != 4 or not all(np.isfinite(box)) or box[0] >= box[2] or box[1] >= box[3]:
                continue
            color = _COLORS[(index - 1) % len(_COLORS)]
            draw.rectangle(box, outline=color, width=2)
            label = str(index) if score is None else f"{index}  {score:.2f}"
            draw.text((max(0, box[0]), max(0, box[1] - 13)), label, fill=color, stroke_width=1, stroke_fill="black")
        if selected is not None:
            box = selected.landmark.box
            draw.rectangle(box, outline=(64, 255, 110), width=2)
        if annotation := proposal.get("annotation_xyxy"):
            draw.rectangle(annotation, outline="white", width=1)
        title = f"{camera} | {proposal.get('backend')} | {target}"
        draw.text((4, 3), title, fill="white", stroke_width=2, stroke_fill="black")
        overlay.save(directory / "overlay.png")
        (directory / "frame.json").write_text(json.dumps({
            **proposal, "camera": camera, "target": target, "rgb": "rgb.png",
            "overlay": "overlay.png", "masks": mask_files,
            "selected_box": list(selected.landmark.box) if selected is not None else None,
            "selected_mask": "selected-mask.png" if selected is not None and selected.mask is not None else None,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return directory.relative_to(self.directory.parent) / "overlay.png"
