"""Well-defined, bounded RGB grounding protocol shared by the client and model."""

import base64
import io
import json
import urllib.request
from urllib.error import URLError

import numpy as np
from PIL import Image


class LocatorTimeout(TimeoutError):
    pass


def parse_response(answer):
    answer = answer.strip()
    if answer.startswith("```") and answer.endswith("```"):
        _, _, answer = answer[:-3].partition("\n")
    try:
        return json.loads(answer)
    except json.JSONDecodeError:
        return None


def pixel_boxes(answer, original, processed):
    result = parse_response(answer)
    if isinstance(result, dict):
        result = result.get("boxes", [result])
    if not isinstance(result, list):
        return []
    scale = np.array(original, dtype=float) / np.asarray(processed, dtype=float)
    boxes = []
    for row in result[:8]:
        try:
            raw = row.get("bbox_2d", row.get("box")) if isinstance(row, dict) else row
            box = np.asarray(raw, dtype=float)
            if box.shape != (4,) or not np.isfinite(box).all():
                continue
            if not (0 <= box[0] < box[2] <= processed[0] and 0 <= box[1] < box[3] <= processed[1]):
                continue
            box *= np.tile(scale, 2)
            # The model may give the outer image boundary, which is a valid exclusive edge.
            box[[2, 3]] = np.minimum(box[[2, 3]], np.asarray(original) - 1)
            if min(box[2:] - box[:2]) >= 5:
                boxes.append(box.tolist())
        except (ValueError, TypeError):
            continue
    return boxes


class HttpLocator:
    def __init__(self, url, timeout=25.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.last_response = None

    def _request(self, operation, image, **fields):
        with io.BytesIO() as buffer:
            Image.fromarray(image).save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        payload = json.dumps({"image": encoded, **fields}, allow_nan=False).encode()
        request = urllib.request.Request(self.url + "/" + operation, data=payload,
                                         headers={"Content-Type": "application/json"})
        self.last_response = None
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                self.last_response = json.load(response)
                return self.last_response
        except TimeoutError as exc:
            raise LocatorTimeout(f"VLM {operation} timed out") from exc
        except URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise LocatorTimeout(f"VLM {operation} timed out") from exc
            raise RuntimeError(f"VLM {operation} failed: {exc}") from exc
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"VLM {operation} failed: {exc}") from exc

    def detect(self, image, target):
        boxes = self._request("detect", image, target=target)["boxes"]
        if not isinstance(boxes, list):
            raise ValueError("VLM detect response requires a list of boxes")
        return boxes

    def verify(self, image, target):
        return self._request("verify", image, target=target)["decision"] == "match"

    def decide(self, image, context):
        return self._request("decide", image, context=context)["tool"]
