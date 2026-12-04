# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Serve open-vocabulary grounding and structured tool calls from one Qwen VLM."""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
from PIL import Image

_PLAN_PROMPT = """You control an aerial gripper through the tools listed below.
Use the instruction, current camera image, measured landmarks and feedback.
Identify objects in the scene beyond the robot. Use look for changing the view.
Choose a single available tool and its arguments. For locate, describe one feature using
the object name and its visible appearance. Give it a short landmark name. Use a name
from landmarks when calling a motion tool. A grasp needs a visible object. A slide needs
a measured guide and a held object. If a feature is distant or clipped, change the view.
Use a motion tool when the required landmark has already been measured.
Finish when the instruction is visibly complete. Return only a JSON object in the form
{"tool":"name","args":{"argument":"value"}} without surrounding explanation.
"""


class QwenModel:
    """Use the same image model for semantic tool calls and pixel proposals."""

    def __init__(self, checkpoint: str, device: str) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.device = device
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(checkpoint, torch_dtype=dtype).to(device).eval()

    def plan(self, image: Image.Image, context: dict) -> dict:
        prompt = _PLAN_PROMPT + json.dumps(context, ensure_ascii=False, separators=(",", ":"))
        answer, _ = self._ask(image, prompt, tokens=120)
        parsed = _decode(answer)
        tool = parsed.get("tool") if isinstance(parsed, dict) else None
        if not isinstance(tool, str) or tool not in context["tools"]:
            logging.info("Invalid tool call %r", answer[:180])
            return {"call": None}
        if not isinstance(parsed.get("args", {}), dict):
            return {"call": None}
        return {"call": {"tool": parsed["tool"], "args": parsed.get("args", {})}}

    def detect(self, image: Image.Image, target: str) -> dict:
        prompt = (
            f"Find visible instances of {json.dumps(target)}. "
            "Exclude the gripper, unrelated objects and uncertain guesses. "
            'Return the exact pixel bounds as JSON {"boxes":[{"bbox_2d":[x0,y0,x1,y1]}]}. '
            'If it cannot be found return {"boxes":[]}.'
        )
        detection_image = image
        if max(image.size) < 672:
            scale = 672 / max(image.size)
            detection_image = image.resize(tuple(round(size * scale) for size in image.size), Image.Resampling.BICUBIC)
        answer, processed_size = self._ask(detection_image, prompt, tokens=160)
        parsed = _decode(answer)
        if isinstance(parsed, dict):
            parsed = parsed.get("boxes", [parsed])
        boxes = _pixel_boxes(parsed, image.size, processed_size)
        return {"boxes": boxes}

    def _ask(self, image: Image.Image, prompt: str, tokens: int) -> tuple[str, tuple[int, int]]:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        formatted = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[formatted], images=[image], return_tensors="pt")
        _, rows, cols = inputs["image_grid_thw"][0].tolist()
        patch = self.processor.image_processor.patch_size
        with self.torch.inference_mode():
            result = self.model.generate(**inputs.to(self.device), max_new_tokens=tokens, do_sample=False)
        text = self.processor.batch_decode(result[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]
        return text, (cols * patch, rows * patch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8013)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    model = QwenModel(args.model, args.device)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                self._respond(200, {"ready": True, "operations": ["plan", "detect"]})
            else:
                self._respond(404, {"error": "unknown endpoint"})

        def do_POST(self) -> None:
            if self.path not in ("/plan", "/detect"):
                self._respond(404, {"error": "unknown endpoint"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 12_000_000:
                    raise ValueError("Invalid payload length.")
                data = json.loads(self.rfile.read(length))
                with Image.open(io.BytesIO(base64.b64decode(data["image"], validate=True))) as image:
                    if max(image.size) > 1536:
                        raise ValueError("Image is too large.")
                    rgb = image.convert("RGB")
                if self.path == "/plan":
                    context = data["context"]
                    if not isinstance(context, dict) or not isinstance(context.get("tools"), dict):
                        raise ValueError("A tool menu is required.")
                    payload = model.plan(rgb, context)
                else:
                    target = data["target"]
                    if not isinstance(target, str) or not 1 <= len(target.strip()) <= 160:
                        raise ValueError("A short target description is required.")
                    payload = model.detect(rgb, target)
            except (TypeError, ValueError, KeyError, OSError) as error:
                self._respond(400, {"error": str(error)})
                return
            except RuntimeError:
                logging.exception("VLM inference failed")
                self._respond(500, {"error": "inference failed"})
                return
            self._respond(200, payload)

        def _respond(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                logging.info("VLM client disconnected")

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        logging.info("VLM ready on port %d (%s)", args.port, args.model)
        server.serve_forever()


def _decode(answer: str) -> object:
    answer = answer.strip()
    if answer.startswith("```") and answer.endswith("```"):
        answer = answer[3:-3].partition("\n")[2]
    try:
        return json.loads(answer)
    except json.JSONDecodeError:
        return None


def _pixel_boxes(parsed: object, original: tuple[int, int], processed: tuple[int, int]) -> list[list[float]]:
    if not isinstance(parsed, list):
        return []
    scale = np.tile(np.asarray(original) / np.asarray(processed), 2)
    boxes = []
    for entry in parsed[:8]:
        try:
            values = entry.get("bbox_2d", entry.get("box")) if isinstance(entry, dict) else entry
            box = np.asarray(values, dtype=float)
        except (TypeError, ValueError):
            continue
        if box.shape != (4,) or not np.isfinite(box).all():
            continue
        x0, y0, x1, y1 = box
        if 0 <= x0 < x1 <= processed[0] and 0 <= y0 < y1 <= processed[1]:
            scaled = np.minimum(box * scale, np.tile(np.asarray(original) - 1, 2))
            if np.min(scaled[2:] - scaled[:2]) >= 5:
                boxes.append(scaled.tolist())
    return boxes


if __name__ == "__main__":
    main()
