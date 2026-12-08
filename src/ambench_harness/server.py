"""Serve the native Qwen checkpoint with workflow-aware planning prompts."""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
import json
import logging

from PIL import Image

from ambench_learn.policies.vlm_tools.server import _decode

from .qwen import load_model
from .tools.search import VIEWPOINT_SYSTEM


_WORKFLOW_SYSTEM = '''Select a reusable skill for context.instruction using the
descriptions in context.tools. Populate its declared arguments from the
instruction, preserving visual attributes and spatial relations. Return
unsupported if no listed skill fits. Return one JSON object with tool and args.
'''


def choose(model, image, context):
    system = VIEWPOINT_SYSTEM if context.get("purpose") == "search_viewpoint" else _WORKFLOW_SYSTEM
    answer, _ = model._ask(image, system + "\ncontext=" + json.dumps(context, ensure_ascii=False), tokens=192)
    call = _decode(answer)
    if not isinstance(call, dict) or not isinstance(call.get("args"), dict):
        return {"call": None}
    tool = call.get("tool")
    if not isinstance(tool, str) or tool not in context["tools"]:
        return {"call": None}
    return {"call": {"tool": tool, "args": call["args"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8014)
    parser.add_argument("--port-file", type=Path, help="write the bound port after loading the model")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    model = load_model(args.model, args.device)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data):
            body = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                logging.info("VLM client disconnected")

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"ready": True, "operations": ["plan"], "planner": "workflow"})
            else:
                self.reply(404, {"error": "unknown_endpoint"})

        def do_POST(self):
            if self.path != "/plan":
                self.reply(404, {"error": "unknown_endpoint"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 12_000_000:
                    raise ValueError("invalid request length")
                body = json.loads(self.rfile.read(length))
                with Image.open(BytesIO(base64.b64decode(body["image"], validate=True))) as image:
                    if max(image.size) > 1536:
                        raise ValueError("invalid image dimensions")
                    frame = image.convert("RGB")
                context = body["context"]
                if not isinstance(context, dict) or not isinstance(context.get("tools"), dict):
                    raise ValueError("missing skill catalogue")
                result = choose(model, frame, context)
            except (ValueError, TypeError, KeyError, OSError):
                self.reply(400, {"error": "invalid_request"})
                return
            except RuntimeError:
                logging.exception("VLM inference failed")
                self.reply(500, {"error": "inference_failed"})
                return
            self.reply(200, result)

    with HTTPServer(("127.0.0.1", args.port), Handler) as service:
        port = service.server_port
        if args.port_file is not None:
            temporary = args.port_file.with_suffix(".tmp")
            temporary.write_text(f"{port}\n", encoding="ascii")
            temporary.replace(args.port_file)
        logging.info("Workflow planner listening on 127.0.0.1:%d", port)
        service.serve_forever()


if __name__ == "__main__":
    main()
