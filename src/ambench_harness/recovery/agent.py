"""Optional policy process. Only the observations on the local socket reach it."""

import argparse
import base64
import io
import json
import os
from pathlib import Path
import socketserver
import sys

import numpy as np
from PIL import Image

from ..vlm import VlmClient
from .policy import public_packet
from .skills import validate


TOOLS = {
    "observe": "Stay still for 0.25 s and observe again.",
    "move": "Relative world translation delta_m [x,y,z], norm <= 0.30 m. Optional yaw_rad and jaw keep/open/close.",
    "reobserve": "Open the jaws and return to the original pre-pick view, then observe.",
    "pick": "Perform the pickup from the current inspection pose and extract the item.",
    "transport": "Carry the item towards the receiver. Preserves current pose offset.",
    "place": "Lower and release here. Does not correct lateral error.",
    "withdraw": "Withdraw from the receiver after placing.",
    "next": "Transition to the next target after finishing this one.",
    "finish": "Declare completion of the entire instruction.",
    "abort": "Terminate without declaring completion.",
}


def vision_action(client, packet):
    packet = public_packet(packet)
    camera = packet["wrist"]
    image = Image.open(io.BytesIO(base64.b64decode(camera["depth_mm_png"])))
    depth = np.asarray(image)
    ranges = [[int(np.median(block[block > 0])) if block.any() else None
               for block in np.array_split(row, 4, axis=1)] for row in np.array_split(depth, 4)]
    context = dict(packet, tools=TOOLS, view="wrist",
                   wrist={k: v for k, v in camera.items() if not k.endswith("_png")},
                   wrist_depth_mm_4x4=ranges,
                   objective=("Decide whether execution is on plan and choose the next action. "
                              "Include diagnosis from diagnoses in args. Poses are xyz and quaternion wxyz. "
                              "Jaw width is measured in metres. Jaw command +1 means open and -1 close. "
                              "Use the original goal. Only finish after all deliveries and withdrawal."))
    call, _ = client.decide(context, {"wrist": camera["rgb_png"]}, purpose="recovery")
    if not isinstance(call["args"], dict) or "skill" in call["args"]:
        raise ValueError("Invalid recovery skill arguments")
    return validate(dict(call["args"], skill=call["tool"]))


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(60.)
        raw = self.rfile.readline(4_000_001)
        if len(raw) > 4_000_000 or not raw.endswith(b"\n"):
            return
        try:
            action = validate(self.server.decide(public_packet(json.loads(raw))))
            data = json.dumps(action, allow_nan=False).encode()
        except Exception as exc:
            print("Agent error", type(exc).__name__, file=sys.stderr, flush=True)
            data = b"{}"
        self.wfile.write(data + b"\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True, type=Path)
    controllers = parser.add_mutually_exclusive_group(required=True)
    controllers.add_argument("--policy", help="Local Python callable module:function(observation)")
    controllers.add_argument("--url", help="Explicitly selected vision server")
    parser.add_argument("--backend", choices=("native", "openai"), default="native")
    parser.add_argument("--model")
    args = parser.parse_args(argv)
    if args.policy:
        from importlib import import_module
        module, _, name = args.policy.partition(":")
        if not name.isidentifier():
            parser.error("Use module:function")
        decide = getattr(import_module(module), name)
    else:
        client = VlmClient(args.url, backend=args.backend, model=args.model, timeout_s=50,
                           api_key=os.getenv("RECOVERY_VLM_API_KEY"))
        def decide(packet):
            return vision_action(client, packet)

    old = os.umask(0o177)
    try:
        server = socketserver.UnixStreamServer(str(args.socket), Handler)
    finally:
        os.umask(old)
    with server:
        server.decide = decide
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            args.socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
