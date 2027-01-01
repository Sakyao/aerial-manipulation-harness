"""Single resident RGB model per experiment. Every request is a new conversation."""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import socket
import socketserver

import numpy as np

from ambench_harness.x650 import tabletop_wire as wire
from scripts import x650_motion_model as process, x650_parallel as parallel

MAX_PACKET = 1_000_000
MAX_BATCH = 512
read = process.read
save = process.save
_assert = process.require


def _image(prompt, rgb):
    _assert(type(prompt) is str and 1 <= len(prompt) <= 2000
            and isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8
            and rgb.shape == (384, 384, 3), "Expected a public instruction and original wrist RGB")
    return sha256(rgb.tobytes()).hexdigest()


class Handler(socketserver.StreamRequestHandler):
    """Each request has exactly two fields and uses one fresh conversation."""

    def handle(self):
        try:
            self.connection.settimeout(25)
            size = self.rfile.read(4)
            n = int.from_bytes(size, "big")
            _assert(len(size) == 4 and 0 < n < MAX_PACKET
                    and self.server.count < self.server.limit, "Invalid question or exhausted budget")
            raw = self.rfile.read(n)
            _assert(len(raw) == n, "Truncated request")
            meta, data = wire._unpack(raw)
            _assert(set(meta) == {"prompt"} and set(data) == {"rgb"}, "Private field in model packet")
            prompt, rgb = meta["prompt"], data["rgb"]
            rgb_hash = _image(prompt, rgb)
            answer = dict(self.server.ask(prompt, rgb), prompt=prompt, rgb_sha256=rgb_hash)
            save(self.server.root/f"reply-{self.server.count:04d}.json", answer)
            self.server.count += 1
            self.wfile.write((wire._json(answer)+"\n").encode())
        except Exception as exc:
            self.server.errors.append(str(exc))
            print("Unscored inference error", repr(exc), flush=True)


def question(prompt, rgb):
    requested = _image(prompt, rgb)
    packet = wire._pack(dict(prompt=prompt), dict(rgb=rgb))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(120)
        conn.connect(os.environ[process.CHANNEL])
        conn.sendall(len(packet).to_bytes(4, "big")+packet)
        with conn.makefile("rb") as incoming:
            raw = incoming.readline(16384)
        _assert(raw.endswith(b"\n"), "Missing live answer")
        answer = json.loads(raw)
    _assert(answer["prompt"] == prompt and answer["rgb_sha256"] == requested,
            "Question or observation changed in transit")
    return answer


def model_records(folder, plan):
    files = sorted(folder.glob("*_reply.json"))
    if (folder/"grounding.json").is_file():
        files.append(folder/"grounding.json")
    if "calls_per_cell" not in plan or "grounding" in plan:
        _assert((folder/"selection_reply.json").is_file(), "Missing choice or unaccounted inference")
    _assert(len(files) <= plan.get("calls_per_cell", 6), "Unaccounted inference")
    for f in files:
        r = read(f)
        _assert(r["config_sha256"] == plan["model_config_sha256"] and
                r["checkpoint"] == Path(plan["model"]).name and r["dtype"] == "bfloat16" and
                r["decoding"] == "greedy" and r["max_tokens"] == 56 and
                type(r["raw"]) is str and type(r["inference_s"]) in (float, int)
                and math.isfinite(r["inference_s"]) and r["inference_s"] > 0,
                "Unexpected model or response record")
        yield r


def audit_calls(root, plan):
    """Compare a multiset: identical images or repeated raw strings still cost one call each."""
    observed = sorted(root.glob("reply-*.json"))
    _assert(0 < len(observed) <= plan["model_budget"] and
            all(f.name == f"reply-{i:04d}.json" for i, f in enumerate(observed)), "Bad reply inventory")
    expected = Counter(wire._json(item) for c in plan["cells"]
                       for item in model_records(parallel.folder(root, c), plan))
    _assert(Counter(wire._json(read(p)) for p in observed) == expected,
            "Mission records differ from model-side evidence")
    return len(observed)


@contextmanager
def session(root, plan):
    """Start before simulation, free the GPU on every exit including errors."""
    if "model" not in plan:
        yield
        return
    limit = plan["model_budget"]
    _assert(0 < limit <= MAX_BATCH, "Too many requests for one model process")
    ram, _, free, cards = parallel.resources(root)
    device, memory = cards[plan["model_gpu"]]
    _assert(memory >= 19500 and ram >= 30 and free >= plan["min_disk_gib"],
            "Insufficient model, simulator or storage resources")
    with process.model_process(Path(plan["model"]), device) as ask, process.broker(
            root, ask, limit, parent="/dev/shm", handler=Handler):
        yield
