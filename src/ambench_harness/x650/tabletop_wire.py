"""Isolated X650 policy process. The caller transmits a bounded, typed sensor record."""
from functools import lru_cache
import io
import json
import os
import subprocess
import sys

import numpy as np

from . import agent_tools, tabletop_policy as skills
from .model import X650Model

MAX_BYTES = 8_000_000
# Separate cold reads of the local checkpoint from the online decision deadline.
MODEL_STARTUP_S = 1200
LOC = {"source_xy", "source_top", "support_z", "receiver_xy", "receiver_floor",
       "observed_rim", "observed_extent", "points"}


def _json(value):
    def encode(item):
        if isinstance(item, (np.generic, np.ndarray)):
            return item.tolist()
        raise TypeError(type(item).__name__)
    return json.dumps(value, allow_nan=False, default=encode, sort_keys=True)


def _pack(header, arrays):
    buf = io.BytesIO()
    np.savez(buf, header=_json(header), **arrays)
    if buf.tell() > MAX_BYTES:
        raise ValueError("Oversized packet")
    return buf.getvalue()


def _unpack(data):
    if len(data) > MAX_BYTES:
        raise ValueError("Oversized packet")
    with np.load(io.BytesIO(data), allow_pickle=False) as pack:
        header = json.loads(str(pack["header"].item()))
        return header, {k: pack[k] for k in pack.files if k != "header"}


def _check(header, arrays):
    kind = header["kind"]
    extra = {"survey": {"mode", "reply"}, "feedback": {"goal", "response", "issued", "remaining"},
             "acquire": {"localization"}}
    expected = skills.FIELDS if kind != "feedback" else set()
    if kind not in extra or set(header) != {"kind"} | extra[kind] or set(arrays) != expected | {"base"}:
        raise ValueError("Unexpected decision inputs")
    base = arrays["base"]
    if base.shape != (3,) or not np.all(np.isfinite(base)):
        raise ValueError("Expected a finite position")
    if kind == "acquire" and set(header["localization"]) != LOC:
        raise ValueError("Unknown localization fields")
    if kind == "feedback":
        if not np.isfinite(header["remaining"]) or np.shape(header["goal"]) != (3,):
            raise ValueError("Invalid feedback")
    return kind


def evaluate(model, header, arrays):
    header, transit, method = agent_tools.unpack(header, transit={"survey"}, contact={"acquire"})
    kind = _check(header, arrays)
    base = arrays["base"]
    sensors = {k: v for k, v in arrays.items() if k != "base"}
    try:
        if kind == "survey":
            obs = skills.locate(sensors, header["mode"], header["reply"])
            goal = skills.approach(model, obs)
            action = dict(skill="approach", localization=obs, goal=goal.tolist())
            if transit in agent_tools.SPEED_FACTORS:
                commands = skills.navigate(base, goal, speed_factor=agent_tools.SPEED_FACTORS[transit])
            else:
                from . import arc_planning
                commands, action["arc"] = arc_planning.commands(sensors, base, goal, transit, skills.MAX_NAVIGATION_S)
            return action, {"commands": commands}
        if kind == "feedback":
            action = skills.decide(header["response"], base, header["goal"],
                                   header["issued"], header["remaining"])
            if action["skill"] != "replan":
                return action, {}
            motion = skills.navigate(base, header["goal"])
            skills.require(len(motion)/skills.HZ <= header["remaining"], "navigation_budget")
            return action, {"commands": motion}
        evidence, phase, motion, mask = skills.acquire(model, sensors, base, header["localization"], method=method)
        return dict(skill="pick_place", **evidence), dict(phase=phase, commands=motion, mask=mask)
    except skills.Abstain as exc:
        return dict(skill="stop", reason=str(exc)), {}


def _invoke(message, command, *, timeout=120, gpu=""):
    # Do not propagate trial arguments, experiment paths, model answers or solver config.
    keep = {"PATH", "HOME", "PYTHONPATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL"}
    if not gpu:
        keep.update({"X650_ARC_PLANNER", "X650_ROS_PREFIX", "X650_ROS_OVERLAY", "X650_ROS_PYTHON"})
    env = {k:v for k, v in os.environ.items() if k in keep}
    env.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false")
    p = subprocess.run(command, input=message, stdout=subprocess.PIPE, check=True,
                       timeout=timeout, env=env)
    return p.stdout


def request(header, arrays):
    clean, _, _ = agent_tools.unpack(header, transit={"survey"}, contact={"acquire"})
    _check(clean, arrays)
    answer = _invoke(_pack(header, arrays),
                     [sys.executable, "-B", "-m", "ambench_harness.x650.tabletop_wire"])
    return _unpack(answer)


def ground(rgb, instruction, checkpoint, gpu, *, python=None):
    """The language model gets only RGB and the user-level instruction."""
    question = skills.ground_prompt(instruction)
    output = _invoke(_pack(dict(prompt=question), dict(rgb=rgb)),
                     [python or sys.executable, "-B", "-m", "ambench_harness.x650.tabletop_wire",
                      "ground", str(checkpoint)], timeout=MODEL_STARTUP_S+35, gpu=gpu)
    result = json.loads(output)
    return dict(result, prompt=question)


@lru_cache(maxsize=1)
def _load_model(checkpoint):
    """Keep weights between standalone images, never attention state or answers."""
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("No assigned inference device")
    processor = transformers.AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = transformers.Qwen3VLForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16).eval().to("cuda")
    return processor, model


def _ground(packet, checkpoint):
    import hashlib
    from pathlib import Path
    from time import perf_counter
    from PIL import Image
    import torch
    import transformers

    meta, data = _unpack(packet)
    if set(meta) != {"prompt"} or set(data) != {"rgb"}:
        raise ValueError("Unexpected model inputs")
    start = perf_counter()
    torch.manual_seed(101)
    checkpoint = Path(checkpoint)
    processor, model = _load_model(checkpoint)
    content = [{"type": "image"}, {"type": "text", "text": meta["prompt"]}]
    prompt = processor.apply_chat_template([{"role": "user", "content": content}],
                                           tokenize=False, add_generation_prompt=True)
    batch = processor(text=[prompt], images=[Image.fromarray(data["rgb"])],
                      return_tensors="pt").to("cuda")
    torch.cuda.synchronize()
    loaded = perf_counter()
    with torch.inference_mode():
        ids = model.generate(**batch, max_new_tokens=56, do_sample=False)
        output = ids[:, batch["input_ids"].shape[1]:]
        reply = processor.batch_decode(output, skip_special_tokens=True)[0]
    torch.cuda.synchronize()
    return dict(raw=reply, checkpoint=checkpoint.name, config_sha256=hashlib.sha256(
        (checkpoint/"config.json").read_bytes()).hexdigest(), transformers=transformers.__version__,
        torch=torch.__version__, load_s=loaded-start, inference_s=perf_counter()-loaded,
        device=torch.cuda.get_device_name(), dtype="bfloat16", decoding="greedy", max_tokens=56)


def batch_ground(pairs, checkpoint, gpu):
    """One isolated forward generation per exposure, with no trial identifiers."""
    if not 0 < len(pairs) <= 512:
        raise ValueError("Expected 1 to 512 exposures")
    messages = []
    for prompt, rgb in pairs:
        if not isinstance(prompt, str) or not 0 < len(prompt) <= 1600:
            raise ValueError("Expected a task instruction")
        if rgb.dtype != np.uint8 or rgb.shape != (384, 384, 3):
            raise ValueError("Expected wrist RGB only")
        packet = _pack(dict(prompt=prompt), dict(rgb=rgb))
        messages.append(len(packet).to_bytes(4, "big")+packet)
    data = _invoke(b"".join(messages), [sys.executable, "-B", "-m", "ambench_harness.x650.tabletop_wire",
                   "ground-batch", str(checkpoint)], timeout=MODEL_STARTUP_S+20*len(pairs), gpu=gpu)
    results = [json.loads(row) for row in data.splitlines()]
    if len(results) != len(pairs):
        raise ValueError("Missing model output")
    return results


def _serve_batch(stream, out, checkpoint):
    count = 0
    while raw := stream.read(4):
        n = int.from_bytes(raw, "big")
        count += 1
        if len(raw) != 4 or not 0 < n <= MAX_BYTES or count > 512:
            raise ValueError("Malformed image batch")
        packet = stream.read(n)
        if len(packet) != n:
            raise ValueError("Truncated image")
        response = _ground(packet, checkpoint)
        out.write((_json(response)+"\n").encode())
        out.flush()


if __name__ == "__main__":
    # Library chatter must not contaminate the binary response.
    with os.fdopen(os.dup(1), "wb") as out:
        os.dup2(2, 1)
        if len(sys.argv) == 3 and sys.argv[1] == 'ground-batch':
            _serve_batch(sys.stdin.buffer, out, sys.argv[2])
            raise SystemExit(0)
        data = sys.stdin.buffer.read(MAX_BYTES+1)
        if len(sys.argv) == 3 and sys.argv[1] == "ground":
            out.write(_json(_ground(data, sys.argv[2])).encode())
        elif len(sys.argv) == 1:
            out.write(_pack(*evaluate(X650Model("tilt"), *_unpack(data))))
        else:
            raise SystemExit("Expected a binary request on stdin")
