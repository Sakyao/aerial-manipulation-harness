"""One offline CPU Qwen process. The only per-query inputs are pixels and a prompt."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

TOKENS = 12
MAX_LINE = 4 * 1024 * 1024
MODEL = Path(os.environ.get("X650_VLM_MODEL", "models/Qwen3-VL-8B-Instruct"))


def validate_info(info):
    required = {"model", "class", "torch", "transformers", "device", "dtype", "threads", "generation",
                "config_sha256", "max_new_tokens", "startup_s"}
    if (set(info) != required or info["class"] != "Qwen3VLForConditionalGeneration"
            or info["device"] != "cpu" or info["dtype"] != "torch.float32"
            or info["generation"] != "greedy" or info["max_new_tokens"] != TOKENS
            or type(info["threads"]) is not int or info["threads"] < 1
            or not 0 < info["startup_s"] < float("inf")
            or not all(isinstance(info[k], str) and info[k] for k in ("model", "torch", "transformers"))
            or len(info["config_sha256"]) != 64):
        raise ValueError("Expected a greedy CPU FP32 Qwen3-VL worker")
    return info


class _SingleImage:
    """Same single-image greedy decode as Qwen3Model, with no robotics imports."""

    def __init__(self, checkpoint, torch, transformers):
        self.torch = torch
        self.processor = transformers.AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
        self.model = transformers.Qwen3VLForConditionalGeneration.from_pretrained(
            str(checkpoint), local_files_only=True, torch_dtype=torch.float32).to("cpu").eval()

    def _ask(self, image, prompt, *, tokens):
        content = [{"type": "image"}, {"type": "text", "text": prompt}]
        messages = [{"role": "user", "content": content}]
        chat = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[chat], images=[image], return_tensors="pt").to("cpu")
        _, height, width = inputs["image_grid_thw"][0].tolist()
        patch = self.processor.image_processor.patch_size
        with self.torch.inference_mode():
            result = self.model.generate(**inputs, max_new_tokens=tokens, do_sample=False)
        generated = result[:, inputs["input_ids"].shape[1]:]
        answer = self.processor.batch_decode(generated, skip_special_tokens=True)[0]
        return answer, (width*patch, height*patch)


def _load(checkpoint, threads):
    start = perf_counter()
    import torch
    import transformers

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(101)
    if torch.cuda.is_available():
        raise RuntimeError("GPU visibility must be disabled in the CPU inference worker")
    model = _SingleImage(checkpoint, torch, transformers)
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.model.parameters()):
        raise RuntimeError("Expected every parameter on CPU in FP32")
    info = dict(model=checkpoint.name, **{"class": type(model.model).__name__},
                device="cpu", dtype="torch.float32", generation="greedy", max_new_tokens=TOKENS,
                threads=torch.get_num_threads(), torch=torch.__version__, transformers=transformers.__version__,
                config_sha256=hashlib.sha256((checkpoint/"config.json").read_bytes()).hexdigest(),
                startup_s=perf_counter()-start)
    return model, validate_info(info)


def _serve(checkpoint, threads):
    # Reserve one descriptor for JSON even when native libraries log to stdout.
    pipe = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    from PIL import Image
    model, info = _load(checkpoint, threads)
    print(json.dumps(info, allow_nan=False), file=pipe)
    while line := sys.stdin.buffer.readline(MAX_LINE):
        if not line.endswith(b"\n"):
            raise ValueError("Incomplete or oversized model request")
        request = json.loads(line)
        if set(request) != {"prompt", "rgb_png"} or len(request["prompt"]) > 8192:
            raise ValueError("Unexpected model request")
        with Image.open(io.BytesIO(base64.b64decode(request["rgb_png"], validate=True))) as image:
            if image.format != "PNG" or image.mode != "RGB" or max(image.size) > 1536 or image.info:
                raise ValueError("Expected an unannotated wrist RGB PNG")
            rgb = image.convert("RGB")
        start = perf_counter()
        # _ask creates a fresh chat template and processes only the current image.
        answer, shape = model._ask(rgb, request["prompt"], tokens=TOKENS)
        result = dict(raw=answer, model_px=[int(n) for n in shape], inference_s=perf_counter()-start)
        print(json.dumps(result, allow_nan=False), file=pipe)


class WorkerUnavailable(RuntimeError):
    """A shared model process or its channel failed. Stop the batch."""


class Worker:
    """Start before Kit to keep its Python libraries and GPU runtime out of Qwen."""

    def __init__(self, python, checkpoint, threads):
        self.command = [str(python), "-u", str(Path(__file__).resolve()), str(checkpoint.resolve()), str(threads)]
        self.process = None

    def __enter__(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
        self.process = subprocess.Popen(self.command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            self.info = validate_info(self._receive())
        except BaseException:
            self.close()
            raise
        return self

    def ensure_alive(self):
        if self.process is None:
            raise WorkerUnavailable("VLM worker is not running")
        code = self.process.poll()
        if code is not None:
            raise WorkerUnavailable(f"VLM worker unavailable (exit {code})")

    def _failure(self, reason):
        code = self.process.poll()
        status = "" if code is None else f" (exit {code})"
        return WorkerUnavailable(f"VLM worker {reason}{status}")

    def _receive(self):
        try:
            line = self.process.stdout.readline(MAX_LINE)
        except (OSError, ValueError) as exc:
            raise self._failure(f"read failed ({type(exc).__name__})") from exc
        if not line.endswith(b"\n"):
            raise self._failure("returned an incomplete response")
        # A complete response remains usable if the process exited just after writing it.
        try:
            return json.loads(line)
        except ValueError as exc:
            raise self._failure("returned invalid JSON") from exc

    def ask(self, request):
        data = (json.dumps(request, allow_nan=False)+"\n").encode()
        if len(data) >= MAX_LINE:
            raise ValueError("Oversized VLM request")
        self.ensure_alive()
        try:
            self.process.stdin.write(data)
            self.process.stdin.flush()
        except (OSError, ValueError) as exc:
            # BrokenPipeError would otherwise be treated as a per-episode spawn error.
            raise self._failure(f"write failed ({type(exc).__name__})") from exc
        return self._receive()

    def close(self):
        process = self.process
        if process is not None:
            self.process = None
            try:
                process.stdin.close()
                process.wait(timeout=10)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            finally:
                process.stdout.close()

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    _serve(Path(sys.argv[1]), int(sys.argv[2]))
