"""Serial, one-shot Kit processes with a private one-question channel to the parent."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from . import recover_run as runner

MAX_MESSAGE = 4 * 1024 * 1024
HEADER_BYTES = 4


def _send(channel, message):
    encoded = json.dumps(message, allow_nan=False, separators=(",", ":")).encode()
    if len(encoded) > MAX_MESSAGE:
        raise ValueError("Oversized handoff message")
    # Boundaries must not rely on half-close propagation. In particular a Mac
    # socketpair can otherwise leave both sides in recv after a large RGB frame.
    channel.sendall(len(encoded).to_bytes(HEADER_BYTES, "big") + encoded)


def _read_exact(channel, length, *, allow_empty=False):
    data = bytearray()
    while len(data) < length:
        chunk = channel.recv(min(65536, length - len(data)))
        if not chunk:
            if allow_empty and not data:
                return None  # Child exited before reaching the decision point.
            raise ValueError("Truncated handoff message")
        data.extend(chunk)
    return data


def _receive(channel):
    header = _read_exact(channel, HEADER_BYTES, allow_empty=True)
    if header is None:
        return None
    size = int.from_bytes(header, "big")
    if not 0 < size <= MAX_MESSAGE:
        raise ValueError("Invalid handoff message length")
    value = json.loads(_read_exact(channel, size))
    if not isinstance(value, dict):
        raise ValueError("Expected exactly one handoff object")
    return value


class RemoteDecision:
    """The socket carries the unwrapped public observation, with no experiment identifiers."""

    def __init__(self, channel):
        self.channel = channel

    def decide(self, packet, agent):
        # The parent already knows which prompt to use. Do not transmit agent or item fields.
        _send(self.channel, packet)
        response = _receive(self.channel)
        if not response or set(response) != {"action", "receipt"}:
            raise RuntimeError("Parent did not return a complete VLM decision")
        return response["action"], response["receipt"]


def _command(root, cache, solver_dir, index):
    return [sys.executable, "-u", "-m", "ambench_harness.x650.recover_isolated",
            str(root), str(cache), str(solver_dir), str(index)]


def launch(root, cache, solver_dir, index, agent, experiment):
    """One Kit child at a time. No torch/Kit import or solver initialization in the coordinator."""
    cmd = _command(root, cache, solver_dir, index)
    queried = False
    if experiment is None:
        with subprocess.Popen(cmd) as process:
            if process.wait() != 0:
                raise subprocess.CalledProcessError(process.returncode, process.args)
    else:
        parent, child = socket.socketpair()
        with parent, child:
            fd = child.fileno()
            process = subprocess.Popen(cmd + ["--fd", str(fd)], pass_fds=(fd,))
            child.close()
            try:
                packet = _receive(parent)
                if packet is not None:
                    action, receipt = experiment.decide(packet, agent)
                    _send(parent, dict(action=action, receipt=receipt))
                    queried = True
                if process.wait() != 0:
                    raise subprocess.CalledProcessError(process.returncode, process.args)
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                raise
    folder = root/f"item_{index:04d}"
    marker = runner.load(folder/"process.json")
    if marker["parent_pid"] != os.getpid() or marker["pid"] != process.pid:
        raise RuntimeError("Unexpected Isaac process identity")
    record = runner.load(folder/"recovery.json")
    if queried != (experiment is not None and record["excluded"] is None):
        raise RuntimeError("VLM call did not correspond to a confirmed handoff")


def check_processes(root, count):
    identities = [runner.load(root/f"item_{i:04d}"/"process.json") for i in range(count)]
    if (any(set(row) != {"pid", "parent_pid"} or row["pid"] == row["parent_pid"]
            or any(type(n) is not int or n <= 0 for n in row.values()) for row in identities)
            or len({row["pid"] for row in identities}) != count
            or len({row["parent_pid"] for row in identities}) != 1):
        raise ValueError("Expected separate Isaac processes under one coordinator")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("solver_dir", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("--fd", type=int)
    args = parser.parse_args(argv)
    plan = runner.load(args.root/"schedule.json")
    config, schedule = plan["config"], plan["episodes"]
    if (config.get("execution") != "fresh_kit_per_episode" or not 0 <= args.index < len(schedule)
            or ("model" in config) != (args.fd is not None) or (args.root/f"item_{args.index:04d}").exists()):
        raise ValueError("Invalid isolated episode or existing output")
    params = args.root, args.cache, args.solver_dir, config, schedule
    if args.fd is None:
        runner._physics(*params, None, index=args.index)
    else:
        with socket.socket(fileno=args.fd) as channel:
            channel.set_inheritable(False)
            runner._physics(*params, RemoteDecision(channel), index=args.index)


if __name__ == "__main__":
    main()
