"""Remote OpenPI action chunk transport shared by the two benchmark adapters."""

from collections import deque
import json
from time import monotonic

import numpy as np


class OpenPiPolicy:
    """Request action chunks and record inference timing."""

    action_dim = 8

    def __init__(self, client, prompt, output):
        self.client = client
        self.prompt = prompt
        self.output = output
        self.actions = deque()
        self.events = []
        self.started = monotonic()

    def __call__(self, observation):
        if not self.actions:
            cameras = observation["cameras"]
            start = monotonic()
            reply = self.client.infer(self._payload(observation["robot"], cameras))
            elapsed = monotonic() - start
            actions = np.asarray(reply["actions"], dtype=np.float64)
            if actions.ndim != 2 or actions.shape[1] != self.action_dim or not len(actions) or not np.isfinite(actions).all():
                raise ValueError(f"OpenPI requires a nonempty finite [horizon, {self.action_dim}] action chunk")
            self.actions.extend(self._prepare_chunk(actions, observation["robot"]))
            self.events.append({"kind": "vla", "stage": "inference", "backend": "openpi",
                                "duration_s": elapsed, "blocked_start_s": start - self.started,
                                "blocked_end_s": start + elapsed - self.started, "outcome": "ok"})
        return self._command(self.actions.popleft(), observation["robot"])

    def _payload(self, robot, cameras):
        raise NotImplementedError

    def _prepare_chunk(self, actions, robot):
        raise NotImplementedError

    def _command(self, action, robot):
        return action

    def close(self):
        try:
            (self.output / "harness_events.json").write_text(
                json.dumps({"events": self.events}, allow_nan=False), encoding="utf-8",
            )
        finally:
            close = getattr(self.client, "close", None)
            if close is None:
                # Older OpenPI clients expose only their connected WebSocket.
                close = getattr(getattr(self.client, "_ws", None), "close", None)
            if callable(close):
                close()
