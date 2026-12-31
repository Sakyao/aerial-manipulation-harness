"""Private V5 control histories. No simulator state setter or policy imports."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..unified import HZ, build_cases, fingerprint, missions
from ..unified.stages import STAGES, digest
from ..unified.experts import SUPPORT
from ..tools.backends import GRASP_POSE_BACKENDS
from ..tools.backends.grasp import quintic_blend
from . import PROTOCOL, SCENARIOS

WINDOW = round(.1 * HZ) + 1
SHAPES = dict(time_s=(), base_m=(3,), tool_pose=(7,), jaw_m=(), object_m=(3,),
              command=(8,), arm_rad=(4,), base_quat=(4,), object_quat=(4,))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def signature(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def revision():
    """Do not mix starts or scores across changes to the physical evaluator."""
    root = Path(__file__).resolve().parent
    files = [root / f"{name}.py" for name in ("__init__", "cases", "trial", "judge", "skills", "policy")]
    return signature([fingerprint(), digest(root.parent / "airvla_grasp.py"), *map(digest, files)])


def trace(path, checksum):
    if digest(path) != checksum:
        raise ValueError("Control history checksum mismatch")
    with np.load(path, allow_pickle=False) as raw:
        data = {k: raw[k] for k in SHAPES}
    n = len(data["time_s"])
    if (n < WINDOW or any(v.shape != (n, *SHAPES[k]) or not np.isfinite(v).all()
                          for k, v in data.items())
            or not np.allclose(data["time_s"], np.arange(n)/HZ, atol=1e-8, rtol=0)
            or np.max(abs(data["command"][:, -1])) > 1.
            or any(not np.allclose(np.linalg.norm(q, axis=1), 1., atol=1e-4)
                   for q in (data["command"][:, 3:7], data["tool_pose"][:, 3:],
                             data["object_quat"], data["base_quat"]))):
        raise ValueError("Malformed 120 Hz trajectory")
    return data


def window(data, tick):
    if tick < WINDOW - 1 or tick >= len(data["time_s"]):
        raise ValueError("Incomplete replay window")
    return {key: values[tick+1-WINDOW:tick+1] for key, values in data.items()}


def _run(root, case_id=None):
    manifest = read(root / "manifest.json")
    method, = manifest["methods"]
    candidates = [c for c in manifest["cases"] if not case_id or c["id"] == case_id]
    if len(candidates) != 1:
        raise ValueError("Select one unique work order with --case")
    case, = candidates
    spec = dict(mission="work_order", jobs=[case["job"]], seeds=[case["seed"]], l1_modes=[case["mode"]])
    if case["id"].endswith("-nearest_bin"):
        spec["harvest_order"] = "nearest_bin"
    stages = manifest["stage_eval"]
    if (manifest["benchmark"] != "unified" or manifest["platform"] != "fa_hexa"
            or manifest["controller"] != "mpc" or manifest["physics_hz"] != HZ
            or manifest["grasp_mpc_hz"] != HZ or manifest["task_catalogue"] != fingerprint()
            or manifest["success_protocol"] != missions.PROTOCOL
            or manifest["run_type"] not in ("single_attempt", "expert_demo")
            or stages.get("grasp_retries") or stages.get("source") or stages.get("motion")
            or method not in (*GRASP_POSE_BACKENDS, SUPPORT) or method == "gpd_amg"
            or signature(build_cases(spec)[0]) != signature(case)):
        raise ValueError("Expected an unmodified single-attempt V5 EE run")
    folder = root / case["id"] / method
    row = read(folder / "grasp.json")
    if (row["case_id"] != case["id"] or row["method"] != method or row.get("attempts")
            or row["protocol"] != missions.PROTOCOL or row.get("returncode") != 0):
        raise ValueError("Incomplete or incompatible trial")
    return case, manifest, folder, row


@dataclass
class Cycle:
    target: str
    ticks: dict
    data: dict
    checksum: str

    @classmethod
    def load(cls, folder, target, row):
        data = trace(folder / "trajectory.npz", row["trajectory_sha256"])
        events = row["phase_events"]
        ticks = {e["phase"]: round(e["time_s"] * HZ) for e in events}
        phases = ["pick", "carry", "lower", "open", "retreat", "finished"]
        if (not row["success"] or row["target"] != target or len(ticks) != len(events)
                or list(ticks)[-6:] != phases or list(ticks.values()) != sorted(set(ticks.values()))
                or any(abs(e["time_s"] * HZ - ticks[e["phase"]]) > 1e-6 for e in events)
                or min(ticks.values()) != 0 or ticks["finished"] != len(data["time_s"])-1
                or not all(row["eligible_starts"].get(s) for s in STAGES[1:])):
            raise ValueError("Expected a complete delivery in the original target order")
        return cls(target, ticks, data, row["trajectory_sha256"])


class Scenario:
    """Use the same work order, plan and post-handoff budget for each pair."""

    def __init__(self, source, kind, case_id=None, failed=None):
        self.kind = kind
        self.next_skill, self.label = SCENARIOS[kind]
        self.root = Path(source).resolve()
        self.case, manifest, folder, row = _run(self.root, case_id)
        case = self.case
        targets = case.get("assembly_steps", case.get("targets", [case["target"]]))
        rows = row.get("cycles", [row])
        if (not row["success"] or manifest["stage_eval"]["stages"] != list(STAGES)
                or len(rows) != len(targets)):
            raise ValueError("Recovery requires a complete nominal work order")
        self.cycles = [Cycle.load(folder if i == 0 else folder / f"cycle_{i+1}", target, r)
                       for i, (target, r) in enumerate(zip(targets, rows, strict=True))]
        self.room = manifest["room"]
        self.scene = self.room["scenes"][case["scene"]]
        self.method = row["method"]
        self.budget = round(missions.duration(case, 18.) * HZ)
        ref = self.cycles[0]
        self.nominal_tick = ref.ticks["carry" if self.next_skill == "transport" else "lower"]
        self.expected = ref.data
        # Command at t advances the world to t+1. At the handoff the agent
        # supplies the next command. Never execute the source suffix in secret.
        self.prefix = ref.data["command"][:self.nominal_tick].copy()
        self.check_tick = len(self.prefix)
        failure_sha = None
        if (kind == "failed_approach") != (failed is not None):
            raise ValueError("Only failed_approach requires --failed-from")
        if failed is not None:
            other, old, path, fail = _run(Path(failed), case["id"])
            if (other != case or old["room"]["scenes"][case["scene"]] != self.scene
                    or old["room"]["sources"] != self.room["sources"]
                    or fail["success"] or fail["outcome"] != "approach_not_reached"
                    or fail["close_commanded"]):
                raise ValueError("Expected an actual failed approach on this exact scene")
            failure_sha = fail["trajectory_sha256"]
            self.expected = trace(path / "trajectory.npz", failure_sha)
            self.prefix = self.expected["command"][:-1].copy()
            self.check_tick = len(self.prefix)
        elif kind == "missed_pick":
            # Late jaw command, not an artificial detach or a teleported object.
            close = np.flatnonzero(self.prefix[ref.ticks["pick"]:, -1] < 0)
            if not len(close):
                raise ValueError("No closure to delay")
            self.check_tick = ref.ticks["pick"] + int(close[0])
            stop = len(self.prefix) - round(.45 * HZ)
            if stop <= self.check_tick:
                raise ValueError("Not enough extraction time to delay closure")
            self.prefix[self.check_tick:stop, -1] = 1.
        elif kind == "off_target":
            # Smooth transverse tracking error while approaching the receiver.
            n = 3 * HZ
            self.check_tick -= n
            if self.check_tick < ref.ticks["carry"]:
                raise ValueError("Too short a transport for this disturbance")
            offset = missions.order_for(case).half_side + .035
            self.prefix[-n:, 1] -= offset * quintic_blend(np.linspace(0., 1., n))
        self.check = window(self.expected, self.check_tick)
        self.handoff = len(self.prefix)
        self.revision = revision()
        self.pair = signature([PROTOCOL, self.revision, case, self.next_skill, self.scene, self.budget,
                               [c.checksum for c in self.cycles]])
        self.key = signature([self.pair, kind, failure_sha, self.check_tick,
                              sha256(self.prefix.tobytes()).hexdigest()])

    def describe(self):
        return dict(protocol=PROTOCOL, revision=self.revision, case=self.case["id"], kind=self.kind, pair=self.pair,
                    key=self.key, source_method=self.method, physics_hz=HZ,
                    targets=len(self.cycles), check_tick=self.check_tick,
                    prefix_ticks=self.handoff, budget_ticks=self.budget,
                    next_skill=self.next_skill, physical_start_verified=False)
