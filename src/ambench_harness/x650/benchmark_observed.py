"""V6 continuous orders with the expert stations used for isolated grasp tests.

Only the reference for reaching an observation changes. The original survey,
transfer, return, time limits, measured policy and judges stay in control.
Only relative translations from the calibration are used as waypoints.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import benchmark_robust as robust, entry_bank, expert_view, l1, side_plan

MODULE = "ambench_harness.x650.benchmark_observed"
VERSIONS = {"geometry": "x650-nine-high-v6-strips-observed"}
SEEDS = robust.SEEDS
LAMPS = robust.LAMPS
BANK = Path(__file__).with_name("wall_keyframes.json")
BANK_SHA256 = "b6e05726074eaec5304fd51a469e8f69493241239d87139e025dfb49333aa84f"


def calibration():
    data = BANK.read_bytes()
    if sha256(data).hexdigest() != BANK_SHA256:
        raise ValueError("Changed expert wall calibration")
    bank = json.loads(data)
    entry_bank.validate(bank)
    return bank


@contextmanager
def installed():
    original = side_plan.station
    bank = calibration()
    # Work backwards from the sampled exposure waypoint. Keep the original
    # approach, including the time it consumes and any tracking error.
    lift = side_plan.survey(np.zeros(3), adaptive=True).tcp[-1]

    def station(case, report, index):
        if not case.get("inspection_lanes"):
            return original(case, report, index)
        job, seed = case["job"], case["seed"]
        order = {(job, seed): side_plan.targets(case)}
        sample = entry_bank.assignments(bank, order)[f"{job}-{seed}"][index]
        # Static scene landmark. Never chase a moving fruit or write state.
        landmark = np.asarray(report["objects"][sample["name"]], float)
        return landmark + sample["relative_m"] - lift

    with (robust.installed(module=MODULE, versions=VERSIONS),
          patch.object(l1, "start_position", expert_view.overhead_home),
          patch.object(side_plan, "station", station)):
        yield


@contextmanager
def audit_context(method):
    if method not in VERSIONS:
        raise ValueError("Expected single-view geometry")
    with installed(), robust.high.audit_context(method) as batch:
        batch.PROTOCOL.update(overhead_station=expert_view.RULE, wall_station=entry_bank.VERSION,
                              wall_sha256=BANK_SHA256, wall_mode="continuous_survey")
        yield batch


def main(argv):
    if argv[0] == "_worker":
        with installed():
            return robust.high.main(argv)
    with audit_context(argv[0]) as batch:
        return batch.main(argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
