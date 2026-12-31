"""Isolated high-fixture insertion ablation with the original single measured pickup."""
from contextlib import contextmanager
import sys
from unittest.mock import patch

from . import benchmark, cloud_execution, cloud_grasp, high_lamp, insertion, side_plan

MODULE = "ambench_harness.x650.benchmark_insert_probe"
VERSIONS = {"geometry": "x650-round-section-diagnostic"}
JOBS = ("I2", "I3")


@contextmanager
def installed():
    original = cloud_execution.after_observation

    def after_observation(model, case, report, index, method, move, view, frame, receipt,
                          before, replay_command=None):
        # The closure lives for one exposure, including during independent replay.
        # The previous pickup in a continuous order cannot supply this estimate.
        select = cloud_execution.side
        shift = None

        def measured(robot, image, policy, start, direction):
            nonlocal shift
            decision, refusal = select(robot, image, policy, start, direction)
            if decision is not None:
                scene = cloud_grasp.measure(robot, cloud_grasp.Observation.capture(image))
                fit = insertion.estimate(scene, decision)
                # Only the assembly reference uses a correction. Old-part removal
                # and every pickup retain their exact original commands.
                shift = insertion.correction(fit, case["axis"])
                decision["diagnostics"]["insertion"] = dict(
                    method=insertion.METHOD, fit=fit,
                    tool_offset_m=None if shift is None else shift.tolist())
            return decision, refusal

        def transfer(route, order, pick, cycle):
            return high_lamp.transfer(route, order, pick, cycle, insertion_offset=shift)

        with (patch.object(cloud_execution, "side", measured), patch.object(side_plan, "_lamp", transfer)):
            return original(model, case, report, index, method, move, view, frame, receipt,
                            before, replay_command)

    with (patch.object(benchmark, "MODULE", MODULE), patch.object(benchmark, "VERSIONS", VERSIONS),
          patch.object(cloud_execution, "after_observation", after_observation)):
        yield


@contextmanager
def audit_context(method):
    if method not in VERSIONS:
        raise ValueError("Expected measured geometry")
    with installed(), benchmark.audit_context(method) as batch:
        batch.PROTOCOL.update(insertion=insertion.METHOD, diagnostic=True)
        with patch.object(batch, "JOBS", JOBS):
            yield batch


def main(argv):
    if argv[:1] == ["_worker"]:
        if argv[1] not in VERSIONS:
            raise ValueError("Expected measured geometry")
        if argv[argv.index("--job")+1] not in JOBS:
            raise ValueError("Expected an insertion diagnostic")
        with installed():
            return benchmark.main(argv)
    with audit_context(argv[0]) as batch:
        return batch.main(argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
