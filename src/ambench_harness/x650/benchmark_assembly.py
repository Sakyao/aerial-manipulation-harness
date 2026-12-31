"""Paired nine-task evaluation with explicit observed transverse assembly alignment.

Both grasp methods receive the same downstream skill. The nominal nine-task
protocol and the insertion-only causal probe remain separately auditable.
"""
from contextlib import contextmanager
from functools import partial
import sys
from unittest.mock import patch

from . import benchmark, cloud_execution, insertion

MODULE = "ambench_harness.x650.benchmark_assembly"
VERSIONS = {"geometry": "x650-aligned-measured", "mask": "x650-aligned-midpoint"}
JOBS = benchmark.JOBS


@contextmanager
def installed():
    # One process per trajectory. Use exactly the same adapter for offline replay.
    adapter = partial(cloud_execution.after_observation, align=True)
    with (patch.object(benchmark, "MODULE", MODULE), patch.object(benchmark, "VERSIONS", VERSIONS),
          patch.object(cloud_execution, "after_observation", adapter)):
        yield


@contextmanager
def audit_context(method):
    with installed(), benchmark.audit_context(method) as batch:
        batch.PROTOCOL.update(insertion=insertion.METHOD, assembly_axis="provided",
                              missing_section="nominal_reference", diagnostic=False)
        yield batch


def main(argv):
    worker = argv[:1] == ["_worker"]
    method = argv[1] if worker else argv[0]
    if method not in VERSIONS:
        raise ValueError("Expected a registered paired method")
    if worker:
        with installed():
            return benchmark.main(argv)
    with audit_context(method) as batch:
        return batch.main(argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
