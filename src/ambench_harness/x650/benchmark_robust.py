"""Paired rerun on the unchanged high-lamp suite using measured contact strips."""
from contextlib import contextmanager
import sys
from unittest.mock import patch

from . import benchmark_high as high, cloud_grasp, cloud_strips, side_policy

MODULE = "ambench_harness.x650.benchmark_robust"
VERSIONS = {"geometry": "x650-nine-high-v6-strips"}
SEEDS = high.SEEDS
LAMPS = high.LAMPS


@contextmanager
def installed(*, module=MODULE, versions=VERSIONS):
    # Scope the selector to this worker or replayer. Old archives retain
    # their own candidate generators and their original method identities.
    with (patch.object(high, "MODULE", module), patch.object(high, "VERSIONS", versions),
          patch.object(high.common, "SELECTORS", {"geometry": "stable"}),
          patch.object(cloud_grasp, "POLICIES", {"stable": cloud_strips.POLICY}),
          patch.object(side_policy, "SELECTORS", ("stable",))):
        yield


@contextmanager
def audit_context(method):
    if method not in VERSIONS:
        raise ValueError("Expected single-view geometry")
    with installed(), high.audit_context(method) as batch:
        yield batch


def main(argv):
    with installed():
        return high.main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
