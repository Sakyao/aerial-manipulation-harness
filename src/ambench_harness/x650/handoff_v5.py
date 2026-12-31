"""Recheck an A3 or I3 prefix and replace only the requested observed grasp."""
import sys

from . import benchmark_v5, handoff_v4 as shared

PROTOCOL = "x650-side-handoff-v5"
MODULE = "ambench_harness.x650.handoff_v5"


def main(argv=None):
    return shared.main(argv, backend=benchmark_v5, protocol=PROTOCOL, module=MODULE)


if __name__ == "__main__":
    sys.exit(main())
