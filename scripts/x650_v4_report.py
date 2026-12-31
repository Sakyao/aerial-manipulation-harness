"""Audit X650 v4. Each method must supply all nine jobs on the same ten seeds.

python scripts/x650_v4_report.py --primary GEO --baseline MASK --output NEW
"""
from pathlib import Path
import sys
from unittest.mock import patch

if not __package__:
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/"src"), str(root/"benchmarks/ambench/source/ambench_learn")]

from scripts import x650_v3_report as shared
from ambench_harness.x650 import benchmark_v4

REVISION = ("工业维修台沿用与厨房、农业共用的室内场景生成器。厨房侧取任务调整了松爪与撤离。"
            "种子 1101 等开发验证单独保留。"+shared.REVISION)


def main(argv=None):
    with (shared.labels(), patch.object(shared.reports, "REVISION", REVISION),
          patch.object(shared.reports, "__doc__", __doc__)):
        return shared.reports.main(argv, edition=benchmark_v4, default_seeds=benchmark_v4.SEEDS)


if __name__ == "__main__":
    sys.exit(main())
