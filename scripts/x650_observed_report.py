"""Verify the continuous V6 orders with calibrated expert observation stations."""
from unittest.mock import patch

from ambench_harness.x650 import benchmark_observed as observed
from scripts import x650_robust_report as robust

REVISION = (robust.REVISION + "俯视站位按相机投影留边。果墙以专家关键帧为观测航点，"
            "每次按实际到达状态拍摄，多目标之间连续飞行。")


def main(argv=None):
    with (robust.labels() as reports, patch.object(reports, "REVISION", REVISION),
          patch.object(reports, "__doc__", __doc__)):
        return reports.main(argv, edition=observed, default_seeds=observed.SEEDS)


if __name__ == "__main__":
    raise SystemExit(main())
