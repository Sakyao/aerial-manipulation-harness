"""Recheck X650 single-view geometry or matched geometry and midpoint runs (1301–1310)."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

if not __package__:
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/"src"), str(root/"benchmarks/ambench/source/ambench_learn")]

from scripts import x650_v3_report as shared
from ambench_harness.x650 import benchmark_v5, cloud_grasp

REVISION = ("沿用 v4 工位和专家轨迹。两种抓法只接收一次腕部深度观测、目标掩码和标定，"
            "使用同一套夹爪检查。场景类别、零件尺寸和专家抓取点不参与候选生成。"
            + shared.REVISION)


@contextmanager
def labels():
    paired = shared.reports.paired
    main_id, base_id = cloud_grasp.POLICIES["cloud"], cloud_grasp.POLICIES["midpoint"]
    with (shared.labels(), patch.object(shared.reports, "REVISION", REVISION),
          patch.object(shared.reports, "__doc__", __doc__),
          patch.object(paired, "PRIMARY", main_id), patch.object(paired, "BASELINE", base_id),
          patch.object(paired, "LABEL", {main_id: "几何搜索", base_id: "掩码点云中点"})):
        yield


def main(argv=None):
    with labels():
        return shared.reports.main(argv, edition=benchmark_v5, default_seeds=benchmark_v5.SEEDS)


if __name__ == "__main__":
    sys.exit(main())
