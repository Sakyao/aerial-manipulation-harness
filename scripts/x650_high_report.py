"""Recheck the nine orders including high disassembly, installation and exchange."""
from contextlib import contextmanager
from unittest.mock import patch

from ambench_harness.x650 import benchmark_high
from scripts import x650_v5_report as base

REVISION = (
    "工业任务采用卷帘门上方 3.05 米工位。I1 拆回旧灯，I2 安装新灯，I3 连续更换。"
    "每个目标允许一次腕部深度观测。专家提供站位、目标、抽取方向和交付路径。"
    "结果不涵盖自主搜索、电气通断或失败恢复。"
)


@contextmanager
def labels():
    reports = base.shared.reports
    with base.labels():
        names = dict(reports.export.NAMES, I1="高位拆灯回收", I2="高位安装新灯", I3="连续拆旧换新")
        with (patch.object(reports, "REVISION", REVISION), patch.object(reports, "__doc__", __doc__),
              patch.object(reports.export, "NAMES", names)):
            yield reports


def main(argv=None):
    with labels() as reports:
        return reports.main(argv, edition=benchmark_high, default_seeds=benchmark_high.SEEDS)


if __name__ == "__main__":
    raise SystemExit(main())
