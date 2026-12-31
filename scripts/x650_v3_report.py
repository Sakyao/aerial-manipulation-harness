"""Audit the nine X650 v3 workstations. Defaults to ten held-out seeds 1201–1210.

python scripts/x650_v3_report.py --primary GEO --baseline MASK --output NEW
"""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

if not __package__:
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/"src"), str(root/"benchmarks/ambench/source/ambench_learn")]

from scripts import x650_v2_report as reports
from ambench_harness.x650 import benchmark_v3

export = reports.export
REVISION = (
    "厨房三项使用同款肉罐，开架和滑门任务的托盘位于台面进深中线。"
    "工业三项共用灯具维修台，分别考察入盘、安装和拆旧换新。"
    "农业沿用 v2 的果实碰撞网格与留存检查。"
    "每次均给定目标实例与工位，抓取以外由任务脚本控制。"
    "该实验没有测模型自主识别、搜索或恢复能力，也不能单凭成功率相近断言同级等难。"
)


@contextmanager
def labels():
    names = dict(export.NAMES, K2="开架取肉罐", K3="推门取肉罐", I1="桌面搬灯入盘")
    with (patch.object(export, "NAMES", names), patch.object(export, "STAGES", dict(export.STAGES, tray="托盘对位")),
          patch.object(export.batch, "LAMPS", benchmark_v3.LAMPS)):
        yield


def main(argv=None):
    with labels(), patch.object(reports, "REVISION", REVISION), patch.object(reports, "__doc__", __doc__):
        return reports.main(argv, edition=benchmark_v3, default_seeds=benchmark_v3.SEEDS)


if __name__ == "__main__":
    sys.exit(main())
