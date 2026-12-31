"""Verify the one-view contact-strip policy on the unchanged high fixture."""
from contextlib import contextmanager
from unittest.mock import patch

from ambench_harness.x650 import benchmark_robust, cloud_strips
from scripts import x650_high_report as high

REVISION = (high.REVISION + "本组采用平行接触带搜索。1501 至 1510 的历史观测曾用于开发，"
            "同种子对比只用于回归检查。整项成功以本批连续物理仿真记录为准。")


@contextmanager
def labels():
    with high.labels() as reports:
        paired = reports.paired
        names = {cloud_strips.POLICY: "几何搜索（平行接触带）", paired.BASELINE: paired.LABEL[paired.BASELINE]}
        with (patch.object(paired, "PRIMARY", cloud_strips.POLICY),
              patch.object(paired, "LABEL", names),
              patch.object(reports, "REVISION", REVISION),
              patch.object(reports, "__doc__", __doc__)):
            yield reports


def main(argv=None):
    with labels() as reports:
        return reports.main(argv, edition=benchmark_robust, default_seeds=benchmark_robust.SEEDS)


if __name__ == "__main__":
    raise SystemExit(main())
