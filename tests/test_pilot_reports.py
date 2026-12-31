import json

import pytest

from scripts import refresh_work_order_pilot as refresh


def test_refresh_preserves_last_good_snapshot_if_exports_shrink(tmp_path, monkeypatch):
    (tmp_path/"seed-201").mkdir()
    (tmp_path/"seed-201"/"manifest.json").write_text("{}")
    counts = iter([2, 4, 3])

    def run(cmd, **kwargs):
        if "--output-dir" in cmd:
            target = cmd[-1]
            target.mkdir(parents=True)
            (target/"audit.json").write_text(json.dumps(
                dict(scored=next(counts), task_catalogue="same", seeds=[201], methods=["geometry", "ggcnn"])))

    monkeypatch.setattr(refresh.subprocess, "run", run)
    for _ in range(2):
        refresh.publish(tmp_path, tmp_path, [201])
    link = tmp_path/"snapshots"/"latest"
    assert json.loads((link/"audit.json").read_text())["scored"] == 4
    with pytest.raises(ValueError, match="lose results"):
        refresh.publish(tmp_path, tmp_path, [201])
    assert json.loads((link/"audit.json").read_text())["scored"] == 4


def test_no_manifests_is_not_a_report(tmp_path):
    with pytest.raises(ValueError, match="No manifests"):
        refresh.publish(tmp_path, tmp_path, [201])
