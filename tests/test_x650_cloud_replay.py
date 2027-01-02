"""A shortened flight and an incomplete copy have different meanings."""
import json
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import x650_benchmark as batch
from scripts.diagnostics import x650_cloud_replay as replay


def test_incomplete_copy_needs_evidence_and_cannot_be_replaced_by_another_view(tmp_path):
    file = tmp_path / "wrist_2.npz"
    with pytest.raises(ValueError, match="Missing exposure"):
        replay._resolve(file, None)
    original = tmp_path / "original" / file.name
    original.parent.mkdir()
    original.write_bytes(b"first camera frame")
    assert replay._resolve(file, dict(file=original)) == original
    file.write_bytes(b"another camera frame")
    with pytest.raises(ValueError, match="differs from original"):
        replay._resolve(file, dict(file=original))
    with pytest.raises(ValueError, match="unreached target"):
        replay._resolve(file, dict(file=None))


def test_archive_refusal_does_not_become_a_second_refusal_or_fake_third_frame(tmp_path, monkeypatch):
    # A different seed from the motivating recording. The third target is never observed.
    names = ["/World/a", "/World/b", "/World/c"]
    folder = tmp_path / "A3-7"
    folder.mkdir()
    case = dict(job="A3", seed=7, target=names[0], targets=names)
    (folder/"case.json").write_text(json.dumps(case))
    (folder/"scene.json").write_text("{}")
    observations = [dict(tick=0, target=names[0], mask_pixels=45),
                    dict(tick=8, target=names[1], mask_pixels=45, refusal="outline")]
    (folder/"observations.json").write_text(json.dumps(observations))
    np.savez(folder/"states.npz", t=np.arange(12)/120, cycle=[0]*6+[1]*6,
             phase=["pick","pick","carry","lower","open","retreat","return"]+["pick"]*5,
             segment=["align","close","across","lower","open","retreat","next_lane",
                      "survey","refused","refused","refused","refused"])
    for i in (1, 2):
        np.savez(folder/f"wrist_{i}.npz", frame=i)
    score = dict(cycles=[dict(target=names[0], start_tick=0, stop_tick=6,
                              stages={"grasp": True}, eligible_starts={}),
                         dict(target=names[1], start_tick=7, stop_tick=12,
                              stages={"grasp": False}, eligible_starts={})])
    receipt = dict(verified=True, success=False, outcome="no_grasp", score=score)
    monkeypatch.setattr(batch, "_manifest", lambda root: dict(jobs=["A3"], seeds=[7]))
    monkeypatch.setattr(batch, "_inspect", lambda *args: receipt)
    (folder/"boundary_1.json").write_text('{"outcome":"cycle_pending"}')
    monkeypatch.setattr(replay.side_stages.side_score, "score", lambda *a, **kw: dict(outcome="cycle_pending"))
    slots = replay._audit_source(folder, folder)
    policy = Mock(return_value=(None, "test_refusal"))
    monkeypatch.setattr(replay.side_policy, "cycle", policy)
    rows = list(replay.replay(None, folder, folder, "geometry", slots=slots))
    assert policy.call_count == 2
    assert [r["status"] for r in rows] == ["refused", "refused", "not_entered"]
    assert rows[2]["input"] is None and "sha256" not in rows[2]
    assert rows[2]["last_observed_index"] == 2 and rows[2]["reason"] == "outline"
    receipt.update(verified=False, error="incomplete")
    with pytest.raises(ValueError, match="Unverified source"):
        replay._audit_source(folder, folder)
