import json


def test_comparison_keeps_failures_in_count_and_separates_video(tmp_path, monkeypatch):
    from ambench_harness.x650 import compare_l1
    from ambench_harness.x650.delivery import TICKS

    def records(directory, seeds, controller):
        rows = {}
        for seed in seeds:
            row = dict(job="K1", controller=controller, viewpoint_tick=None,
                       finger_slew_from="reference", compensation_limit_n=6.,
                       viewpoint_mode="on_rejection", surface_profile="lid",
                       stages=dict(grasp=seed == 1), success=seed == 1)
            path = directory / str(seed)
            path.mkdir(parents=True, exist_ok=True)
            (path / "case.json").write_text(json.dumps(dict(seed=seed)))
            (path / "result.json").write_text(json.dumps(
                dict(ticks=TICKS, video_frames=1008) if seed == 1 else dict(ticks=0, video_frames=0)))
            rows[seed] = (path, row)
        return rows

    monkeypatch.setattr(compare_l1, "_records", records)
    result = compare_l1.compare(tmp_path / "linear", tmp_path / "arc", [1, 2])
    assert result["paired_unrecorded_full_motion_seeds"] == []
    for key in ("linear", "arc_nmpc"):
        assert result[key]["trials"] == 2
        assert result[key]["grasp"] == result[key]["delivery"] == 1
        assert "motion_ms" not in result[key]
