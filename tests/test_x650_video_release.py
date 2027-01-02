"""No simulator or network. The packaging fixture substitutes only the canonical episode replay."""
from hashlib import sha256
import json
import re

import numpy as np
import pytest

from scripts.diagnostics import x650_video_release as release
from test_x650_report import archive


def test_measured_shard_labels_retain_only_published_primary_sources():
    for zone in ("K", "A", "A3", "I"):
        assert re.fullmatch(release.SHARD, f"geometry-{zone}-1501-1510")
        assert not re.fullmatch(release.SHARD, f"mask-{zone}-1501-1510")
        assert not re.fullmatch(release.SHARD, f"repair-geometry-{zone}-1501-1510")


def dump(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf8")


def synthetic(root, job, seed):
    folder = root/f"{job}-{seed}"
    folder.mkdir()
    objects = [f"/World/object_{i}" for i in range(release.export.TARGETS[job])]
    case = dict(job=job, seed=seed, target=objects[0], targets=objects)
    dump(folder/"case.json", case)
    success = job != "K2" or seed > 1502
    outcome = release.SUCCESS[job] if success else "placement_not_stable"
    steps = 11
    raw = dict(job=job, seed=seed, ticks=steps, seconds=steps/120, hz=120, video_fps=24, video_frames=3,
               engine="isaac_lab_physx", controller="arc_nmpc", fast_control=True, retries=0, success=success,
               outcome=outcome, nmpc=dict(solves=120+steps, failures=0, interface="native"),
               observation_count=1, **release.benchmark._labels("geometry"),
               perception=release.benchmark.cloud_execution.PERCEPTION,
               edition_evidence={"edition":release.benchmark.VERSIONS["geometry"]})
    (root/"logs").mkdir(exist_ok=True)
    dump(release.batch._files(root, folder.name)[2], {"returncode":0})
    dump(folder/"result.json", raw)
    (folder/"overview.mp4").write_bytes(b"fixture-"+folder.name.encode())
    (folder/"video_ticks.csv").write_text("physics_tick\n0\n5\n10\n")
    t = np.arange(steps)/120
    score = dict(success=success, outcome=outcome)
    stages = dict.fromkeys(release.export.STANDARD, True)
    if release.batch.top_entry(job):
        for name in ("states.csv", "flight.csv"):
            np.savetxt(folder/name, t, header="t", comments="")
        score.update(stages=stages, audit_passed=True)
    else:
        cycles, frames = [], []
        phase = np.full(steps, "carry", dtype="U6")
        index = np.zeros(steps, dtype=int)
        for i, target in enumerate(release.export.side_plan.targets(case)):
            tick = 3*i
            frames.append(dict(target=target, tick=tick))
            phase[tick] = "pick"
            index[tick:] = i
            cycles.append(dict(target=target, start_tick=tick, success=success, stages=dict(stages, place=success)))
        dump(folder/"observations.json", frames)
        np.savez(folder/"states.npz", phase=phase, cycle=index, t=t)
        if job in release.batch.LAMPS:
            score.update(stages=dict(new_grasp=True, insert=True, new_release=True, new_retreat=True,
                                     old_grasp=True, recycle=True, old_release=True, old_retreat=True))
        else:
            score.update(cycles=cycles, access={"opening_m": .45})
    for name in release._evidence(folder, job, seed):
        if not (folder/name).exists():
            (folder/name).write_bytes(b"fixture")
    return dict(job=job, seed=seed, score=score, success=success, outcome=outcome, video="verified")


@pytest.fixture
def main_shard(tmp_path, monkeypatch):
    replies = {}

    def replay(folder, job, seed, video):
        assert video is True and folder.name == f"{job}-{seed}"
        return replies[job, seed]

    monkeypatch.setattr(release.batch, "_replay", replay)
    folder = tmp_path/"originals"
    folder.mkdir()
    tasks, seeds = release.export.JOBS, release.export.SEEDS
    dump(folder/"manifest.json", dict(protocol=release.batch.PROTOCOL, jobs=tasks, seeds=seeds, video="all"))
    audit = dict(inputs=[str(folder)], verified=True, checked=90, planned=90, errors=[],
                 jobs={j: [] for j in tasks}, seeds=seeds, protocol=release.batch.PROTOCOL)
    for job, seed in release.export.GRID:
        result = replies[job, seed] = synthetic(folder, job, seed)
        episode, log, _ = release.batch._files(folder, f"{job}-{seed}")
        audit["jobs"][job].append(dict(result, directory=str(episode), log=str(log), verified=True,
                                       status="verified", video_requested=True))
    dump(folder/"audit.json", audit)
    return folder


def refresh(root):
    (root/"SHA256SUMS").write_text(release._sums(root, release._inventory(root)-{"SHA256SUMS"}))


def test_release_relocatable_from_full_matrix_and_source_comparison(tmp_path, main_shard):
    moved = tmp_path/"archive"/main_shard.name
    moved.parent.mkdir()
    main_shard.rename(moved)
    dest = tmp_path/"deliverable"
    assert release.main(["build", "--input", str(moved), "--output", str(dest)]) == 0
    manifest = release.export._load(dest/"manifest.json")
    assert len(manifest["ledger"]) == 90
    assert str(tmp_path) not in release._json(manifest)
    expected = [f"{j}-{1503 if j == 'K2' else 1501}.mp4" for j in release.export.JOBS]
    assert [r["file"] for r in manifest["clips"]] == expected
    for record in manifest["clips"]:
        video = dest/record["file"]
        original = moved/record["source_video"]
        assert video.read_bytes() == original.read_bytes() and not video.samefile(original)
        assert record["sha256"] == sha256(original.read_bytes()).hexdigest()
        assert record["last_frame_tick"] == record["last_action_tick"] == 10
        assert record["video_frames"] == 3 and record["nominal_playback_s"] == 3/24
    assert (dest/"evidence/K1-1501/wrist.npz").is_file()
    assert (dest/"evidence/A3-1501/wrist_2.npz").is_file()
    assert (dest/"evidence/I3-1501/wrist_2.npz").is_file()
    lines = (dest/"SHA256SUMS").read_text().splitlines()
    assert len(lines) == len(release._inventory(dest))-1
    for line in lines:
        digest, name = line.split("  ")
        assert digest == sha256((dest/name).read_bytes()).hexdigest()
    renamed = moved.rename(tmp_path/"renamed")
    assert release.main(["verify", "--input", str(dest)]) == 0
    assert release.main(["verify", "--input", str(dest), "--source", str(renamed),
                         "--map-root", str(main_shard), str(renamed)]) == 0
    (renamed/"K2-1503/overview.mp4").write_bytes(b"other")
    with pytest.raises(ValueError, match="Original main matrix"):
        release.verify(dest, [renamed], [(main_shard, renamed)])
    with pytest.raises(ValueError, match="new video directory"):
        release.build([renamed], dest)


def test_four_shards_preserve_archived_labels_even_after_renaming(tmp_path, main_shard):
    original = release.export._load(main_shard/"audit.json")
    plan = release.export._load(main_shard/"manifest.json")
    inputs, pairs = [], []
    for label, jobs in [("K", ["K1","K2","K3"]), ("A", ["A1","A2"]), ("A3", ["A3"]), ("I", ["I1","I2","I3"])]:
        old = tmp_path/f"geometry-{label}-1501-1510"
        local = tmp_path/label
        local.mkdir()
        (local/"logs").mkdir()
        records = {j:original["jobs"][j] for j in jobs}
        for job, rows in records.items():
            for r in rows:
                name = f"{job}-{r['seed']}"
                (main_shard/name).rename(local/name)
                release.batch._files(main_shard, name)[2].rename(release.batch._files(local, name)[2])
                folder, log, _ = release.batch._files(old, name)
                r.update(directory=str(folder), log=str(log))
        n = len(jobs)*10
        dump(local/"audit.json", dict(original, jobs=records, inputs=[str(old)], planned=n, checked=n))
        dump(local/"manifest.json", dict(plan, jobs=jobs))
        inputs.append(local)
        pairs.append((old,local))
    dest = tmp_path/"delivery"
    release.build(inputs, dest, pairs)
    with pytest.raises(ValueError, match="Duplicate"):
        release._plan(inputs + inputs[:1], pairs)
    assert release.verify(dest, list(reversed(inputs)), pairs)
    clips = release.export._load(dest/"manifest.json")["clips"]
    assert {r["source"]["shard"] for r in clips} == {old.name for old,_ in pairs}


def test_bad_provenance_and_incomplete_records_block_publication(main_shard, tmp_path):
    root = tmp_path/"output"
    audit = release.export._load(main_shard/"audit.json")
    for bad in (dict(audit, verified=False, checked=89),
                dict(audit, protocol=dict(audit["protocol"], version="x650-nine-midpoint"))):
        dump(main_shard/"audit.json", bad)
        with pytest.raises(ValueError):
            release.build([main_shard], root)
    audit["jobs"]["A2"][-1]["success"] = False
    dump(main_shard/"audit.json", audit)
    with pytest.raises(ValueError, match="audit.success"):
        release.build([main_shard], root)
    assert not root.exists()


def test_earliest_success_cannot_be_replaced_with_a_later_video(tmp_path, main_shard):
    dest = tmp_path/"output"
    bad = main_shard/"K2-1501/result.json"
    result = release.export._load(bad)
    dump(bad, dict(result, physics_study="modified"))
    with pytest.raises(ValueError, match="Unexpected control"):
        release.build([main_shard], dest)
    dump(bad, result)
    (main_shard/"K2-1503/overview.mp4").unlink()
    with pytest.raises(ValueError, match="Missing or linked"):
        release.build([main_shard], dest)
    assert not dest.exists()


def test_failed_private_replay_cannot_publish(tmp_path, main_shard, monkeypatch):
    replay = release.batch._replay

    def reject_private_copy(folder, *args):
        if folder.parent != main_shard:
            raise ValueError("private replay failed")
        return replay(folder, *args)

    monkeypatch.setattr(release.batch, "_replay", reject_private_copy)
    dest = tmp_path/"output"
    with pytest.raises(ValueError, match="private replay failed"):
        release.build([main_shard], dest)
    assert not dest.exists() and not list(tmp_path.glob(".x650-release-*"))


def test_verify_rejects_edits_rehashed_changes_and_unlisted_files(tmp_path, main_shard):
    dest = tmp_path/"delivery"
    release.build([main_shard], dest)
    file = dest/"K2-1503.mp4"
    original = file.read_bytes()
    file.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="checksum mismatch"):
        release.verify(dest)
    refresh(dest)
    with pytest.raises(ValueError, match="metadata differs"):
        release.verify(dest)
    file.write_bytes(original)
    extra = dest/"extra.txt"
    extra.write_text("unlisted")
    refresh(dest)
    with pytest.raises(ValueError, match="Unlisted"):
        release.verify(dest)
    extra.unlink()
    extra.symlink_to(file)
    with pytest.raises(ValueError, match="Links"):
        release.verify(dest)
    extra.unlink()
    log = dest/"evidence/K1-1501/video_ticks.csv"
    log.write_text("physics_tick\n0\n5\n5\n")
    refresh(dest)
    with pytest.raises(ValueError, match="video tick"):
        release.verify(dest)


def test_ledger_requires_complete_unique_successes():
    source = dict(audit_sha256="a"*64, manifest_sha256="b"*64)
    rows = [dict(job=j, seed=s, success=j!="I3", source=source) for j,s in release.export.GRID]
    with pytest.raises(ValueError, match="lacks a successful"):
        release._selection(rows)
    rows[-1]["success"] = True
    assert release._selection(rows)["I3"]["seed"] == 1510
    with pytest.raises(ValueError, match="exactly one"):
        release._selection(rows[1:]+rows[-1:])
    rows[-1]["source"] = dict(source, shard="../../foo")
    with pytest.raises(ValueError, match="Invalid provenance"):
        release._selection(rows)


def test_detects_state_clock_jumps_and_missing_solver_steps(tmp_path):
    data = dict(job="I3", ticks=13, hz=120, seconds=13/120, video_frames=3, video_fps=24,
                nmpc=dict(failures=0, solves=133))
    (tmp_path/"video_ticks.csv").write_text("physics_tick\n0\n5\n10\n")
    t = np.arange(13)/120
    np.savez(tmp_path/"states.npz", t=t)
    summary = release._clock(tmp_path, data)
    assert summary["last_frame_tick"] == 10 and summary["action_ticks_after_last_frame"] == 2
    assert summary["action_seconds"] == 13/120 and summary["last_state_s"] == 12/120
    with pytest.raises(ValueError, match="control timeline"):
        release._clock(tmp_path, dict(data, nmpc=dict(failures=0, solves=132)))
    t[8] = t[7]
    np.savez(tmp_path/"states.npz", t=t)
    with pytest.raises(ValueError, match="action sample time"):
        release._clock(tmp_path, data)
    t = np.arange(13)/120
    np.savetxt(tmp_path/"states.csv", t[:-1], header="t", comments="")
    np.savetxt(tmp_path/"flight.csv", t, header="t", comments="")
    with pytest.raises(ValueError, match="action sample time"):
        release._clock(tmp_path, dict(data, job="K1"))


@pytest.mark.parametrize("count,fps", [(3,24), (2,24), (3,12)])
def test_actual_ffmpeg_decode_rejects_missing_frames_and_wrong_presentation_clock(tmp_path, count, fps):
    ffmpeg = pytest.importorskip("imageio_ffmpeg")
    writer = ffmpeg.write_frames(str(tmp_path/"overview.mp4"), (16,16), fps=fps, codec="libx264",
                                 ffmpeg_log_level="error", output_params=["-threads","1"])
    writer.send(None)
    try:
        for i in range(count):
            writer.send(bytes([i*90])*(16*16*3))
    finally:
        writer.close()
    (tmp_path/"video_ticks.csv").write_text("physics_tick\n0\n5\n10\n")
    if (count,fps) == (3,24):
        release.batch.check_l1._video(tmp_path,11)
    else:
        with pytest.raises(ValueError, match="frame numbers and PTS"):
            release.batch.check_l1._video(tmp_path,11)


@pytest.fixture
def checked_main(archive, monkeypatch, request):
    """Add clocks and mock videos to the report fixture. Keep the scene evidence checks."""
    root = archive("geometry")
    inspect = release.batch._replay
    calls = []

    def replay(folder, job, seed, video):
        calls.append((folder.parent == root, job, seed))
        assert video
        return inspect(root/folder.name, job, seed, video)

    monkeypatch.setattr(release.batch, "_replay", replay)
    audit = release.export._load(root/"audit.json")
    for job, rows in audit["jobs"].items():
        for row in rows:
            seed = row["seed"]
            dest = root/f"{job}-{seed}"
            raw = release.export._load(dest/"result.json")
            checked = release.batch._check_record(dest, job, seed, True)
            passed = job != "K2" or seed >= getattr(request, "param", 1503)
            for item in [raw, row, row["score"], checked, checked["score"]]:
                item.update(success=passed, outcome=release.SUCCESS[job] if passed else "placement_not_stable")
                if not passed and "cycles" in item:
                    item["cycles"][0]["success"] = item["cycles"][0]["stages"]["place"] = False
            if release.batch.top_entry(job):
                n = 11
                for name in ("states.csv","flight.csv"):
                    np.savetxt(dest/name, np.arange(n)/120, header="t", comments="")
            else:
                with np.load(dest/"states.npz") as series:
                    states = dict(series)
                n = len(states["phase"])
                np.savez(dest/"states.npz", **states, t=np.arange(n)/120)
            ticks = np.arange(0,n,5)
            np.savetxt(dest/"video_ticks.csv", ticks, fmt="%d", header="physics_tick", comments="")
            raw.update(ticks=n, seconds=n/120, video_frames=len(ticks), video_fps=24,
                       nmpc=dict(failures=0, solves=120+n, interface="native"))
            dump(dest/"result.json",raw)
            (dest/"overview.mp4").write_bytes(b"original-"+dest.name.encode())
            for name in release._evidence(dest,job,seed):
                if not (dest/name).exists():
                    (dest/name).write_bytes(b"fixture")
    dump(root/"audit.json",audit)
    return root, calls


def test_measured_rechecks_full_matrix_and_selected_evidence_separately(tmp_path, checked_main):
    root, calls = checked_main
    dest = tmp_path/"videos"
    original = release.export.GRID, release.export.SEEDS, release.batch.PROTOCOL, release.batch._replay
    assert release.main(["build","--input",str(root),"--output",str(dest)]) == 0
    matrix = [(True,j,s) for j in release.export.JOBS for s in range(1501,1511)]
    selected = [(False,j,1503 if j == "K2" else 1501) for j in release.export.JOBS]
    assert calls == matrix+selected
    calls.clear()
    manifest = release.export._load(dest/"manifest.json")
    assert manifest["format"] == "x650-success-originals" and manifest["protocol"]["version"] == "x650-nine-measured"
    assert [r["file"] for r in manifest["clips"]] == [f"{j}-{s}.mp4" for _,j,s in selected]
    for r in manifest["clips"]:
        assert (dest/r["file"]).read_bytes() == (root/r["source_video"]).read_bytes()
    for name in ["K2-1503/case.json","K2-1503/K2_native_1503.usda","I2-1501/high-lamp-I2-1501.json",
                 "I2-1501/high-lamp-I2-1501.usda","A3-1501/A3_native_1501.usda"]:
        assert (dest/"evidence"/name).read_bytes() == (root/name).read_bytes()
    note = (dest/"README.md").read_text()
    assert "verify --input" in note and "1501 至 1510" in note
    assert release.main(["verify","--input",str(dest)]) == 0
    assert calls == selected
    calls.clear()
    assert release.verify(dest,[root])
    assert calls == selected+matrix
    dump(dest/"manifest.json", dict(manifest, format="wrong-protocol"))
    refresh(dest)
    with pytest.raises(ValueError,match="Unexpected video package version"):
        release.verify(dest)
    dump(dest/"manifest.json", manifest)
    refresh(dest)
    for file in ["A3-1501/A3_native_1501.usda","I3-1501/high-lamp-I3-1501.usda","K2-1503/case.json"]:
        field = dest/"evidence"/file
        field.write_bytes(b"#usda 1.0\nchanged" if field.suffix == ".usda" else b"{}")
        refresh(dest)
        with pytest.raises((ValueError,KeyError)):
            release.verify(dest)
        field.write_bytes((root/file).read_bytes())
    assert (release.export.GRID,release.export.SEEDS,release.batch.PROTOCOL,release.batch._replay) == original


def test_measured_blocks_wrong_arm_mixed_policies_and_absent_original(tmp_path, checked_main):
    root, _ = checked_main
    dest = tmp_path/"videos"
    saved = release.export.GRID, release.export.SEEDS, release.batch.PROTOCOL, release.batch._replay
    raw = root/"K2-1501/result.json"  # A failed, unselected row must still be checked.
    data = release.export._load(raw)
    for bad in [dict(data,edition="x650-nine-midpoint"),dict(data,proposal_method="mask_midpoint_v1")]:
        dump(raw,bad)
        with pytest.raises(ValueError,match="Unexpected policy|Expected measured|proposal method"):
            release.build([root],dest)
    dump(raw,data)
    (root/"K2-1503/overview.mp4").unlink()
    with pytest.raises(ValueError,match="Missing or linked"):
        release.build([root],dest)
    assert not dest.exists()
    assert (release.export.GRID,release.export.SEEDS,release.batch.PROTOCOL,release.batch._replay) == saved


def test_measured_rejects_mask_archive_and_nonstandard_seed_plans(tmp_path, archive):
    dest = tmp_path/"videos"
    for source in [archive("mask",method="mask",jobs=["K2"],seeds=[1501]),
                   archive("outsider",jobs=["K2"],seeds=[1701]),
                   archive("partial",jobs=["K2"],seeds=[1501])]:
        with pytest.raises(ValueError,match="protocol|1501–1510|Missing|Incomplete|all nine"):
            release.build([source],dest)
    assert not dest.exists()


@pytest.mark.parametrize("checked_main",[1511],indirect=True)
def test_measured_names_job_and_failure_counts_when_no_delivery_succeeds(tmp_path, checked_main):
    root, _ = checked_main
    dest = tmp_path/"videos"
    with pytest.raises(ValueError,match="K2.*placement_not_stable.*10"):
        release.build([root],dest)
    assert not dest.exists()
