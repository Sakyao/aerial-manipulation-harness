"""Matrix accounting, conservative resume and process isolation. No real Kit launch."""
from pathlib import Path

import pytest

from scripts.diagnostics import x650_handoff_matrix as m


def segment(eligible=True, grasp=True, full=False):
    return dict(eligible=eligible, status=("success" if grasp else "refused") if eligible else "not_entered",
                grasp=grasp if eligible else None, full_success=full, full_outcome="example")


def test_complete_matrix_distinguishes_eligibility_matching_and_delivery():
    rows = []
    for job in m.TARGETS:
        for target in m.TARGETS[job]:
            for seed in m.SEEDS:
                for method in m.STRATEGIES:
                    item = dict(job=job, target=target, seed=seed, strategy=method,
                                reference=segment(), matched=True, status="matched", launched=True)
                    if (job, target, seed) == ("A3", 3, 1505):
                        item.update(reference=segment(False), matched=False,
                                    status="reference_not_entered", launched=False)
                    else:
                        item["branch"] = segment(grasp=method=="repeat")
                    if (job, seed, method) == ("I3", 1502, "repeat"):
                        item.update(matched=False, status="entry_mismatch")
                    rows.append(item)
    report = m.summarize(rows)
    assert report["complete"] and report["verified_flights"] == 58 and report["joint_all_jobs"] == 8
    a3, i3 = (report["jobs"][j] for j in ("A3", "I3"))
    assert a3["joint_all_targets"] == i3["joint_all_targets"] == 9
    fruit = a3["targets"]["3"]
    assert fruit["methods"]["mask"]["coverage"] == .9
    assert fruit["methods"]["mask"]["matched_given_eligible"] == 1
    assert fruit["methods"]["repeat"]["reference_unavailable"] == 1
    assert fruit["joint"]["repeat"] == dict(n=9, stage_passed=9, stage_rate=1., full_passed=0, full_rate=0.)
    assert fruit["joint"]["grasp_discordant"] == dict(mask_only=0,repeat_only=9)
    assert a3["pooled"]["methods"]["mask"]["branch"]["n"] == 19
    assert i3["targets"]["2"]["methods"]["mask"]["matched"] == 10
    assert i3["targets"]["2"]["joint"]["mask"]["n"] == 9


@pytest.fixture
def fake(tmp_path, monkeypatch):
    launches = []
    monkeypatch.setattr(m.study, "_fingerprints", lambda _: {"build":"test"})

    def read(folder, cell=None):
        job, seed = (folder.parent if cell else folder).name.split("-")
        setup = dict(job=job, seed=int(seed), station_jitter=job=="I3")
        return dict(row=dict(setup=setup, video="verified", sha256={}, targets=[{}]*max(m.TARGETS[job])))

    def pick(episode, target):
        setup = episode["row"]["setup"]
        return segment(not (setup["job"] == "A3" and setup["seed"] == 1505 and target == 3))

    monkeypatch.setattr(m.audit, "read", read)
    monkeypatch.setattr(m.audit, "segment", pick)
    monkeypatch.setattr(m.audit, "compare", lambda src, peer, t: dict(
        reference=pick(src,t), branch=segment(grasp=False), matched=True, status="matched"))

    class Child:
        def __init__(self, command, **opts):
            assert {"--fast-control", "--arc-native", "--video"} <= set(command)
            assert ("--station-jitter" in command) == ("I3" in command)
            assert len(opts["pass_fds"]) == 2
            assert "--reference" not in command
            out = Path(command[command.index("--output")+1])
            out.mkdir()
            launches.append(out)
            self.pid = 100+len(launches)
            for f in ("states.npz","nmpc.csv","result.json"):
                (out/f).write_text(str(self.pid))
            self.rc = int("A3-1502" in str(out) and out.name == "target-2-mask")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            return self.rc

    monkeypatch.setattr(m.subprocess, "Popen", Child)
    for job in m.TARGETS:
        ref = tmp_path/job
        ref.mkdir()
        m._save(ref/"manifest.json", dict(jobs=[job], seeds=list(m.SEEDS), video="all",
                                         protocol=m.benchmark.protocol()))
    return launches


def start(tmp, job, seeds, name):
    return ["run", "--reference", str(tmp/job), "--job", job, "--seed", *map(str,seeds),
            "--arc-solver", str(tmp/"solver"), "--kit-root", str(tmp/"kit"), "--output", str(tmp/name)]


def check(tmp, names, out="review"):
    return m.main(["verify", "--reference", str(tmp/"A3"), str(tmp/"I3"),
                   "--input", *[str(tmp/n) for n in names], "--output", str(tmp/out)])


def test_shards_recheck_and_no_duplicate(tmp_path, fake):
    for job, seeds, name in (("A3",[1505],"a"), ("I3",[1501],"i"), ("A3",[1501],"b")):
        assert m.main(start(tmp_path,job,seeds,name)) == 0
    assert len(fake) == 8
    assert check(tmp_path,["a","b","i"]) == 0
    info = m.audit._raw(tmp_path/"review"/"summary.json")
    assert not info["complete"] and info["submitted_verified"] and info["unplanned"] == 50
    assert info["statuses"] == {"matched":8,"reference_not_entered":2}
    assert info["joint_seeds"] == [1501]
    with pytest.raises(ValueError, match="Duplicate"):
        check(tmp_path,["a","a"],"again")
    with pytest.raises(ValueError, match="fresh"):
        check(tmp_path,["a"])
    with pytest.raises(FileExistsError):
        m.main(start(tmp_path,"I3",[1501],"i"))


def test_resume_never_relaunches_failed_or_completed_and_rejects_changed_plan(tmp_path, fake):
    args = start(tmp_path,"A3",[1502],"batch")
    assert m.main(args)==1 and len(fake)==4
    assert m.main([*args,"--resume"])==1 and len(fake)==4
    assert check(tmp_path,["batch"]) == 1
    stats = m.audit._raw(tmp_path/"review"/"summary.json")
    assert stats["statuses"] == {"matched":3, "worker_failed":1}
    with pytest.raises(ValueError,match="registered"):
        m.main([*start(tmp_path,"A3",[1503],"batch"),"--resume"])


def test_first_incomplete_launch_is_preserved_unstarted_cells_continue(tmp_path, fake, monkeypatch):
    args = start(tmp_path,"A3",[1501,1503],"batch")
    original = m._launch

    def interrupt(plan, folder, cell, *other):
        if len(fake) == 1:
            m._paths(folder, cell)[1].write_text("started")
            raise KeyboardInterrupt
        original(plan, folder, cell, *other)

    monkeypatch.setattr(m, "_launch", interrupt)
    with pytest.raises(KeyboardInterrupt):
        m.main(args)
    assert check(tmp_path,["batch"]) == 1
    s = m.audit._raw(tmp_path/"review"/"summary.json")
    assert s["statuses"]=={"matched":1, "incomplete":1, "pending":6}
    monkeypatch.setattr(m, "_launch", original)
    assert m.main([*args,"--resume"]) == 1 and len(fake) == 7
    assert not any(p.name == "target-2-repeat" and p.parent.name=="A3-1501" for p in fake)


def test_video_policy_and_receipt_hashes_are_binding(tmp_path, fake):
    args = start(tmp_path,"I3",[1501],"i")
    assert m.main(args) == 0
    (fake[0]/"states.npz").write_text("altered")
    assert check(tmp_path,["i"]) == 1
    info = m.audit._raw(tmp_path/"review"/"summary.json")
    assert info["joint_all_jobs"]==0 and info["statuses"]["invalid_evidence"] == 1
    manifest = tmp_path/"I3"/"manifest.json"
    manifest.write_text(manifest.read_text().replace('"all"', '"first"'))
    with pytest.raises(ValueError,match="video"):
        m.main([*args,"--resume"])
