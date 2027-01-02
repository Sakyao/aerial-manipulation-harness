import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import x650_parallel as p


def args(root):
    return ["--physics-device","cpu","--gpu","0","2","3","--per-gpu","3","--kit-roots",str(root/"k0"),str(root/"k1"),
            "--arc-solver",str(root),"--output",str(root/"out"),"--methods","geometry","mask",
            "--seed","1201","1202"]


def stats(ram=70, pressure=1, disk=16):
    return (ram,pressure,disk,{i:(str(i),23000) for i in range(4)})


def test_scheduler_admission():
    a = SimpleNamespace(per_gpu=3, gpu=[0,2,3], min_disk_gib=6)
    assert p.choose(a, stats(), [(2,50),(3,50)], 60) == (0,"0")
    assert p.choose(a, stats(ram=23), [(2,50)], 60) is None
    assert p.choose(a, stats(disk=5), [], 60) is None
    assert p.choose(a, stats(ram=40,pressure=40), [], 60) is None
    assert p.choose(a, stats(ram=65,pressure=20), [(2,0),(3,0)]*3, 60) == (0,"0")
    assert p.choose(a, stats(), [(i,0) for i in a.gpu]*3, 60) is None


def test_dry_run(tmp_path, capsys):
    assert p.main(args(tmp_path)+["--dry-run"]) == 0
    cells = json.loads(capsys.readouterr().out)["cells"]
    assert len(set(map(tuple,cells))) == 36 and cells[0][1].endswith("3")
    assert not list(tmp_path.iterdir())
    with pytest.raises(SystemExit):
        p.main(args(tmp_path)+["--gpu","0","0","--dry-run"])


def test_reuse_ordinary_failure_but_never_incomplete_evidence(tmp_path,monkeypatch):
    seen = []
    times = iter(range(100,5000,10))
    monkeypatch.setattr(p,"time",SimpleNamespace(sleep=lambda x:None,monotonic=lambda:next(times),strftime=lambda f:""))
    monkeypatch.setattr(p,"resources",lambda root:stats())

    def launch(cmd,env,**kw):
        assert "--video-all" in cmd and "--resume" not in cmd
        assert env["CUDA_VISIBLE_DEVICES"] in ("0","2","3")
        out = Path(cmd[cmd.index("--output")+1])
        assert out not in seen
        seen.append(out)
        (out/"logs").mkdir(parents=True)
        job,seed = out.name.split("-")
        data = dict(success=False,outcome="no_grasp",job=job,seed=int(seed),verified=True)
        p.batch._save(out/"manifest.json", {})
        p.batch._save(out/"logs"/(out.name+".exit.json"),dict(returncode=0))
        p.batch._save(out/"audit.json",dict(inputs=[str(out)],planned=1,checked=1,verified=True,
                       protocol=dict(version=p.benchmark.VERSIONS[out.parent.name]),jobs={job:[data]}))
        return SimpleNamespace(returncode=0,pid=1,poll=lambda:0)

    monkeypatch.setattr(p.subprocess,"Popen",launch)
    cmd = args(tmp_path)+["--jobs","K3"]
    assert p.main(cmd) == 0 and len(seen)==4
    assert p.main(cmd+["--resume"]) == 0 and len(seen)==4
    p.batch._save(seen[0]/"logs"/(seen[0].name+".exit.json"),dict(returncode=2))
    with pytest.raises(ValueError, match="Unverified"):
        p.main(cmd+["--resume"])
    assert len(seen)==4


def test_multi_queue_startup_and_peak_reservations():
    a = SimpleNamespace(per_gpu=5, gpu=[0], min_disk_gib=6)
    cards = p.Cards("0, GPU-A, 15000, 24564\n1, GPU-B, 23000, 49140")
    stats = (70, 1, 16, cards)
    held = [[-1, "GPU-A", 55], [-2, "GPU-B", 12], [p.os.getpid(), "GPU-A", 40]]
    assert p.other_workers(cards, held) == [(0, 55), (1, 12)]
    assert p.choose(a, stats, [], 60, p.other_workers(cards, held)) is None
    assert p.choose(a, stats, [], 68, [(0, 55), (0, 45)]) is None
    assert p.choose(a, stats, [(0, 0)]*2, 68) == (0, "GPU-A")
    assert p.choose(a, stats, [(0, 0)]*2, 68, [(0, 0)]) is None
    assert p.choose(a, stats, [(0, 0)]*2, 68, [(0, 0)]*2) is None
    a.gpu = [1]
    assert p.choose(a, stats, [(1, 0)]*4, 68) == (1, "GPU-B")


def test_delayed_physx_reservation_is_shared_across_launchers():
    a = SimpleNamespace(per_gpu=5, gpu=[0], min_disk_gib=6)
    cards = p.Cards("0, GPU-A, 11101, 24564")
    sample = (65, 0, 24, cards)
    # One busy card still has room for a second process, but another queue
    # has an unobserved initial allocation more than 30 seconds after launch.
    assert p.choose(a, sample, [(0, 0)], 120, [(0, 85)]) is None
    assert p.choose(a, sample, [(0, 0)], 150, [(0, 85)]) == (0, "GPU-A")
    cards[0] = ("GPU-A", p.START_FREE_MIB - 1)
    assert p.choose(a, sample, [], 160) is None


def test_start_slot_held_until_child_exit(tmp_path):
    directory = tmp_path/"leases"
    with p.admission(directory) as (held, lease):
        assert not held
        json.dump([12, "GPU-X", 123], lease)
        lease.flush()
        proc = p.subprocess.Popen([p.sys.executable, "-c", "import sys; sys.stdin.read()"],
                                  stdin=p.subprocess.PIPE, pass_fds=(lease.fileno(),))
    try:
        with p.admission(directory) as (held, slot):
            assert held == [[12, "GPU-X", 123]]
            assert slot.name != lease.name
    finally:
        proc.communicate(timeout=5)
    with p.admission(directory) as (held, _):
        assert not held


def model_args(root):
    return dict(root=root, preferred=3, simulators=[0, 1, 2], directory=root/"leases",
                min_free_mib=19500, min_ram_gib=30, min_disk_gib=12)


def test_swapping_an_occupied_model_card_preserves_reservations(tmp_path, monkeypatch):
    cards = p.Cards("0, GPU-A, 24063, 24564\n1, GPU-B, 13830, 24564\n"
                    "2, GPU-C, 13829, 24564\n3, GPU-D, 18883, 24564")
    observed = (95, 0, 27, cards)
    monkeypatch.setattr(p, "resources", lambda _: observed)
    options = model_args(tmp_path)
    with pytest.raises(ValueError, match="18883"):
        with p.model_slot(**options):
            pytest.fail("A pinned model cannot move to another GPU")
    with p.model_slot(**options, allow_swap=True) as placement:
        assert placement == (0, "GPU-A", [3, 1, 2])
        assert options["simulators"] == [0, 1, 2]
        # Check a fresh reservation even before the model appears in nvidia-smi.
        with p.admission(options["directory"]) as (held, _):
            assert p.reserved_models(held) == {"GPU-A"} and not p.other_workers(cards, held)
            args0 = SimpleNamespace(per_gpu=3, gpu=[0], min_disk_gib=12)
            assert p.choose(args0, observed, [], 60, model_devices=p.reserved_models(held)) is None
        with pytest.raises(ValueError, match="No model slot"):
            with p.model_slot(**options, allow_swap=True):
                pytest.fail("Duplicate model load")
    with p.admission(options["directory"]) as (held, _):
        assert not held


def test_preference_pool_and_active_worker_are_respected(tmp_path, monkeypatch):
    options = model_args(tmp_path)
    cards = {0:("zero", 23000), 1:("one", 22000), 2:("two", 24000), 3:("three", 19500)}
    monkeypatch.setattr(p, "resources", lambda _: (30, 0, 12, cards))
    options.update(allow_swap=True, simulators=[0, 1])
    with p.model_slot(**options) as placement:
        assert placement == (3, "three", [0, 1])
    cards[3] = ("three", 19499)
    with p.admission(options["directory"]) as (_, worker):
        json.dump([-1, "zero", 50], worker)
        worker.flush()
        fd = p.os.dup(worker.fileno())
    try:
        with p.model_slot(**options) as placement:
            assert placement == (1, "one", [0, 3])
    finally:
        p.os.close(fd)
    with pytest.raises(ValueError, match="Unknown GPU"):
        with p.model_slot(**dict(options, preferred=4)):
            pytest.fail("Never substitute an unregistered GPU")


@pytest.mark.parametrize("field,bad", [("ram", 29), ("disk", 11)])
def test_wait_for_resources_is_bounded_and_does_not_overrule_limits(tmp_path, monkeypatch, field, bad):
    clock = [0.]
    calls = []
    monkeypatch.setattr(p, "time", SimpleNamespace(monotonic=lambda: clock[0],
                       sleep=lambda seconds: clock.__setitem__(0, clock[0]+seconds)))
    def current(_):
        calls.append(clock[0])
        return stats(**{field:bad})
    monkeypatch.setattr(p, "resources", current)
    with pytest.raises(ValueError, match="No model slot"):
        with p.model_slot(**model_args(tmp_path), wait_s=7., allow_swap=True):
            pytest.fail("Should time out before starting")
    assert clock[0] == 7. and calls == [0., 5., 7.]
    monkeypatch.setattr(p, "resources", lambda _: stats(ram=29 if clock[0] < 10 else 36))
    with p.model_slot(**model_args(tmp_path), wait_s=6.) as placement:
        assert clock[0] == 12. and placement[0] == 3
