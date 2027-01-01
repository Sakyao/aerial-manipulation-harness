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
    assert p.choose(a, stats, [(0, 0)]*2, 68, [(0, 0)]) == (0, "GPU-A")
    assert p.choose(a, stats, [(0, 0)]*2, 68, [(0, 0)]*2) is None
    a.gpu = [1]
    assert p.choose(a, stats, [(1, 0)]*4, 68) == (1, "GPU-B")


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
