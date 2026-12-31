import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import x650_demo

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("job", [f"{a}{b}" for a in "KAI" for b in (1,2,3)])
def test_example_entry_is_standalone_and_never_retries(tmp_path, job):
    script = ROOT/"scripts"/"experts"/"x650"/(job+".sh")
    data = subprocess.check_output(["bash", script, "--kit-root", "isolated kit", "--output", "fresh",
             "--arc-solver", "arc", "--dry-run"], text=True, cwd=tmp_path,
             env=dict(os.environ, ISAACLAB_PYTHON=sys.executable))
    info = json.loads(data)
    args = info["command"]
    assert info["job"] == job and info["retries"] == 0
    assert info["method"] == "geometry" and info["seed"] == 1501
    assert args[1:9] == ["-m", "ambench_harness.x650.benchmark", "geometry", "run",
                         "--jobs", job, "--seed", "1501"]
    assert "--video-all" in args and "--resume" not in args
    assert Path(args[args.index("--kit-root")+1]) == tmp_path/"isolated kit"
    assert not (tmp_path/"fresh").exists()


@pytest.mark.parametrize("kind", ["failure", "refusal", "success", "infra"])
def test_demo_returns_actual_outcome(monkeypatch, tmp_path, kind):
    folder = tmp_path/"run"
    def fake(args, **kwargs):
        assert args[args.index("--seed")+1] == "405"
        if kind != "infra":
            folder.mkdir()
            row = dict(verified=True, seed=405, success=kind=="success", outcome=kind,
                       video="not_recorded" if kind=="refusal" else "verified")
            (folder/"audit.json").write_text(json.dumps(dict(verified=True, jobs=dict(K1=[row]))))
        return subprocess.CompletedProcess(args, int(kind=="infra"))
    monkeypatch.setattr(subprocess, "run", fake)
    rc = x650_demo.main(["K1", "--kit-root", str(tmp_path/"kit"), "--output", str(folder),
                         "--arc-solver", str(tmp_path), "--seed", "405"])
    assert rc == dict(success=0, failure=3, refusal=3, infra=1)[kind]


def test_existing_output_and_overlapping_paths_blocked(tmp_path):
    for kit, out in [(tmp_path/"cache", tmp_path), (tmp_path/"test", tmp_path/"test"/"a")]:
        with pytest.raises(SystemExit):
            x650_demo.main(["K3", "--kit-root", str(kit), "--output", str(out),
                            "--arc-solver", str(tmp_path), "--dry-run"])
