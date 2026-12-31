"""No simulator, solver, hardware or model is required for preflight tests."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

from scripts import x650_doctor as doctor


def test_source_assets_and_task_specific_inventory():
    assert doctor._meshes(doctor.ROOT) and doctor._textures(doctor.ROOT)
    assert all(not list(doctor._assets(j)) for j in ("I1","I2","I3"))
    assert any("manipulation_room.usda" in f for _, f in doctor._assets("K1"))
    assert all("cabinet_can" not in f for _, f in doctor._assets("K1"))
    assert set(doctor._assets("K2")) == set(doctor._assets("K3"))
    assert all(any("lemon_01.usd" in f for _, f in doctor._assets(j)) for j in ("A1","A2","A3"))


def test_static_checks_do_not_execute_modules_or_ffmpeg(tmp_path, monkeypatch):
    marker = tmp_path/"executed"
    module = tmp_path/"dummy_reader"
    module.mkdir()
    (module/"__init__.py").write_text(f"open({str(marker)!r}, 'w').close()")
    binary = tmp_path/"probe"
    binary.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    binary.chmod(0o700)
    monkeypatch.syspath_prepend(str(tmp_path))
    assert doctor._local_package("dummy_reader", module)
    assert not doctor._local_package("dummy_reader", tmp_path/"other")
    assert doctor._ffmpeg({"IMAGEIO_FFMPEG_EXE":str(binary)})
    assert not marker.exists() and "dummy_reader" not in sys.modules


def test_failed_paths_are_redacted_and_no_cache_created(tmp_path, monkeypatch, capsys):
    missing = str(tmp_path/"do-not-print")
    for key in ("X650_ARC_BUILD","ACADOS_SOURCE_DIR","AMBENCH_OBJECTS","AMBENCH_ASSET_CACHE",
                "AIRVLA_ROOT","IMAGEIO_FFMPEG_EXE","X650_VLM_MODEL"):
        monkeypatch.setenv(key, missing)
    assert doctor.main(["--profile","sim","--jobs","K2","--json"]) == 1
    text = capsys.readouterr().out
    data = json.loads(text)
    assert missing not in text and data["static_only"] and not data["ok"]
    assert not data["checks"]["FFmpeg executable"] and not data["checks"]["X650_ARC_BUILD native SQP_RTI"]
    assert data["edition"] == "v5" and "cabinet_can" not in text and "AIRVLA_ROOT" in text
    assert "lemon" not in text
    assert doctor.main(["--profile","sim","--edition","v1","--jobs","K2","--json"]) == 1
    text = capsys.readouterr().out
    assert missing not in text and "cabinet_can" in text and "lemon" not in text and "AIRVLA_ROOT" not in text
    assert not list(tmp_path.iterdir())
    with pytest.raises(SystemExit):
        doctor.main(["--profile",missing])
    assert missing not in capsys.readouterr().err


def test_external_entries_match_scene_lookup_and_enable_no_execution(tmp_path):
    env = {k:str(tmp_path/k) for k in ("AMBENCH_ASSET_CACHE","AIRVLA_ROOT","AMBENCH_OBJECTS")}
    for name, path in doctor._assets("A1"):
        entry = Path(env[name])/path
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text("dummy")
    result = doctor.check("sim", ["A3","K1","I2"], env=env)
    assert not result["ok"]
    assert all(result["checks"][name+"/"+path] for name,path in doctor._assets("A3"))
    assert all(not result["checks"][name+"/"+path] for name,path in doctor._assets("K1"))


def test_v2_asset_pins_match_the_actual_workers():
    from ambench_harness.x650 import benchmark_v2, can_study

    layers = {str(benchmark_v2.LEMON_DIR/name): sha for name, sha in benchmark_v2.LEMON_LAYERS.items()}
    assert len(layers) == 4
    assert doctor.V2_SHA256 == {"cabinet_can/can.usd": can_study.ASSET_SHA256, **layers}
    for job in ("A1", "A2", "A3"):
        assert set(layers) <= {rel for _, rel in doctor._assets(job, "v2")}


def test_v2_detects_missing_or_changed_layers_and_expands_home(tmp_path, monkeypatch):
    from ambench_harness.x650 import benchmark_v2

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AMBENCH_ASSET_CACHE", "~/fruit")
    for _, rel in doctor._assets("A3", "v2"):
        path = tmp_path/"fruit"/rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(rel.encode())
        if rel in doctor.V2_SHA256:
            sha = hashlib.sha256(rel.encode()).hexdigest()
            monkeypatch.setitem(doctor.V2_SHA256, rel, sha)
            monkeypatch.setitem(benchmark_v2.LEMON_LAYERS, path.name, sha)
    folder = tmp_path/"fruit"/benchmark_v2.LEMON_DIR
    assert benchmark_v2._assets() == folder
    checks = doctor.check("sim", ["A1", "A3"], edition="v2")["checks"]
    assert all(ok for key, ok in checks.items() if key.startswith("AMBENCH_ASSET_CACHE"))
    assert sum(key.endswith(" SHA256") for key in checks) == 4
    (folder/"lemon_01_inst.usd").write_bytes(b"different layer")
    (folder/"lemon_01_base.usd").unlink()
    checks = doctor.check("sim", ["A2"], edition="v2")["checks"]
    prefix = "AMBENCH_ASSET_CACHE/"+doctor.LEMON_DIR+"/"
    assert checks[prefix+"lemon_01_inst.usd"]
    assert not checks[prefix+"lemon_01_inst.usd SHA256"]
    assert not checks[prefix+"lemon_01_base.usd"]
    assert checks[prefix+"lemon_01.usd SHA256"]
    assert not any(key.endswith(" SHA256") for key in doctor.check("sim", ["A1"])["checks"])


def test_v2_cli_checks_only_requested_assets_and_flags_missing_roots(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AMBENCH_OBJECTS", "relative/path")
    monkeypatch.setenv("X650_ARC_BUILD", "relative/build")
    assert doctor.main(["--profile", "sim", "--edition", "v2", "--jobs", "K3", "--demo", "--json"]) == 1
    text = capsys.readouterr().out
    report = json.loads(text)
    assert report["edition"] == "v2" and report["demo"] and "relative/" not in text and "lemon" not in text
    assert not report["checks"]["AMBENCH_OBJECTS directory"]
    assert not report["checks"]["X650_ARC_BUILD directory"]
    monkeypatch.setenv("AMBENCH_OBJECTS", str(tmp_path))
    can = tmp_path/"cabinet_can/can.usd"
    can.parent.mkdir()
    can.write_bytes(b"another model")
    checks = doctor.check("sim", ["K2"], edition="v2")["checks"]
    assert checks["AMBENCH_OBJECTS/cabinet_can/can.usd"]
    assert not checks["AMBENCH_OBJECTS/cabinet_can/can.usd SHA256"]
    assert not any(k.startswith("AMBENCH_") for k in doctor.check("sim", ["I1"], edition="v2")["checks"])
    with pytest.raises(SystemExit) as exc:
        doctor.main(["--profile", "tests", "--edition", "v2"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        doctor.main(["--profile", "arc", "--demo"])
    assert exc.value.code == 2


def test_detects_shadowed_scripts_package_without_loading_it(tmp_path, monkeypatch):
    package = tmp_path/"scripts"
    package.mkdir()
    (package/"__init__.py").write_text("raise RuntimeError('must not import')")
    (package/"x650_benchmark.py").write_text("raise RuntimeError('must not import')")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert not doctor._local_batch(doctor.ROOT)


def test_review_rejects_replacement_stale_hashes_and_directory_links(tmp_path):
    root = tmp_path/"release"
    names = ["REVIEW.md","REVIEW.json",*doctor.CORE]
    checksum = hashlib.sha256(b"source").hexdigest()
    for name in names:
        path = root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"source")
    sums = root/"SHA256SUMS"
    original = "".join(f"{checksum}  {name}\n" for name in names)
    sums.write_text(original)
    assert doctor._integrity(root)
    for invalid in ("REVIEW.md","../other","sub/../name","/external","link/data"):
        sums.write_text(original+f"{checksum}  {invalid}\n")
        assert not doctor._integrity(root)
    sums.write_text(original)
    (root/"REVIEW.md").write_text("changed")
    assert not doctor._integrity(root)
    (root/"REVIEW.md").write_text("source")
    (root/"scripts").rename(tmp_path/"replaced")
    (root/"scripts").symlink_to(tmp_path/"replaced",target_is_directory=True)
    assert not doctor._integrity(root)


def _mock_build(tmp_path):
    ext = ".dylib" if sys.platform=="darwin" else ".so"
    spec = dict(model=dict(name="x650_arc"),dims=dict(N=32,nx=13,nu=6,np=26),
                solver_options=dict(nlp_solver_type="SQP_RTI",tf=.64,qp_solver="PARTIAL_CONDENSING_HPIPM"))
    file = tmp_path/"x650_arc.json"
    file.write_text(json.dumps(spec))
    assert not doctor._arc(tmp_path)
    for name in ("libx650_step", "c_generated_code/libacados_ocp_solver_x650_arc"):
        entry = tmp_path/(name+ext)
        entry.parent.mkdir(parents=True,exist_ok=True)
        entry.write_bytes(b"dummy")
    assert doctor._arc(tmp_path)
    return file, spec


def test_wrong_horizon_or_missing_compiled_library_is_rejected(tmp_path):
    file, spec = _mock_build(tmp_path)
    spec["dims"]["N"] -= 1
    file.write_text(json.dumps(spec))
    assert not doctor._arc(tmp_path)


@pytest.mark.parametrize("demo", [False, True])
def test_relative_assets_and_solver_follow_launch_directories(tmp_path, monkeypatch, demo):
    caller, project = tmp_path/"caller", tmp_path/"project"
    caller.mkdir()
    project.mkdir()
    monkeypatch.chdir(caller)
    (caller/"build").mkdir()
    _mock_build(caller/"build")
    # Only the child process changes directory in x650_demo.py.
    assets = project if demo else caller
    env = dict(AMBENCH_OBJECTS="props", AIRVLA_ROOT="room", AMBENCH_ASSET_CACHE="fruit",
               X650_ARC_BUILD="build", ACADOS_SOURCE_DIR="acados", IMAGEIO_FFMPEG_EXE="./bin/encode")
    encoder = assets/"bin"/"encode"
    encoder.parent.mkdir()
    encoder.write_bytes(b"dummy")
    encoder.chmod(0o700)
    for job in ("A1", "K1", "K2"):
        for key, rel in doctor._assets(job, "v2"):
            file = assets/env[key]/rel
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_bytes(rel.encode())
            if rel in doctor.V2_SHA256:
                monkeypatch.setitem(doctor.V2_SHA256, rel, hashlib.sha256(rel.encode()).hexdigest())
    kwargs = dict(profile="sim", jobs=["A1","K1","K2"], env=env, root=project, edition="v2")
    checks = doctor.check(**kwargs, demo=demo)["checks"]
    assert all(ok for label, ok in checks.items() if label.startswith(("AMBENCH_", "AIRVLA_", "X650_ARC_BUILD")))
    assert checks["FFmpeg executable"] and not checks["ACADOS_SOURCE_DIR absolute path"]
    other = doctor.check(**kwargs, demo=not demo)["checks"]
    assert all(not ok for label, ok in other.items() if label.startswith(("AMBENCH_", "AIRVLA_")))
    assert other["X650_ARC_BUILD native SQP_RTI"] and not other["FFmpeg executable"]
    assert doctor._ffmpeg(dict(IMAGEIO_FFMPEG_EXE="encode", PATH="bin"), cwd=assets)
    assert Path.cwd() == caller


def test_quoted_tilde_only_expands_for_scene_roots(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    _mock_build(tmp_path)
    for name in ("config.json", "tokenizer.json", "preprocessor_config.json", "weights.safetensors"):
        (tmp_path/name).write_bytes(b"dummy")
    for folder, ok in (("~", False), (".", True), (str(tmp_path), True)):
        env = dict(X650_ARC_BUILD=folder, X650_VLM_MODEL=folder)
        assert doctor.check("arc", env=env)["checks"]["X650_ARC_BUILD native SQP_RTI"] is ok
        assert doctor.check("vlm", env=env)["checks"]["X650_VLM_MODEL configuration and weights"] is ok
