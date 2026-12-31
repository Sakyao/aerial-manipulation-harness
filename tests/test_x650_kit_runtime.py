import os
import sys
import pytest

from ambench_harness.x650.kit_runtime import prepare, confirm_reporting_off


def test_isolated_kit_boot_disables_crash_uploads(tmp_path, monkeypatch):
    original = tmp_path / "user.toml"
    original.write_text("# existing file")
    monkeypatch.setenv("OMNI_CRASHREPORTER_ENABLED", "1")
    monkeypatch.setenv("OMNI_CRASHREPORTER_SKIPOLDDUMPUPLOAD", "0")
    monkeypatch.setenv("OMNI_CRASHREPORTER_URL", "configured")
    monkeypatch.setattr(sys, "argv", ["my_sim", "--seed", "103"])
    cache = tmp_path / "trial" / "kit"
    prepare(cache)
    assert cache.is_dir() and not list(cache.iterdir())
    assert sys.argv[:3] == ["my_sim", "--portable-root", str(cache.resolve())]
    assert "--/crashreporter/enabled=false" in sys.argv
    assert "--/crashreporter/url=" in sys.argv
    assert "--/crashreporter/skipOldDumpUpload=true" in sys.argv
    assert os.environ["OMNI_CRASHREPORTER_ENABLED"] == "0"
    assert os.environ["OMNI_CRASHREPORTER_SKIPOLDDUMPUPLOAD"] == "1"
    assert os.environ["OMNI_CRASHREPORTER_URL"] == ""
    assert original.read_text() == "# existing file"


def test_live_process_readback_fails_if_reporting_is_forced():
    class Settings(dict):
        set = dict.__setitem__
    local = Settings()
    confirm_reporting_off(local)
    assert local["/crashreporter/url"] == ""
    assert local["/crashreporter/enabled"] is False
    assert local["/crashreporter/skipOldDumpUpload"] is True
    local.get = lambda key: True
    with pytest.raises(RuntimeError, match="option not applied"):
        confirm_reporting_off(local)
