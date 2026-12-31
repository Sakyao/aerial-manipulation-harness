"""Keep Kit's crash reporting local to the current simulation process."""
import os
from pathlib import Path
import sys


def prepare(cache):
    """Call before importing Isaac Lab. Never edit user or installation settings."""
    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["OMNI_CRASHREPORTER_ENABLED"] = "0"
    os.environ["OMNI_CRASHREPORTER_SKIPOLDDUMPUPLOAD"] = "1"
    os.environ["OMNI_CRASHREPORTER_URL"] = ""
    sys.argv[:] = [sys.argv[0], "--portable-root", str(cache),
                   "--/crashreporter/enabled=false",
                   "--/crashreporter/url=",
                   "--/crashreporter/skipOldDumpUpload=true",
                   "--/crashreporter/devOnlyOverridePrivacyAndForceUpload=false"]


def confirm_reporting_off(settings):
    """Apply and read back process settings after Kit loads its bundled defaults."""
    values = {"enabled": False, "skipOldDumpUpload": True,
              "devOnlyOverridePrivacyAndForceUpload": False, "url": ""}
    for key, value in values.items():
        settings.set("/crashreporter/" + key, value)
    for key, expected in values.items():
        observed = settings.get("/crashreporter/" + key)
        if observed != expected or type(observed) is not type(expected):
            raise RuntimeError(f"Kit crash reporting option not applied: {key}")
    print("Kit crash reporter disabled, URL empty, prior uploads skipped (settings read back)", flush=True)
