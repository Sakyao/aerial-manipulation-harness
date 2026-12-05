"""Launch a bundled AM-Bench evaluator with the shared Isaac Lab 3 setup."""

import argparse
import json
import os
from pathlib import Path
import runpy
import sys

from .baselines import AM_BENCH_MODULES, amb_eval_args


REQUEST_ENV = "AERIAL_HARNESS_AMBENCH_BASELINE_REQUEST"


def run(request_path):
    request = json.loads(request_path.read_text(encoding="utf-8"))
    policy = request["config"]["policy"]
    module = AM_BENCH_MODULES[policy]
    root = Path(os.environ.get("AERIAL_HARNESS_ROOT", Path(__file__).resolve().parents[2]))
    deps = root / "external" / "native-policy-deps" / policy
    if deps.is_dir():
        sys.path.insert(0, str(deps))
    os.environ[REQUEST_ENV] = str(request_path)
    sys.argv[:] = [module, *amb_eval_args(request)]
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    run(parser.parse_args().request.resolve())
