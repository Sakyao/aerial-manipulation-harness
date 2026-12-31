#!/usr/bin/env bash
set -euo pipefail
exec "${ISAACLAB_PYTHON:-python3}" "$(dirname -- "$0")/../../x650_demo.py" K3 "$@"
