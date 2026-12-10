#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
if [[ $# == 0 || $1 == --help || $1 == -h ]]; then
    echo "Usage: $0 --openpi-root DIR [--python PATH] [--gpu INDEX] train|train-official|serve [OPTIONS]"
    echo "Use train --help, train-official --help or serve --help after choosing the matching OpenPI checkout."
    exit 0
fi
openpi=
python_bin=
gpu=
while [[ $# -ge 2 ]]; do
    case "$1" in
        --openpi-root) openpi=$2 ;;
        --python) python_bin=$2 ;;
        --gpu) gpu=$2 ;;
        *) break ;;
    esac
    shift 2
done
if [[ -z $openpi || ! -d $openpi/src/openpi ]]; then
    echo "--openpi-root must point to the OpenPI checkout that has the benchmark configuration." >&2
    exit 2
fi
openpi=$(cd -- "$openpi" && pwd)
if [[ -z $python_bin ]]; then
    python_bin=$openpi/.venv/bin/python
fi
if [[ ! -x $python_bin ]]; then
    echo "OpenPI Python is unavailable at $python_bin" >&2
    exit 2
fi
if [[ -n $gpu ]]; then
    if [[ ! $gpu =~ ^[0-9]+$ || -v CUDA_VISIBLE_DEVICES ]]; then
        echo "With --gpu, use one physical index and leave CUDA_VISIBLE_DEVICES unset." >&2
        exit 2
    fi
    CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES
fi
python_path="$openpi:$openpi/src:$openpi/packages/openpi-client/src"
if [[ -v PYTHONPATH ]]; then
    python_path="$python_path:$PYTHONPATH"
fi
export PYTHONPATH="$python_path" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
if [[ ! -v XLA_PYTHON_CLIENT_PREALLOCATE ]]; then
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
fi
exec "$python_bin" "$repo/training/vla/openpi_workflow.py" "$@"
