#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
python_bin=${ISAACLAB_PYTHON:-/home/ljf/miniconda3/envs/isaacsim/bin/python}
export AERIAL_HARNESS_ROOT="$root"
export ACADOS_SOURCE_DIR=${ACADOS_SOURCE_DIR:-/home/ljf/wrj/acados}
if [[ -f "$ACADOS_SOURCE_DIR/solver-threads" ]]; then
    # Generated solvers retain their build paths. Keep the official cache intact.
    (cd "$ACADOS_SOURCE_DIR" && sha256sum --quiet -c libraries.sha256)
    export AIRVLA_MPC_CACHE="$ACADOS_SOURCE_DIR/airvla-cache"
    export OMP_WAIT_POLICY=PASSIVE
else
    export AIRVLA_MPC_CACHE=${AIRVLA_MPC_CACHE:-$HOME/.cache/ambench-harness/airvla-mpc}
fi
export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib:$(dirname -- "$python_bin")/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$root/src:$root/benchmarks/ambench/source/ambench:$root/benchmarks/ambench/source/ambench_learn:$root/platforms/amg${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d "$root/external/native-policy-deps" ]]; then
    export PYTHONPATH="$PYTHONPATH:$root/external/native-policy-deps"
fi
export PATH="$(dirname -- "$python_bin"):$PATH"
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=Y

if [[ "${1:-}" == --gpu ]]; then
    if [[ ! "${2:-}" =~ ^[0-9]+$ || "${CUDA_VISIBLE_DEVICES+x}" == x ]]; then
        printf '%s\n' '--gpu must be the first option and specify a physical index. Omit it if CUDA_VISIBLE_DEVICES is set.' >&2
        exit 2
    fi
    CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$2" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES
    shift 2
fi
exec "$python_bin" -m ambench_harness.grasp_eval "$@"
