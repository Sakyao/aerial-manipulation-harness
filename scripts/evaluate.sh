#!/usr/bin/env bash
set -eo pipefail

harness=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$harness"

config=
output=
gpu=
model=
policy=
vlm_gpu=
video=false
benchmark=
dry_run=false
options=()
while (($#)); do
    case "$1" in
        --config|--output-dir|--gpu|--model|--vlm-gpu|--benchmark|--high-level)
            if (($# < 2)) || [[ "$2" == --* ]]; then
                printf '%s requires a value\n' "$1" >&2
                exit 2
            fi
            case "$1" in
                --config) config=$2 ;;
                --output-dir) output=$2 ;;
                --gpu) gpu=$2 ;;
                --model) model=$2 ;;
                --policy|--high-level) policy=$2; options+=("$1" "$2") ;;
                --vlm-gpu) vlm_gpu=$2 ;;
                --benchmark) benchmark=$2 ;;
            esac
            shift 2
            ;;
        --video) video=true; shift ;;
        --dry-run) dry_run=true; options+=("$1"); shift ;;
        -h|--help)
            cat <<'USAGE'
Usage: ./scripts/evaluate.sh [--config FILE | [--benchmark ambench|air-vla] [--video]] [--gpu INDEX]
                             [--platform NAME] [--controller NAME] [--duration SEC]
                             [--high-level harness|act|diffusion_policy|openpi|airvla_vla]
                             [--checkpoint PATH | --policy-url WS_URL] [--policy-id ID]
                             [--policy-action-semantics airvla_ee_absolute|droid_joint_velocity|airvla_hybrid_12d]
                             [--env-profile NAME]
                             [--cameras CAMERA ...] [--depth-source none|sensor|estimated]
                             [--depth-model DIR]
                             [--model CHECKPOINT_NAME] [--vlm-gpu INDEX]
                             [--output-dir DIR] [--all-tasks | --tasks TASK ...]
                             [--repeats N | --seeds SEED ...] [--method TOOL=BACKEND] [--dry-run]

The default runs all tasks in the selected benchmark. --video for AM-Bench
runs PressButton seed 101 and records the front and wrist cameras.
--model starts a local Qwen checkpoint for this run, for example
Qwen3-VL-8B-Instruct. Checkpoints are read from AMBENCH_MODELS_DIR
(default /home/datasets/models). Without --model, use the configured VLM service.
AM-Bench defaults to fa_hexa + mpc; AIR-VLA defaults to quad_panda + mpc.
See docs/REPOSITORY_STRUCTURE.md for all supported combinations and method names.
Both use ISAACLAB_PYTHON (Isaac Sim 6.1 / Isaac Lab 3).
Relative paths are resolved from the harness checkout.
USAGE
            exit 0
            ;;
        *) options+=("$1"); shift ;;
    esac
done

if [[ -n "$config" && "$video" == true ]]; then
    printf 'Choose --video or --config FILE.\n' >&2
    exit 2
fi
if [[ -z "$config" ]]; then
    case "$benchmark" in
        ""|ambench) config=configs/default.json ;;
        air-vla) config=configs/air-vla.json; benchmark=air-vla ;;
        *) printf 'Unknown benchmark: %s\n' "$benchmark" >&2; exit 2 ;;
    esac
    if [[ "$video" == true && "$benchmark" != air-vla ]]; then
        config=configs/press-button-video.json
    fi
elif [[ -n "$benchmark" ]]; then
    printf 'Set benchmark in the configuration when using --config.\n' >&2
    exit 2
fi
if [[ ! -f "$config" ]]; then
    printf 'Evaluation config not found at %s\n' "$config" >&2
    exit 2
fi

if [[ -n "$model" && -n "$policy" && "$policy" != harness ]]; then
    printf '%s\n' '--model is only used for the Harness policy.' >&2
    exit 2
fi
if [[ -n "$model" && ! "$model" =~ ^Qwen(2[.]5|3)-VL-[0-9]+B-Instruct$ ]]; then
    printf 'Use a local Qwen checkpoint name, such as Qwen3-VL-8B-Instruct.\n' >&2
    exit 2
fi
if [[ -n "$vlm_gpu" && ( -z "$model" || ! "$vlm_gpu" =~ ^[0-9]+$ ) ]]; then
    printf -- '--vlm-gpu requires --model and a physical GPU index.\n' >&2
    exit 2
fi

export AERIAL_HARNESS_ROOT="$harness"
native="$harness/benchmarks/ambench"
isaac_python=${ISAACLAB_PYTHON:-/home/ljf/miniconda3/envs/isaacsim/bin/python}
acados=${ACADOS_SOURCE_DIR:-/home/ljf/wrj/acados}
export PYTHONPATH="$harness/src:$native/source/ambench:$native/source/ambench_learn:$harness/platforms/amg${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d "$harness/external/native-policy-deps" ]]; then
    export PYTHONPATH="$PYTHONPATH:$harness/external/native-policy-deps"
fi

if [[ -z "${AMBENCH_ASSET_CACHE:-}" && -d "$HOME/ambench_assets" ]]; then
    export AMBENCH_ASSET_CACHE="$HOME/ambench_assets"
fi

if [[ -z "$output" ]]; then
    mkdir -p runs
    run_dir=$(mktemp -d "$harness/runs/eval-XXXXXX")
    output="$run_dir/evaluation"
fi
if [[ -e "$output" || -L "$output" ]]; then
    printf 'Evaluation output already exists: %s\n' "$output" >&2
    exit 2
fi
local_vlm=()
server_pid=
evaluation_succeeded=false

if [[ "$dry_run" == true ]]; then
    if [[ -n "$model" ]]; then
        local_vlm=("--local-vlm" "$model" "http://127.0.0.1:0")
    fi
    python_bin=python3
    if [[ -x "$isaac_python" ]]; then
        python_bin="$isaac_python"
    fi
else
    if [[ ! -x "$isaac_python" ]]; then
        printf 'Set ISAACLAB_PYTHON to the Python executable for Isaac Sim 6.1 / Isaac Lab 3.\n' >&2
        exit 1
    fi
    if [[ ! -f "$acados/lib/libacados.so" ]]; then
        printf 'acados was not found at %s. Set ACADOS_SOURCE_DIR.\n' "$acados" >&2
        exit 1
    fi
    python_bin="$isaac_python"
    "$python_bin" -c 'from ambench_harness.runtime import check_runtime; check_runtime()'
    if [[ ! -c /dev/nvidiactl ]]; then
        printf 'The launcher cannot access /dev/nvidiactl. Run it in the GPU-enabled session on the server.\n' >&2
        exit 1
    fi
    if [[ -n "$gpu" && ! "$gpu" =~ ^[0-9]+$ ]]; then
        printf '%s is not a physical GPU index.\n' "$gpu" >&2
        exit 2
    fi
    if [[ -n "$gpu" && "${CUDA_VISIBLE_DEVICES+x}" == x ]]; then
        printf 'CUDA_VISIBLE_DEVICES is already set. Use the existing GPU assignment by omitting --gpu.\n' >&2
        exit 2
    fi
    if [[ "${CUDA_VISIBLE_DEVICES+x}" != x || -n "$vlm_gpu" ]]; then
        inventory=$(nvidia-smi --query-gpu=index,uuid,memory.free --format=csv,noheader,nounits)
        pick_gpu() {
            awk -F ', *' -v requested="$1" -v excluded="$2" -v minimum="$3" '
                (requested == "" || $1 == requested) && $1 != excluded && $3 >= minimum &&
                    (uuid == "" || $3 > free) { card = $1; uuid = $2; free = $3 }
                END { if (uuid != "") print card, uuid, free }
            ' <<< "$inventory"
        }
        model_gpu_uuid=${CUDA_VISIBLE_DEVICES:-}
        if [[ -n "$model" && ( "${CUDA_VISIBLE_DEVICES+x}" != x || -n "$vlm_gpu" ) ]]; then
            exclude=
            if [[ -z "$vlm_gpu" ]]; then
                exclude=$gpu
            fi
            selection=$(pick_gpu "$vlm_gpu" "$exclude" 0)
            if [[ -z "$selection" && -z "$vlm_gpu" ]]; then
                selection=$(pick_gpu "$gpu" "" 0)
            fi
            if [[ -z "$selection" ]]; then
                printf 'No matching NVIDIA GPU was found for the VLM.\n' >&2
                exit 1
            fi
            read -r vlm_gpu model_gpu_uuid _ <<< "$selection"
        fi
        if [[ "${CUDA_VISIBLE_DEVICES+x}" != x ]]; then
            selection=
            if [[ -z "$gpu" && -n "$vlm_gpu" ]]; then
                selection=$(pick_gpu "" "$vlm_gpu" "${AMBENCH_MIN_FREE_MIB:-10000}")
            fi
            if [[ -z "$selection" ]]; then
                selection=$(pick_gpu "$gpu" "" 0)
            fi
            if [[ -z "$selection" ]]; then
                printf 'No matching NVIDIA GPU was found for Isaac Lab.\n' >&2
                exit 1
            fi
            read -r physical_gpu gpu_uuid free_mib <<< "$selection"
            printf 'Selected physical GPU %s with %s MiB free for Isaac Lab.\n' "$physical_gpu" "$free_mib"
            export CUDA_VISIBLE_DEVICES="$gpu_uuid"
        fi
    else
        model_gpu_uuid=$CUDA_VISIBLE_DEVICES
    fi

    export PYTHONUNBUFFERED=1
    export OMNI_KIT_ACCEPT_EULA=Y JAX_PLATFORMS=cpu
    export ACADOS_SOURCE_DIR="$acados"
    export PATH="$(dirname -- "$python_bin"):$PATH"
    export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib:$(dirname -- "$python_bin")/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if [[ -n "${AMBENCH_ASSET_CACHE:-}" && -w "$AMBENCH_ASSET_CACHE/tmp" ]]; then
        export TMPDIR="$AMBENCH_ASSET_CACHE/tmp"
    fi

    if [[ -n "$model" ]]; then
        checkpoint="${AMBENCH_MODELS_DIR:-/home/datasets/models}/$model"
        if [[ ! -f "$checkpoint/config.json" ]]; then
            printf 'VLM checkpoint was not found at %s.\n' "$checkpoint" >&2
            exit 1
        fi
        mkdir -p -- "$(dirname -- "$output")"
        service_dir=$(mktemp -d "$(dirname -- "$output")/.vlm-XXXXXX")
        CUDA_VISIBLE_DEVICES="$model_gpu_uuid" "$python_bin" -u -m ambench_harness.server \
            --model "$checkpoint" --device cuda:0 --port 0 --port-file "$service_dir/port" \
            >"$service_dir/vlm.log" 2>&1 &
        server_pid=$!
        cleanup_vlm() {
            kill "$server_pid" 2>/dev/null || true
            wait "$server_pid" 2>/dev/null || true
            if [[ "$evaluation_succeeded" == true ]]; then
                mv -- "$service_dir/vlm.log" "$output/vlm.log"
                rm -f -- "$service_dir/port" "$service_dir/port.tmp"
                rmdir -- "$service_dir"
            fi
        }
        trap cleanup_vlm EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM
        printf 'Loading %s. Model server log: %s/vlm.log\n' "$model" "$service_dir"
        for ((attempt=0; attempt<300; attempt++)); do
            if [[ -s "$service_dir/port" ]] || ! kill -0 "$server_pid" 2>/dev/null; then
                break
            fi
            sleep 1
        done
        if [[ ! -s "$service_dir/port" ]]; then
            printf 'The model server did not start. See %s/vlm.log\n' "$service_dir" >&2
            tail -20 "$service_dir/vlm.log" >&2
            exit 1
        fi
        model_port=$(<"$service_dir/port")
        local_vlm=("--local-vlm" "$model" "http://127.0.0.1:$model_port")
    fi

    "$python_bin" - "$config" "$policy" "${local_vlm[@]}" <<'PY'
import os
from pathlib import Path
import sys

import torch

from ambench_harness.cli import _load_config
from ambench_harness.vlm import VlmClient

try:
    model_override = tuple(sys.argv[4:]) or None  # --local-vlm MODEL URL
    config = _load_config(Path(sys.argv[1]), None, None, local_vlm=model_override)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this process. Check its NVIDIA device access.")
    free, _ = torch.cuda.mem_get_info(config["device"])
    minimum_mib = int(os.environ.get("AMBENCH_MIN_FREE_MIB", "10000"))
    if free < minimum_mib * 1024**2:
        raise RuntimeError(f"{config['device']} has {free // 1024**2} MiB free; this launch needs {minimum_mib} MiB.")
    if config["video_cameras"]:
        from imageio_ffmpeg import get_ffmpeg_exe

        get_ffmpeg_exe()
    if (sys.argv[2] or config.get("high_level", config.get("policy", "harness"))) == "harness":
        model = config["vlm"]
        key_name = model.get("api_key_env")
        vlm = VlmClient(
            model["url"], backend=model["backend"], model=model.get("model"),
            timeout_s=min(model["timeout_s"], 5), api_key=os.getenv(key_name) if key_name else None,
        )
        if not vlm.health()["ready"]:
            raise RuntimeError("The configured VLM service is not ready.")
except (ImportError, OSError, ValueError, RuntimeError) as error:
    raise SystemExit(f"Evaluation preflight failed: {error}") from None
PY
fi

command=("$python_bin" -u -m ambench_harness evaluate --config "$config" --output-dir "$output"
         "${options[@]}" "${local_vlm[@]}")
if [[ -n "$server_pid" ]]; then
    "${command[@]}"
    evaluation_succeeded=true
else
    exec "${command[@]}"
fi
