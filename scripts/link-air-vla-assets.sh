#!/usr/bin/env bash
set -euo pipefail

checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
assets=$(cd -- "${1:-/home/datasets/AIR-VLA}" && pwd -P)
destination="$checkout/benchmarks/air_vla"
directories=(amg_generated environments isaac_assets)

for directory in "${directories[@]}"; do
    source="$assets/$directory"
    link="$destination/$directory"
    if [[ ! -d "$source" ]]; then
        printf 'Missing AIR-VLA asset directory %s\n' "$source" >&2
        exit 1
    fi
    if [[ -e "$link" || -L "$link" ]]; then
        if [[ ! "$source" -ef "$link" ]]; then
            printf 'Existing AIR-VLA asset path points elsewhere at %s\n' "$link" >&2
            exit 1
        fi
    fi
done

for directory in "${directories[@]}"; do
    if [[ ! -e "$destination/$directory" ]]; then
        ln -s -- "$assets/$directory" "$destination/$directory"
    fi
done
