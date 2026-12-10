"""Compute openpi statistics from numeric Parquet columns, without decoding RGB.

Uses the same endpoint-clamped future action chunks as LeRobotDataset. This is
much faster for a four-camera image dataset than decoding images for statistics.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
import numpy as np
import pyarrow.parquet as pq

from openpi.shared import normalize
from openpi.training import config as training_config
from openpi.training import data_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="pi05_airvla")
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument("--repo-id", help="Prepared dataset ID, read under HF_LEROBOT_HOME")
    args = parser.parse_args()
    base = training_config.get_config(args.config_name)
    data = replace(base.data, repo_id=args.repo_id) if args.repo_id else base.data
    config = replace(base, data=data, assets_base_dir=str(args.assets_dir.resolve()))
    data_config = config.data.create(config.assets_dirs, config.model)
    meta = LeRobotDatasetMetadata(data_config.repo_id)
    manifest = json.loads((meta.root / "conversion_manifest.json").read_text())
    if not manifest["complete"] or manifest["split"] != "train":
        raise ValueError("Statistics require a complete training split")
    stats = {key: normalize.RunningStats() for key in ("state", "actions")}
    horizon = config.model.action_horizon
    checked_sampling = False
    observed_min = {}
    observed_max = {}
    print(f"Computing training-only statistics: {len(manifest['episodes'])} episodes, horizon={horizon}", flush=True)
    for ep in manifest["episodes"]:
        path = meta.root / meta.get_data_file_path(ep["episode_index"])
        table = pq.read_table(path, columns=["observation.state", "action"])
        states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        if len(states) != ep["frames"]:
            raise ValueError(f"Unexpected row count in {path}")
        stats["state"].update(states)
        indices = np.minimum(np.arange(len(actions))[:, None] + np.arange(horizon), len(actions) - 1)
        chunks = actions[indices]
        for key, array in (("state", states), ("actions", chunks.reshape(-1, actions.shape[-1]))):
            lo, hi = array.min(axis=0), array.max(axis=0)
            observed_min[key] = np.minimum(observed_min.get(key, lo), lo)
            observed_max[key] = np.maximum(observed_max.get(key, hi), hi)
        if not checked_sampling:
            # Verify the optimized sampling against the actual pinned LeRobot loader.
            print("Cross-checking action sampling against LeRobotDataset...", flush=True)
            dataset = data_loader.create_torch_dataset(data_config, horizon, config.model)
            for index in (0, max(0, len(actions) - 2), len(actions) - 1):
                np.testing.assert_array_equal(np.asarray(dataset[index]["action"]), chunks[index])
            checked_sampling = True
        stats["actions"].update(chunks)
        if (ep["episode_index"] + 1) % 20 == 0:
            print(f"Statistics: {ep['episode_index'] + 1}/{len(manifest['episodes'])} episodes", flush=True)
    result = {key: running.get_statistics() for key, running in stats.items()}
    adjustments = {}
    for key, values in result.items():
        if not np.isfinite(values.mean).all():
            raise ValueError(f"Nonfinite statistics for {key}")
        span = values.q99 - values.q01
        # Histogram quantiles can have a small nonzero span for sparse actions.
        # Checking only for exactly collapsed quantiles misses huge targets.
        normalized_extreme = np.maximum(
            np.abs(2 * (observed_min[key] - values.q01) / (span + 1e-6) - 1),
            np.abs(2 * (observed_max[key] - values.q01) / (span + 1e-6) - 1),
        )
        dimensions = np.flatnonzero((span < 1e-6) | (normalized_extreme > 10))
        adjustments[key] = []
        for dimension in dimensions:
            lo, hi = observed_min[key][dimension], observed_max[key][dimension]
            constant = hi - lo < 1e-6
            values.q01[dimension] = values.mean[dimension] - 1 if constant else lo
            values.q99[dimension] = values.mean[dimension] + 1 if constant else hi
            adjustments[key].append(
                {
                    "dimension": int(dimension),
                    "previous_max_abs_normalized": float(normalized_extreme[dimension]),
                    "method": "constant_mean_plus_minus_one" if constant else "observed_min_max",
                    "q01": float(values.q01[dimension]),
                    "q99": float(values.q99[dimension]),
                }
            )
        bound = np.maximum(
            np.abs(2 * (observed_min[key] - values.q01) / (values.q99 - values.q01 + 1e-6) - 1),
            np.abs(2 * (observed_max[key] - values.q01) / (values.q99 - values.q01 + 1e-6) - 1),
        )
        if not np.isfinite(bound).all() or np.any(bound > 10):
            raise ValueError(f"Unsafe normalized {key} extrema: {bound}")
        print(f"Maximum absolute normalized {key} by dimension: {bound}", flush=True)
    output = config.assets_dirs / data_config.repo_id
    normalize.save(output, result)
    (output / "normalization_adjustments.json").write_text(json.dumps(adjustments, indent=2))
    print(f"Saved training-only stats to {output / 'norm_stats.json'}; horizon={horizon}")


if __name__ == "__main__":
    main()
