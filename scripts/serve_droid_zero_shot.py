"""Serve the unmodified OpenPI pi05_base checkpoint with DROID input and output transforms."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="local official pi05_base directory")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not (args.checkpoint / "params").is_dir() or not (
        args.checkpoint / "assets" / "droid" / "norm_stats.json"
    ).is_file():
        parser.error("--checkpoint must contain JAX params and the official DROID normalization stats")

    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server
    from openpi.training import config

    print(f"Loading pi05_base from {args.checkpoint}", flush=True)
    policy = policy_config.create_trained_policy(config.get_config("pi05_droid"), args.checkpoint)
    server = websocket_policy_server.WebsocketPolicyServer(
        policy, host="127.0.0.1", port=args.port,
        metadata={**policy.metadata, "action_semantics": "droid_joint_velocity",
                  "checkpoint_id": "pi05_base", "fine_tuned_on_air_vla": False},
    )
    print(f"Starting DROID OpenPI service on 127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
