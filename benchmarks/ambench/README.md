<p align="center">
  <img src="assets/ambench-overview.png" width="100%" alt="AM-Bench: aerial manipulation platforms, tasks, controllers, and disturbances" />
</p>

# AM-Bench

**A modular simulation suite and benchmark for aerial manipulation policy learning.**

[![arXiv](https://img.shields.io/badge/arXiv-2609.00641-b31b1b.svg)](https://arxiv.org/abs/2609.00641)
[![Isaac Sim](https://img.shields.io/badge/IsaacSim-6.1-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![Platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![License](https://img.shields.io/badge/license-Apache--2.0-yellow.svg)](https://opensource.org/license/apache-2-0)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen.svg)](https://pre-commit.com/)

[**[Project page]**](https://ambench.github.io/) &ensp; [**[Documentation]**](https://ambench.github.io/docs/) &ensp; [**[Paper]**](https://arxiv.org/abs/2609.00641)

Standardized benchmarks have driven robot manipulation learning, but they overwhelmingly
assume a fixed, ground-supported base. Aerial manipulation breaks that assumption: the
arm moves the base it is mounted on, thrust is limited, and aerodynamics couple the two.
AM-Bench is an [Isaac Lab](https://developer.nvidia.com/isaac-lab) suite for studying how
embodiment, control, disturbances, and policy choice interact in that regime.

## Key Features

- **Embodiments spanning actuation regimes** — underactuated (`UAQuad`, `UAHexa`), fully
  actuated (`FAHexa`), and overactuated (`OmniHexa`), plus an `EE` floating end-effector
  oracle for isolating task logic from flight dynamics.
- **12 tasks across three interaction classes** — instantaneous contact, object transport,
  and articulated or constrained contact.
- **Standard low-level controllers** — 4-DoF and 6-DoF PID, L1 adaptive, and whole-body
  MPC, with Pyroki inverse kinematics.
- **Configurable disturbances** — aerodynamic drag, ground effect, near-wall effect, and
  rotor actuator saturation, all switchable per environment.
- **Policy-learning baselines** — ACT, Diffusion Policy, and OpenPI (π₀ / π₀.₅), sharing
  one canonical LeRobot dataset format, plus scripted experts for every task.
- **One action interface** — absolute end-effector pose, or absolute base pose and arm
  joints when a policy should command the whole body directly.

## Running the bundled benchmark

This copy of [AM-Bench](https://github.com/ambench/ambench) runs through the
[Harness entry point](../../README.md#launch-evaluations) with Isaac Sim 6.1 and
Isaac Lab 3.0. Follow [Runtime and assets](../../README.md#runtime-and-assets)
for the shared environment and external dependencies. The standalone installer
assumes Pyroki and acados submodules that are absent from this checkout.

From the Harness root, preview an evaluation with

```bash
./scripts/evaluate.sh --benchmark ambench --platform fa_hexa --controller ik_pid --tasks PressButton --repeats 1 --dry-run
```

## Upstream examples

The following commands use the benchmark directory as their working directory and require the benchmark packages on the Python path.

Step an environment with zero actions to confirm the scene loads:

```bash
python scripts/environments/zero_agent.py \
  --task PressButton-Am-EE-Abs-PID-Direct-v0 \
  --num_envs 1 --headless --device cuda:0
```

Record demonstrations from the scripted expert:

```bash
python scripts/data/record_demos_scripted.py \
  --task PressButton-Am-FAHexa-Abs-PID-Direct-v0 \
  --dataset_root <dataset-root> \
  --state_keys ee_pos ee_quat gripper_width \
  --task_prompt "press the button" \
  --num_demos 10
```

## Documentation

[ambench.github.io/docs](https://ambench.github.io/docs/) covers installation, the
environment registry, configuration, demonstration collection, policy evaluation, and
extension guides. The source lives in the [ambench.github.io](https://github.com/ambench/ambench.github.io) repository under `docs/`; send documentation changes there.

## Citation

If you use AM-Bench in your research, please cite:

```bibtex
@article{wang2026ambench,
  title  = {{AM-Bench}: A Modular Simulation Suite and Benchmark for Aerial Manipulation Policy Learning},
  author = {Wang, Yutong and Lee, Dongjae and Guo, Xiaofeng and Zhan, Yuanzhu and
            Jiang, Yufei and Saravanan, Bavin and Cao, Muqing and Xie, Jia and
            Mao, Chenyang and Scherer, Sebastian and Geng, Junyi and Shi, Guanya},
  year   = {2026},
  journal = {arXiv preprint arXiv:2609.00641},
  eprint = {2609.00641},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2609.00641}
}
```

Machine-readable metadata is in [`CITATION.cff`](CITATION.cff).

## License

AM-Bench is released under the [Apache License 2.0](LICENSE).

This repository redistributes third-party components under their own licenses, including
the Universal Manipulation Interface / Diffusion Policy source tree (MIT, Columbia
Artificial Intelligence and Robotics Lab) and several files derived from Isaac Lab
(BSD-3-Clause). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the complete
list.
