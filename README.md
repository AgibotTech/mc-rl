# AgiBot X2 Locomotion RL

**English** | [简体中文](README-cn.md)

## 1. What it does

Full reinforcement-learning pipeline for AgiBot X2 (lx2501 / T2.5, 29-DoF humanoid) locomotion:

- **Training**: train a velocity-tracking policy with PPO in Isaac Lab and export it to ONNX.
- **Simulation validation**: validate across physics engines with MuJoCo (Sim2Sim) to isolate the sim2real gap.
- **On-robot deployment**: drive the real robot through a ROS 2 node that loads the ONNX policy.

The shipped model `x2_deploy_pkg/models/policy.onnx` has passed on-robot validation across the full velocity range. Training is not required for validation: both Sim2Sim and on-robot deployment load the in-repo model.

See [Getting started](docs/en/getting-started.md) for the full procedure.

## 2. Platform and versions

The pipeline spans two **mutually exclusive** Python environments that cannot share one interpreter: ROS 2 Humble is bound to system Python 3.10, while Isaac Lab requires Python 3.11.

| Item | Training machine | Deployment machine |
| --- | --- | --- |
| Purpose | PPO training, ONNX export, MuJoCo Sim2Sim | Run `deploy_x2.py` against the robot |
| Python | conda 3.11 | system 3.10 |
| Key dependencies | Isaac Sim 5.1.0 / Isaac Lab 2.3.2 / rsl_rl 5.0.1 / MuJoCo ≥ 3.0 / PyTorch 2.7.0+cu128 | ROS 2 Humble / aimdk_msgs / onnxruntime ≥ 1.16 / PyYAML |
| Hardware | RTX 5090, NVIDIA driver ≥ 580.65 | AgiBot X2 real robot |

The only artifact exchanged between the two environments is `x2_deploy_pkg/models/policy.onnx`. Pre-deploy self-check: `x2_deploy_pkg/env_check.sh`.

Joint KP/KD come from the single source `x2_config/joint_gains.yaml`, read by training, Sim2Sim, and deployment alike, so one edit applies to all three. The `rl_gains` set is a **simulation recipe, not a hardware-identified value**.

## 3. Safety notice

**This module drives physical motion on the real robot. It is a reference implementation provided as is, and makes no guarantee about motion safety, policy quality, or real-robot behavior.** Users must perform their own site assessment, calibration, and acceptance testing, and bear all consequences of using this module.

Confirm the following before use:

1. **Hoist or support protection.** The first stand-up and walking must be done under a hoist or reliable support, with an on-site operator confirming the area is clear and no teleoperation is conflicting.

2. **Emergency stop first.** Always use the hardware emergency stop in an emergency. `Backspace` (damping) and `Ctrl+C` (send 5 damping frames then exit) are auxiliary measures, not replacements for it.

3. **Control gains are simulation values.** `rl_gains` has not been system-identified on hardware, so real-robot response may differ from simulation. After obtaining identified values, update `x2_config/joint_gains.yaml` and re-run validation.

4. **The tip-over threshold is loose.** On the deployment side, `GRAVITY_PITCH_LIMIT=1.0` triggers `ESTOP` only near a 90° tilt, so it barely intervenes for a standing fall and acts only as an extreme backstop. Lower the value if earlier intervention is required.

Re-run Sim2Sim and hoisted real-robot acceptance testing after long runs, model swaps, or gain changes.

## 4. Get the SDK and dependencies

Training dependencies come from public sources:

- The [Isaac Lab installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) covers the conda flow for Isaac Sim and Isaac Lab.
- Install [PyTorch](https://pytorch.org/get-started/locally/) for your local CUDA version.
- Install the remaining Python dependencies with `pip install mujoco rsl-rl-lib onnxruntime numpy`.
- Install both extension packages in editable mode:

  ```bash
  pip install -e third_party/unitree_rl_lab/source/unitree_rl_lab
  pip install -e rl/agibot_rl_lab/source/agibot_rl_lab
  ```

Deployment requires ROS 2 Humble and `aimdk_msgs` from the robot environment; download the SDK and version information from the [AgiBot X2 site](https://x2-aimdk.agibot.com/). `third_party/unitree_rl_lab` is a regular directory in this repository, so no `git submodule update` is needed.

## 5. Upstream projects and modifications

This module adapts the AgiBot X2 onto Unitree's open-source framework. The main changes are the robot definition, the task configuration, and the migration to the rsl_rl 5.0 API. Licenses and full provenance are listed in the table below and in the license files inside each directory.

| Upstream | Version | License | Location in this module | Main modifications |
| --- | --- | --- | --- | --- |
| [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) | pinned `4960b84` | Apache-2.0 | `third_party/unitree_rl_lab/` (read-only) | Reuses its locomotion mdp (reward / observation / event / curriculum) unchanged |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab) | 2.3.2 | BSD-3-Clause | training dependency | `agibot_rl_lab` follows its extension layout; license in `third_party/unitree_rl_lab/doc/licenses/isaaclab-license.txt` |
| [Isaac Sim](https://github.com/isaac-sim/IsaacSim) | 5.1.0 | Apache-2.0 | training dependency | Physics backend during training |
| [rsl_rl](https://github.com/leggedrobotics/rsl_rl) | 5.0.1 (`rsl-rl-lib`) | BSD-3-Clause | `tasks/locomotion/agents/rsl_rl_ppo_cfg.py` | PPO config migrated from `RslRlPpoActorCriticCfg` to 5.0 `RslRlMLPModelCfg`; separate actor and critic MLPs (512-256-128, ELU) |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | ≥ 3.0 | Apache-2.0 | `rl/sim2sim/sim2sim_x2.py` | Cross-engine Sim2Sim validation and a disturbance test bench |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | ≥ 1.16 | MIT | `x2_deploy_pkg/deploy_x2.py` | Loads `policy.onnx` on the robot; license in `third_party/unitree_rl_lab/doc/licenses/onnxruntime-license.txt` |
| [PyTorch](https://github.com/pytorch/pytorch) | 2.7.0+cu128 | BSD-3-Clause | training dependency | Training and ONNX export |

**What was adapted from upstream:**

- **Training scripts**: `rl/agibot_rl_lab/scripts/rsl_rl/{train,play,cli_args}.py` derive from the same-named scripts in unitree_rl_lab. Changes are limited to four points: the task is registered as `Agibot-X2-29dof-Velocity`, `agibot_rl_lab.tasks` is imported, `handle_deprecated_rsl_rl_cfg()` is wired in for rsl_rl 5.0, and `play.py` gains an `--export-only` switch.
- **Task config**: `velocity_env_cfg.py` is rewritten from the upstream G1-29dof velocity task, swapping in `AGIBOT_X2_29DOF_CFG`, aligning to 29 actions / 31 observation joints, and retuning reward weights.
- **Local extension**: `tasks/locomotion/mdp_ext.py` is new and adds the training-time IMU pitch-bias domain-randomization observation `projected_gravity_with_bias`, which upstream does not provide.
- **Original to this workspace**: the X2 articulation config (`assets/robots/agibot.py`), deploy program `x2_deploy_pkg/deploy_x2.py`, Sim2Sim script `rl/sim2sim/sim2sim_x2.py`, shared config `x2_config/`, URDF assets `x2_urdf/`, and the batch-training / best-checkpoint export scripts.

## 6. Documentation

For a first deployment, start with Getting started and work through environment setup, training and export, simulation validation, and on-robot deployment:

- [Getting started](docs/en/getting-started.md) — environment setup, training and model export, MuJoCo Sim2Sim validation, on-robot Sim2Real deployment, per-stage troubleshooting

### Demos

[![MuJoCo Sim2Sim demo](docs/assets/sim2sim-1-cover.png)](docs/assets/sim2sim-1.webm)

Click the cover to play: the policy walks forward steadily at `cmd_vx` in MuJoCo (about 24 s, 960×566, 50 Hz inference, loading the same `policy.onnx` as the robot).

[![Disturbance rejection demo](docs/assets/sim2sim-2-cover.png)](docs/assets/sim2sim-2.webm)

Click the cover to play: the policy recovers its gait after a push on the torso (about 12 s, 960×566; `I/J/K/L` sets direction, number keys `1`–`5` set force scale).

[![On-robot RL walking demo](docs/assets/sim2real-cover.png)](docs/assets/sim2real.mp4)

Click the cover to play: real-robot RL walking under hoist protection (about 22 s, 540×960, shipped model validated across the full velocity range).

## 7. Licenses

Original code and documentation in this repository are licensed under the **Apache License 2.0**; full text in [LICENSE](LICENSE). Copyright 2026 AgiBot.

`third_party/unitree_rl_lab/` (see its [LICENCE](third_party/unitree_rl_lab/LICENCE)) and `rl/agibot_rl_lab/` (see its [LICENSE](rl/agibot_rl_lab/LICENSE)) are also Apache-2.0. IsaacLab is BSD-3-Clause; rsl_rl, MuJoCo, ONNX Runtime, PyTorch, and other dependencies remain under their own licenses. Full notices live in the license files inside each component's directory.
