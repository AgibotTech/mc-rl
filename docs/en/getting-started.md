# X2 Locomotion RL Getting Started

[Project home](../../README.md) · [简体中文](../cn/getting-started.md)

This guide covers the complete pipeline for the AgiBot X2 (lx2501 / T2.5, 29-DoF humanoid) locomotion module: environment setup, PPO training, ONNX export, cross-engine validation in MuJoCo, and finally real-robot deployment.

```text
X2 URDF → Isaac Lab training (PPO) → ONNX export → MuJoCo Sim2Sim validation → real-robot Sim2Real deployment
```

**Code root** below means this directory, the one containing `rl/`, `x2_deploy_pkg/`, and `x2_config/`. Commands run there unless stated otherwise.

## Contents

1. [Development environment](#1-development-environment)
2. [Training and model export](#2-training-and-model-export)
3. [MuJoCo Sim2Sim validation](#3-mujoco-sim2sim-validation)
4. [Real-robot Sim2Real deployment](#4-real-robot-sim2real-deployment)
5. [FAQ and troubleshooting](#5-faq-and-troubleshooting)

## 1. Development environment

The full X2 locomotion RL pipeline (URDF → Isaac Lab training → ONNX export → MuJoCo Sim2Sim → real-robot deployment) spans two mutually exclusive Python environments. This section describes the code layout and how to set up both.

### 1.1 Why two environments

The pipeline needs two Python environments whose **versions are incompatible and cannot be merged**:

| Role | Purpose | Python | Key dependencies |
| --- | --- | --- | --- |
| **Training machine** | Isaac Lab PPO training, ONNX export, MuJoCo Sim2Sim | conda Python **3.11** | IsaacSim / IsaacLab / rsl_rl |
| **Deployment machine** | Runs `deploy_x2.py` against the real robot | system Python **3.10** | ROS2 Humble / aimdk_msgs / onnxruntime |

The conflict is structural: **ROS 2 Humble binds to system Python 3.10, while IsaacLab requires Python 3.11**, so the two cannot coexist in one interpreter. Training therefore uses an isolated conda environment and deployment uses system Python. The only artifact passed between them is the exported `x2_deploy_pkg/models/policy.onnx`, produced on the training machine and loaded on the deployment machine.

### 1.2 Code layout

The code and assets ship with the SDK. This directory (`extra/mc-rl/`) is the code root; all commands below run here unless stated otherwise. Confirm the contents are complete, then set up the environments:

```text
mc-rl/
├── rl/                          # RL training and validation code
│   ├── agibot_rl_lab/           # X2 robot definition, RL tasks, PPO config; training / inference scripts in scripts/rsl_rl/{train,play}.py
│   ├── sim2sim/                 # Sim2Sim validation scripts
│   └── train/                   # Batch training, model export, checkpoint selection
├── x2_deploy_pkg/               # Real-robot deployment package
│   ├── deploy_x2.py             # Deployment entry point
│   ├── env_check.sh             # Pre-deploy self-check
│   ├── deploy_to_board.sh       # One-shot deployment script
│   └── models/
│       └── policy.onnx          # Deployment model (the only artifact from training to deployment)
├── x2_config/                   # Configuration layer shared by training / Sim2Sim / deployment
│   ├── joint_gains.yaml         # Single source of truth for joint PD gains, loaded by joint_gains.py
│   ├── shared/                  # Shared constants (policy_defs.py) and key bindings (keyboard.py)
│   ├── deploy/                  # Deployment-specific parameters (deploy_config.py: HAL topic map, control params)
│   └── sim/                     # Sim2Sim-specific parameters (sim_config.py: MuJoCo scene, simulation step)
├── third_party/
│   └── unitree_rl_lab/          # Upstream Unitree training framework (X2 reuses its mdp)
├── x2_urdf/                     # X2 URDF and MuJoCo XML assets
└── docs/                        # Documentation and demo assets
```

`third_party/unitree_rl_lab` is a plain directory in this repository, no longer a git submodule, so no `git submodule update` is needed.

### 1.3 Training environment

The training machine handles Isaac Lab PPO training, ONNX export, and MuJoCo Sim2Sim, using conda Python **3.11**.

**Version table**

| Component | Requirement | Verified version |
| --- | --- | --- |
| Python | 3.11 | 3.11.15 |
| IsaacSim | 5.1.0 | 5.1.0.0 |
| IsaacLab | 2.3.2 | 2.3.2 |
| rsl_rl (rsl_rl_lib) | 5.0.1 | 5.0.1 |
| MuJoCo | ≥ 3.0 | 3.7.0 |
| PyTorch | CUDA build | 2.7.0+cu128 |
| numpy | — | 1.26.0 |
| onnxruntime | — | 1.24.4 |
| NVIDIA driver | ≥ 580.65 | 580.126.09 |
| GPU | RTX 5090 | RTX 5090 |

**Installing key dependencies**

See the version table above. Install in this order:

1. **NVIDIA driver**: follow the NVIDIA documentation.
2. **PyTorch (CUDA build)**: see the [PyTorch site](https://pytorch.org/get-started/locally/) and pick the build matching your CUDA version.
3. **Isaac Sim / Isaac Lab**: see the [Isaac Lab installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html); the conda flow is recommended because it installs Isaac Sim too.
4. Activate the training environment and point at the Isaac Lab install directory:

   ```bash
   conda activate isaaclab
   export ISAACLAB_PATH=<isaaclab-path>   # path to your Isaac Lab installation
   ```

5. Install the remaining Python dependencies (MuJoCo, rsl_rl, onnxruntime, numpy):

   ```bash
   pip install mujoco rsl-rl-lib onnxruntime numpy
   ```

**Installing the two extension packages**

With the training environment active, install `unitree_rl_lab` and `agibot_rl_lab` in **editable mode** (`pip install -e`):

```bash
pip install -e third_party/unitree_rl_lab/source/unitree_rl_lab   # Unitree framework (mdp reuse)
pip install -e rl/agibot_rl_lab/source/agibot_rl_lab              # AgiBot X2 (robot / tasks / PPO / scripts)
```

Editable mode (`-e`) does not copy the sources; it links the repository directories into the Python environment, so edits take effect immediately without reinstalling. That matters when iterating on training recipes in files such as `velocity_env_cfg.py`.

Division of labour:

- **`unitree_rl_lab`** is reused as the underlying framework. X2 only imports its `mdp` (reward / curriculum / observation) and does not modify its sources.
- **`agibot_rl_lab`** is the X2 implementation, with training scripts and PPO configuration tuned for X2.

Once installed, this environment runs training (`train.py`), export (`play.py --export-only`), and Sim2Sim (`rl/sim2sim/sim2sim_x2.py`); see sections 2 and 3.

### 1.4 Deployment environment

**Deployment version table**

| Component | Version |
| --- | --- |
| Python | 3.10 |
| ROS2 | Humble |
| aimdk_msgs | AimDK workspace |
| onnxruntime | ≥ 1.16 |
| numpy | system / `pip3 install --user numpy` |
| PyYAML | system / `pip3 install --user PyYAML` |

The deployment machine **has no conda and no IsaacLab**; it uses system Python 3.10 to avoid the ROS2 Python version conflict (see 1.5). If `onnxruntime`, `numpy`, or `PyYAML` is missing, install it into the user directory with `pip3 install --user <package>`.

`PyYAML` is easy to overlook but required: `x2_config/joint_gains.py` does `import yaml` to load the gain file, and `deploy_x2.py` fails at startup without it.

**Source order**

Source two setups in order before deploying: ROS2 base first, then the AimDK workspace.

```bash
source /opt/ros/humble/setup.bash
source <aimdk-workspace>/install/setup.bash    # AimDK workspace, actual path on your machine
```

Use the AimDK workspace path as installed on your machine. To verify, the import below succeeds once configured correctly:

```bash
python3 -c "from aimdk_msgs.msg import JointCommandArray"
```

### 1.5 Common issues

| Issue | Cause | Fix |
| --- | --- | --- |
| **Python version conflict** | ROS2 is py3.10 while IsaacLab is py3.11, mutually exclusive | Train in conda (py3.11) and deploy with system Python (py3.10), kept physically separate |
| **`aimdk_msgs` cannot be imported** | AimDK workspace not sourced | Run `source <aimdk-workspace>/install/setup.bash` and retry |
| **`env_check.sh` occasionally reports `waist/state` missing** | `ros2 topic list` 5-second timeout combined with DDS discovery delay | `waist/state` actually publishes at 500 Hz; **rerunning usually clears it**. If it persists, see the waist and mc initialization notes in 4.2 |
| **`ros2 service call` gets no response on X2** | Centralized DDS discovery issue | Use an rclpy script that talks to topics directly (such as `deploy_x2.py`) instead of the `ros2 service call` CLI; see section 4 |
| **`python3 deploy_x2.py` raises `rclpy._rclpy_pybind11` ImportError** | A conda/miniforge installation shadows `python3`, and its ABI does not match the C extensions built for ROS2's py3.10 | Run the deploy script with **system Python 3.10**: `conda deactivate` first, confirm `which python3` does not point at miniforge (use `/usr/bin/python3` explicitly if needed), then source ROS2 and AimDK |
| **`ModuleNotFoundError: No module named 'yaml'`** | Deployment machine lacks PyYAML, so `joint_gains.py` cannot load gains | `pip3 install --user PyYAML` |
| **`ModuleNotFoundError: No module named 'imageio'`** (Sim2Sim recording) | Recording needs imageio with its ffmpeg backend | `pip install imageio imageio-ffmpeg` |

**Origin and nature of KP/KD** (spans training and deployment): joint KP/KD come from the single source `x2_config/joint_gains.yaml` (loaded through `x2_config/joint_gains.py`). Training (`agibot.py`), Sim2Sim, and deployment (`deploy_x2.py`) all read from it, so **one edit applies to all three**. The `rl_gains` set (robot X2 T2.5) is a **simulation recipe, not hardware-identified**; `standup_gains` and `damping_kd` are measured values. No changes are needed during setup, only awareness.

### 1.6 Minimal environment for validation only

If you are not training and only want to validate the bundled model, one environment is enough:

| Goal | Environment needed | Not needed |
| --- | --- | --- |
| MuJoCo Sim2Sim only | Any Python 3.10/3.11 with `mujoco` + `onnxruntime` + `numpy` | IsaacLab, ROS2, robot |
| Real-robot deployment only | Deployment machine (ROS2 + aimdk_msgs + onnxruntime + PyYAML) | IsaacLab, conda, training machine |

The two chains are fully isolated:

- `rl/sim2sim/sim2sim_x2.py` imports only `mujoco`, `onnxruntime`, `numpy`, and `imageio`; it references neither `rclpy` nor `agibot_rl_lab`.
- `x2_deploy_pkg/deploy_x2.py` imports only `numpy`, `onnxruntime`, `rclpy`, and `sensor_msgs`; it does not reference `rl/`.

Both read constants only from `x2_config/`, which holds plain Python and YAML files and needs no compilation.

## 2. Training and model export

This section covers starting PPO training under Isaac Lab + rsl_rl 5.0, understanding the training recipe, choosing a checkpoint, and exporting a deployable `policy.onnx`.

### 2.1 Starting training

```bash
conda activate isaaclab
export ISAACLAB_PATH=<isaaclab-path>   # path to your Isaac Lab installation
cd rl/agibot_rl_lab
python scripts/rsl_rl/train.py --task Agibot-X2-29dof-Velocity --num_envs 4096 --headless
```

| Option | Meaning | Notes |
| --- | --- | --- |
| `--task Agibot-X2-29dof-Velocity` | X2 29-DoF velocity task (registered in `agibot_rl_lab.tasks`) | Required; valid values are the registered tasks |
| `--num_envs 4096` | Number of parallel environments | Configuration default applies if omitted |
| `--headless` | No rendering (AppLauncher flag) | Always enable during training to save VRAM and compute |
| `--max_iterations` | Upper bound on training iterations | PPO config default `max_iterations=50000` applies if omitted |
| `--seed` / `--distributed` | Random seed / multi-GPU | Optional |

Training takes roughly **15–19 hours** (RTX 5090, running to 40k–50k iterations).

Log output directory:

```text
rl/agibot_rl_lab/logs/rsl_rl/agibot_x2_29dof_velocity/<timestamp_run-name>/
```

`<timestamp>` uses `YYYY-MM-DD_HH-MM-SS`. The directory is gitignored and not committed; it holds `model_*.pt` checkpoints, `params/` (exported `env.yaml` / `agent.yaml` config copies), and TensorBoard event files.

To inspect training curves:

```bash
tensorboard --logdir rl/agibot_rl_lab/logs/rsl_rl/agibot_x2_29dof_velocity
```

### 2.2 Training recipe

`velocity_env_cfg.py` starts with `from unitree_rl_lab.tasks.locomotion import mdp`, **reusing the mdp from `third_party/unitree_rl_lab`**, and adjusts reward weights (plus one observation scale and one termination threshold) and robot-specific parameters on top.

Beyond reusing the upstream mdp, you can write local mdp extensions inside `agibot_rl_lab` (custom rewards, observations, events) and reference them from the relevant terms in `velocity_env_cfg.py` without touching upstream `unitree_rl_lab`. The X2 recipe does exactly this to add training-time IMU pitch bias domain randomization on the projected gravity observation (local extension `projected_gravity_with_bias`).

Main reward weights:

| Term | Value | Purpose |
| --- | --- | --- |
| `track_lin_vel_xy` (std) | **√0.1 ≈ 0.316** | Linear velocity tracking (smaller std tracks more strictly, helping low-speed walking) |
| `track_ang_vel_z` (weight) | **1.0** | Yaw rate tracking |
| `base_angular_velocity` (`ang_vel_xy_l2`) | **−0.15** | Suppresses torso sway |
| `action_rate` (`action_rate_l2`) | **−0.1** | Smooths actions, suppresses jitter |
| `joint_deviation_arms` (`joint_deviation_l1`) | **−0.3** | Constrains arms, reduces idle swinging |
| `base_height` (target) | **0.68** | Target pelvis standing height |
| Termination `base_height` (min) | **0.3** | Pelvis below this height counts as a fall and terminates early |
| `base_ang_vel` (obs scale) | **0.25** | Observation normalization, identical in training and deployment |

Other rewards keep mdp defaults: alive 0.15, `lin_vel_z_l2` −2.0, `joint_acc` −2.5e-7, energy −2e-5, `flat_orientation` −5.0, `base_height` weight −10, gait 0.5, `feet_clearance` 1.0, `undesired_contacts` −1, and so on.

Velocity commands use a curriculum: initially ±0.1 per axis, with curriculum limits `x ∈ (−1.0, 1.0)`, `y ∈ (−0.3, 0.3)`, `yaw ∈ (−0.2, 0.2)`; see `limit_ranges` in `velocity_env_cfg.py`.

### 2.3 Joint KP/KD and effort

| Group | Joint | Count | Kp | Kd | effort |
| --- | --- | --- | --- | --- | --- |
| Leg | hip_pitch | 2 | 120 | 5 | 120 |
| Leg | hip_roll | 2 | 100 | 4 | 120 |
| Leg | hip_yaw | 2 | 100 | 4 | 120 |
| Leg | knee | 2 | 150 | 5 | 120 |
| Ankle | ankle_pitch | 2 | 40 | 2 | 36 |
| Ankle | ankle_roll | 2 | 40 | 2 | 24 |
| Waist | waist_yaw | 1 | 40.18 | 2.56 | 120 |
| Waist | waist_pitch/roll | 2 | 200 | 2 | 48 |
| Shoulder / elbow | shoulder_*/elbow | 8 | 50 | 3 | 24–36 |
| Wrist | wrist_* | 6 | 20 | 2 | 4.8–24 |
| Head | head_yaw/pitch | 2 | 0 | 2 | — (URDF has 31 joints, only 29 are driven; head is not part of RL, Kd=2 is only a placeholder in `joint_gains.yaml`) |

- **KP/KD source**: the single source `x2_config/joint_gains.yaml` (`rl_gains` section), loaded by `load_gains()` in `x2_config/joint_gains.py`. Training (`agibot.py`), Sim2Sim, and deployment (`deploy_x2.py`) all read this YAML, so one edit applies to all three. The set is a simulation recipe, not hardware-identified; update the YAML once you have measured values and retrain.
- **effort source**: the AgiBot X2 URDF and MJCF.

### 2.4 Choosing a checkpoint

- Training to final (say 50k) is not the same as optimal: the reward curve often degrades late in training, and the best checkpoint is usually in the middle.
- Picking the best: `export_best.py` already does it, automatically selecting the best `Train/mean_reward` moving average and exporting it. You can also inspect the peak of the smoothed reward curve in TensorBoard and pick the matching `model_<iter>.pt` by hand.
- Deployment rule: **export the best checkpoint, not final**. `play.py` auto-loads final for quick sim playback; production models should be exported from best via `export_best.py`.

### 2.5 Batch experiments

`rl/train/batch_train.py` is a **batch training orchestrator**: it calls `train.py` in a loop and runs several reward-weight combinations unattended. Use `train.py` for a single run and `batch_train.py` to sweep weights.

Which groups run is defined by the `EXPERIMENTS` list in the script, covering combinations of `joint_deviation_arms` / `track_ang_vel_z` / `base_angular_velocity` / `action_rate`. The built-in example defines four groups:

| Experiment | `joint_deviation_arms` | `track_ang_vel_z` | `base_angular_velocity` | `action_rate` | Notes |
| --- | --- | --- | --- | --- | --- |
| exp-E | −0.25 | 0.75 | −0.10 | −0.08 | Milder arm constraint and yaw tracking |
| exp-F | −0.30 | 1.00 | −0.15 | −0.10 | Medium strength everywhere (matches the 2.2 default recipe) |
| exp-G | −0.25 | 1.00 | −0.10 | −0.08 | Strong yaw tracking, milder elsewhere |
| exp-H | −0.30 | 1.00 | −0.15 | −0.08 | Medium combination |

These are the script's default examples, not a fixed baseline; add, remove, or edit experiments by changing the `EXPERIMENTS` list at the top of `batch_train.py`. Unlisted rewards keep the 2.2 defaults.

Mechanics:

1. The script rewrites the four weights in `velocity_env_cfg.py` before training, using regex replacement.
2. It backs up the original to `velocity_env_cfg.py.bak` and restores it after all runs finish.
3. Each group goes through `verify_config` to confirm the weights were written; a failed check skips that group.
4. Each group calls `train.py` with `MAX_ITER = 40000`.

In practice you only run the batch script:

```bash
conda activate isaaclab
export ISAACLAB_PATH=<isaaclab-path>
nohup python rl/train/batch_train.py > batch_train.log 2>&1 &
```

If you force-kill the process, `velocity_env_cfg.py` may not be restored; recover it manually from `velocity_env_cfg.py.bak`.

### 2.6 Model export

Export produces two formats: `policy.onnx` (used by deployment here, loaded by onnxruntime) and `policy.pt` (JIT / TorchScript, a fallback for runtimes such as LibTorch).

**Option 1: automatic export with play.py**

```bash
cd rl/agibot_rl_lab
python scripts/rsl_rl/play.py --task Agibot-X2-29dof-Velocity --headless --num_envs 1 --export-only
```

- Loads the latest checkpoint of the newest run for that task automatically (or pass `--checkpoint <path>` for a specific `.pt`).
- Exports to `logs/rsl_rl/agibot_x2_29dof_velocity/<run>/exported/policy.onnx` and produces a JIT `policy.pt` alongside.
- Internally: `runner.load(ckpt)` then `runner.alg.actor` (MLPModel), an ONNX wrapper from `policy_nn.as_onnx()`, then `torch.onnx.export(opset_version=18)`; JIT goes through `policy_nn.as_jit()` and `torch.jit.script`.
- With `--export-only` it exports and exits, skipping the visualization loop; without it you get live playback (combine with `--real-time` to watch the gait).

**Option 2: export a specific best checkpoint manually**

When the best checkpoint is not final, use `rl/train/export_best.py`, which does **best selection + export** in one step: it picks the best checkpoint from TensorBoard logs by `Train/mean_reward` (moving average) and rebuilds the MLP from that `.pt` to export. Output goes to that run's `exported/`:

```bash
conda activate isaaclab

# Usage 1: automatic — locates the latest run and exports its best checkpoint
python rl/train/export_best.py

# Usage 2: given a run directory, export that run's best checkpoint
python rl/train/export_best.py <run-dir>

# Usage 3: skip selection and export a specific checkpoint
python rl/train/export_best.py <run-dir> model_44100.pt
```

| Option | Default | Description |
| --- | --- | --- |
| `log_dir` (positional) | latest run | Training run directory; when omitted, the newest run under `rl/agibot_rl_lab/logs/rsl_rl` by modification time |
| `model` (positional) | best by selection | Specific checkpoint filename (such as `model_44100.pt`); skips selection and exports it |
| `--top` | `5` | Prints the top N checkpoints by reward for comparison |
| `--smooth` | `5` | Moving-average window used for best selection |
| `--iter` | best | Also prints detailed metrics for that iteration (defaults to best) |

### 2.7 Policy network structure

Rebuilding the network manually requires knowing the actor structure in the checkpoint. Its weights are in `ckpt["actor_state_dict"]` with the `mlp.` prefix, a 4-layer MLP:

**500 (observation) → 512 → 256 → 128 → 29 (action)**, with ELU activations (`[512, 256, 128]` hidden dimensions).

`distribution.std_param` (dimension 29) is PPO exploration noise, not needed for deployment, and should be dropped in manual export.

## 3. MuJoCo Sim2Sim validation

Before going to hardware, validate the exported ONNX policy on a different physics engine (MuJoCo) to check transferability and isolate each sim2real gap dimension with fidelity parameters. This is the last software gate before hardware.

### 3.1 Why Sim2Sim

Training runs in Isaac Lab (PhysX engine) while deployment runs on hardware, with engine, calibration, and latency differences in between. Deploying a freshly trained policy directly is risky and expensive to debug. Sim2Sim adds a validation step: load the same `policy.onnx` in MuJoCo to confirm the policy did not merely overfit PhysX but learned a transferable gait.

- Validation script: `rl/sim2sim/sim2sim_x2.py` (GUI, FSM, key control, disturbance rejection, recording).
- Default model: `--onnx` defaults to the bundled deployment model `x2_deploy_pkg/models/policy.onnx`, so omitting the flag evaluates that model. Pass an explicit path to evaluate your own export.

### 3.2 Running

```bash
# Option A: full FSM + live keys (WASD+QE), closest to the deploy_x2.py state machine
python rl/sim2sim/sim2sim_x2.py

# Option B: skip FSM, walk directly with a fixed forward velocity
python rl/sim2sim/sim2sim_x2.py --no-fsm --cmd_vx 0.3

# Option C: explicit ONNX model (bundled model, or an export from a training run)
python rl/sim2sim/sim2sim_x2.py \
    --onnx x2_deploy_pkg/models/policy.onnx

# Or a model exported by a specific training run
python rl/sim2sim/sim2sim_x2.py \
    --onnx rl/agibot_rl_lab/logs/rsl_rl/agibot_x2_29dof_velocity/<run>/exported/policy.onnx

# Option D: no GUI (remote server / no desktop), EGL offscreen recording
MUJOCO_GL=egl python rl/sim2sim/sim2sim_x2.py --no-fsm --cmd_vx 0.3 --record sim_walk.mp4 --duration 10
```

Options A and B need a GLX desktop for the MuJoCo viewer. Without a GUI only option D works (`--record` with `MUJOCO_GL=egl` offscreen rendering); otherwise the viewer cannot start.

Recording also needs `imageio` with its ffmpeg backend (`pip install imageio imageio-ffmpeg`), or the write step fails with a missing backend.

[![MuJoCo Sim2Sim demo](../assets/sim2sim-1-cover.png)](../assets/sim2sim-1.webm)

*MuJoCo Sim2Sim: the policy walks forward steadily at cmd_vx (50 Hz inference, same `policy.onnx` across engines). Click the cover to play.*

### 3.3 Parameters

| Option | Default | Description |
| --- | --- | --- |
| `--onnx` | `x2_deploy_pkg/models/policy.onnx` (bundled model) | ONNX model path; pass the path of your own export to evaluate it |
| `--xml` | `x2_urdf/X2_URDF-v1.3.0/scene.xml` | MuJoCo scene XML |
| `--cmd_vx` | `0.3` | Fixed forward velocity (m/s), **only in `--no-fsm` mode**; ignored with FSM, which uses key control |
| `--cmd_vy` | `0.0` | Fixed lateral velocity |
| `--cmd_vyaw` | `0.0` | Fixed yaw rate |
| `--no-fsm` | false | Skips the FSM and enters `RL_ACTIVE` directly |
| `--record` | none | Records video to a file (such as `sim_walk.mp4`) via EGL offscreen rendering, no GUI needed |
| `--duration` | `10.0` | Simulation duration in seconds, **only with `--record`** |
| `--initial_cmd_vx` | `0.2` | In FSM mode, the value `RL_ACTIVE` jumps to from 0 on the first W press. Measured behaviour is stable walking only at cmd_vx ≥ 0.2; below that the policy stands still |
| `--cmd_vx_step` | `0.1` | W/S velocity step |
| `--cmd_vx_max` / `--cmd_vx_min` | `1.0` / `-1.0` | Forward velocity limits |
| `--cmd_vy_step` | `0.1` | A/D lateral step (clamped to ±0.3) |
| `--cmd_vyaw_step` | `0.1` | Q/E yaw step (clamped to ±0.2) |
| `--imu_pitch_bias` | `0.0` | Simulates an IMU pitch zero offset by adding a constant to projected_gravity[x]. Positive means the robot leans forward, negative backward (for example `0.08` simulates a +0.08 hardware offset), matching the training-side IMU bias DR |

### 3.4 Key control

The full FSM is `DAMPING → [Enter/Space] → JOINT_DEFAULT → STANDUP → RL_ACTIVE`. On entering `RL_ACTIVE`, `forward_velocity=0` (stand first); the robot walks only after you press W.

| Key | Action |
| --- | --- |
| `Enter` / `Space` | `DAMPING → JOINT_DEFAULT` (advances the FSM). Note: in `RL_ACTIVE`, `Space` means "zero all velocities and stand still" |
| `W` / `S` | Forward / backward ±step. Note: the first W jumps from 0 to `initial_cmd_vx` (default 0.2), then accumulates by step |
| `A` / `D` | Strafe left / right ±vy_step |
| `Q` / `E` | Turn left / right ±vyaw_step |
| `I` / `K` / `J` / `L` | Apply one 100 ms external impulse: forward / backward / left / right (base 100 N, scalable with number keys) |
| `U` | Apply one impulse in a random direction (base 150 N) |
| `1`–`5` | Set impulse multiplier (1=100 N … 5=500 N); applies to the next direction key |
| `Backspace` | Switch from any RL / transition state to `DAMPING` (emergency damping) |
| `Esc` | Exit in `DAMPING` / `ESTOP` |
| `?` | Print full key help |

Keys match `deploy_x2.py` so habits carry over to hardware. In `RL_ACTIVE`, an attitude beyond `GRAVITY_PITCH_LIMIT=0.72` (about 46°, aligned with the training `bad_orientation` limit_angle=0.8) triggers `ESTOP` automatically.

### 3.5 Three control frequencies

The policy rate is always 50 Hz (`POLICY_DT=0.02`); only the physics step and decimation differ across the three targets, which is why Sim2Sim is valid. The policy infers every 20 ms regardless of the underlying PD frequency.

| Environment | sim_dt | PD rate | decimation | Policy rate |
| --- | --- | --- | --- | --- |
| Isaac Lab training | 0.005 s | 200 Hz | 4 | 50 Hz |
| MuJoCo Sim2Sim | 0.001 s | 1000 Hz | 20 | 50 Hz |
| Real robot | ~0.001 s | ~1000 Hz | commands at 200 Hz (`CONTROL_DT=0.005`) | 50 Hz |

On the Sim2Sim side, `SIM_DT=0.001` and `DECIMATION = int(POLICY_DT / SIM_DT) = int(0.02 / 0.001) = 20` are defined in `x2_config/sim/sim_config.py` (`POLICY_DT` comes from the shared source `x2_config/shared/policy_defs.py`), meaning one policy inference every 20 physics steps at 1 kHz, or 50 Hz.

Real-robot commands at 200 Hz correspond to `CONTROL_DT=0.005` in `deploy_x2.py` (the control loop infers every `int(POLICY_DT/CONTROL_DT)=4` ticks, or 50 Hz). The inner motor PD loop runs above 1 kHz inside the driver, which is a different thing from the command rate.

Matching frequencies is not enough: **joint order and observation layout must match bit for bit across all three targets**. Otherwise the policy reads misaligned observations and emits misaligned actions, which looks like a broken policy but is really a data alignment error. The joint order, observation layout, `ACTION_SCALE`, `OBS_TERM_DIMS`, `HISTORY_LENGTH`, and related constants are defined once in `x2_config/shared/policy_defs.py`.

1. **Action mapping**: `target_pos = action × 0.25 + default_pos` (`ACTION_SCALE = 0.25`). The 29-D action maps to joint targets by `ACTION_JOINT_ORDER`, then goes through PD control.
2. **Observation layout**: 500-D total, 100-D per frame × 5 frames of history (`HISTORY_LENGTH=5`). Each 100-D frame concatenates six terms in `OBS_TERM_DIMS` order:

   | obs term | Dim | scale |
   | --- | --- | --- |
   | base_ang_vel | 3 | ×0.25 |
   | projected_gravity | 3 | ×1.0 |
   | velocity_commands | 3 | ×1.0 |
   | joint_pos_rel | 31 | (relative to default, ×1.0) |
   | joint_vel_rel | 31 | ×0.05 |
   | last_action | 29 | ×1.0 |

   Total 3+3+3+31+31+29 = **100**, ×5 = **500**.

   - `joint_pos_rel` and `joint_vel_rel` use **31 dims** (the URDF has 31 revolute joints including head_yaw / head_pitch) while the action is only **29 dims** (head is not part of RL). On the MuJoCo side the head joints use `KP=0` (no position tracking) and `KD=2.0` (velocity damping only), so they are not driven by the policy and damp to rest with negligible effect.
   - `joint_vel` scale is **0.05** on the training side (the unitree_rl_lab convention); training and deployment must agree and must not be mixed.

History is concatenated **per-term** (each obs term keeps its own 5-frame CircularBuffer, oldest first), not per-frame. A wrong concatenation makes the policy behave obviously wrong.

### 3.6 Acceptance criteria

The core criterion is **stable forward walking at cmd_vx=0.2**. A working policy should travel metres in 10 s at cmd_vx=0.2 (about 0.16 m/s actual). Near-zero displacement with stepping in place means failure.

| Metric | Pass criteria | Notes |
| --- | --- | --- |
| Forward displacement | About 1.5 m or more in 10 s at cmd_vx=0.2 (about 0.16 m/s actual) | Matching the command magnitude is enough; slightly lower actual speed is normal at low speed |
| Action norm \|a\| steady state | About **3.2–3.7** | Matches hardware measurements; too large means jitter, too small may mean a stalled policy standing still |
| yaw drift | Smaller is better; systematic yaw rate bias under a straight command should approach 0 | See the deeper evaluation below |
| pelvis height | Stable near the training base_height (0.68) with small std | `--record` prints `Pelvis height: mean ± std` |

**Deeper evaluation: 30 s and multiple seeds**

A 10 s snapshot cannot expose accumulated yaw drift, since yaw accumulates and a systematic bias is hard to see quickly. Recommended:

1. **Extend to 30 s** and check whether yaw drifts steadily in one direction rather than oscillating. A stable non-zero yaw rate bias under a straight command (for example −0.03 rad/s, about −50° over 30 s) indicates an intrinsic yaw bias rather than instability.
2. **5-seed joint perturbation (±0.02 rad per joint)** and report yaw mean and std. A small std means the bias is intrinsic and reproducible; a large std means the policy is sensitive to initial conditions and less robust.
3. **Keep test commands inside the training distribution.** Training uses a curriculum: initially ±0.1 per axis, with limits `x ∈ (−1.0, 1.0)`, `y ∈ (−0.3, 0.3)`, `yaw ∈ (−0.2, 0.2)`. Evaluate within that range: vx may reach 1.0, but `vyaw` beyond 0.2 is out of distribution, so you would be testing extrapolation failure rather than policy quality.

**Evaluation limits**: Sim2Sim runs on flat ground with fixed commands from zero initial velocity, while hardware has rough terrain, changing teleop commands, and external disturbances. Good Sim2Sim robustness does not guarantee hardware success; the sim-real gap is not fully covered. **Sim2Sim passing is necessary, not sufficient.**

### 3.7 Headless evaluation and recording

Without a GUI (remote server / no desktop), use `--record` with `MUJOCO_GL=egl` offscreen rendering to run fixed commands, record video, and print metrics:

```bash
# 30 s straight-line evaluation with recording (bundled deployment model)
MUJOCO_GL=egl python rl/sim2sim/sim2sim_x2.py --no-fsm --cmd_vx 0.2 \
    --onnx x2_deploy_pkg/models/policy.onnx --record sim_walk.mp4 --duration 30
```

For multi-model or multi-scenario regression, wrap the script in a shell loop with different `--onnx` and commands.

### 3.8 Disturbance and fidelity tests

`sim2sim_x2.py` offers two sim2real diagnostics, both research tools rather than training configuration:

[![Impulse response demo](../assets/sim2sim-2-cover.png)](../assets/sim2sim-2.webm)

*Impulse response: after one external impulse on the torso the policy recovers its gait (`I/J/K/L` pick direction, number keys `1`–`5` set the multiplier). Click the cover to play.*

1. **Interactive impulse response**: `I/J/K/L` for forward / backward / left / right and `U` for a random direction apply a 100 ms impulse to the torso; number keys `1`–`5` set the multiplier (1=100 N … 5=500 N, random direction base 150 N). Use it to observe recovery under different directions and strengths.
2. **IMU pitch zero bias** (`--imu_pitch_bias`): adds a constant to projected_gravity[x] to simulate IMU mounting or calibration offset, aligned with the training-side IMU bias randomization. Sweeping it alone shows how much attitude bias the policy tolerates.

Sim2Sim PD gains (`KP` / `KD`) come from the single source `x2_config/joint_gains.yaml`, read by training (`agibot.py`), Sim2Sim, and deployment (`deploy_x2.py`), so **one edit applies to all three**. The set is a simulation recipe, not hardware-identified.

### 3.9 One known intentional difference

Sim2Sim emulates `DAMPING` with PD hold (`apply_damping` sends `-DAMPING_KD * vel`, with coefficients from `joint_gains.yaml`, default 5.0 with per-joint overrides, consistent with deploy). Truly setting kp=0 in simulation makes the robot collapse and prevents standing up, so simulation uses PD hold while hardware uses real damping. This is a known intentional difference, not a defect.

Once Sim2Sim passes, continue to section 4.

## 4. Real-robot Sim2Real deployment

This is the final stage. This section covers how to move safely from `env_check` to RL walking on hardware, and describes the state machine (FSM), safety mechanisms, and model rollback path.

### 4.1 Overview

- **Deployment model**: `x2_deploy_pkg/models/policy.onnx` (bundled default; after syncing to the robot it lives at `models/policy.onnx`).
- **Deployment script**: `x2_deploy_pkg/deploy_x2.py` (Python, based on aimdk_msgs and ROS2).
- **Rates**: 50 Hz policy inference (`POLICY_DT=0.02`) / 200 Hz command output (`CONTROL_DT=0.005`; the control loop infers once every `int(POLICY_DT/CONTROL_DT)=4` ticks).

The source path is `x2_deploy_pkg/deploy_x2.py`; on the robot you run the deployment copy `deploy_x2.py`. Below, `<robot-ip>` / `<robot-user>` are placeholders for the actual robot IP and login. The robot side is a deployment copy (not git), so local changes must be resynced with `x2_deploy_pkg/deploy_to_board.sh` to take effect.

### 4.2 Pre-deployment preparation

**Source the environment**

```bash
source /opt/ros/humble/setup.bash
source <aimdk-workspace>/install/setup.bash
```

`<aimdk-workspace>/install/setup.bash` provides `aimdk_msgs` (`JointStateArray` / `JointCommandArray` / `Imu`). Without it, `deploy_x2.py` exits at startup with `aimdk_msgs not found`.

**One-shot deployment to the robot**

From the code root on the host, the deployment script syncs files to the robot, checks the model md5 in both directions, and runs `env_check.sh` on the robot:

```bash
bash x2_deploy_pkg/deploy_to_board.sh <robot-user> <robot-ip> [board-dir]   # board-dir defaults to x2_deploy
```

`env_check.sh` checks Python, ROS2, aimdk_msgs, rclpy and sensor_msgs, onnxruntime, numpy, PyYAML, `models/policy.onnx`, the deploy script and config files (`deploy_x2.py`, `x2_config/joint_gains.py` / `joint_gains.yaml`, `x2_config/shared/policy_defs.py` / `shared/keyboard.py`, `x2_config/deploy/deploy_config.py` / `deploy/rc_control_proxy.py`), and the `/aima/hal` topic list. All must pass before continuing.

`env_check.sh` occasionally reports waist/state missing because of the `ros2 topic list` 5-second timeout combined with DDS discovery delay; waist/state actually publishes at 500 Hz, and rerunning usually clears it.

**Manual deployment (fallback)**

If you skip the one-shot script, `scp` `x2_deploy_pkg/deploy_x2.py`, `x2_deploy_pkg/env_check.sh`, the whole `x2_config/` (gains `joint_gains.{py,yaml}` plus the `shared/` and `deploy/` subdirectories, all required), and `x2_deploy_pkg/models/policy.onnx` to `~/<board-dir>/` on the robot (the model goes into its `models/` subdirectory). On the robot, source ROS2 and the AimDK workspace, then `cd ~/<board-dir> && bash env_check.sh`; also run `md5sum models/policy.onnx` on both host and robot to confirm they match.

**Disabling the robot's native MC**

RL deployment requires the robot's own MC (Motion Controller) to be off; otherwise two controllers publish joint commands that conflict.

```bash
# Check mc state first
ssh <robot-user>@<robot-ip> "aima em get-app mc"
```

Handle the two cases:

| `get-app mc` returns | Action |
| --- | --- |
| `Running` | Run `ssh <robot-user>@<robot-ip> "aima em stop-app mc"` to stop it |
| `Idle` | Run `ssh <robot-user>@<robot-ip> "aima em start-app mc && sleep 2 && aima em stop-app mc"` |

After boot, mc may be `Idle`, in which case joint state is published only once as a `TRANSIENT_LOCAL` latched message rather than continuously, freezing the RL observations (`deploy_x2.py` stalls at sensor-ready). For `Idle`, first `start-app` to bring the publisher up, `sleep 2` until publishing is stable, then `stop-app` to release control; joint state keeps publishing at 500 Hz afterwards.

### 4.3 Stepwise deployment, Step 0–3

After the one-shot deployment, ssh to the board and `cd ~/<board-dir>`, then execute **in order**, confirming each step before moving on. `deploy_x2.py` already contains the DAMPING → JOINT_DEFAULT → STANDUP → RL_ACTIVE state machine, so separate damping or stand-up test scripts are unnecessary.

| Step | Command | Expected behaviour / notes |
| --- | --- | --- |
| **Step 0** | `bash x2_deploy_pkg/deploy_to_board.sh <robot-user> <robot-ip>` (on the host) | Files synced, md5 matches both ways, robot-side `env_check.sh` fully passes |
| **Step 0.5** | `ssh <robot-user>@<robot-ip> "aima em get-app mc"`, then stop mc by state | `Running` → `stop-app mc`; `Idle` → `start-app mc && sleep 2 && stop-app mc` |
| **Step 1** | (ssh to board, `cd ~/<board-dir>`) `python3 deploy_x2.py` | After sensors ready it enters DAMPING (joints go soft); press Enter twice to advance JOINT_DEFAULT → STANDUP (staged switch to training gains, smooth interpolation of joint angles with smoothstep and cosine curves, standing without impact) → automatic RL_ACTIVE, standing still at cmd_vx=0 (self-supporting when the hoist is released, recovering from small disturbances, \|a\| steady state about 3.5–4.0) |
| **Step 2** | (same session) press **W** to walk | The first W jumps from 0 to `initial_cmd_vx=0.2`; later W/S changes speed by `cmd_vx_step=0.1` |
| **Wrap-up** | `ssh <robot-user>@<robot-ip> "aima em start-app mc"` | Start the robot's native MC again and restore normal operation |

Before starting, also confirm no stray deploy_x2 process remains:

```bash
ps aux | grep deploy_x2
```

Terminate any leftovers first.

### 4.4 FSM and safety mechanisms

**Six-state FSM**

`deploy_x2.py` uses a three-stage transition FSM (the `State` enum):

```mermaid
flowchart LR
    W["WAITING<br/>waiting for sensors"] --> D["DAMPING<br/>pure damping"]
    D -->|Enter / Space| J["JOINT_DEFAULT<br/>soft PD half-squat"]
    J -->|interpolation done + Enter| S["STANDUP<br/>hard PD standing"]
    S -->|auto after 1.5s| R["RL_ACTIVE<br/>50 Hz policy inference"]
    R -->|tilt beyond limit| E["ESTOP<br/>tip-over stop"]
    R -->|Backspace| D
    E -->|Backspace| D
```

| State | Meaning | Entry condition |
| --- | --- | --- |
| `WAITING` | Waiting for IMU and leg/waist/arm joint state | Initial state on startup |
| `DAMPING` | Pure damping on all joints (kp=0, kd=`damping_kd`), joints go soft | Automatic once sensors are ready |
| `JOINT_DEFAULT` | Soft PD half-squat preparation, 1.5 s smoothstep interpolation | Enter/Space in DAMPING |
| `STANDUP` | Hard PD (training KP/KD) standing at the RL default pose, 1.5 s cosine interpolation | Enter/Space after JOINT_DEFAULT interpolation finishes |
| `RL_ACTIVE` | 50 Hz policy walking, cmd_vx=0 on entry | Automatic 1.5 s after STANDUP interpolation completes |
| `ESTOP` | Tip-over stop, sends damping | Automatic in RL_ACTIVE when tilt exceeds the limit |

On entering RL_ACTIVE, `velocity_cmd` is forced to zero (`velocity_cmd[0]=0.0` in `_enter_rl_active`), following the "stand first, walk later" rule; the robot walks only after an explicit W press.

**Keys**

| Key | Action | Notes |
| --- | --- | --- |
| `Enter` / `Space` | Advance the FSM: DAMPING→JOINT_DEFAULT; after interpolation→STANDUP | Requires two Enter presses |
| `W` / `S` | Forward / backward ±`cmd_vx_step` (0.1) | First W jumps from 0 to `initial_cmd_vx` (0.2); clamped to [`cmd_vx_min`=-0.3, `cmd_vx_max`=0.5] |
| `A` / `D` | Strafe left / right ±`cmd_vy_step` (0.1) | Clamped to [-0.3, 0.3] |
| `Q` / `E` | Turn left / right ±`cmd_vyaw_step` (0.1) | Clamped to [-0.2, 0.2] |
| `Space` (in RL_ACTIVE) | Zero all velocities (stand still) | Clears vx/vy/vyaw |
| `Backspace` | Switch from any RL / transition state to DAMPING (emergency damping) | Press before a fall to preserve logs |
| `Esc` | Exit in DAMPING/ESTOP/WAITING | No effect in RL_ACTIVE; press Backspace first |
| `Ctrl+C` | Send 5 damping frames in any state and exit | Safe exit |
| `?` | Print full key help | |

**Safety mechanisms**

| Mechanism | Value / implementation | Notes |
| --- | --- | --- |
| `DAMPING_KD` | **Default 5.0**, with per-joint overrides (hip pitch 9.0, hip roll/yaw and knee 8.0, ankle pitch 7.5, ankle roll 3.0, etc.); single source `x2_config/joint_gains.yaml` | `--damping_kd` only changes the fallback for joints not listed in the YAML; listed joints keep their YAML values |
| `GRAVITY_PITCH_LIMIT` | **1.0** (gravity projection component threshold) | Tip-over backstop |
| Action clip | `±5.0` (`np.clip(output[0], -5.0, 5.0)`) | Hard output clip |
| Action delta clip | `ACTION_DELTA_LIMIT=0.5` (per-step change of the target position) | Prevents single-step jumps |
| Damping on start | Enters DAMPING before any position command once sensors are ready | FSM design |
| Cosine-interpolated stand-up | STANDUP uses `0.5*(1-cos(πp))` smoothing over 1.5 s | Standing without impact |
| Ctrl+C safe exit | Sends 5 damping frames in `finally` before shutdown | Safe exit |

`GRAVITY_PITCH_LIMIT` uses the unit gravity vector component (equal to sin(tilt)) as a proxy: during normal walking it stays below 0.15 and does not trigger falsely. A threshold of 1.0 means the component reaches its maximum (about 90°, nearly level) before triggering, so a standing fall barely triggers automatic stop and it acts only as an extreme backstop. Lower the value for earlier intervention (0.72 is about 46°, 0.5 about 30°). The deployment-side `GRAVITY_PITCH_LIMIT`, `ACTION_DELTA_LIMIT`, and `CONTROL_DT` live in `x2_config/deploy/deploy_config.py` (the Sim2Sim counterparts are in `x2_config/sim/sim_config.py`).

**KP/KD are simulation values**: training KP/KD come from the single source `x2_config/joint_gains.yaml` (loaded by `x2_config/joint_gains.py`, so one edit applies to training / Sim2Sim / deployment). RL_ACTIVE and STANDUP use its `rl_gains` (`DEPLOY_KP` / `DEPLOY_KD`); JOINT_DEFAULT uses `standup_gains`. `rl_gains` (robot X2 T2.5) matches training joint by joint; it is a simulation recipe not calibrated on hardware, so real response may differ. Apply measured values to `x2_config/joint_gains.yaml` once available.

### 4.5 RC controller (optional)

Besides the keyboard, the robot's stock RC controller can drive RL walking. Start deployment with `--enable_rc_proxy`:

```bash
python3 deploy_x2.py --enable_rc_proxy
```

The sticks then replace WASD+QE and drive cmd_vx / cmd_vy / cmd_vyaw directly.

The controller can also advance the FSM (other transitions still work from the keyboard). Supported combinations:

| Combination | Action |
| --- | --- |
| `L2 + X` | Enter JOINT_DEFAULT (half-squat preparation) |
| `L2 + ↑` (d-pad up) | Enter STANDUP (stand, then automatic RL_ACTIVE) |
| `L1 + R1 + Create` | Back to DAMPING (damping / emergency) |

| Option | Default | Description |
| --- | --- | --- |
| `--enable_rc_proxy` | off | Enable the RC controller |
| `--rc_velocity_topic` | `/aima/mc/locomotion/velocity` | Controller velocity command topic |
| `--rc_timeout` | `0.5` | Velocity timeout in seconds; RL velocities clear when no command arrives in time |

The robot's native MC must be stopped and the stock RC still running before use.

### 4.6 ROS 2 topic interface

`deploy_x2.py` talks to aimdk topics directly through `rclpy` (not `ros2 service call`, which gets no response on X2).

| Topic | Type | Direction | Notes |
| --- | --- | --- | --- |
| `/aima/hal/joint/{leg,waist,arm,head}/state` | `JointStateArray` | Subscribe | Joint state (position / velocity) |
| `/aima/hal/joint/{leg,waist,arm,head}/command` | `JointCommandArray` | Publish | Joint command (position / stiffness / damping) |
| `/aima/hal/imu/torso/state` | `sensor_msgs/Imu` | Subscribe | Base IMU (orientation quaternion and angular velocity) |

QoS: state subscriptions use `BEST_EFFORT`, command publishing uses `RELIABLE`. `_sensors_ready()` requires only the leg, waist, and arm joint states plus IMU (head is not required).

The torso IMU used in training is physically in the hip / pelvis, which is counter-intuitive. `IMU_TOPIC = "/aima/hal/imu/torso/state"` is the IMU aligned with training, and deployment uses it directly as the base frame; do not switch to the chest topic.

### 4.7 Hardware validation status

All velocity dimensions have been validated on hardware: \|a\| matches the Sim2Sim expectation, ESTOP never triggered, and there is no jitter.

[![On-robot RL walking demo](../assets/sim2real-cover.png)](../assets/sim2real.mp4)

*Real-robot RL walking under hoist protection, with the bundled model validated across the full velocity range. Click the cover to play.*

| Dimension | Range validated | Result |
| --- | --- | --- |
| cmd_vx (forward / backward) | −0.3 ~ 0.5 m/s full range | ✅ Stable, including standing still and high speed |
| cmd_vy (A/D strafe) | ±0.3 m/s | ✅ Stable |
| cmd_vyaw (Q/E turn) | ±0.2 rad/s | ✅ Stable |
| Combined commands (vx + vyaw) | Combinations within the ranges above | ✅ Stable |
| Speed changes (repeated key presses) | Within the ranges above | ✅ Stable |
| Long runs | Continuous operation | ✅ Stable |

The full pipeline is complete.

## 5. FAQ and troubleshooting

Environment and dependency issues are collected in 1.5. This section covers issues specific to training, Sim2Sim, and deployment.

### 5.1 Training and export

| Issue | Cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: unitree_rl_lab` | Extension package not installed, or `third_party/unitree_rl_lab/` is incomplete | Run the two `pip install -e` commands from 1.3 and confirm that directory has `source/` |
| rsl_rl 5.0 incompatible | `ActorCritic` was refactored into `MLPModel` | Migrate the PPO config to `RslRlMLPModelCfg`; `train.py` / `play.py` call `handle_deprecated_rsl_rl_cfg(agent_cfg, "5.0.1")`. Old ActorCritic checkpoints are not interchangeable with the new structure |
| ONNX export IndexError | `MLPModel.forward()` expects a TensorDict input | Use the built-in `MLPModel.as_onnx()` rather than exporting forward directly |
| Wrong obs history concatenation | Per-frame concatenation breaks Sim2Sim behaviour | Concatenate per-term: each observation term keeps its own history buffer |

### 5.2 Sim2Sim

| Symptom | Cause | Fix |
| --- | --- | --- |
| Obviously wrong Sim2Sim behaviour | obs history concatenated per-frame instead of per-term | Switch to per-term: each obs term keeps its own 5-frame history buffer (`TermHistory` in `sim2sim_x2.py`) |
| Viewer cannot start without a GUI | The viewer needs a GLX desktop | Use `MUJOCO_GL=egl` with `--record` for EGL offscreen rendering |
| Recording ends with a missing backend error | imageio's ffmpeg backend is missing | `pip install imageio imageio-ffmpeg` |
| Policy stalls, standing in place, \|a\| nearly constant | Over-regularization makes the policy converge to a "constant action, stand still" local optimum in MuJoCo (deterministic, no exploration noise) | This is a model problem, not a script defect: retrain with less regularization or use a checkpoint that walks properly |
| No movement at cmd_vx < 0.2 | Measured behaviour is stable walking only at cmd_vx ≥ 0.2; low speeds default to standing | Start with `--initial_cmd_vx 0.2` (first W jumps straight to 0.2) rather than starting from 0.1 |

### 5.3 Real-robot deployment

| Issue | Symptom | Fix |
| --- | --- | --- |
| `env_check.sh` falsely reports waist/state missing | `ros2 topic list` 5-second timeout combined with DDS discovery delay | `waist/state` actually publishes at 500 Hz; rerunning usually clears it |
| waist/state depends on mc initialization | While mc is Idle, joint state is published as a single latched message, freezing RL observations and stalling at sensor-ready | Run `start-app mc && sleep 2 && stop-app mc` |
| Model mismatch before deployment | The robot-side `policy.onnx` md5 differs from the host | Deploy with `deploy_to_board.sh`, which verifies md5 in both directions |
| Leftover deploy_x2 process causes conflicting vibration | A previous `deploy_x2.py` did not exit cleanly, so the leftover process and the new node both publish commands | Run `ps aux \| grep deploy_x2` before starting and terminate leftovers |
| `ros2 service call` gets no response on X2 | Centralized DDS discovery issue | Use an rclpy script that talks to topics directly (such as `deploy_x2.py`) instead of the `ros2 service call` CLI |
