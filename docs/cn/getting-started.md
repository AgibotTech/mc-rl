# X2 Locomotion RL 上手指南

[工作目录首页](../../README-cn.md) · [English](../en/getting-started.md)

本指南覆盖灵犀 X2（lx2501 / T2.5，29-DoF 人形）locomotion 模块的完整链路：从环境搭建、PPO 训练、ONNX 导出，到 MuJoCo 跨引擎验证，最终部署到真机。

```text
X2 URDF → Isaac Lab 训练（PPO） → ONNX 导出 → MuJoCo Sim2Sim 验证 → 真机 Sim2Real 部署
```

下文所称**代码根目录**指本目录（即包含 `rl/`、`x2_deploy_pkg/`、`x2_config/` 的目录），未特别说明时命令均在此目录下执行。

## 目录

1. [开发环境搭建](#1-开发环境搭建)
2. [训练与模型导出](#2-训练与模型导出)
3. [MuJoCo Sim2Sim 仿真验证](#3-mujoco-sim2sim-仿真验证)
4. [真机 Sim2Real 部署](#4-真机-sim2real-部署)
5. [常见问题与排查](#5-常见问题与排查)

## 1. 开发环境搭建

X2 locomotion 强化学习全链路（URDF → Isaac Lab 训练 → ONNX 导出 → MuJoCo Sim2Sim → 真机部署）横跨两套互斥的 Python 环境。本节说明代码结构、训练与部署两套环境的搭建方式。

### 1.1 概述：为何需要两套环境

X2 全链路涉及两个 Python 环境，二者**版本互斥，无法合并到同一环境**：

| 角色 | 用途 | Python | 关键依赖 |
| --- | --- | --- | --- |
| **训练机** | Isaac Lab PPO 训练、ONNX 导出、MuJoCo Sim2Sim | conda Python **3.11** | IsaacSim / IsaacLab / rsl_rl |
| **部署机** | 连接真机运行部署脚本 `deploy_x2.py` | 系统 Python **3.10** | ROS2 Humble / aimdk_msgs / onnxruntime |

冲突的根本原因在于：**ROS2 Humble 绑定系统 Python 3.10，而 IsaacLab 要求 Python 3.11**，二者无法共存于同一解释器。因此训练环境使用 conda 隔离，部署环境直接使用系统 Python。两套环境之间唯一的传递产物是导出的 `x2_deploy_pkg/models/policy.onnx`——由训练机产出、部署机加载使用。

### 1.2 代码结构

代码与资产随 SDK 软件包一同提供，本目录（`extra/mc-rl/`）即代码根目录，下文所有命令未特别说明时均在此目录下执行。目录组成如下，确认内容齐全即可进入后续环境搭建：

```text
mc-rl/
├── rl/                          # RL 训练与验证代码
│   ├── agibot_rl_lab/           # X2 机器人定义、RL 任务与 PPO 配置；训练 / 推理脚本位于 scripts/rsl_rl/{train,play}.py
│   ├── sim2sim/                 # Sim2Sim 验证脚本
│   └── train/                   # 批量训练、模型导出与 checkpoint 选择
├── x2_deploy_pkg/               # 真机部署包
│   ├── deploy_x2.py             # 部署主程序
│   ├── env_check.sh             # 部署前自检脚本
│   ├── deploy_to_board.sh       # 一键部署脚本
│   └── models/
│       └── policy.onnx          # 部署模型（训练机导出、部署机加载的唯一传递产物）
├── x2_config/                   # 训练 / Sim2Sim / 部署三方共用的配置层
│   ├── joint_gains.yaml         # 关节 PD 增益单一真源，由同目录 joint_gains.py 加载
│   ├── shared/                  # 三方共享常量（policy_defs.py）与键位（keyboard.py）
│   ├── deploy/                  # 部署侧专属参数（deploy_config.py：HAL topic 映射、控制参数等）
│   └── sim/                     # Sim2Sim 侧专属参数（sim_config.py：MuJoCo 场景、仿真步长等）
├── third_party/
│   └── unitree_rl_lab/          # 所依赖的宇树训练框架（X2 复用其 mdp）
├── x2_urdf/                     # X2 的 URDF 与 MuJoCo XML 资产
└── docs/                        # 使用文档与演示资源
```

`third_party/unitree_rl_lab` 已作为普通目录并入本仓库，不再是 git 子模块，无需执行 `git submodule update` 即可直接使用。

### 1.3 训练环境

训练机负责 Isaac Lab PPO 训练、ONNX 导出与 MuJoCo Sim2Sim，使用 conda Python **3.11**。

**版本表**

| 组件 | 要求 | 参考实测版本 |
| --- | --- | --- |
| Python | 3.11 | 3.11.15 |
| IsaacSim | 5.1.0 | 5.1.0.0 |
| IsaacLab | 2.3.2 | 2.3.2 |
| rsl_rl (rsl_rl_lib) | 5.0.1 | 5.0.1 |
| MuJoCo | ≥ 3.0 | 3.7.0 |
| PyTorch | CUDA 构建 | 2.7.0+cu128 |
| numpy | — | 1.26.0 |
| onnxruntime | — | 1.24.4 |
| NVIDIA 驱动 | ≥ 580.65 | 580.126.09 |
| GPU | RTX 5090 | RTX 5090 |

**关键依赖安装**

各组件版本要求见上文「版本表」。请按以下顺序安装：

1. **NVIDIA 驱动**：按 NVIDIA 官方文档安装。
2. **PyTorch（CUDA 构建）**：参见 [PyTorch 官网](https://pytorch.org/get-started/locally/)，按本机 CUDA 版本选择。
3. **Isaac Sim / Isaac Lab**：参见 [Isaac Lab 官方安装文档](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)，推荐采用其提供的 conda 流程（可一并安装 Isaac Sim）。
4. 激活训练环境，并指定 Isaac Lab 安装目录：

   ```bash
   conda activate isaaclab
   export ISAACLAB_PATH=<isaaclab-path>   # 指向本机 Isaac Lab 安装目录，按实际路径填写
   ```

5. 安装其余 Python 依赖（MuJoCo、rsl_rl、onnxruntime、numpy）：

   ```bash
   pip install mujoco rsl-rl-lib onnxruntime numpy
   ```

**安装本仓两个扩展包**

在已激活的训练环境中，将 `unitree_rl_lab` 与 `agibot_rl_lab` 两个包以 **editable 模式**（`pip install -e`）安装：

```bash
pip install -e third_party/unitree_rl_lab/source/unitree_rl_lab   # 宇树框架（复用其 mdp）
pip install -e rl/agibot_rl_lab/source/agibot_rl_lab              # 灵犀 X2（机器人 / 任务 / PPO / 脚本）
```

editable 模式（`-e`）不复制源码，而是将仓库中的源码目录直接链接进 Python 环境，修改源码即时生效、无需重新安装，便于调试训练配方时反复修改 `velocity_env_cfg.py` 等文件。

两个包的分工：

- **`unitree_rl_lab`** 作为底层框架被复用，X2 仅 `import` 其 `mdp`（reward / curriculum / observation），不修改其源码。
- **`agibot_rl_lab`** 是 X2 自身的实现，含训练脚本与 PPO 配置（已针对 X2 适配）。

安装完成后，即可在此环境中执行训练（`train.py`）、导出（`play.py --export-only`）与 Sim2Sim（`rl/sim2sim/sim2sim_x2.py`），详见第 2、3 节。

### 1.4 部署环境

**部署环境版本表**

| 组件 | 版本 |
| --- | --- |
| Python | 3.10 |
| ROS2 | Humble |
| aimdk_msgs | AimDK workspace |
| onnxruntime | ≥ 1.16 |
| numpy | 系统 / `pip3 install --user numpy` |
| PyYAML | 系统 / `pip3 install --user PyYAML` |

部署机**不安装 conda、不安装 IsaacLab**，直接使用系统 Python 3.10，以避免与 ROS2 的 Python 版本冲突（参见 1.5）。若缺少 `onnxruntime`、`numpy` 或 `PyYAML`，可通过 `pip3 install --user <包名>` 安装到用户目录。

`PyYAML` 常被忽略但不可缺少：`x2_config/joint_gains.py` 会 `import yaml` 加载增益文件，缺它 `deploy_x2.py` 启动即失败。

**source 顺序**

部署前须依次 source 两个 setup：先 ROS2 base，再 AimDK workspace。

```bash
source /opt/ros/humble/setup.bash
source <aimdk-workspace>/install/setup.bash    # AimDK workspace，按本机实际路径
```

AimDK workspace 路径以本机实际安装为准。验证方式：source 后执行以下命令，能成功 import 即配置正确：

```bash
python3 -c "from aimdk_msgs.msg import JointCommandArray"
```

### 1.5 常见问题与排查

| 问题 | 原因 | 解决 |
| --- | --- | --- |
| **Python 版本冲突** | ROS2 为 py3.10、IsaacLab 为 py3.11，二者互斥 | 训练使用 conda（py3.11）、部署使用系统 Python（py3.10），物理隔离 |
| **`aimdk_msgs` 无法 import** | 未 source AimDK workspace | 执行 `source <aimdk-workspace>/install/setup.bash` 后重新运行 |
| **`env_check.sh` 偶尔误报 `waist/state` 缺失** | `ros2 topic list` 5 秒超时叠加 DDS 发现延迟 | `waist/state` 实际以 500 Hz 正常发布，**重新运行通常即可恢复**；若持续缺失，参见第 4.2 节 waist 与 mc 初始化相关说明 |
| **`ros2 service call` 在 X2 上无响应** | 中心化 DDS 发现问题 | 改用 rclpy 脚本直接收发 topic（如部署主程序 `deploy_x2.py`），不依赖 `ros2 service call` 命令行，详见第 4 节 |
| **`python3 deploy_x2.py` 报 `rclpy._rclpy_pybind11` ImportError** | 开发机安装了 conda/miniforge，默认 `python3` 指向 conda Python，与 ROS2 为 py3.10 编译的 C 扩展 ABI 不匹配 | 部署脚本须使用**系统 Python 3.10** 运行：先执行 `conda deactivate` 退出 conda，确认 `which python3` 不指向 miniforge 路径（必要时显式使用 `/usr/bin/python3`），再 source ROS2 与 AimDK |
| **`ModuleNotFoundError: No module named 'yaml'`** | 部署机缺 PyYAML，`joint_gains.py` 无法加载增益 | `pip3 install --user PyYAML` |
| **`ModuleNotFoundError: No module named 'imageio'`**（Sim2Sim 录制） | 录制视频需要 imageio 及其 ffmpeg 后端 | `pip install imageio imageio-ffmpeg` |

**KP/KD 的来源与性质**（贯穿训练与部署）：关节 KP/KD 来源于单一真源 `x2_config/joint_gains.yaml`（经 `x2_config/joint_gains.py` 加载），训练 `agibot.py`、Sim2Sim 与部署 `deploy_x2.py` 三方均从此处读取，**改一处即三方同步生效**。其中 `rl_gains`（机型 X2 T2.5）为**仿真值、非真机实测**；站立相 `standup_gains` 与阻尼 `damping_kd` 为实测值。搭建环境时无需修改、知悉即可。

### 1.6 只做验证时的最小环境

若不自训练、只验证随仓模型，可以只装其中一套环境：

| 验证目标 | 需要的环境 | 不需要 |
| --- | --- | --- |
| 只跑 MuJoCo Sim2Sim | 任意含 `mujoco` + `onnxruntime` + `numpy` 的 Python 3.10/3.11 环境 | IsaacLab、ROS2、机器人 |
| 只跑真机部署 | 部署机（ROS2 + aimdk_msgs + onnxruntime + PyYAML） | IsaacLab、conda、训练机 |

两条链路的代码依赖完全隔离：

- `rl/sim2sim/sim2sim_x2.py` 只 `import mujoco`、`onnxruntime`、`numpy`、`imageio`，不含任何 `rclpy` 或 `agibot_rl_lab` 引用。
- `x2_deploy_pkg/deploy_x2.py` 只 `import numpy`、`onnxruntime`、`rclpy`、`sensor_msgs`，不引用 `rl/` 目录。

两者都只从 `x2_config/` 读取常量，而该目录是纯 Python 与 YAML 文件，无需编译。

## 2. 训练与模型导出

本节介绍如何在 Isaac Lab + rsl_rl 5.0 下启动 PPO 训练、理解训练配方、从 checkpoint 中选择合适模型，并导出可部署的 `policy.onnx`。

### 2.1 启动训练

```bash
conda activate isaaclab
export ISAACLAB_PATH=<isaaclab-path>   # 指向本机 Isaac Lab 安装目录，按实际路径填写
cd rl/agibot_rl_lab
python scripts/rsl_rl/train.py --task Agibot-X2-29dof-Velocity --num_envs 4096 --headless
```

| 参数 | 含义 | 备注 |
| --- | --- | --- |
| `--task Agibot-X2-29dof-Velocity` | X2 29-DoF 速度任务（在 `agibot_rl_lab.tasks` 注册） | 必填，可选值来自已注册任务 |
| `--num_envs 4096` | 并行环境数 | 不传则使用配置默认值 |
| `--headless` | 无渲染模式（AppLauncher 参数） | 训练时务必开启，以节省显存与算力 |
| `--max_iterations` | 训练迭代上限 | 不传则使用 PPO 配置默认值 `max_iterations=50000` |
| `--seed` / `--distributed` | 随机种子 / 多卡 | 可选 |

训练时长约 **15–19 小时**（RTX 5090，迭代至 40k–50k）。

日志输出目录：

```text
rl/agibot_rl_lab/logs/rsl_rl/agibot_x2_29dof_velocity/<时间戳_run名>/
```

其中 `<时间戳>` 为 `YYYY-MM-DD_HH-MM-SS`。该目录已被 gitignore、不入库，内含 `model_*.pt`（checkpoint）、`params/`（导出的 `env.yaml` / `agent.yaml` 等配置副本）与 TensorBoard 事件文件。

查看训练曲线：

```bash
tensorboard --logdir rl/agibot_rl_lab/logs/rsl_rl/agibot_x2_29dof_velocity
```

### 2.2 训练配方

`velocity_env_cfg.py` 开头即 `from unitree_rl_lab.tasks.locomotion import mdp`，**直接复用 `third_party/` 下 unitree_rl_lab 的 mdp**，在此基础上调整奖励权重（外加 1 个观测 scale、1 个终止阈值）及机器人相关参数。

除复用上游 mdp 外，也可在 `agibot_rl_lab` 内编写本地 mdp 扩展函数（自定义奖励 / 观测 / 事件等），再在 `velocity_env_cfg.py` 的相应 Term 中引用——无需修改上游 `unitree_rl_lab`。X2 配方即以此方式在重力投影观测上加入训练期 IMU pitch 偏置域随机化（本地扩展 `projected_gravity_with_bias`）。

主要奖励权重：

| 项 | 取值 | 作用 |
| --- | --- | --- |
| `track_lin_vel_xy`（std） | **√0.1 ≈ 0.316** | 线速度跟踪（std 越小跟踪越严，利于低速行走） |
| `track_ang_vel_z`（weight） | **1.0** | 转向角速度跟踪 |
| `base_angular_velocity`（`ang_vel_xy_l2`） | **−0.15** | 抑制躯干晃动 |
| `action_rate`（`action_rate_l2`） | **−0.1** | 平滑动作、抑制抖动 |
| `joint_deviation_arms`（`joint_deviation_l1`） | **−0.3** | 约束手臂、减少无关摆动 |
| `base_height`（target） | **0.68** | 目标骨盆站立高度 |
| 终止 `base_height`（min） | **0.3** | 骨盆低于此高度即判定摔倒、提前终止 |
| `base_ang_vel`（obs scale） | **0.25** | 观测归一化，训练与部署一致 |

其余 reward 项沿用 mdp 默认值：alive 0.15、`lin_vel_z_l2` −2.0、`joint_acc` −2.5e-7、energy −2e-5、`flat_orientation` −5.0、`base_height` weight −10、gait 0.5、`feet_clearance` 1.0、`undesired_contacts` −1 等。

速度命令为课程式区间：初始各轴 ±0.1，课程上限 `x ∈ (−1.0, 1.0)`、`y ∈ (−0.3, 0.3)`、`yaw ∈ (−0.2, 0.2)`，见 `velocity_env_cfg.py` 的 `limit_ranges`。

### 2.3 关节 KP/KD 与 effort

| 组 | 关节 | 数量 | Kp | Kd | effort |
| --- | --- | --- | --- | --- | --- |
| 腿部 | hip_pitch | 2 | 120 | 5 | 120 |
| 腿部 | hip_roll | 2 | 100 | 4 | 120 |
| 腿部 | hip_yaw | 2 | 100 | 4 | 120 |
| 腿部 | knee | 2 | 150 | 5 | 120 |
| 脚踝 | ankle_pitch | 2 | 40 | 2 | 36 |
| 脚踝 | ankle_roll | 2 | 40 | 2 | 24 |
| 腰部 | waist_yaw | 1 | 40.18 | 2.56 | 120 |
| 腰部 | waist_pitch/roll | 2 | 200 | 2 | 48 |
| 肩 / 肘 | shoulder_*/elbow | 8 | 50 | 3 | 24–36 |
| 手腕 | wrist_* | 6 | 20 | 2 | 4.8–24 |
| 头部 | head_yaw/pitch | 2 | 0 | 2 | —（URDF 共 31 关节，仅驱动 29，头部不参与 RL；KD=2 仅为 `joint_gains.yaml` 占位） |

- **KP/KD 来源**：单一真源 `x2_config/joint_gains.yaml`（`rl_gains` 段），由 `x2_config/joint_gains.py` 的 `load_gains()` 加载；训练 `agibot.py`、Sim2Sim 与部署 `deploy_x2.py` 三方均从该 YAML 读取，改一处三方同步生效。该套为仿真值、非真机实测，取得真机标定值后改该 YAML 即可重训。
- **effort 来源**：灵犀 X2 URDF 与 MJCF。

### 2.4 checkpoint 选择

- 训练到 final（如 50k）并不等同于最优：训练后期 reward 曲线常出现退化，best 往往位于训练中段。
- 选择 best：`export_best.py` 已内置——按 `Train/mean_reward` 滑动平均自动挑出 best 并导出；也可观察 TensorBoard 中 reward 曲线滑动平均峰值附近，人工选取对应的 `model_<iter>.pt`。
- 部署原则：**使用 best checkpoint 导出，而非 final**。final 由 `play.py` 自动加载，适合快速 sim 回放；正式部署模型应按 `export_best.py` 选 best 导出。

### 2.5 批量实验

`rl/train/batch_train.py` 是一个**批量训练编排器**：内部循环调用 `train.py`，自动顺序运行多组 reward 权重，无需人工值守。单次训练用 `train.py`，批量扫描权重用 `batch_train.py`。

具体运行哪几组由脚本中的 `EXPERIMENTS` 列表定义，针对 `joint_deviation_arms` / `track_ang_vel_z` / `base_angular_velocity` / `action_rate` 四个权重项给出不同组合。脚本自带默认示例为以下 4 组：

| 实验 | `joint_deviation_arms` | `track_ang_vel_z` | `base_angular_velocity` | `action_rate` | 说明 |
| --- | --- | --- | --- | --- | --- |
| exp-E | −0.25 | 0.75 | −0.10 | −0.08 | 较温和的手臂约束与转向跟踪 |
| exp-F | −0.30 | 1.00 | −0.15 | −0.10 | 各项中等强度（与 2.2 默认配方一致） |
| exp-G | −0.25 | 1.00 | −0.10 | −0.08 | 强转向跟踪，其余较温和 |
| exp-H | −0.30 | 1.00 | −0.15 | −0.08 | 组合中等强度 |

以上为脚本自带的默认示例配置，并非固定基线；增删或修改实验直接编辑 `batch_train.py` 顶部的 `EXPERIMENTS` 列表即可。其余未列出的 reward 项保持 2.2 的默认值不变。

机制要点：

1. 脚本会直接改写 `velocity_env_cfg.py` 中的权重后再训练：通过正则替换上述四个权重。
2. 改写前备份为 `velocity_env_cfg.py.bak`，全部运行结束后自动还原原文件。
3. 每组改写后先经 `verify_config` 校验权重已写入，校验失败则跳过该组。
4. 每组在内部以 `MAX_ITER = 40000` 自动调用 `train.py`。

实际只需运行批量脚本本身：

```bash
conda activate isaaclab
export ISAACLAB_PATH=<isaaclab-path>
nohup python rl/train/batch_train.py > batch_train.log 2>&1 &
```

若中途强制终止进程，`velocity_env_cfg.py` 可能未及还原，需手动从 `velocity_env_cfg.py.bak` 恢复。

### 2.6 模型导出

模型导出同时产出两种格式：`policy.onnx`（本项目部署实际使用，由 onnxruntime 加载）与 `policy.pt`（JIT / TorchScript，作为备选格式，供 LibTorch 等运行时使用）。

**方法一：play.py 自动导出**

```bash
cd rl/agibot_rl_lab
python scripts/rsl_rl/play.py --task Agibot-X2-29dof-Velocity --headless --num_envs 1 --export-only
```

- 自动加载该任务最新 run 的 checkpoint（也可用 `--checkpoint <path>` 指定具体 `.pt`）。
- 导出至 `logs/rsl_rl/agibot_x2_29dof_velocity/<run>/exported/policy.onnx`，同时产出 JIT 格式的 `policy.pt`。
- 内部流程：`runner.load(ckpt)` 加载后取 `runner.alg.actor`（MLPModel），经 `policy_nn.as_onnx()` 生成 ONNX wrapper，再由 `torch.onnx.export(opset_version=18)` 导出；JIT 经 `policy_nn.as_jit()` 与 `torch.jit.script` 导出。
- 加 `--export-only` 时导出后即退出、跳过可视化循环；不加则进入实时回放（可配合 `--real-time` 观察步态）。

**方法二：手动导出指定 best checkpoint**

当最优 checkpoint 不是 final 时，使用 `rl/train/export_best.py`。该脚本一站式完成 **best 选择 + 导出**：从 TensorBoard 日志中按 `Train/mean_reward`（滑动平均）挑出 best checkpoint，再从其 `.pt` 重建 MLP 并导出。导出目录自动定为该 run 下的 `exported/`：

```bash
conda activate isaaclab

# 用法一：自动挑选——不带参数时自动定位最新 run，并导出其 best checkpoint
python rl/train/export_best.py

# 用法二：指定 run 目录，导出该 run 的 best checkpoint
python rl/train/export_best.py <run目录>

# 用法三：跳过挑选，直接导出指定 checkpoint
python rl/train/export_best.py <run目录> model_44100.pt
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `log_dir`（位置参数） | 自动定位最新 run | 训练 run 目录路径；省略时在 `rl/agibot_rl_lab/logs/rsl_rl` 下按修改时间取最新 run |
| `model`（位置参数） | 自动按 best 挑选 | 指定具体 checkpoint 文件名（如 `model_44100.pt`），给定时跳过挑选直接导出 |
| `--top` | `5` | 打印 reward 最高的前 N 个 checkpoint 供对照 |
| `--smooth` | `5` | best 选择时 reward 曲线的滑动平均窗口 |
| `--iter` | best | 额外打印该 iter 的详细指标（默认打印 best 的） |

### 2.7 策略网络结构

手动重建网络时需了解 checkpoint 中策略（actor）的结构。其权重位于 `ckpt["actor_state_dict"]`，前缀为 `mlp.`，整体为一个 4 层 MLP：

**500（观测） → 512 → 256 → 128 → 29（动作）**，隐藏层激活函数为 ELU（隐藏维度 `[512, 256, 128]`）。

其中 `distribution.std_param`（维度 29）为 PPO 探索噪声，部署不需要，手动导出时应丢弃。

## 3. MuJoCo Sim2Sim 仿真验证

上真机前，用 MuJoCo（与训练不同的物理引擎）跨引擎验证导出的 ONNX 策略的可迁移性，并通过保真度参数逐维隔离 sim2real gap。这是上真机前的最后一道软件验证环节。

### 3.1 为何需要 Sim2Sim

训练在 Isaac Lab（PhysX 引擎）中进行，部署在真机上，两者之间存在引擎差异、标定差异与延迟差异。将训练好的策略直接部署到真机风险较高、调试代价大。Sim2Sim 在这条链路中间增加一道验证：用 MuJoCo 加载同一份 `policy.onnx`，验证策略并非仅在 PhysX 中过拟合，而是确实学到了可迁移的步态。

- 验证脚本：`rl/sim2sim/sim2sim_x2.py`（带 GUI、FSM、键控、外力抗扰与录制）。
- 默认模型：`--onnx` 的默认值即随仓部署模型 `x2_deploy_pkg/models/policy.onnx`，不传该参数即评估此模型；评估自己训练导出的模型时显式传入导出路径。

### 3.2 运行方式

```bash
# 用法 A：完整 FSM + 实时键控（WASD+QE），最贴近 deploy_x2.py 的状态机逻辑
python rl/sim2sim/sim2sim_x2.py

# 用法 B：跳过 FSM，直接 RL 行走，指定前进速度
python rl/sim2sim/sim2sim_x2.py --no-fsm --cmd_vx 0.3

# 用法 C：显式指定 ONNX 模型文件（如评估随仓部署模型或某次训练导出的模型）
python rl/sim2sim/sim2sim_x2.py \
    --onnx x2_deploy_pkg/models/policy.onnx

# 也可指定某次训练 run 导出的模型
python rl/sim2sim/sim2sim_x2.py \
    --onnx rl/agibot_rl_lab/logs/rsl_rl/agibot_x2_29dof_velocity/<run>/exported/policy.onnx

# 用法 D：无 GUI（如远程服务器 / 无桌面），EGL 离屏录制视频
MUJOCO_GL=egl python rl/sim2sim/sim2sim_x2.py --no-fsm --cmd_vx 0.3 --record sim_walk.mp4 --duration 10
```

用法 A、B 使用 MuJoCo viewer，需要 GLX 桌面环境；无 GUI 时只能使用用法 D（`--record` 配合 `MUJOCO_GL=egl` 离屏渲染），否则 viewer 无法启动。

导出视频除需要 `mujoco` 与 `onnxruntime` 外，还需安装 `imageio` 及 ffmpeg 后端（`pip install imageio imageio-ffmpeg`），否则渲染完成、写文件阶段会报找不到后端。

[![MuJoCo Sim2Sim 演示](../assets/sim2sim-1-cover.png)](../assets/sim2sim-1.webm)

*MuJoCo Sim2Sim：策略在 MuJoCo 中以 cmd_vx 稳定前进行走（50 Hz 推理，跨引擎验证同一份 `policy.onnx`）。点击封面播放。*

### 3.3 参数表

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--onnx` | `x2_deploy_pkg/models/policy.onnx`（随仓部署模型） | ONNX 模型路径；评估自己训练导出的模型时传入对应路径 |
| `--xml` | `x2_urdf/X2_URDF-v1.3.0/scene.xml` | MuJoCo 场景 XML |
| `--cmd_vx` | `0.3` | 固定前进速度（m/s），**仅 `--no-fsm` 模式生效**；FSM 模式忽略此值，改用键控 |
| `--cmd_vy` | `0.0` | 固定横移速度 |
| `--cmd_vyaw` | `0.0` | 固定转向角速度 |
| `--no-fsm` | false | 跳过 FSM，直接进入 `RL_ACTIVE` |
| `--record` | 无 | 录制视频到文件（如 `sim_walk.mp4`），采用 EGL 离屏渲染，无需 GUI |
| `--duration` | `10.0` | 仿真时长（秒），**仅 `--record` 模式生效** |
| `--initial_cmd_vx` | `0.2` | FSM 模式下 `RL_ACTIVE` 首次按 W 时由 0 跳变到的值。策略实测在 cmd_vx ≥ 0.2 时才稳定行走，低于 0.2 时默认原地静止 |
| `--cmd_vx_step` | `0.1` | W/S 调速步长 |
| `--cmd_vx_max` / `--cmd_vx_min` | `1.0` / `-1.0` | 前进速度上下限 |
| `--cmd_vy_step` | `0.1` | A/D 横移调速步长（限幅 ±0.3） |
| `--cmd_vyaw_step` | `0.1` | Q/E 转向调速步长（限幅 ±0.2） |
| `--imu_pitch_bias` | `0.0` | 模拟 IMU pitch 零点偏置：在 projected_gravity[x] 上加常量。正值=机器人实际偏前，负值=偏后（例 `0.08` 模拟实机 +0.08 偏置），与训练侧 IMU 偏置 DR 对齐 |

### 3.4 键控

完整 FSM 流转为 `DAMPING → [Enter/空格] → JOINT_DEFAULT → STANDUP → RL_ACTIVE`。进入 `RL_ACTIVE` 时 `forward_velocity=0`（先站稳），按 W 后方才行走。

| 按键 | 作用 |
| --- | --- |
| `Enter` / `空格` | `DAMPING → JOINT_DEFAULT`（推进 FSM）。注意：`空格` 在 `RL_ACTIVE` 下的作用是「所有速度归零、原地站稳」 |
| `W` / `S` | 前进 / 后退 ±step。注意：首次按 W 由 0 直接跳变到 `initial_cmd_vx`（默认 0.2），之后按 step 累加 |
| `A` / `D` | 左移 / 右移 ±vy_step |
| `Q` / `E` | 左转 / 右转 ±vyaw_step |
| `I` / `K` / `J` / `L` | 施加一次 100ms 外力冲击：向前 / 后 / 左 / 右（基础 100N，可被数字键放大） |
| `U` | 随机方向施加一次外力冲击（基础 150N） |
| `1`–`5` | 设置外力倍数（1=100N … 5=500N），随后再按方向键生效 |
| `Backspace` | 任何 RL / 过渡状态切换至 `DAMPING`（紧急制动） |
| `Esc` | 在 `DAMPING` / `ESTOP` 下退出 |
| `?` | 打印完整键位帮助 |

键位与 `deploy_x2.py` 保持一致，使 Sim2Sim 中的操作习惯可直接迁移到真机。`RL_ACTIVE` 下若姿态超过 `GRAVITY_PITCH_LIMIT=0.72`（约 46° 倾角，对齐训练 `bad_orientation` limit_angle=0.8），自动进入 `ESTOP`。

### 3.5 三套控制频率对照

策略频率恒为 50 Hz（`POLICY_DT=0.02`），三端仅底层物理步长与 decimation 不同——这是 Sim2Sim 得以成立的前提之一：策略每 20 ms 推理一次，与底层 PD 频率无关。

| 环境 | sim_dt | PD 频率 | decimation | 策略频率 |
| --- | --- | --- | --- | --- |
| Isaac Lab 训练 | 0.005 s | 200 Hz | 4 | 50 Hz |
| MuJoCo Sim2Sim | 0.001 s | 1000 Hz | 20 | 50 Hz |
| 真机 | ~0.001 s | ~1000 Hz | 下发 200 Hz（`CONTROL_DT=0.005`） | 50 Hz |

Sim2Sim 侧 `SIM_DT=0.001`、`DECIMATION = int(POLICY_DT / SIM_DT) = int(0.02 / 0.001) = 20` 定义于 `x2_config/sim/sim_config.py`（`POLICY_DT` 取自共享真源 `x2_config/shared/policy_defs.py`），即每 20 个 1 kHz 物理步执行一次策略推理，等于 50 Hz。

真机下发 200 Hz 对应 `deploy_x2.py` 的 `CONTROL_DT=0.005`（控制环每 `int(POLICY_DT/CONTROL_DT)=4` 个 tick 推理一次策略 = 50 Hz）。底层电机 PD 内环在驱动器中以约 1 kHz 以上运行，与下发频率是两个概念。

仅频率一致并不足够，**关节序与观测结构在三端逐位一致**才有效；否则策略读取的观测错位、输出的动作也错位，表现上类似策略失效，实则是数据对齐错误。三端一致的关节序、观测结构与 `ACTION_SCALE`、`OBS_TERM_DIMS`、`HISTORY_LENGTH` 等常量统一定义在 `x2_config/shared/policy_defs.py`。

1. **动作映射**：`target_pos = action × 0.25 + default_pos`（`ACTION_SCALE = 0.25`）。29 维 action 按 `ACTION_JOINT_ORDER` 映射到关节目标位置，再经 PD 控制。
2. **观测结构**：obs 共 500 维，为每帧 100 维 × 5 帧历史（`HISTORY_LENGTH=5`）。每帧 100 维由 6 个 term 按 `OBS_TERM_DIMS` 顺序拼接：

   | obs term | 维度 | scale |
   | --- | --- | --- |
   | base_ang_vel | 3 | ×0.25 |
   | projected_gravity | 3 | ×1.0 |
   | velocity_commands | 3 | ×1.0 |
   | joint_pos_rel | 31 | （相对 default，×1.0） |
   | joint_vel_rel | 31 | ×0.05 |
   | last_action | 29 | ×1.0 |

   合计 3+3+3+31+31+29 = **100**，×5 = **500**。

   - `joint_pos_rel` 与 `joint_vel_rel` 使用 **31 维**（URDF 共 31 个 revolute joint，含 head_yaw / head_pitch），而 action 仅 **29 维**（head 不参与 RL）。MuJoCo 侧 head 关节设 `KP=0`（不做位置跟踪）、`KD=2.0`（仅速度阻尼），即不被策略驱动、阻尼至静止，对策略影响可忽略。
   - `joint_vel` scale 训练端取 **0.05**（unitree_rl_lab 统一惯例）；须保证训练与部署内部一致，不可混用。

历史拼接采用 **per-term** 方式（每个 obs term 独立维护 5 帧 CircularBuffer，oldest first），而非 per-frame。该处若拼接错误会导致策略行为明显异常。

### 3.6 验收标准

核心判据是 **cmd_vx=0.2 时能稳定向前行进**。一个有效的策略，在 cmd_vx=0.2 下 10s 应产生米级位移（实速约 0.16 m/s）；若位移趋近于 0、近似原地踏步，则未通过。

| 指标 | 通过标准 | 说明 |
| --- | --- | --- |
| 前进位移 | cmd_vx=0.2 时约 1.5 m 以上 / 10s（实速约 0.16 m/s） | 与命令量级吻合即可；低速任务下实速略低于命令值属正常 |
| 动作范数 \|a\| 稳态 | 约 **3.2–3.7** | 与真机实测吻合；过大表示抖动，过小可能表示策略停滞、原地静站 |
| yaw 漂移 | 越小越好；直行命令下系统性 yaw rate 偏置应接近 0 | 见下方深度评估 |
| pelvis 高度 | 稳定在训练 base_height（0.68）附近、标准差较小 | `--record` 模式会打印 `Pelvis height: mean ± std` |

**深度评估：30s 与多 seed**

10s 快照不足以暴露累积的 yaw 漂移——yaw 为累积量，短时间内难以看出系统性偏置。建议如下：

1. **将时长延长至 30s**：观察单次轨迹中 yaw 是否呈持续单向偏移（而非震荡）。若 yaw rate 中心存在稳定的非零偏置（例如直行命令下稳定为 −0.03 rad/s，30s 累积约 −50°），说明策略存在系统性 yaw 偏差（属内在行为，而非失稳）。
2. **5-seed 关节扰动（±0.02 rad/joint）**：统计 yaw 的均值与标准差。标准差小说明该偏置为策略内在、可复现；标准差大说明策略对初始扰动敏感、鲁棒性较差。
3. **将测试命令收敛回训练分布**：训练命令为课程式区间——初始各轴 ±0.1，课程上限 `x ∈ (−1.0, 1.0)`、`y ∈ (−0.3, 0.3)`、`yaw ∈ (−0.2, 0.2)`。评估应落在该区间内：vx 最高可到 1.0；但 `vyaw` 超过 0.2 即超出训练分布，测试的是外推失败，而非策略质量。

**评估局限**：Sim2Sim 在平地、固定命令、零初速度条件下进行；真机存在粗糙地面、遥控命令变化与外部扰动。Sim2Sim 鲁棒性数据良好并不保证真机通过——sim-real gap 未被当前评估完全覆盖。**Sim2Sim 通过是必要条件，而非充分条件。**

### 3.7 headless 评估与录制

无 GUI（远程服务器 / 无桌面）时，用 `--record` 配合 `MUJOCO_GL=egl` 离屏渲染跑固定命令、录制视频并打印指标：

```bash
# 30s 直行评估并录制（评估随仓部署模型）
MUJOCO_GL=egl python rl/sim2sim/sim2sim_x2.py --no-fsm --cmd_vx 0.2 \
    --onnx x2_deploy_pkg/models/policy.onnx --record sim_walk.mp4 --duration 30
```

如需多模型 / 多场景批量回归，可在外层用 shell 循环多次调用本脚本（分别传不同 `--onnx` 与命令）。

### 3.8 抗扰与保真度测试

`sim2sim_x2.py` 当前提供两类 sim2real 相关测试手段，均为诊断 / 研究工具，并非训练配置：

[![外力抗扰演示](../assets/sim2sim-2-cover.png)](../assets/sim2sim-2.webm)

*外力抗扰：对躯干施加一次外力冲击后策略自行恢复步态（`I/J/K/L` 选方向、数字 `1`–`5` 设力倍数）。点击封面播放。*

1. **交互式外力抗扰**：`I/J/K/L` 向前 / 后 / 左 / 右、`U` 随机方向，对躯干施加 100ms 外力冲击；数字 `1`–`5` 设置力倍数（1=100N … 5=500N，随机方向基础 150N）。用于观察策略在不同方向、不同强度推扰下的恢复能力。
2. **IMU pitch 零点偏置**（`--imu_pitch_bias`）：在 projected_gravity[x] 上加常量偏置，模拟真机 IMU 安装 / 标定造成的姿态零偏，与训练侧 IMU 偏置域随机化对齐。单独扫此参数，可观察策略对姿态零偏的容忍度。

Sim2Sim 使用的 PD 增益（`KP` / `KD`）来源于单一真源 `x2_config/joint_gains.yaml`，训练 `agibot.py`、Sim2Sim 与部署 `deploy_x2.py` 三方均从该文件加载，**改一处即三方同步生效**。该套增益为仿真值、非真机实测。

### 3.9 一个已知的有意差异

Sim2Sim 的 `DAMPING` 状态以 PD hold 模拟（`apply_damping` 发送 `-DAMPING_KD * vel`，阻尼系数取自 `joint_gains.yaml`，默认 5.0 并按关节覆盖，与 deploy 一致）。仿真中若真正令 kp=0 会塌地无法起立，因此仿真使用 PD hold、实机才使用真实阻尼——这是已知的有意差异，并非缺陷。

Sim2Sim 验收通过后，可继续第 4 节。

## 4. 真机 Sim2Real 部署

这是全链路的最后一站。本节介绍如何在真机上安全地从 `env_check` 自检逐步推进至 RL 行走，并说明状态机（FSM）、安全机制与模型回退路径。

### 4.1 总览

- **部署模型**：`x2_deploy_pkg/models/policy.onnx`（随仓默认模型；同步到机器人后位于 `models/policy.onnx`）。
- **部署脚本**：`x2_deploy_pkg/deploy_x2.py`（Python 实现，基于 aimdk_msgs 与 ROS2）。
- **频率**：50 Hz 策略推理（`POLICY_DT=0.02`）/ 200 Hz 控制下发（`CONTROL_DT=0.005`，控制环每 `int(POLICY_DT/CONTROL_DT)=4` 个 tick 推理一次）。

本机源码路径为 `x2_deploy_pkg/deploy_x2.py`；同步到机器人后运行部署副本 `deploy_x2.py`。下文 `<robot-ip>` / `<robot-user>` 为占位符，请按实际机器人 IP 与登录名替换。机器人侧为部署副本（非 git），本机改动需经 `x2_deploy_pkg/deploy_to_board.sh` 重新同步到机器人方可生效。

### 4.2 上机前准备

**source 环境**

```bash
source /opt/ros/humble/setup.bash
source <aimdk-workspace>/install/setup.bash
```

`<aimdk-workspace>/install/setup.bash` 提供 `aimdk_msgs`（`JointStateArray` / `JointCommandArray` / `Imu`）。未 source 时，`deploy_x2.py` 启动会直接报 `aimdk_msgs not found` 并退出。

**一键部署到机器人**

在上位机（代码根目录）执行一键部署脚本，它会把部署文件同步到机器人、双向校验模型 md5、并在机器人侧自动跑一遍 `env_check.sh`：

```bash
bash x2_deploy_pkg/deploy_to_board.sh <robot-user> <robot-ip> [板子目录]   # 板子目录默认 x2_deploy
```

`env_check.sh` 的检查项包括：Python、ROS2、aimdk_msgs、rclpy 与 sensor_msgs、onnxruntime、numpy、PyYAML、`models/policy.onnx`、部署脚本与配置文件（`deploy_x2.py`、`x2_config/joint_gains.py` / `joint_gains.yaml`、`x2_config/shared/policy_defs.py` / `shared/keyboard.py`、`x2_config/deploy/deploy_config.py` / `deploy/rc_control_proxy.py`）、`/aima/hal` topic 列表，全部通过后方可进入下一步。

`env_check.sh` 偶尔会误报 waist/state 缺失，原因是 `ros2 topic list` 5 秒超时叠加 DDS 发现延迟。waist/state 实际以 500 Hz 正常发布，重新运行通常即可恢复。

**手动部署（备用）**

若不走一键脚本，可手动将 `x2_deploy_pkg/deploy_x2.py`、`x2_deploy_pkg/env_check.sh`、整个 `x2_config/`（增益 `joint_gains.{py,yaml}` 及 `shared/`、`deploy/` 两个子目录，缺一不可）与 `x2_deploy_pkg/models/policy.onnx` 用 `scp` 到机器人 `~/<板子目录>/`（模型放入其 `models/` 子目录），在机器人侧 source ROS2 与 AimDK workspace 后 `cd ~/<板子目录> && bash env_check.sh`；并在上位机与机器人两侧分别 `md5sum models/policy.onnx` 确认一致，避免误用旧模型。

**关闭机器人自带 MC**

RL 部署前必须关闭机器人自带的 MC（Motion Controller），否则两个控制器同时发送 joint command 会产生冲突。

```bash
# 先查询 mc 状态
ssh <robot-user>@<robot-ip> "aima em get-app mc"
```

根据返回的 state 分两种情况处理：

| `get-app mc` 返回 | 处理 |
| --- | --- |
| `Running` | 直接执行 `ssh <robot-user>@<robot-ip> "aima em stop-app mc"` 关闭 |
| `Idle` | 先执行 `ssh <robot-user>@<robot-ip> "aima em start-app mc && sleep 2 && aima em stop-app mc"` |

开机后 mc 可能处于 `Idle` 状态：此时 joint state 仅以 `TRANSIENT_LOCAL` latched 方式发布一帧、不持续，会导致 RL 观测冻结（`deploy_x2.py` 卡在 sensor-ready）。因此 `Idle` 时应先 `start-app` 拉起 publisher，`sleep 2` 等待其稳定发布，再 `stop-app` 释放控制权——之后 joint state 仍持续以 500 Hz 发布。

### 4.3 分步部署 Step 0–3

完成一键部署后，ssh 上板进入 `~/<板子目录>`，**按顺序**执行，每一步确认无异常后再进入下一步。`deploy_x2.py` 内部即包含 DAMPING → JOINT_DEFAULT → STANDUP → RL_ACTIVE 的完整状态机，无需单独的阻尼 / 站立测试脚本。

| 步骤 | 命令 | 期望现象 / 说明 |
| --- | --- | --- |
| **Step 0** | `bash x2_deploy_pkg/deploy_to_board.sh <robot-user> <robot-ip>`（上位机执行） | 同步部署文件、md5 双向一致、机器人侧 `env_check.sh` 各项检查全部通过 |
| **Step 0.5** | `ssh <robot-user>@<robot-ip> "aima em get-app mc"` 后按状态关闭 mc | `Running` 时执行 `stop-app mc`；`Idle` 时执行 `start-app mc && sleep 2 && stop-app mc` |
| **Step 1** | （ssh 上板，`cd ~/<板子目录>`）`python3 deploy_x2.py` | 自检 sensors ready 后进入 DAMPING（关节变软）；按 Enter 两次依次推进 JOINT_DEFAULT → STANDUP（分阶段切换到训练增益，关节角按 smoothstep 与余弦曲线平滑插值到位、平稳站立无冲击）→ 自动进入 RL_ACTIVE，cmd_vx=0 时原地站稳（松开吊装可自持、轻微扰动可恢复，\|a\| 稳态约 3.5–4.0） |
| **Step 2** | （同一会话中）按 **W** 行走 | 首次按 W 由 0 跳变到 `initial_cmd_vx=0.2`；之后按 W/S 以 `cmd_vx_step=0.1` 加减速 |
| **收场** | `ssh <robot-user>@<robot-ip> "aima em start-app mc"` | 启动机器人自带 MC，恢复正常业务状态 |

启动前还应确认无残留的 deploy_x2 进程：

```bash
ps aux | grep deploy_x2
```

若有残留，先将其结束。

### 4.4 FSM 与安全机制

**六态 FSM**

`deploy_x2.py` 采用三段式过渡 FSM（`State` 枚举）：

```mermaid
flowchart LR
    W["WAITING<br/>等待传感器"] --> D["DAMPING<br/>纯阻尼"]
    D -->|Enter / Space| J["JOINT_DEFAULT<br/>软 PD 半蹲"]
    J -->|插值完成 + Enter| S["STANDUP<br/>硬 PD 站立"]
    S -->|1.5s 后自动| R["RL_ACTIVE<br/>50 Hz 策略推理"]
    R -->|倾角超阈值自动| E["ESTOP<br/>倾倒急停"]
    R -->|Backspace| D
    E -->|Backspace| D
```

| 状态 | 含义 | 进入条件 |
| --- | --- | --- |
| `WAITING` | 等待 IMU 与 leg/waist/arm joint state 就绪 | 启动即为此态 |
| `DAMPING` | 全关节纯阻尼（kp=0、kd=`damping_kd`），关节变软 | sensors ready 后自动进入 |
| `JOINT_DEFAULT` | 软 PD 半蹲准备，1.5s smoothstep 插值 | DAMPING 下按 Enter/Space |
| `STANDUP` | 硬 PD（训练 KP/KD）站至 RL 默认姿态，1.5s Cosine 插值 | JOINT_DEFAULT 插值完成后按 Enter/Space |
| `RL_ACTIVE` | 50 Hz 策略推理行走，进入时 cmd_vx=0 站稳 | STANDUP 插值满 1.5s 后自动进入 |
| `ESTOP` | 倾倒急停，发送阻尼 | RL_ACTIVE 中倾角超阈值时自动触发 |

进入 RL_ACTIVE 时 `velocity_cmd` 强制归零（`_enter_rl_active` 中 `velocity_cmd[0]=0.0`）——遵循「先站稳再行走」原则，须由用户显式按 W 后方才行走。

**键控**

| 键 | 作用 | 备注 |
| --- | --- | --- |
| `Enter` / `Space` | 推进 FSM：DAMPING→JOINT_DEFAULT；JOINT_DEFAULT 插值完成后→STANDUP | 需按两次 Enter |
| `W` / `S` | 前进 / 后退 ±`cmd_vx_step`（0.1） | 首次按 W 由 0 跳变到 `initial_cmd_vx`（0.2）；限幅至 [`cmd_vx_min`=-0.3, `cmd_vx_max`=0.5] |
| `A` / `D` | 左移 / 右移 ±`cmd_vy_step`（0.1） | 限幅至 [-0.3, 0.3] |
| `Q` / `E` | 左转 / 右转 ±`cmd_vyaw_step`（0.1） | 限幅至 [-0.2, 0.2] |
| `Space`（RL_ACTIVE 内） | 全部速度归零（原地站稳） | vx/vy/vyaw 全部清零 |
| `Backspace` | 任何 RL / 过渡态切换至 DAMPING（紧急制动） | 摔倒前先按此键以保留日志 |
| `Esc` | DAMPING/ESTOP/WAITING 下退出程序 | RL_ACTIVE 中按 Esc 无效，需先按 Backspace |
| `Ctrl+C` | 任何状态下发送 5 帧阻尼并退出 | 安全退出 |
| `?` | 打印完整键位帮助 | |

**安全机制**

| 机制 | 值 / 实现 | 说明 |
| --- | --- | --- |
| `DAMPING_KD` | **默认 5.0**，按关节覆盖（髋 pitch 9.0、髋 roll/yaw 与膝 8.0、踝 pitch 7.5、踝 roll 3.0 等），单一真源为 `x2_config/joint_gains.yaml` | `--damping_kd` 只改 YAML 未列出关节的兜底值；已列出的关节仍按 YAML 的关节值生效 |
| `GRAVITY_PITCH_LIMIT` | **1.0**（重力投影分量阈值） | 倾倒兜底 |
| Action clip | `±5.0`（`np.clip(output[0], -5.0, 5.0)`） | 输出动作硬限幅 |
| Action delta clip | `ACTION_DELTA_LIMIT=0.5`（相邻目标位置增量限幅） | 防止单步跳变 |
| 阻尼启动 | sensors ready 后先进入 DAMPING，不直接发送位置 | FSM 设计 |
| Cosine 插值站立 | STANDUP 采用 `0.5*(1-cos(πp))` 平滑，时长 1.5s | 无冲击站立 |
| Ctrl+C 安全退出 | `finally` 中发送 5 帧阻尼后再 shutdown | 安全退出 |

`GRAVITY_PITCH_LIMIT` 以单位重力向量分量（等于 sin(倾角)）作为代理：正常行走时该分量小于 0.15、不会误触发。阈值 1.0 对应分量达到上限（约 90°、近乎放平）才触发，对站立姿态下的倾倒几乎不会自动急停，仅作极端兜底；若需在较小倾角即急停，应调小该值（如 0.72 约对应 46°、0.5 约对应 30°）。部署侧阈值 `GRAVITY_PITCH_LIMIT`、`ACTION_DELTA_LIMIT`、`CONTROL_DT` 定义在 `x2_config/deploy/deploy_config.py`（Sim2Sim 侧对应参数见 `x2_config/sim/sim_config.py`）。

**KP/KD 为仿真值**：训练 KP/KD 来源于单一真源 `x2_config/joint_gains.yaml`（经 `x2_config/joint_gains.py` 加载，改一处训练 / Sim2Sim / 部署三方同步生效）。RL_ACTIVE 与 STANDUP 使用其中的 `rl_gains`（`DEPLOY_KP` / `DEPLOY_KD`），JOINT_DEFAULT 使用 `standup_gains`。`rl_gains`（机型 X2 T2.5）与训练逐关节一致；该套增益未经真机标定，为仿真值，真机实际响应可能不同，取得真机系统辨识值后改 `x2_config/joint_gains.yaml` 即可。

### 4.5 RC 手柄控制（可选）

除键盘外，也可用机器人原厂遥控手柄驱动 RL 行走。启动部署时加 `--enable_rc_proxy`：

```bash
python3 deploy_x2.py --enable_rc_proxy
```

启用后由手柄摇杆替代键盘 WASD+QE，直接驱动 cmd_vx / cmd_vy / cmd_vyaw 行走。

手柄也可推进 FSM 状态切换（其余状态切换仍可用键盘）。目前支持的组合键：

| 手柄组合键 | 动作 |
| --- | --- |
| `L2 + X` | 进入 JOINT_DEFAULT（半蹲准备） |
| `L2 + ↑`（方向键上） | 进入 STANDUP（站立，随后自动进入 RL_ACTIVE） |
| `L1 + R1 + 创造键` | 切回 DAMPING（阻尼 / 急停） |

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--enable_rc_proxy` | 关 | 启用 RC 手柄接入 |
| `--rc_velocity_topic` | `/aima/mc/locomotion/velocity` | 手柄速度命令 topic |
| `--rc_timeout` | `0.5` | 手柄速度超时（秒）；超时未收到命令即将 RL 速度清零 |

使用前需已停掉机器人自带 MC 且原厂 RC 仍在运行。

### 4.6 ROS2 topic 接口

`deploy_x2.py` 通过 `rclpy` 直接收发 aimdk topic（不使用 `ros2 service call`，后者在 X2 上会无响应）。

| Topic | 类型 | 方向 | 说明 |
| --- | --- | --- | --- |
| `/aima/hal/joint/{leg,waist,arm,head}/state` | `JointStateArray` | 订阅 | 关节状态（position / velocity） |
| `/aima/hal/joint/{leg,waist,arm,head}/command` | `JointCommandArray` | 发布 | 关节指令（position / stiffness / damping） |
| `/aima/hal/imu/torso/state` | `sensor_msgs/Imu` | 订阅 | base IMU（姿态四元数与角速度） |

QoS：state 订阅采用 `BEST_EFFORT`，command 发布采用 `RELIABLE`。`_sensors_ready()` 仅要求 leg、waist、arm 三组 joint state 与 IMU 就绪（head 非必需）。

训练所用的 torso IMU 实际位于髋部 / 骨盆，命名与直觉相反。`IMU_TOPIC = "/aima/hal/imu/torso/state"` 即训练所对齐的 IMU，部署端直接将其作为 base frame，不应改为 chest topic。

### 4.7 模型实机验证现状

全速度维度均已实机验证通过：\|a\| 与 Sim2Sim 预期吻合，未触发 ESTOP，无震颤。

[![真机 RL 行走演示](../assets/sim2real-cover.png)](../assets/sim2real.mp4)

*真机 RL 行走实拍（吊装保护下，随仓模型全速度维度验证）。点击封面播放。*

| 维度 | 验证范围 | 结果 |
| --- | --- | --- |
| cmd_vx（前进 / 后退） | −0.3 ~ 0.5 m/s 全程 | ✅ 稳定，含静止站立与高速 |
| cmd_vy（A/D 横移） | ±0.3 m/s | ✅ 稳定 |
| cmd_vyaw（Q/E 转向） | ±0.2 rad/s | ✅ 稳定 |
| 复合命令（vx + vyaw） | 上述范围内组合 | ✅ 稳定 |
| 速度切换（连续按键调速） | 上述范围内 | ✅ 稳定 |
| 长时间运行 | 连续运行 | ✅ 稳定 |

至此全链路完成。

## 5. 常见问题与排查

环境与依赖类问题已在 1.5 汇总。本节只列训练、Sim2Sim 与部署三个环节的特有排查项。

### 5.1 训练与导出

| 问题 | 原因 | 解决 |
| --- | --- | --- |
| `ModuleNotFoundError: unitree_rl_lab` | 未安装扩展包，或 `third_party/unitree_rl_lab/` 目录不完整 | 执行 1.3 的两条 `pip install -e`，并确认该目录下有 `source/` |
| rsl_rl 5.0 不兼容 | `ActorCritic` 重构为 `MLPModel` | PPO 配置迁移至 `RslRlMLPModelCfg`；`train.py` / `play.py` 调用 `handle_deprecated_rsl_rl_cfg(agent_cfg, "5.0.1")`。旧 ActorCritic checkpoint 与新结构不互通 |
| ONNX 导出 IndexError | `MLPModel.forward()` 需要 TensorDict 输入 | 使用 `MLPModel.as_onnx()` 内置方法，不要直接 export forward |
| obs history 拼接错误 | 按 per-frame 拼接导致 Sim2Sim 行为异常 | 应按 per-term 拼接：每个观测 term 独立维护 history buffer |

### 5.2 Sim2Sim

| 现象 | 原因 | 解决 |
| --- | --- | --- |
| Sim2Sim 行为明显异常 | obs history 误按 per-frame 拼接 | 改为 per-term：每个 obs term 独立维护 5 帧 history buffer（`sim2sim_x2.py` 的 `TermHistory`） |
| 无 GUI 时 viewer 无法启动 | viewer 需要 GLX 桌面环境 | 使用 `MUJOCO_GL=egl` 配合 `--record` 走 EGL 离屏渲染 |
| 录制结尾报找不到 backend | 缺 imageio 的 ffmpeg 后端 | `pip install imageio imageio-ffmpeg` |
| 策略停滞、原地不动，\|a\| 趋于恒定 | 过度正则化导致策略在 MuJoCo（确定性、无探索噪声）下收敛到「恒定 action 静站」的局部最优 | 此为模型问题而非脚本缺陷：降低正则化重新训练，或更换为可正常行走的 checkpoint |
| cmd_vx < 0.2 时原地不动 | 策略实测在 cmd_vx ≥ 0.2 时才稳定行走，低速默认静止 | 起步使用 `--initial_cmd_vx 0.2`（首次按 W 直接跳到 0.2），不要从 0.1 起步 |

### 5.3 真机部署

| 问题 | 现象 | 解决 |
| --- | --- | --- |
| `env_check.sh` 误报 waist/state 缺失 | `ros2 topic list` 5 秒超时叠加 DDS 发现延迟 | `waist/state` 实际以 500 Hz 正常发布，重新运行通常即可恢复 |
| waist/state 依赖 mc 初始化 | mc 处于 Idle 时 joint state 仅发布 latched 一帧，RL 观测冻结，卡在 sensor-ready | 执行 `start-app mc && sleep 2 && stop-app mc` |
| 上机前模型不一致 | 机器人侧 `policy.onnx` 的 md5 与上位机不一致 | 用 `deploy_to_board.sh` 部署，脚本会双向校验 md5 |
| 后台残留 deploy_x2 进程导致冲突震动 | 上次 `deploy_x2.py` 未干净退出，残留进程与新节点同时发送 command | 启动前执行 `ps aux \| grep deploy_x2`，结束残留进程 |
| `ros2 service call` 在 X2 上无响应 | 中心化 DDS 发现问题 | 改用 rclpy 脚本直接收发 topic（如 `deploy_x2.py`），不依赖 `ros2 service call` 命令行 |
