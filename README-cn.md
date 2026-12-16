# AgiBot X2 Locomotion RL

**简体中文** | [English](README.md)

## 1. 功能说明

为灵犀 X2（lx2501 / T2.5，29-DoF 人形）提供 locomotion 的强化学习全链路：

- **训练**：在 Isaac Lab 中用 PPO 训练速度跟踪策略，导出为 ONNX。
- **仿真验证**：用 MuJoCo 做跨引擎 Sim2Sim 验证，隔离 sim2real gap。
- **真机部署**：通过 ROS 2 节点加载 ONNX，驱动真机行走。

随仓模型 `x2_deploy_pkg/models/policy.onnx` 已在全速度维度完成实机验证。只做验证时无需训练环境，Sim2Sim 与真机部署都直接加载该模型。

完整操作步骤见[上手指南](docs/cn/getting-started.md)。

## 2. 运行平台与版本

本链路横跨两套**互斥**的 Python 环境，无法合并到同一解释器：ROS 2 Humble 绑定系统 Python 3.10，Isaac Lab 要求 Python 3.11。

| 项目 | 训练机 | 部署机 |
| --- | --- | --- |
| 用途 | PPO 训练、ONNX 导出、MuJoCo Sim2Sim | 连接真机运行 `deploy_x2.py` |
| Python | conda 3.11 | 系统 3.10 |
| 关键依赖 | Isaac Sim 5.1.0 / Isaac Lab 2.3.2 / rsl_rl 5.0.1 / MuJoCo ≥ 3.0 / PyTorch 2.7.0+cu128 | ROS 2 Humble / aimdk_msgs / onnxruntime ≥ 1.16 / PyYAML |
| 硬件 | RTX 5090，NVIDIA 驱动 ≥ 580.65 | 灵犀 X2，真机 |

两套环境之间唯一的传递产物是 `x2_deploy_pkg/models/policy.onnx`。部署前自检见 `x2_deploy_pkg/env_check.sh`。

关节 KP/KD 的单一真源为 `x2_config/joint_gains.yaml`，训练、Sim2Sim、部署三方共同读取，改一处即三方生效。其中 `rl_gains` 为**仿真值、非真机实测**。

## 3. 安全声明

**本模块会驱动真机产生实际运动。它是参考实现，按现状提供，不构成对机器人运动安全、策略效果或真机表现的任何保证。** 使用者需自行完成场地评估、参数标定和运行验收，并自行承担使用本模块产生的一切后果。

使用前必须确认以下事项：

1. **吊装或支撑保护。** 首次站立与行走必须在吊装或可靠支撑下进行，由现场人员确认场地清空、无遥操冲突后亲自执行。

2. **急停优先。** 紧急情况一律优先使用硬件急停。`Backspace` 切阻尼、`Ctrl+C` 发送 5 帧阻尼后退出均为辅助手段，不替代硬件急停。

3. **控制增益为仿真值。** `rl_gains` 未经真机系统辨识，真机响应可能与仿真不同。取得标定值后修改 `x2_config/joint_gains.yaml` 并重新验证。

4. **倾倒兜底阈值偏松。** 部署侧 `GRAVITY_PITCH_LIMIT=1.0` 对应近 90° 倾角才触发 `ESTOP`，对站立姿态下的倾倒几乎不会自动急停，仅作极端兜底。需要更早介入时应调小该值。

长时间运行、换模型或调整增益后，都应重新完成 Sim2Sim 与吊装下的真机验收。

## 4. 获取 SDK 与依赖

训练侧依赖公开安装源：

- [Isaac Lab 官方安装文档](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)提供 Isaac Sim 与 Isaac Lab 的 conda 流程。
- [PyTorch 官网](https://pytorch.org/get-started/locally/)按本机 CUDA 版本安装。
- 其余 Python 依赖：`pip install mujoco rsl-rl-lib onnxruntime numpy`。
- 本仓两个扩展包以 editable 模式安装：

  ```bash
  pip install -e third_party/unitree_rl_lab/source/unitree_rl_lab
  pip install -e rl/agibot_rl_lab/source/agibot_rl_lab
  ```

部署侧需要机器人环境中的 ROS 2 Humble 与 `aimdk_msgs`，SDK 与版本信息参见[灵犀 X2 官网](https://x2-aimdk.agibot.com/)。`third_party/unitree_rl_lab` 已作为普通目录并入本仓库，无需执行 `git submodule update`。

## 5. 上游项目与适配说明

本模块在宇树开源框架基础上适配灵犀 X2，主要改动集中在机器人定义、任务配置与 rsl_rl 5.0 接口迁移。各组件的许可与完整来源见下方表格及各目录内的许可证文件。

| 上游项目 | 版本 | 许可 | 在本模块中的位置 | 主要改编 |
| --- | --- | --- | --- | --- |
| [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) | 钉 `4960b84` | Apache-2.0 | `third_party/unitree_rl_lab/`（只读） | 原样复用其 locomotion mdp（reward / observation / event / curriculum），不修改源码 |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab) | 2.3.2 | BSD-3-Clause | 训练依赖 | `agibot_rl_lab` 按其 extension 规范组织；许可证见 `third_party/unitree_rl_lab/doc/licenses/isaaclab-license.txt` |
| [Isaac Sim](https://github.com/isaac-sim/IsaacSim) | 5.1.0 | Apache-2.0 | 训练依赖 | 训练时的物理仿真后端 |
| [rsl_rl](https://github.com/leggedrobotics/rsl_rl) | 5.0.1（`rsl-rl-lib`） | BSD-3-Clause | `tasks/locomotion/agents/rsl_rl_ppo_cfg.py` | PPO 配置由 `RslRlPpoActorCriticCfg` 迁移为 5.0 的 `RslRlMLPModelCfg`，actor 与 critic 为独立 MLP（512-256-128，ELU） |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | ≥ 3.0 | Apache-2.0 | `rl/sim2sim/sim2sim_x2.py` | Sim2Sim 跨引擎验证与抗扰测试台 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | ≥ 1.16 | MIT | `x2_deploy_pkg/deploy_x2.py` | 真机侧加载 `policy.onnx`；许可证见 `third_party/unitree_rl_lab/doc/licenses/onnxruntime-license.txt` |
| [PyTorch](https://github.com/pytorch/pytorch) | 2.7.0+cu128 | BSD-3-Clause | 训练依赖 | 训练与 ONNX 导出 |

**基于上游的适配内容：**

- **训练脚本派生**：`rl/agibot_rl_lab/scripts/rsl_rl/{train,play,cli_args}.py` 由 unitree_rl_lab 同名脚本派生。改动集中在四处：任务注册改为 `Agibot-X2-29dof-Velocity`、导入 `agibot_rl_lab.tasks`、接入 `handle_deprecated_rsl_rl_cfg()` 兼容 rsl_rl 5.0、`play.py` 新增 `--export-only` 导出开关。
- **任务配置改写**：`velocity_env_cfg.py` 以上游 G1-29dof 速度任务为模板，替换机器人为 `AGIBOT_X2_29DOF_CFG`，关节维度对齐 29 维动作 / 31 维观测，并重新调整奖励权重。
- **本地扩展**：`tasks/locomotion/mdp_ext.py` 为新增文件，提供训练期 IMU pitch 偏置域随机化观测项 `projected_gravity_with_bias`，上游无对应实现。
- **本仓库原创**：X2 articulation 配置（`assets/robots/agibot.py`）、部署程序 `x2_deploy_pkg/deploy_x2.py`、Sim2Sim 脚本 `rl/sim2sim/sim2sim_x2.py`、共享配置 `x2_config/`、URDF 资产 `x2_urdf/`，以及批量训练与 best 模型导出脚本。

## 6. 文档

首次部署从上手指南开始，依次完成环境搭建、训练与导出、仿真验证和真机部署：

- [上手指南](docs/cn/getting-started.md) — 环境搭建、训练与模型导出、MuJoCo Sim2Sim 验证、真机 Sim2Real 部署、各环节常见问题排查

### 演示

[![MuJoCo Sim2Sim 演示](docs/assets/sim2sim-1-cover.png)](docs/assets/sim2sim-1.webm)

点击封面播放：策略在 MuJoCo 中以 `cmd_vx` 稳定前进行走（约 24 秒，960×566，50 Hz 推理，与真机加载同一份 `policy.onnx`）。

[![外力抗扰演示](docs/assets/sim2sim-2-cover.png)](docs/assets/sim2sim-2.webm)

点击封面播放：对躯干施加一次冲击后策略自行恢复步态（约 12 秒，960×566；`I/J/K/L` 选方向、数字 `1`–`5` 设力倍数）。

[![真机 RL 行走演示](docs/assets/sim2real-cover.png)](docs/assets/sim2real.mp4)

点击封面播放：吊装保护下的真机 RL 行走（约 22 秒，540×960，随仓模型全速度维度验证）。

## 7. 许可证

本仓库原创代码与文档采用 **Apache License 2.0**，全文见 [LICENSE](LICENSE)。Copyright 2026 AgiBot（灵犀）。

`third_party/unitree_rl_lab/`（见其 [LICENCE](third_party/unitree_rl_lab/LICENCE)）与 `rl/agibot_rl_lab/`（见其 [LICENSE](rl/agibot_rl_lab/LICENSE)）同为 Apache-2.0；IsaacLab 为 BSD-3-Clause，rsl_rl、MuJoCo、ONNX Runtime、PyTorch 等依赖适用各自的许可证。各组件的完整声明见其目录内的许可证文件。
