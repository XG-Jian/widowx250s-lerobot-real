# WidowX 250s + LeRobot Real-Robot Stack

**Dual-Runtime ROS 2 Humble ↔ LeRobot 0.6.2 Teleoperation, Data Collection & VLA Deployment Stack**

[![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble%20(Py3.10)-22314E?logo=ros&logoColor=white)](https://docs.ros.org/en/humble/)
[![LeRobot 0.6.2](https://img.shields.io/badge/LeRobot-0.6.2%20(Py3.12)-000000)](https://github.com/huggingface/lerobot)
[![PyQt5](https://img.shields.io/badge/GUI-PyQt5-41CD52?logo=qt&logoColor=white)](https://riverbankcomputing.com/software/pyqt/)
[![Hardware](https://img.shields.io/badge/Robot-WidowX%20250s-orange)](https://www.trossenrobotics.com/widowx-250)

[English](#english) | [中文](#中文)

---

## English

### Overview

This repository provides a complete real-robot software stack for the **Interbotix WidowX 250s** 6-DOF manipulator running **ROS 2 Humble** (Python 3.10) alongside **LeRobot 0.6.2** (Python 3.12+). It bridges teleoperation, 30 Hz multi-camera dataset collection, gripper semantic normalization/relabeling, hardware diagnostics, PyQt5 operator panels, and closed-loop inference for **Evo-1 / Evo-1 GTO / EO-1 / SmolVLA**.

### Architecture: Dual-Process Unix Socket Bridge

ROS 2 Humble (`rclpy`) binds to Python 3.10 while LeRobot 0.6.2 requires Python >= 3.12. Instead of mixing interpreters, the two runtimes are strictly isolated across a newline-delimited JSON Unix socket (`/tmp/wx250s.sock`):

```text
PS4/Xbox Controller -> xsarm_joy (C++) -> /wx250s/commands/* -> xs_sdk -> Dynamixel Bus
                             ^
                      xsarm_robot.py (Python 3.10, 30 Hz joint + gripper target control)
                             | ROS 2 topics
                    widowx_joint_bridge.py (Python 3.10)
                             | Unix socket (/tmp/wx250s.sock)
               lerobot_robot_widowx250s (Python 3.12 LeRobot plugin)
                             |
               lerobot-record (collection)  |  lerobot-rollout (RTC / sync inference)
```

- **Passive Mode (`--passive`)**: Used during teleoperation and data collection (`xsarm_joy` drives the arm; the bridge streams state & teleop targets without publishing joint commands).
- **Active Mode (`--passive=false`)**: Used during closed-loop policy rollout; slow socket clients drop stale frames automatically to avoid stalling the broadcast loop.
- **Auto-Detected Gripper Control**: Automatically inspects checkpoint action ranges to select `target` mode (`radians_millimeters`, `radians_meters`, or `degrees_normalized`) with slew-rate limiting and contact stall latching, or `threshold` mode (`0/1` binary with moving-average + hold/open-confirm timers); continuous velocity checkpoints are explicitly rejected.

### Repository Layout

```text
widowx250s-lerobot-real/
├── bridge/         # ROS 2 <-> Unix socket bridge (widowx_joint_bridge.py)
├── plugin/         # Installable LeRobot 0.6.2 plugin (lerobot_robot_widowx250s)
├── collection/     # Teleop stack, lerobot-record launchers & YAML mode configs
├── panels/         # PyQt5 GUI panels (record, infer, WX_V1, SmolVLA, dashboard, viz)
├── deploy/         # Real-robot rollout bundles (Evo-1 / GTO / EO-1 / SmolVLA)
├── diagnostics/    # Dynamixel servo, camera, ROS topic & raw-action probes
├── finetune/       # Gripper semantic inspection, binary relabeling & HF Hub upload
├── inference/      # Memory & VRAM gate wrapper for heavy VLM policies (eo1_guard.sh)
├── setup/          # udev rules, latency tuning, apt deps & Interbotix ROS overlay
├── common/         # Shared unit conversion helpers
├── patches/        # Optional LeRobot 0.6.2 camera-timeout safety patch
└── docs/           # Detailed hardware wiring & operational notes
```

### Prerequisites & Setup

1. **System & ROS 2 Humble (Python 3.10)**:
   - Install udev rules and apply the Interbotix ROS overlay under `setup/ros_overlay/` in `$INTERBOTIX_WS` (defaults to `~/interbotix_ws`), then rebuild `interbotix_xsarm_joy`.
   - Ensure PyQt5 is available in system `/usr/bin/python3` for GUI panels.
2. **Install the LeRobot Plugin (Python 3.12)**:
   ```bash
   export LEROBOT_DIR=/path/to/lerobot
   cd "$LEROBOT_DIR"
   env -u PYTHONPATH uv pip install -e /path/to/widowx250s-lerobot-real/plugin/lerobot_robot_widowx250s
   ```
3. *(Optional)* **Apply the camera-timeout safety patch to LeRobot 0.6.2**:
   ```bash
   cd "$LEROBOT_DIR"
   git apply /path/to/widowx250s-lerobot-real/patches/lerobot_0.6.2_record_camera_timeout.patch
   ```

### Quickstart

```bash
# Hardware diagnostics (verify Dynamixel servos & 3 OpenCV cameras)
python3 diagnostics/check_cameras.py
python3 diagnostics/query_dxl.py /dev/ttyDXL --baud 1000000

# Teleoperation + passive bridge + Recording GUI
bash collection/start_collect_stack.sh
/usr/bin/python3 panels/record_panel.py

# Real-robot Inference GUI (Evo-1 / GTO / EO-1)
MODELS_ROOT=/path/to/models LEROBOT_DIR=/path/to/lerobot \
  /usr/bin/python3 panels/infer_panel.py

# CLI Rollout (Evo-1 / GTO, RTC mode)
LEROBOT_DIR=/path/to/lerobot POLICY_PATH=/path/to/pretrained_model \
  TASK="Pick up the chili pepper and place it in the iron bowl." \
  bash deploy/widowx250s_inference_bundle/run_inference_grapes.sh
```

> **Safety Note**: Never launch the teleoperation stack (`xsarm_joy` / `xsarm_robot.py`) concurrently with closed-loop inference, and always stop recording via the panel's save/quit button rather than `Ctrl+C`.

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `LEROBOT_DIR` | `~/lerobot` (or sibling `../lerobot`) | Path to LeRobot 0.6.2 checkout & `.venv` |
| `INTERBOTIX_WS` | `~/interbotix_ws` | Path to compiled Interbotix ROS 2 workspace |
| `MODELS_ROOT` | `./models` | Root directory scanned for checkpoints by GUI panels |
| `VLM_PATH` | `~/evo1_deploy/models/InternVL3-1B-hf` | Local `InternVL3-1B-hf` weights directory |
| `WX250S_SOCKET` | `/tmp/wx250s.sock` | Unix domain socket path for ROS ↔ LeRobot bridge |

### Related Repositories

| Repository | Role | Link |
|---|---|---|
| **evo1-gto** | GTO VLA architecture, LoRA training & ablation suite | [`XG-Jian/evo1-gto`](https://github.com/XG-Jian/evo1-gto) |
| **widowx250s-lerobot-real** | WidowX 250s ROS 2 ↔ LeRobot real-robot bridge & panels | [`XG-Jian/widowx250s-lerobot-real`](https://github.com/XG-Jian/widowx250s-lerobot-real) |
| **mujoco-lerobot-sim** | Multi-robot MuJoCo simulation, benchmarks & EEE pipeline | [`XG-Jian/mujoco-lerobot-sim`](https://github.com/XG-Jian/mujoco-lerobot-sim) |
| **mujoco-scene-studio** | Interactive PySide6 3D scene editor & data factory | [`XG-Jian/mujoco-scene-studio`](https://github.com/XG-Jian/mujoco-scene-studio) |

---

## 中文

### 项目简介

本仓库提供面向 **Interbotix WidowX 250s** 机械臂的完整真机软件栈，打通 **ROS 2 Humble**（Python 3.10）与 **LeRobot 0.6.2**（Python 3.12+），覆盖手柄遥操作、30 Hz 三路相机数据采集、夹爪语义检查与重标、硬件诊断、PyQt5 操作面板，以及 **Evo-1 / Evo-1 GTO / EO-1 / SmolVLA** 的真机闭环推理部署。

### 核心架构：双进程 Unix Socket 关节桥

ROS 2 Humble 的 `rclpy` 绑定 Python 3.10，而 LeRobot 0.6.2 需要 Python ≥ 3.12。系统通过行分隔 JSON Unix Socket（`/tmp/wx250s.sock`）实现两个运行时完全隔离：

```text
PS4/Xbox 手柄 -> xsarm_joy (C++) -> /wx250s/commands/* -> xs_sdk -> Dynamixel 总线
                     ^
              xsarm_robot.py (Python 3.10, 30 Hz 关节与夹爪目标位置控制)
                     | ROS 2 Topics
            widowx_joint_bridge.py (Python 3.10)
                     | Unix Socket (/tmp/wx250s.sock)
       lerobot_robot_widowx250s (Python 3.12 LeRobot 插件)
                     |
       lerobot-record (数据采集)  |  lerobot-rollout (RTC / Sync 推理)
```

- **被动模式（`--passive`）**：用于遥操作与采集，桥接进程只读状态与遥操作目标，不下发控制命令。
- **主动模式（`--passive=false`）**：用于模型闭环推理；面对慢客户端自动丢弃过期帧，防止阻塞状态广播循环。
- **夹爪语义自动适配**：推理前自动读取 Checkpoint 动作范围，自适应切换目标位置控制（`radians_millimeters`、`radians_meters`、`degrees_normalized`，含斜率限速与接触锁存）或二值阈值控制（均值滤波 + 保持/确认防抖），并显式拒绝旧版速度控制模型。

### 目录结构

```text
widowx250s-lerobot-real/
├── bridge/         # ROS 2 <-> Unix Socket 关节桥（widowx_joint_bridge.py）
├── plugin/         # 可独立安装的 LeRobot 0.6.2 机器人/遥操作插件
├── collection/     # 遥操作栈、lerobot-record 启动脚本与驱动模式配置
├── panels/         # PyQt5 面板（采集、通用推理、WX_V1、SmolVLA、仪表盘、数据集可视化）
├── deploy/         # 真机推理部署包（Evo-1 / GTO / EO-1 / SmolVLA）
├── diagnostics/    # 舵机/温度、相机、ROS 话题与原始模型动作诊断脚本
├── finetune/       # 夹爪语义检查、二值重标（relabel）与 Hugging Face 上传脚本
├── inference/      # 显存与内存安全门控脚本（eo1_guard.sh）
├── setup/          # udev 规则、串口低延迟配置与 Interbotix ROS 覆盖补丁
├── common/         # 单位换算公共工具
├── patches/        # LeRobot 0.6.2 相机超时优雅退出补丁
└── docs/           # 硬件接线、数据契约与操作手册
```

### 安装与配置

1. **系统与 ROS 2 Humble（Python 3.10）**：
   - 应用 `setup/` 中的 udev 规则与 `setup/ros_overlay/` 覆盖文件到 `$INTERBOTIX_WS`（默认 `~/interbotix_ws`），并重新编译 `interbotix_xsarm_joy`。
2. **安装 LeRobot 插件（Python 3.12）**：
   ```bash
   export LEROBOT_DIR=/path/to/lerobot
   cd "$LEROBOT_DIR"
   env -u PYTHONPATH uv pip install -e /path/to/widowx250s-lerobot-real/plugin/lerobot_robot_widowx250s
   ```
3. *（可选）* **为 LeRobot 0.6.2 打上相机超时保护补丁**：
   ```bash
   cd "$LEROBOT_DIR"
   git apply /path/to/widowx250s-lerobot-real/patches/lerobot_0.6.2_record_camera_timeout.patch
   ```

### 快速开始

```bash
# 硬件自检（三路相机与 Dynamixel 舵机）
python3 diagnostics/check_cameras.py
python3 diagnostics/query_dxl.py /dev/ttyDXL --baud 1000000

# 启动遥操作采集栈 + 采集 GUI 面板
bash collection/start_collect_stack.sh
/usr/bin/python3 panels/record_panel.py

# 启动真机推理 GUI 面板（支持 Evo-1 / GTO / EO-1）
MODELS_ROOT=/path/to/models LEROBOT_DIR=/path/to/lerobot \
  /usr/bin/python3 panels/infer_panel.py

# CLI 一键推理（Evo-1 / GTO，RTC 模式）
LEROBOT_DIR=/path/to/lerobot POLICY_PATH=/path/to/pretrained_model \
  TASK="Pick up the chili pepper and place it in the iron bowl." \
  bash deploy/widowx250s_inference_bundle/run_inference_grapes.sh
```

> **安全提示**：严禁在推理运行时同时开启手柄遥操作栈；录制过程中请通过面板的「停止并保存 / `q`」结束，避免直接 `Ctrl+C` 损坏视频与元数据。详细硬件细节见 [docs/WIDOWX_TOOLS_NOTES.md](docs/WIDOWX_TOOLS_NOTES.md)。

### 相关仓库导航

| 仓库 | 定位 | 地址 |
|---|---|---|
| **evo1-gto** | GTO VLA 架构、LoRA 训练与消融套件 | [`XG-Jian/evo1-gto`](https://github.com/XG-Jian/evo1-gto) |
| **widowx250s-lerobot-real** | WidowX 250s ROS 2 ↔ LeRobot 真机桥接与控制面板 | [`XG-Jian/widowx250s-lerobot-real`](https://github.com/XG-Jian/widowx250s-lerobot-real) |
| **mujoco-lerobot-sim** | 多机械臂 MuJoCo 仿真、闭环基准与 EEE 评估框架 | [`XG-Jian/mujoco-lerobot-sim`](https://github.com/XG-Jian/mujoco-lerobot-sim) |
| **mujoco-scene-studio** | PySide6 交互式 3D 场景编辑器与数据采集控制台 | [`XG-Jian/mujoco-scene-studio`](https://github.com/XG-Jian/mujoco-scene-studio) |
