# WidowX 250s + Evo-1 推理机部署包

适用：**Ubuntu 22.04 + NVIDIA RTX 3060 Ti 8 GB**，用训练好的 Evo-1 checkpoint 在真机上做推理。

> 这个包只用于**推理**。采集机上的 `start_arm_joy.sh` / 手柄遥操作栈**不要**在推理时运行；
> 推理只启动 Interbotix 驱动（`xs_sdk`），由策略通过关节桥直接发命令。

---

## 1. 包内容

```text
widowx250s_inference_bundle/
├── README_INFERENCE.md          本文件
├── setup_inference.sh           一键安装：源码、依赖、编译、插件、udev
├── run_inference.sh             启动驱动 + 主动关节桥 + lerobot-rollout
├── tools/                       WidowX 工具、关节桥、LeRobot 插件、udev 规则
├── lerobot_src/                 LeRobot 0.6.2 源码快照（commit 11c2480d）
├── interbotix_ws_src/           Interbotix 源码快照（含本机修改）
├── models/                      放置训练好的 policy 和 VLM
└── docs/                        操作指南与 Evo-1 云端微调方案
```

没有包含（需要单独准备）：

- ROS 2 Humble Desktop（apt 安装）
- NVIDIA 驱动 + CUDA 运行时
- 训练好的 policy checkpoint
- `OpenGVLab/InternVL3-1B-hf` 模型（约 2–3 GB）

---

## 2. 先安装 ROS 2 Humble

```bash
sudo apt update
sudo apt install -y software-properties-common curl
sudo add-apt-repository universe
sudo apt install -y ros-humble-desktop
echo 'source /opt/ros/humble/setup.bash' >> ~/.bashrc
source /opt/ros/humble/setup.bash
```

确认：

```bash
ls /opt/ros/humble/setup.bash
nvidia-smi
```

> `nvidia-smi` 的驱动版本建议 **≥ 570.86**（LeRobot 锁文件用 torch cu128）。
> 驱动太旧时先升级驱动，或改用 CUDA 12.4 的 torch。

---

## 3. 运行安装脚本

```bash
cd ~/Wn250s-EVO1/inference/widowx250s_inference_bundle   # 本仓库布局
# live 扁平布局：cd ~/Wn250s-EVO1/widowx250s_inference_bundle
bash setup_inference.sh
```

脚本会：

1. 把 `tools/` 复制到 `~/widowx_tools`
2. 把 `interbotix_ws_src/` 复制到 `~/interbotix_ws/src`
3. 把 `lerobot_src/` 复制到 `~/lerobot`
4. `rosdep install` + `colcon build`（只编译到 `interbotix_xsarm_control`）
5. 在 `~/lerobot` 创建 Python 3.12 venv：`uv sync --locked --extra core_scripts --extra training --extra evo1`
6. 安装 LeRobot 插件 `lerobot_robot_widowx250s`
7. 安装 U2D2 / 相机 udev 规则

编译需要 sudo 密码；首次大约 10–20 分钟。

---

## 4. 放入模型

### 4.1 训练好的 policy

从云端把整个 `pretrained_model` 目录复制到：

```text
~/models/evo1_stage2/checkpoints/050000/pretrained_model/
```

目录里应有 `config.json`、模型权重等文件。

### 4.2 VLM

把 `OpenGVLab/InternVL3-1B-hf` 复制到：

```text
~/models/InternVL3-1B-hf/
```

如果云端训练时 `--policy.vlm_model_name` 用的是 `/mnt/workspace/models/InternVL3-1B-hf`，
checkpoint 配置里会记着云端路径。推理时需要通过 `VLM_PATH` 覆盖为本机路径（`run_inference.sh` 会自动加 `--policy.vlm_model_name`）：

```bash
VLM_PATH=$HOME/models/InternVL3-1B-hf
```

也可以在云端训练时直接用 `--policy.vlm_model_name=OpenGVLab/InternVL3-1B-hf`，
这样 checkpoint 里记录的是模型名，推理机只要缓存了该模型即可。

---

## 5. 检查硬件

```bash
# U2D2 + 相机别名
ls -l /dev/ttyDXL
ls -l /dev/wx250s_cam_global /dev/wx250s_cam_gripper

# 两路相机快照
cd ~/lerobot
uv run --no-sync python ~/widowx_tools/diagnostics/check_cameras.py

# 关节桥（需要驱动先运行，见下一步）
```

相机顺序必须和训练时一致：

```text
image        -> 全局相机（RealSense D435）
wrist_image  -> 夹爪/腕部相机（XHH 2M）
```

---

## 6. 运行推理

```bash
export POLICY_PATH=$HOME/models/evo1_stage2/checkpoints/050000/pretrained_model
export VLM_PATH=$HOME/models/InternVL3-1B-hf
export DURATION=10          # 第一次先跑 10 秒
bash run_inference.sh
```

脚本会：

1. 检查没有手柄遥操作栈在运行（`xsarm_robot.py` / `xsarm_joy`）；
2. 启动 `interbotix_xsarm_control`（只启动 `xs_sdk` + `robot_state_publisher`）；
3. 启动 `widowx_joint_bridge.py --passive=false`（主动模式）；
4. 运行 `lerobot-rollout`，策略输出直接驱动机械臂；
5. 退出时清理驱动和关节桥。

默认任务指令：

```text
Pick up the white radish and place it on the cutting board.
```

必须和训练时一致；可以用 `TASK="..."` 覆盖。

其他可用环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `DURATION` | `60` | 推理时长（秒） |
| `POLICY_DEVICE` | `cuda` | 推理设备 |
| `DISPLAY_DATA` | `0` | 设为 1 打开 rerun 可视化 |
| `CAM_GLOBAL` / `CAM_GRIPPER` | udev 别名 | 相机路径 |
| `TOOLS_DIR` / `LEROBOT_DIR` / `INTERBOTIX_WS` | `~/widowx_tools` / `~/lerobot` / `~/interbotix_ws` | 路径覆盖 |

---

## 7. 3060 Ti 8 GB 注意事项

- 默认 `--policy.dtype=bfloat16`；3060 Ti 是 Ampere，支持 bf16；
- Evo-1 是 1B VLM + 2 路 448×448 图像，8 GB 大概率够；
- 首次跑之前关闭浏览器/其他占显存程序，用 `nvidia-smi -l 1` 观察；
- 如果 OOM：
  - 确认 `--policy.use_amp=true`（默认）；
  - 尝试 `--inference.type=sync`；
  - 尽量安装 flash-attn；没装时 Evo-1 会回退到普通注意力，显存更高；
  - 仍 OOM 时考虑 12 GB+ 显卡（不建议减少视图数，训练是 2 路）。

---

## 8. 故障排查

| 现象 | 处理 |
|---|---|
| `nvidia-smi` 不可用 | 先装 NVIDIA 驱动并重启 |
| `torch.cuda.is_available()` 为 False | 检查驱动/CUDA；cu128 需要驱动 ≥570.86 |
| 找不到 `--robot.type=widowx250s` | 重新安装插件：`cd ~/lerobot && uv pip install -e ~/widowx_tools/plugin/lerobot_robot_widowx250s` |
| `No fresh data from the WidowX joint bridge` | 关节桥没启动或驱动没起来；看 `/tmp/wx250s_inference_bridge.log` 和 `/tmp/wx250s_inference_driver.log` |
| 驱动提示找不到某个舵机 | 检查 U2D2、12V 电源、舵机 LED；必要时用 `query_dxl.py /dev/ttyDXL` 扫描 |
| 相机打不开 | `ls /dev/wx250s_cam_*`；重新插拔；`check_cameras.py` |
| `env -u PYTHONPATH` 相关错误 | 推理脚本已处理；手动运行 LeRobot 时必须加 |
| 策略输出 NaN/OOM | 降低 batch（推理没有 batch）；检查 8 GB 显存/其他进程 |
| 机器人收到的动作不对 | 确认只启动了 `xs_sdk`，没有 `xsarm_robot.py`；确认关节桥是 `--passive=false` |

日志：

```text
/tmp/wx250s_inference_driver.log
/tmp/wx250s_inference_bridge.log
```

---

## 9. 安全

1. 推理前把机械臂放到**训练时的起始/复位姿态**，周围 1 m 清空；
2. 手边保留电源开关或急停方式；
3. 第一次用 `DURATION=10` 低速测试；
4. 策略驱动的动作幅度可能比遥操作大，先观察再延长；
5. 不要在推理时同时运行 `start_arm_joy.sh`，两套命令会抢控制权；
6. 需要手动接管时，先停止 `run_inference.sh`，再启动手柄栈。

---

## 10. 目录与版本

- LeRobot：0.6.2，commit `11c2480d5c79734b768da860b2eb2651941efb3c`
- 插件：`lerobot_robot_widowx250s`
- 相机：`image` / `wrist_image`，640×480 @30fps，H.264
- 动作/状态：7 维（6 关节 + 夹爪）
- 数据集：48 集 / 31612 帧（已上传 HF，仅训练用，推理机不需要）
