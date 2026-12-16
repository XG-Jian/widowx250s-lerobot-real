# WidowX 250s 工具集

本目录是 WidowX 250s（Interbotix / Dynamixel + U2D2）在 **Ubuntu 22.04 + ROS 2 Humble + LeRobot 0.6.x** 下的自研工具集：遥操作采集、LeRobot 录制、Evo-1/EO-1 推理、数据重标与上传、硬件诊断和环境安装。

> 下面用 `widowx_tools/` 表示本目录。实际运行时按你的路径替换：
> - 本仓库副本：`$TOOLS_DIR/`
> - live 副本：`~/widowx_tools/`
>
> 采集/推理脚本会根据自身位置推导 `TOOLS_DIR`；也可以用环境变量覆盖（见第 8 节）。

---

## 1. 目录结构

```text
widowx_tools/
├── bridge/
│   └── widowx_joint_bridge.py          # ROS 2 ↔ Unix socket 关节桥（Python 3.10）
├── collection/
│   ├── start_arm_joy.sh                # 启动驱动 + 手柄遥操作
│   ├── start_collect_stack.sh          # 一键启动采集栈（驱动 + 手柄 + 被动桥）
│   ├── start_collect_stack_terminal.sh # GNOME 终端包装，供桌面快捷方式使用
│   ├── record_wx250s.sh                # 命令行录制（面板底层调用）
│   └── config/
│       └── modes_collect_linear_gripper.yaml  # 采集夹爪模式
├── panels/
│   ├── infer_panel.py                  # 通用推理面板（模型选择、Dry-run、实时 7 维动作、夹爪参数）
│   ├── wx_v1_infer_panel.py            # WX_V1 Evo-1 多任务推理面板（模型/任务选择）
│   ├── wx_smolvla_infer_panel.py       # WX_SmolVLA 推理面板（模型选择、调参、Dry-run）
│   ├── record_panel.py                 # 采集面板（开始/下一集/重录/停止并保存）
│   ├── dataset_viz_panel.py            # LeRobot 数据集可视化启动器（Rerun）
│   ├── arm_dashboard.py                # 遥操作状态/急停面板
│   └── start_dashboard.sh              # 启动状态面板
├── inference/
│   └── eo1_guard.sh                    # EO-1 大模型内存/显存闸门
├── finetune/
│   ├── relabel_gripper_binary.py       # 连续 v → 0/1 重标
│   ├── check_banana_dataset.py         # 数据集完整性检查
│   ├── inspect_gripper_action.py       # 查看某集 action[6]/state[6]
│   ├── smoke_load_evo1.py              # Evo-1 权重加载自检
│   └── upload_dataset.sh               # 上传数据集到 Hugging Face
├── diagnostics/
│   ├── query_dxl.py                    # 扫描 Dynamixel：型号/位置/温度/电压/错误码
│   ├── check_cameras.py                # 三相机抓图检查
│   ├── probe_ros.py                    # ROS 话题/服务探测
│   └── gripper_test.py                 # 夹爪单独测试（PWM/位置模式自适应）
├── setup/
│   ├── install_apt_deps.sh             # apt/pip 依赖
│   ├── bootstrap_deps.sh               # rosdep 依赖
│   ├── fix_latency.sh                  # U2D2 udev 规则 + latency_timer
│   ├── 99-interbotix-udev.rules        # U2D2 → /dev/ttyDXL
│   ├── 99-wx250s-cameras.rules         # 相机固定别名
│   └── ros_overlay/                    # 改过的 Interbotix 遥操作源码
└── plugin/
    └── lerobot_robot_widowx250s/        # LeRobot 机器人/遥操作插件（Python 3.12）
```

---

## 2. 运行前提

- Ubuntu 22.04，ROS 2 Humble：`/opt/ros/humble/setup.bash`
- Interbotix 工作空间已编译：`~/interbotix_ws/install/setup.bash`
- U2D2 已识别为 `/dev/ttyDXL`
- 相机别名存在：
  - 全局相机：`/dev/wx250s_cam_global`（RealSense D435 彩色）
  - 腕部相机：`/dev/wx250s_cam_gripper`（当前为 WCM USB WEB CAM，`1b3f:1147`）
  - 侧视相机：`/dev/wx250s_cam_side`（Syntek `174f:179a` RGB，640×480 MJPG）
- LeRobot 环境（本仓库副本）：`$LEROBOT_DIR/.venv`；live 环境：`~/lerobot/.venv`
- 插件已安装（见第 6 节）

---

## 3. 两套 Python 运行时（非常重要）

| 用途 | 解释器 |
|---|---|
| ROS 2 驱动、关节桥、PyQt 面板、诊断脚本 | `/usr/bin/python3`（3.10） |
| LeRobot 训练/推理、插件 | `~/lerobot/.venv` 或本仓库 `lerobot/.venv`（3.12） |

- **不要把 3.12 venv 和 ROS 的 3.10 包混用。**
- `.bashrc` 会 source ROS，给 3.12 环境注入 `PYTHONPATH`。手动运行 LeRobot 命令时要：
  ```bash
  env -u PYTHONPATH uv run ...
  # 或
  unset PYTHONPATH
  ```
- 面板和推理脚本内部已经处理了这一点。

---

## 4. 快速开始

### 4.1 采集

终端 1（驱动 + 手柄 + 被动关节桥）：

```bash
bash widowx_tools/collection/start_collect_stack.sh
```

终端 2（图形化采集面板）：

```bash
/usr/bin/python3 widowx_tools/panels/record_panel.py
```

面板里设置任务指令、数据集 repo、本地目录、集数、录制时间、复位时间，点「开始录制」。

面板会在开始录制和关闭时把当前任务指令、repo、本地目录、目标集数、录制时间、
复位时间、续录选项、其他关节/腰部频率、提示音开关和重置舵机 ID 保存到：

```text
~/.local/state/evo1/record_panel_settings.json
```

下次启动自动恢复。频率在开始录制时自动下发；如果手柄栈未运行，则等下次开始
录制时再应用。

当前采集栈使用 LeRobot 原生数值：

```bash
--gripper-action-source target
```

- 手柄 **Y（PS4 △ / Xbox Y）按一次张开，A（PS4 × / Xbox A）按一次闭合**；
- `xsarm_robot.py` 直接下发**目标 left_finger 位置**（0.037 / 0.016 m），松开后保持；
- 遥操作通过 `/wx250s/teleop/gripper_target`（`Float32`）发布该目标；
- `observation.state[0:6]` / `action[0:6]` = 绝对关节角，单位 **radians**；
- `observation.state[6]` / `action[6]` = 实测/目标 left_finger 开度，单位 **mm**；
- 驱动收到的是两指总间距（left_finger 的 2 倍）。

三路相机：

```text
image        全局
wrist_image  腕部
side_image   侧视（640×480 MJPG）
```

这适合训练连续位置动作的 Evo-1；旧的 `velocity` / `binary` 数据集不要和它混在一起训练。

命令行录制（需要先运行 `start_arm_joy.sh`）：

```bash
REPO_ID=Gaojianjun123/evo1_wx250s_chili_bowl_mm_v1 \
DATASET_ROOT=$HOME/datasets/evo1_wx250s_chili_bowl_mm_v1 \
TASK='Pick up the chili pepper and place it in the iron bowl.' \
EPISODES=30 \
bash widowx_tools/collection/record_wx250s.sh
# 续录：RESUME=true
# 已有数据集的 action[6] 若不是 0.005–0.050 m，脚本会拒绝续录。
```

停止录制请用面板的「停止并保存」或终端的 `q`，**不要按 Ctrl+C**，否则元数据和视频可能不一致。

### 4.2 推理

WX_V1 多任务推理面板（自动扫描 `models` 与 `trained_models`，可在模型和任务之间切换，
也支持自定义任务指令）：

```text
桌面快捷方式：WX_V1
```

或：

```bash
/usr/bin/python3 $TOOLS_DIR/panels/wx_v1_infer_panel.py
```

通用面板：

```bash
/usr/bin/python3 widowx_tools/panels/infer_panel.py
```

WX_V1 顶部的「选择模型」下拉框会递归扫描：

```text
Wn250s-EVO1/models/
Wn250s-EVO1/trained_models/
```

支持完整的 `model.safetensors` checkpoint，也支持 LoRA 训练的
`adapter_model.safetensors` checkpoint；Stage 1（只训练动作头）不会显示。
默认选最新/最高 step，运行中禁止切换。

模型下方新增「任务指令」可编辑下拉框：会列出该模型训练时使用的任务
（多任务模型会列出多条），也可以直接输入自定义任务文本。任务文本会随
`TASK` 传给推理脚本，必须与训练数据完全一致。

切换模型时任务指令会自动更新。解析顺序：

1. 模型目录或其上级目录的 `task.txt`；
2. `train_config.json` 里的训练数据集名（如 `local/wooden_egg_v1`）；
3. 模型路径关键字（egg / chili / grape / banana）；
4. 默认辣椒任务。

新任务建议在模型目录放一个 `task.txt`，内容就是训练时使用的完整指令。

WX_V1 主界面有「启用 RTC」开关；关闭后改用 sync。RTC 视野/队列/guidance 在
「高级参数」里调整。高级参数还可调去噪步数、执行步数、臂关节平滑、夹爪最大速度、
夹爪闭合/张开位置、夹爪滞回阈值（默认 ≥30 mm 开、≤18 mm 关、中间保持）和推理精度；
参数保存到
`~/.local/state/evo1/wx_v1_settings.json`，下次启动自动加载。点击
「保存为默认参数」会把当前值写入 `~/.local/state/evo1/wx_v1_defaults.json`，
之后点「恢复默认」会回到这组值。

面板提供：

- 自动扫描本仓库 `Wn250s-EVO1/models`（live 为 `~/Wn250s-EVO1`）下的 Evo-1 / EO-1 模型
- **实时显示模型原始 7 维 action**（6 关节角度 + 夹爪 raw action）
- 夹爪张开/闭合阈值、张开/闭合位置、滑动平均窗口、hold/open-confirm 自定义；
  目标位置模型会自动改用连续位置控制，阈值参数不生效
- Dry-run（不动机械臂）、实动 10/30/60 秒、自定义时长
- 保存多相机推理视频（模型使用几个相机就录几个）
- **清除 0x20 / 硬件错误**（选择 ID，默认 ID9 夹爪）

命令行推理：

```bash
cd Wn250s-EVO1/inference/widowx250s_inference_bundle

# Evo-1（RTC）
POLICY_PATH=$HOME/A_Wn250s_Evo1/Wn250s-EVO1/models/evo1_chili_bowl_mm_v1_final_20261111/pretrained_model \
TASK="Pick up the chili pepper and place it in the iron bowl." DURATION=30 \
bash run_inference_grapes.sh

# EO-1（sync）
POLICY_PATH=Wn250s-EVO1/models/<model>/model TASK="..." DURATION=30 \
bash run_inference_eo1.sh
```

推理时不要运行手柄遥操作栈；脚本会检查并拒绝启动。

### 4.3 数据可视化

桌面快捷方式：

```text
WidowX 数据集可视化
```

或直接运行：

```bash
/usr/bin/python3 $TOOLS_DIR/panels/dataset_viz_panel.py
```

选择 `~/datasets` 下的数据集和集号，点「打开 Rerun 可视化」。Rerun 窗口里可以拖动时间轴、
播放/暂停，查看全局相机、腕部相机、state 和 action。也可以导出 `.rrd` 文件离线查看。

底层调用的是 LeRobot 自带的：

```bash
lerobot-dataset-viz --repo-id local/<name> --root <dataset> --episode-index <n>
```

### 4.4 数据检查与微调

```bash
# 查看某集夹爪 action/state；自动识别 position / velocity / binary
lerobot/.venv/bin/python widowx_tools/finetune/inspect_gripper_action.py \
  --root ~/datasets/<name> --episode 0
# 需要强制语义时加 --action-mode position

# 连续 v → 0/1 重标（只支持连续速度源；目标开度数据会被明确拒绝）
lerobot/.venv/bin/python widowx_tools/finetune/relabel_gripper_binary.py \
  --src ~/datasets/evo1_wx250s_banana_v1 \
  --dst ~/datasets/evo1_wx250s_banana_binary_v1

# 数据集检查
lerobot/.venv/bin/python widowx_tools/finetune/check_banana_dataset.py \
  ~/datasets/<name>

# Evo-1 权重加载自检
lerobot/.venv/bin/python widowx_tools/finetune/smoke_load_evo1.py \
  --policy <pretrained_model> --vlm ~/evo1_deploy/models/InternVL3-1B-hf --device cuda

# 上传到 Hugging Face
HF_UPLOAD_PROXY=http://127.0.0.1:7897 \
REPO_ID=Gaojianjun123/<name> DATASET_ROOT=$HOME/datasets/<name> \
bash widowx_tools/finetune/upload_dataset.sh
```

训练在外部 A10 机器上用 `lerobot-train` 两阶段完成（Stage1 冻结 VLM，Stage2 联合微调）。

### 4.5 硬件诊断

```bash
# 9 个舵机；必须驱动停止时执行（串口独占）
python3 widowx_tools/diagnostics/query_dxl.py /dev/ttyDXL --baud 1000000

# 三相机抓图
python3 widowx_tools/diagnostics/check_cameras.py

# ROS 话题/服务探测（先 source ROS）
source /opt/ros/humble/setup.bash
source ~/interbotix_ws/install/setup.bash
python3 widowx_tools/diagnostics/probe_ros.py

# 夹爪单独测试（驱动运行、遥操作/推理停止时）
python3 widowx_tools/diagnostics/gripper_test.py
```

### 4.6 环境与设备

```bash
bash widowx_tools/setup/install_apt_deps.sh
bash widowx_tools/setup/bootstrap_deps.sh
bash widowx_tools/setup/fix_latency.sh

# 安装设备别名（需要 sudo）
sudo cp widowx_tools/setup/99-interbotix-udev.rules /etc/udev/rules.d/
sudo cp widowx_tools/setup/99-wx250s-cameras.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=video4linux
sudo udevadm trigger --subsystem-match=tty
```

---

## 5. 关节桥与数据流

```text
手柄 / 策略
   │
   ├── 采集：xsarm_joy + xsarm_robot.py（Python 3.10）
   │
   └── 推理：lerobot-rollout（Python 3.12）
                 │
                 ▼
          lerobot_robot_widowx250s（socket 客户端）
                 │
        Unix socket /tmp/wx250s.sock
                 │
        widowx_joint_bridge.py（Python 3.10）
                 │
        ROS 2 话题 /wx250s/commands/*
                 │
              xs_sdk
                 │
            Dynamixel 总线
```

- **被动模式**（采集）：桥只读取状态，手柄栈驱动机械臂。
- **主动模式**（推理）：插件发送 7 维 action，桥发布关节/夹爪命令。
- 桥会在 socket 帧里回传 `state`、`action`、`model_action`，面板据此显示状态和模型原始动作。

---

## 6. 安装 LeRobot 插件

插件位于 `widowx_tools/plugin/lerobot_robot_widowx250s`，注册：

```text
robot type:       widowx250s
teleoperator type: widowx250s_joy
```

安装到对应 LeRobot 环境：

```bash
# 本仓库副本
cd $LEROBOT_DIR
env -u PYTHONPATH uv pip install --no-deps \
  -e $TOOLS_DIR/plugin/lerobot_robot_widowx250s

# live 环境
cd ~/lerobot
env -u PYTHONPATH uv pip install --no-deps \
  -e ~/widowx_tools/plugin/lerobot_robot_widowx250s
```

> `uv sync` 会移除手动安装的 editable 包；每次 sync 后都要重装插件。

---

## 7. 夹爪：采集用目标开度，推理自动选择阈值/目标位置

### 7.1 采集动作格式

当前采集桥使用：

```bash
--gripper-action-source target
```

记录内容：

| 字段 | 含义 |
|---|---|
| `action[0:6]` / `state[0:6]` | 6 个绝对关节角，单位 **radians** |
| `action[6]` | 目标 left_finger 开度，单位 **mm** |
| `observation.state[6]` | 实测 left_finger 开度，单位 **mm** |

`--gripper-action-source` 只影响**被动采集桥**写入 `action[6]` 的语义：

- `target`：当前采集方式，连续目标位置（米）；
- `velocity`：旧版连续速度，仅用于读旧数据集；
- `binary`：0/1。

训练/推理时不同动作语义不能混用。`inspect_gripper_action.py` 会自动识别。

### 7.2 推理控制

推理脚本读取 checkpoint 的 unnormalizer，自动选择：

| 模型 | 控制方式 |
|---|---|
| arm radians + `action[6]` 0/1 | `threshold`（0/1 阈值） |
| arm radians + `action[6]` 10–50 mm | `target`（毫米夹爪，当前） |
| arm radians + `action[6]` 0.005–0.050 m | `target`（旧米制目标位置） |
| `action[6]` -1~+1 速度 | 明确拒绝 |

**0/1 阈值模式：**

- `action[6] <= 张开阈值` → 张开，目标 `left_finger = 0.037 m`
- `action[6] >= 闭合阈值` → 闭合，目标 `left_finger = 0.016 m`
- 中间 → 保持当前状态
- 默认加 300 ms 滑动平均 + 400 ms hold + 800 ms open-confirm 去抖

**目标位置模式：**

- `action[6]` 为毫米时先除以 1000，再作为 left_finger 目标；
- 旧数据 `action[6]` 为米时直接使用；
- 限幅到 `GRIPPER_CLOSE_POS`–`GRIPPER_OPEN_POS`（默认 0.016–0.037）
- 默认最大变化速度 `0.05 m/s`，避免目标跳变
- 顶到物体/限位后把目标改成实测位置并锁存，防止 ID9 持续过载
- 插件回初始位时发送当前开度

驱动按两指总间距接收命令，所以实际发送值是 left_finger 的 2 倍（0.032 / 0.074 m）。

面板上可以直接修改位置/阈值；修改后从下一次推理生效。

---

## 8. 常用环境变量

| 变量 | 作用 |
|---|---|
| `TOOLS_DIR` | 工具根目录；默认从脚本位置推导 |
| `LEROBOT_DIR` | LeRobot 目录；默认取脚本所在仓库的 `lerobot/` |
| `INTERBOTIX_WS` | Interbotix 工作空间；默认 `~/interbotix_ws` |
| `WX250S_SOCKET` | 关节桥 socket；默认 `/tmp/wx250s.sock` |
| `CAM_GLOBAL` / `CAM_GRIPPER` | 相机路径覆盖 |
| `POLICY_PATH` | 推理模型目录（含 `config.json`） |
| `TASK` / `DURATION` | 推理任务文本 / 时长 |
| `GRIPPER_CONTROL` | `auto`（默认）/ `threshold` / `target`；按模型 unnormalizer 自动选择 |
| `GRIPPER_OPEN_THRESHOLD` / `GRIPPER_CLOSE_THRESHOLD` | 0/1 阈值模式的阈值 |
| `GRIPPER_OPEN_POS` / `GRIPPER_CLOSE_POS` | left_finger 开/合位置（m），两种模式都用 |
| `GRIPPER_TARGET_MAX_SPEED` | target 模式最大变化速度，默认 `0.05 m/s` |
| `GRIPPER_HOLD_MS` / `GRIPPER_OPEN_CONFIRM_MS` | 0/1 阈值模式去抖时间 |
| `GRIPPER_ACTION_WINDOW_MS` | 0/1 阈值模式 action 滑动平均窗口 |

---

## 9. 常见问题

### 9.1 `/dev/ttyDXL` 不存在

U2D2 没有枚举，不是 udev 别名本身的问题。检查：

```bash
lsusb | grep 0403
ls -l /dev/ttyUSB* /dev/ttyDXL
sudo dmesg -w
```

如果出现 `Cannot enable. Maybe the USB cable is bad?` 或反复 `USB disconnect`，换 **短 USB 线**、换 **主板直连 USB 口**，避免和相机共用不稳定的 Hub。

### 9.2 驱动启动时报 `Failed to write value ... Velocity_Limit`

这是 Interbotix 启动时写 EEPROM 配置失败，常见于某次通信抖动。当前启动脚本已经使用
`load_configs:=false`，跳过每次启动的 EEPROM 写入：

```bash
load_configs:=false
```

只有在更换舵机或修改 motor config 后，才临时改回 `true` 写一次。写入成功后恢复 `false`。
如果仍然启动失败，检查 U2D2/USB 线和对应舵机连接。

### 9.3 驱动报某个 ID 硬件错误（如 ID9 `0x20`）

- 停止驱动/桥；
- 用面板「清除 0x20 / 硬件错误」按钮，或运行 `query_dxl.py` 读取错误码后 reboot 对应 ID；
- 断电 10 秒再上电；
- ID9 反复 `0x20` 时检查夹爪是否顶死、线缆是否被拉扯，或把闭合位置从 0.016 m 调大一点。

### 9.4 相机打不开

```bash
ls -l /dev/wx250s_cam_global /dev/wx250s_cam_gripper /dev/wx250s_cam_side
python3 widowx_tools/diagnostics/check_cameras.py
```

如果腕部相机换了型号，需要更新 `setup/99-wx250s-cameras.rules` 里的 USB ID，并重新安装规则。

如果录制中途出现：

```text
TimeoutError: OpenCVCamera(...) latest frame is too old
```

先看内核日志：

```bash
journalctl -k --since '10 min ago' | grep -E 'uvcvideo|usb .*error -71|USB disconnect'
```

出现 `Non-zero status (-71)`、`Failed to suspend device` 或 `USB disconnect` 说明是
USB 掉线/带宽/供电问题，不是 LeRobot 数据格式问题。当前 D435 和腕部 WCM 相机
共用 USB 2.0 Hub，三路 640×480@30 已接近 480 Mbps 上限：

- 把 RealSense D435 插到主板 **USB 3.0（蓝色）** 口，不要再经过 USB 2.0 Hub；
- 三路相机尽量分到不同 USB 控制器，使用**有源 USB Hub**或短线；
- 安装仓库里的 udev 规则，禁止相机 USB autosuspend：

```bash
sudo cp widowx_tools/setup/99-wx250s-cameras.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=usb --subsystem-match=video4linux
```

新版插件在帧超过 1 s 未更新时会再等 500 ms；仍无新帧则丢弃当前未完成的一集
并正常退出，之前已经保存的集不受影响。处理完 USB 后重启采集栈再继续录制。

### 9.5 `lerobot-rollout: unrecognized arguments: --robot...`

说明 `LEROBOT_DIR` 指向了旧插件。使用本目录的 `lerobot`，或重新安装插件：

```bash
env -u PYTHONPATH uv pip install --no-deps -e \
  widowx_tools/plugin/lerobot_robot_widowx250s
```

检查入口脚本 shebang：

```bash
head -1 <LEROBOT_DIR>/.venv/bin/lerobot-rollout
```

### 9.6 采集/推理互相抢驱动

- `start_collect_stack.sh` / `start_arm_joy.sh` 会拒绝在 `lerobot-rollout` / `lerobot-record` / 主动桥运行时启动。
- 推理脚本也会拒绝在手柄栈运行时启动。
- 切换前先停掉另一套。

### 9.7 停止录制破坏数据

不要 Ctrl+C。使用面板的「停止并保存」或终端 `q`。

---

## 10. 本目录与 live 副本

- `$TOOLS_DIR`：本仓库副本，桌面推理面板使用这一份。
- `~/widowx_tools`：live 运行副本，目前仍是旧的扁平结构；如果直接运行 live 脚本，使用 `~/widowx_tools/` 下的路径。

两边的插件/环境分别位于：

- 本仓库：`$LEROBOT_DIR/.venv`
- live：`~/lerobot/.venv`

不要把两套环境的插件混装到错误目录。