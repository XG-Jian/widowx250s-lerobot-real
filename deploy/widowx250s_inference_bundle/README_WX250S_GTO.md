# WX250s GTO 全量微调推理

模型：

```text
$MODELS_DIR/wx250s_gto_stage2_030000/gto_stage2_030000/pretrained_model
```

这是云端全量微调权重，`use_peft=false`，不是 LoRA adapter。必须使用 GTO 版
`lerobot/src/lerobot/policies/evo1`（包含 `latent_planner.py`）。

## 任务

先列出预设：

```bash
bash run_inference_wx250s_gto.sh --list-tasks
```

```text
box        Pick up the box and place it on the white and yellow mug.
popcorn    Pick up the popcorn and place it on the basket.
popcorn2   Pick up the popcorn and cream cheese and put them on the basket.
bottles    First, pick up the orange bottle and put it in the organizer. Then, pick up the yellow bottle and place it there.
biscuit    Pick up the biscuit and place it in the frying pan.
chili      Pick up the chili and place it on the chefmate.
```

## 启动

```bash
cd $TOOLS_DIR/deploy/widowx250s_inference_bundle

# 默认 box，60 秒
bash run_inference_wx250s_gto.sh

# 指定任务
bash run_inference_wx250s_gto.sh popcorn

# 指定时长
bash run_inference_wx250s_gto.sh --duration 30 chili

# Dry-run：只加载模型/相机，不发送运动指令
bash run_inference_wx250s_gto.sh --dry-run box
```

也可以直接传完整指令：

```bash
bash run_inference_wx250s_gto.sh \
  "Pick up the box and place it on the white and yellow mug."
```

停止用 `Ctrl+C`。脚本会清理 `xs_sdk`、关节桥和 socket。

## 起始位姿

新的 WX250s 数据训练起始位姿不是旧辣椒模型的位姿。脚本已按数据集首帧中位数设置：

```text
arm joints:
  0.00035, -0.36866, 0.16290, 0.000024, 1.79000, 0.000378

left_finger (state[6]) : 0.0324 m
gripper total command  : 0.0648 m  (driver expects total separation)
```

如果换了另一套数据，覆盖：

```bash
START_QPOS="..." START_GRIPPER_CMD="..." bash run_inference_wx250s_gto.sh box
```

## 动作/夹爪

模型输出 7 维绝对关节角：

```text
action[0:6] : 关节角 (rad)
action[6]   : left_finger target (m), 模型范围约 0.009–0.037
```

桥接器使用 `radians_meters + target` 控制，限幅：

```text
GRIPPER_CLOSE_POS = 0.010 m
GRIPPER_OPEN_POS  = 0.037 m
```

模型最小 0.009 m，但桥接器校验要求闭合值 >= 0.010 m，所以实际闭合限幅到 0.010 m。

## 依赖与安全

- 需要 ROS 2 Humble、Interbotix 驱动、`~/interbotix_ws`
- 相机：
  - `/dev/wx250s_cam_global`
  - `/dev/wx250s_cam_gripper`
- 推理前停止手柄遥操作 `xsarm_robot.py` / `xsarm_joy`
- `/dev/ttyDXL` 只能被一个进程占用
- 先在空旷区域、低时长测试；`--dry-run` 不发送运动指令
- 推理结束后电机不会自动断电，必要时使用 dashboard e-stop

## 环境变量

| 变量 | 默认 |
|---|---|
| `POLICY_PATH` | 本 README 顶部模型路径 |
| `VLM_PATH` | `~/evo1_deploy/models/InternVL3-1B-hf` |
| `DURATION` | 60 |
| `ROBOT_PASSIVE` | false |
| `INFERENCE_TYPE` | rtc |
| `RTC_EXECUTION_HORIZON` | 16 |
| `RTC_QUEUE_THRESHOLD` | 10 |
| `GRIPPER_CLOSE_POS` | 0.010 |
| `GRIPPER_OPEN_POS` | 0.037 |
| `START_QPOS` | 新数据集起始位姿 |
| `START_GRIPPER_CMD` | 0.0648 |

## 说明

- `run_inference_wx250s_gto.sh` 复用
  `run_inference_grapes.sh` 的驱动、关节桥、相机、RTC 和清理逻辑，只替换模型、
  任务、起始位姿和夹爪范围。
- 云端 checkpoint 的 `vlm_model_name` 指向云端路径；本脚本通过
  `VLM_PATH` 覆盖为本地 InternVL3-1B。
- 全量模型已用本机数据 metadata 验证可以加载，参数量
  `777,966,488`。