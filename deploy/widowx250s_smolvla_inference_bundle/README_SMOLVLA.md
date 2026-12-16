# WidowX 250s · SmolVLA 推理

这里放 SmolVLA（辣椒 → 铁碗，三路相机）的真机推理入口。驱动、起始位复位、
主动关节桥、相机和三路视频保存都复用
`../widowx250s_inference_bundle/run_inference_grapes.sh`，本目录只覆盖
SmolVLA 的模型、VLM stub 和推理参数。

## 模型位置

训练包：

```text
$SMOLVLA_BUNDLE/
```

可用 checkpoint：

```text
checkpoints/009000/pretrained_model   # 默认，推荐
checkpoints/006000/pretrained_model   # 对照用
vlm_stub/                             # SmolVLM2 配置 + 分词器
```

SmolVLA 的 `config.json` 里 `vlm_model_name` 指向训练服务器的绝对路径，不能直接
加载。本目录的启动脚本会自动传入：

```text
--policy.vlm_model_name=<bundle>/vlm_stub
--policy.load_vlm_weights=false
```

## 依赖

本地 LeRobot venv 已经补装 SmolVLA 处理器需要的 `num2words`。如果换机器后报：

```text
ImportError: Package `num2words` is required to run SmolVLM processor.
```

执行：

```bash
cd $LEROBOT_DIR
env -u PYTHONPATH uv pip install --python .venv/bin/python "num2words>=0.5.14,<0.6.0"
```

## 先做离线自检

不需要机器人，检查权重、分词器、归一化和前向：

```bash
cd $SMOLVLA_BUNDLE
env -u PYTHONPATH HF_HUB_OFFLINE=1 \
  $LEROBOT_DIR/.venv/bin/python infer_smolvla.py \
  --model checkpoints/009000/pretrained_model --device cuda
```

最后应输出 `OK`，action 为 7 维，夹爪约在 16–37。

## 真机推理

桌面快捷方式：**`WX_SmolVLA`**。双击打开图形面板，可选择 006000 / 009000
checkpoint、Dry-run、运行时长、保存视频，并实时查看 7 维 state/action。

「高级参数」可调：

- 推理后端（RTC / sync，默认 RTC）
- 去噪步数（SmolVLA `num_steps`，默认 10）
- 执行步数（`n_action_steps`，默认 50）
- 臂关节平滑
- 夹爪最大速度
- 夹爪闭合/张开位置
- 推理精度（bfloat16 / float32）

参数保存在 `~/.local/state/evo1/wx_smolvla_settings.json`，支持「保存为默认参数」。

也可以手动运行命令行：

先确认：手柄栈未运行、**WX_V1 / Evo-1 推理已停止**（不要有残留 `xs_sdk`）、
`/dev/ttyDXL` 存在、三路相机别名存在、机械臂周围安全。

```bash
cd $TOOLS_DIR/deploy/widowx250s_smolvla_inference_bundle
DURATION=30 bash run_inference_smolvla.sh
```

使用 6000 步 checkpoint：

```bash
SMOLVLA_CHECKPOINT=006000 DURATION=30 bash run_inference_smolvla.sh
```

常用覆盖：

```bash
TASK="Pick up the chili pepper and place it in the iron bowl." \
DURATION=60 \
N_ACTION_STEPS=50 \
GRIPPER_CLOSE_POS=0.016 \
GRIPPER_OPEN_POS=0.037 \
bash run_inference_smolvla.sh
```

## 行为说明

- 三路相机必须齐全：`image`、`wrist_image`、`side_image`，640×480。
- 动作是绝对关节目标 + 夹爪绝对开度（16–37 mm），不是速度。
- 默认 `INFERENCE_TYPE=rtc`。RTC 在后台线程生成 50 步动作块，控制回路不会
  被推理阻塞，实测 5 秒 Dry-run 为 29.92 Hz、0 次超时；日志里的
  `Indexes diff is not equal to real delay` 是 RTC 队列对齐信息，不是故障。
- `sync` 模式会在控制线程内生成动作块，每次生成会出现一次短暂停顿，并打印
  `Control loop is running slower`；只建议用于对比。若使用 sync 持续低于 10 Hz：
  把「去噪步数」调回训练默认 `10`，把「执行步数」设为 `50`。
- 不要把 `num_steps` 拉到 50，这会显著增加首帧延迟且训练时并未使用。
- 推理从训练起始位开始；`HOME_POSE=false` 可跳过复位，但通常不建议。
- 停止时脚本会清理驱动和关节桥，但不会主动关闭电机力矩；需要断电或使用急停。
- 推理期间不要启动 `xsarm_joy` / `xsarm_robot.py`。

## 与 Evo-1 推理的区别

| 项 | Evo-1 | SmolVLA |
|---|---|---|
| 策略类型 | `evo1` | `smolvla` |
| 动作块 | 32 / 执行 16 | 50 / 执行 50 |
| 推理后端 | RTC 常用 | 默认 RTC（可切 sync） |
| VLM | InternVL3-1B | SmolVLM2 + vlm_stub |
| 夹爪 | mm target | mm target |
| 相机 | 3 路 | 3 路 |

共用启动脚本会按 `config.json` 的 `type` 自动跳过 Evo-1 专属参数
（`use_flash_attn`、`num_inference_timesteps`、`postprocess_action_dim`）。