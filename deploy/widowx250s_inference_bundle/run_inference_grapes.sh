#!/usr/bin/env bash
# WidowX 250s + Evo-1 推理（默认辣椒 → 铁碗）
#
# 用法：
#   DURATION=10 bash run_inference_grapes.sh
#
# 默认模型：
#   $REPO_ROOT/Wn250s-EVO1/models/evo1_chili09000_model
# 默认任务：
#   Pick up the chili pepper and place it in the iron bowl.
#
# 只启动 Interbotix 驱动 + 主动关节桥 + lerobot-rollout；
# 不会启动手柄遥操作栈（xsarm_robot.py / xsarm_joy）。
#
# 夹爪控制按 checkpoint 自动识别：
#   毫米位置模型   -> radians_millimeters + target：action[6] 是 16–37 mm
#   米制位置模型   -> radians_meters + target：action[6] 是 0.016–0.037 m
#   0/1 模型       -> threshold：阈值映射到 0.037 / 0.016 m
#   速度模型       -> 直接报错退出
# 目标位置模式会限幅、限制变化速度并做接触锁存。
# 使用关节位置模式，不走 PWM；采集仍使用 PWM。
# 详细开/合/hold 记录见 ~/.local/state/evo1/gripper_close_actions.log。
set -eo pipefail

BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_TOOLS_DIR="$(cd -- "$BUNDLE_DIR/../.." && pwd)"
TOOLS_DIR="${TOOLS_DIR:-$DEFAULT_TOOLS_DIR}"
WORKSPACE_ROOT="$(cd -- "$TOOLS_DIR/.." && pwd)"
WS="${INTERBOTIX_WS:-$HOME/interbotix_ws}"
if [ -d "$WORKSPACE_ROOT/lerobot" ]; then
  LE="${LEROBOT_DIR:-$WORKSPACE_ROOT/lerobot}"
else
  LE="${LEROBOT_DIR:-$HOME/lerobot}"
fi

POLICY_PATH="${POLICY_PATH:-$TOOLS_DIR/models/evo1_chili_bowl_mm_v1_final_20261111/pretrained_model}"
VLM_PATH="${VLM_PATH:-$HOME/evo1_deploy/models/InternVL3-1B-hf}"
TASK="${TASK:-Pick up the chili pepper and place it in the iron bowl.}"
DURATION="${DURATION:-60}"
POLICY_DEVICE="${POLICY_DEVICE:-cuda}"
POLICY_DTYPE="${POLICY_DTYPE:-bfloat16}"
DISPLAY_DATA="${DISPLAY_DATA:-0}"
ROBOT_PASSIVE="${ROBOT_PASSIVE:-false}"
# RTC 推理直接消费完整 chunk_size=50；n_action_steps 只在 sync 推理生效。
# num_inference_timesteps=32 是训练值，再大只会增加耗时。
N_ACTION_STEPS="${N_ACTION_STEPS:-}"
SMOLVLA_NUM_STEPS="${SMOLVLA_NUM_STEPS:-}"
NUM_INFERENCE_TIMESTEPS="${NUM_INFERENCE_TIMESTEPS:-32}"
INFERENCE_TYPE="${INFERENCE_TYPE:-rtc}"
RTC_EXECUTION_HORIZON="${RTC_EXECUTION_HORIZON:-16}"
RTC_QUEUE_THRESHOLD="${RTC_QUEUE_THRESHOLD:-16}"
RTC_MAX_GUIDANCE_WEIGHT="${RTC_MAX_GUIDANCE_WEIGHT:-2.0}"
# Gripper control during inference:
#   linear_position -> joint position command, not PWM.
#   The open/close values are desired left_finger positions [m], the same
#   quantity as observation.state[6]; the bridge doubles them because the
#   Interbotix linear_position interface expects total finger separation.
GRIPPER_MODE="${GRIPPER_MODE:-linear_position}"
GRIPPER_OPEN_THRESHOLD="${GRIPPER_OPEN_THRESHOLD:-0.1}"
# Derived below from the model's unnormalizer; 0/1 models use the midpoint.
GRIPPER_CLOSE_THRESHOLD="${GRIPPER_CLOSE_THRESHOLD:-}"
GRIPPER_HOLD_MS="${GRIPPER_HOLD_MS:-400}"
GRIPPER_OPEN_CONFIRM_MS="${GRIPPER_OPEN_CONFIRM_MS:-800}"
GRIPPER_ACTION_WINDOW_MS="${GRIPPER_ACTION_WINDOW_MS:-300}"
GRIPPER_OPEN_POS="${GRIPPER_OPEN_POS:-0.037}"
GRIPPER_CLOSE_POS="${GRIPPER_CLOSE_POS:-0.0150}"
# auto: inspect the checkpoint. degrees_normalized models store arm angles in
# degrees and the gripper as [0,1]; legacy models use radians/meters.
DATA_UNITS="${DATA_UNITS:-auto}"
# auto: inspect the checkpoint's unnormalizer (0/1 -> threshold,
# 0.016–0.037 m -> continuous target position).
GRIPPER_CONTROL="${GRIPPER_CONTROL:-auto}"
GRIPPER_TARGET_MAX_SPEED="${GRIPPER_TARGET_MAX_SPEED:-0.05}"
# Optional three-state hysteresis for continuous target models.
GRIPPER_HYSTERESIS="${GRIPPER_HYSTERESIS:-0}"
GRIPPER_HYSTERESIS_OPEN_M="${GRIPPER_HYSTERESIS_OPEN_M:-0.030}"
GRIPPER_HYSTERESIS_CLOSE_M="${GRIPPER_HYSTERESIS_CLOSE_M:-0.018}"
MODES_CONFIG="${MODES_CONFIG:-$BUNDLE_DIR/config/modes_inference_linear_gripper.yaml}"
# EMA smoothing for the six arm joint targets in the joint bridge.
# 1.0 disables smoothing; smaller values are smoother but add lag.
SMOOTH_ALPHA="${SMOOTH_ALPHA:-1.0}"
# Training-start pose.  The old chili model and the new WX250s suite use
# different poses; override these for each dataset.
START_QPOS="${START_QPOS:-0.0, -1.808, 1.562, 0.0, 0.803, 0.0}"
START_GRIPPER_CMD="${START_GRIPPER_CMD:-0.074}"
# 动作块长度由模型决定，不能超过。
# 所有 3.12 venv 探测都必须清掉 ROS 的 PYTHONPATH（.bashrc 会注入 3.10 路径），
# 并且失败时明确退出，不能再静默回退到猜测值。
if ! CHUNK_INFO=$(env -u PYTHONPATH "$LE/.venv/bin/python" - "$POLICY_PATH/config.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
chunk = int(d.get("chunk_size", 50) or 50)
n_act = int(d.get("n_action_steps", chunk) or chunk)
print(chunk, min(n_act, chunk))
PYEOF
); then
  echo "错误：无法读取 $POLICY_PATH/config.json 的 chunk 配置。" >&2
  exit 1
fi
CHUNK_SIZE=${CHUNK_INFO%% *}
MODEL_N_ACT=${CHUNK_INFO##* }
if [ -z "$N_ACTION_STEPS" ]; then
  N_ACTION_STEPS=$MODEL_N_ACT
fi
if [ "$N_ACTION_STEPS" -gt "$CHUNK_SIZE" ]; then
  echo "警告：n_action_steps=$N_ACTION_STEPS 超过模型 chunk_size=$CHUNK_SIZE，按 $CHUNK_SIZE 执行。" >&2
  N_ACTION_STEPS=$CHUNK_SIZE
fi
if [ "$RTC_QUEUE_THRESHOLD" -gt "$CHUNK_SIZE" ]; then
  echo "警告：RTC_QUEUE_THRESHOLD=$RTC_QUEUE_THRESHOLD 大于 chunk_size=$CHUNK_SIZE，改为 $CHUNK_SIZE。" >&2
  RTC_QUEUE_THRESHOLD=$CHUNK_SIZE
fi
if [ "$RTC_EXECUTION_HORIZON" -gt "$CHUNK_SIZE" ]; then
  echo "警告：RTC_EXECUTION_HORIZON=$RTC_EXECUTION_HORIZON 大于 chunk_size=$CHUNK_SIZE，改为 $CHUNK_SIZE。" >&2
  RTC_EXECUTION_HORIZON=$CHUNK_SIZE
fi

# 只支持 0/1 阈值夹爪模型。连续模型（action[6] 为 [-1,1] 速度）直接拒绝。
if ! MODEL_GRIPPER=$(env -u PYTHONPATH "$LE/.venv/bin/python" - "$POLICY_PATH" <<'PYEOF'
import sys
from pathlib import Path
from safetensors import safe_open

p = Path(sys.argv[1])
f = next(p.glob("*unnormalizer*.safetensors"), None)
if f is None:
    print("0.0 1.0")
    raise SystemExit
with safe_open(str(f), "pt") as sf:
    amin = sf.get_tensor("action.min").reshape(-1)
    amax = sf.get_tensor("action.max").reshape(-1)
    lo = float(amin[6])
    hi = float(amax[6])
    arm_abs = max(
        max(abs(float(v)) for v in amin[:6]),
        max(abs(float(v)) for v in amax[:6]),
    )
print(f"{lo:.6f} {hi:.6f} {arm_abs:.6f}")
PYEOF
); then
  echo "错误：无法读取 $POLICY_PATH 的 unnormalizer（夹爪动作范围）。" >&2
  echo "      请检查 checkpoint 是否完整。" >&2
  exit 1
fi
read -r AUTO_MIN AUTO_MAX ARM_ABS <<< "$MODEL_GRIPPER"
if awk -v lo="$AUTO_MIN" 'BEGIN { exit !(lo < -0.5) }'; then
  echo "错误：$POLICY_PATH 是连续速度夹爪模型（action.min[6]=$AUTO_MIN）。" >&2
  echo "      现在只支持 0/1 阈值、目标位置或归一化目标模型；速度模型请先用" >&2
  echo "      widowx_tools/finetune/relabel_gripper_binary.py 重标并重新训练。" >&2
  exit 1
fi
if [ "$DATA_UNITS" = "auto" ]; then
  if awk -v arm="$ARM_ABS" -v lo="$AUTO_MIN" -v hi="$AUTO_MAX" \
    'BEGIN { exit !(arm <= 5.0 && lo >= 10.0 && hi <= 50.0) }'; then
    DATA_UNITS=radians_millimeters
  elif awk -v arm="$ARM_ABS" -v lo="$AUTO_MIN" -v hi="$AUTO_MAX" \
    'BEGIN { exit !(arm > 5.0 && lo >= -0.001 && hi <= 1.001) }'; then
    DATA_UNITS=degrees_normalized
  else
    DATA_UNITS=radians_meters
  fi
fi
if [ "$DATA_UNITS" = "degrees_normalized" ] || [ "$DATA_UNITS" = "radians_millimeters" ]; then
  # These contracts are continuous target-position actions.  Always use the
  # target controller so a stale shell GRIPPER_CONTROL=threshold cannot turn
  # millimetre/normalized targets into 0/1 decisions.
  GRIPPER_CONTROL=target
elif [ "$GRIPPER_CONTROL" = "auto" ]; then
  if awk -v lo="$AUTO_MIN" -v hi="$AUTO_MAX" \
    'BEGIN { exit !(lo >= 0.005 && hi <= 0.050) }'; then
    GRIPPER_CONTROL=target
  else
    GRIPPER_CONTROL=threshold
  fi
fi
if [ "$GRIPPER_CONTROL" = "target" ]; then
  # The thresholds are unused in target mode, but the bridge parser still
  # requires a valid pair.
  GRIPPER_CLOSE_THRESHOLD="${GRIPPER_CLOSE_THRESHOLD:-0.5}"
  if [ "$GRIPPER_MODE" != "linear_position" ]; then
    echo "错误：目标位置夹爪需要 GRIPPER_MODE=linear_position。" >&2
    exit 1
  fi
  if [ "$DATA_UNITS" = "degrees_normalized" ]; then
    echo "数据契约：degrees + 归一化夹爪"
    echo "夹爪控制方式：target（action[6]=${AUTO_MIN}–${AUTO_MAX}，0=全闭 1=全开）"
  elif [ "$DATA_UNITS" = "radians_millimeters" ]; then
    echo "数据契约：radians + 毫米夹爪"
    echo "夹爪控制方式：target（action[6]=${AUTO_MIN}–${AUTO_MAX} mm）"
  else
    echo "数据契约：radians + 米；夹爪控制方式：target（action[6]=${AUTO_MIN}–${AUTO_MAX} m）"
  fi
  echo "夹爪限幅：${GRIPPER_CLOSE_POS}–${GRIPPER_OPEN_POS} m，最大速度 ${GRIPPER_TARGET_MAX_SPEED} m/s"
else
  if [ -z "$GRIPPER_CLOSE_THRESHOLD" ]; then
    GRIPPER_CLOSE_THRESHOLD=$(awk -v lo="$AUTO_MIN" -v hi="$AUTO_MAX" \
      'BEGIN { if (hi >= 0.5) printf "%.6f", (lo + hi) / 2; else printf "0.5" }')
  fi
  echo "夹爪控制方式：threshold（chunk=$CHUNK_SIZE）"
  echo "夹爪阈值：open<=$GRIPPER_OPEN_THRESHOLD, close>=$GRIPPER_CLOSE_THRESHOLD；hold=${GRIPPER_HOLD_MS}ms, open_confirm=${GRIPPER_OPEN_CONFIRM_MS}ms"
fi

# 相机键名映射必须和训练时一致：
#   - 训练时用了 rename_map（wrist_image -> image2）的模型，config 里是 image/image2
#   - 直接用数据集原键名训练的模型，config 里是 image/wrist_image
# 这里按模型 config 自动决定，避免把腕部相机改名后模型反而找不到 wrist_image。
if ! RENAME_MAP=$(env -u PYTHONPATH "$LE/.venv/bin/python" - "$POLICY_PATH/config.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
need = {k for k in c.get("input_features", {}) if k.startswith("observation.images.")}
mapping = {}
if "observation.images.image2" in need and "observation.images.wrist_image" not in need:
    mapping["observation.images.wrist_image"] = "observation.images.image2"
print(json.dumps(mapping))
PYEOF
); then
  echo "错误：无法读取 $POLICY_PATH/config.json 的相机特征。" >&2
  exit 1
fi
echo "相机映射：$RENAME_MAP"
if [ "$RTC_QUEUE_THRESHOLD" -lt 10 ] || [ "$RTC_QUEUE_THRESHOLD" -gt 50 ]; then
  echo "警告：RTC_QUEUE_THRESHOLD 应在 10–50 步，改为 10。" >&2
  RTC_QUEUE_THRESHOLD=10
fi
case "$GRIPPER_MODE" in
  pwm|linear_position) ;;
  *)
    echo "错误：GRIPPER_MODE 只能是 pwm 或 linear_position。" >&2
    exit 1
    ;;
esac
if [ "$GRIPPER_MODE" = "linear_position" ]; then
  [ -f "$MODES_CONFIG" ] || {
    echo "错误：找不到 gripper position 模式配置：$MODES_CONFIG" >&2
    exit 1
  }
  awk -v close_pos="$GRIPPER_CLOSE_POS" -v open_pos="$GRIPPER_OPEN_POS" \
    'BEGIN { exit !(close_pos >= 0.01 && open_pos <= 0.04 && open_pos > close_pos) }' || {
    echo "错误：linear_position 要求 0.01 <= GRIPPER_CLOSE_POS < GRIPPER_OPEN_POS <= 0.04 m（left_finger 行程）。" >&2
    exit 1
  }
fi
awk -v alpha="$SMOOTH_ALPHA" 'BEGIN { exit !(alpha > 0 && alpha <= 1) }' || {
  echo "错误：SMOOTH_ALPHA 必须满足 0 < alpha <= 1。" >&2
  exit 1
}
awk -v open_threshold="$GRIPPER_OPEN_THRESHOLD" \
    -v close_threshold="$GRIPPER_CLOSE_THRESHOLD" \
  'BEGIN { exit !(open_threshold < close_threshold) }' || {
  echo "错误：必须满足 GRIPPER_OPEN_THRESHOLD < GRIPPER_CLOSE_THRESHOLD。" >&2
  exit 1
}
awk -v hold_ms="$GRIPPER_HOLD_MS" \
  'BEGIN { exit !(hold_ms >= 0 && hold_ms <= 10000) }' || {
  echo "错误：GRIPPER_HOLD_MS 必须满足 0 <= hold_ms <= 10000。" >&2
  exit 1
}
awk -v confirm_ms="$GRIPPER_OPEN_CONFIRM_MS" \
  'BEGIN { exit !(confirm_ms >= 0 && confirm_ms <= 10000) }' || {
  echo "错误：GRIPPER_OPEN_CONFIRM_MS 必须满足 0 <= confirm_ms <= 10000。" >&2
  exit 1
}
SOCKET="${WX250S_SOCKET:-/tmp/wx250s.sock}"
LOG_DRIVER=/tmp/wx250s_inference_driver.log
LOG_BRIDGE=/tmp/wx250s_inference_bridge.log

GLOBAL_ALIAS=/dev/wx250s_cam_global
GRIPPER_ALIAS=/dev/wx250s_cam_gripper
SIDE_ALIAS=/dev/wx250s_cam_side
GRIPPER_BYID="/dev/v4l/by-id/usb-WCM_USB_WEB_CAM-video-index0"
GLOBAL_CAM="${CAM_GLOBAL:-$GLOBAL_ALIAS}"
GRIPPER_CAM="${CAM_GRIPPER:-$GRIPPER_ALIAS}"
SIDE_CAM="${CAM_SIDE:-$SIDE_ALIAS}"
SIDE_WIDTH="${SIDE_WIDTH:-640}"
SIDE_HEIGHT="${SIDE_HEIGHT:-480}"
SIDE_FPS="${SIDE_FPS:-30}"
SIDE_FOURCC="${SIDE_FOURCC:-MJPG}"
# RealSense RGB is USB interface 1.3; discover it by by-path suffix so a USB
# port change (video4 -> video6) does not break inference.
if [ ! -e "$GLOBAL_CAM" ]; then
  for p in /dev/v4l/by-path/*:1.3-video-index0; do
    [ -e "$p" ] && GLOBAL_CAM="$p" && break
  done
fi
[ -e "$GRIPPER_CAM" ] || GRIPPER_CAM="$GRIPPER_BYID"
if [ ! -e "$SIDE_CAM" ]; then
  for p in /dev/v4l/by-path/*:1.0-video-index0; do
    [ -e "$p" ] || continue
    if udevadm info --query=property --name="$p" 2>/dev/null \
      | grep -q '^ID_VENDOR_ID=174f$'; then
      SIDE_CAM="$p"
      break
    fi
  done
fi

# Three-camera checkpoints list observation.images.side_image in config.json.
NEEDS_SIDE=0
if [ -f "$POLICY_PATH/config.json" ]; then
  NEEDS_SIDE=$(env -u PYTHONPATH "$LE/.venv/bin/python" - "$POLICY_PATH/config.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
keys = c.get("input_features", {})
print(1 if "observation.images.side_image" in keys else 0)
PYEOF
)
fi
if [ "$NEEDS_SIDE" = "1" ] && [ ! -e "$SIDE_CAM" ]; then
  echo "错误：模型需要 observation.images.side_image，但找不到侧视相机 $SIDE_CAM。" >&2
  exit 1
fi

DRIVER_PID=""
BRIDGE_PID=""
STARTED_DRIVER=0

log() { echo; echo "==> $*"; }

cleanup() {
  echo
  log "清理：停止关节桥和驱动"
  if [ -n "$BRIDGE_PID" ]; then
    kill -INT "$BRIDGE_PID" 2>/dev/null || true
  fi
  if [ "$STARTED_DRIVER" = "1" ] && [ -n "$DRIVER_PID" ]; then
    kill -INT -"$DRIVER_PID" 2>/dev/null || true
  fi
  sleep 1
  if [ -n "$BRIDGE_PID" ]; then
    kill -9 "$BRIDGE_PID" 2>/dev/null || true
  fi
  if [ "$STARTED_DRIVER" = "1" ] && [ -n "$DRIVER_PID" ]; then
    kill -9 -"$DRIVER_PID" 2>/dev/null || true
  fi
  rm -f "$SOCKET"
}
trap cleanup EXIT

# ------------------------------------------------------------- 前置检查
if [ ! -f /opt/ros/humble/setup.bash ]; then
  echo "错误：未找到 ROS 2 Humble。" >&2
  exit 1
fi
if [ ! -f "$POLICY_PATH/config.json" ]; then
  echo "错误：POLICY_PATH 不是有效的 LeRobot checkpoint：" >&2
  echo "  $POLICY_PATH/config.json 不存在" >&2
  echo "请把训练好的 pretrained_model 目录复制到该路径，或用 POLICY_PATH=... 指定。" >&2
  exit 1
fi
if ! MODEL_TYPE=$(env -u PYTHONPATH "$LE/.venv/bin/python" - "$POLICY_PATH/config.json" <<'PYEOF'
import json, sys
print(json.load(open(sys.argv[1])).get("type", ""))
PYEOF
); then
  echo "错误：无法读取 $POLICY_PATH/config.json 的 policy type。" >&2
  exit 1
fi

# The rollout CLI parses --robot.gripper_* from the *installed* plugin.  Fail
# loudly if LEROBOT_DIR points at an older venv instead of producing a cryptic
# "unrecognized arguments" error after the driver has started.
if ! env -u PYTHONPATH "$LE/.venv/bin/python" - <<'PY' >/dev/null 2>&1
from lerobot_robot_widowx250s import WidowX250sRobotConfig
raise SystemExit(
    0 if "gripper_open_threshold" in WidowX250sRobotConfig.__dataclass_fields__ else 1
)
PY
then
  echo "错误：$LE 里的 lerobot_robot_widowx250s 是旧版本，" >&2
  echo "      不支持 --robot.gripper_open_threshold / --robot.gripper_close_threshold。" >&2
  echo "      请使用本目录的 lerobot：LEROBOT_DIR=\"$REPO_ROOT/lerobot\"" >&2
  echo "      或重新安装插件：env -u PYTHONPATH uv pip install --no-deps -e \"$TOOLS_DIR/plugin/lerobot_robot_widowx250s\"" >&2
  exit 1
fi

# A copied venv can keep the old interpreter in its console-script shebangs,
# so the plugin check above passes while `lerobot-rollout` still runs the old
# environment.  Verify the entry point actually uses this venv.
ROLLOUT_BIN="$LE/.venv/bin/lerobot-rollout"
if [ -x "$ROLLOUT_BIN" ]; then
  ROLLOUT_SHEBANG="$(head -n 1 "$ROLLOUT_BIN")"
  case "$ROLLOUT_SHEBANG" in
    "#!$LE/.venv/bin/python"*) ;;
    *)
      echo "错误：$ROLLOUT_BIN 的 shebang 指向错误的环境：" >&2
      echo "      $ROLLOUT_SHEBANG" >&2
      echo "      需要 $LE/.venv/bin/python。" >&2
      echo "      请重新安装 lerobot：" >&2
      echo "      cd \"$LE\" && env -u PYTHONPATH uv pip install --no-deps --no-build-isolation -e ." >&2
      exit 1
      ;;
  esac
fi
if [ ! -d "$VLM_PATH" ]; then
  if [ "$MODEL_TYPE" = "smolvla" ]; then
    echo "错误：SmolVLA 需要本地 SmolVLM2 配置/分词器目录，VLM_PATH 不存在：" >&2
    echo "  $VLM_PATH" >&2
    echo "请指向 smolvla_chili_bundle_20261112/vlm_stub。" >&2
    exit 1
  fi
  echo "警告：VLM_PATH 不存在：$VLM_PATH" >&2
  echo "将使用 checkpoint 配置里记录的 vlm_model_name；请确认它在本机可用。" >&2
  VLM_ARG=""
else
  VLM_ARG="--policy.vlm_model_name=$VLM_PATH"
  if [ "$MODEL_TYPE" = "smolvla" ]; then
    # vlm_stub/ contains only config + tokenizer.  The checkpoint supplies all
    # weights, so do not load the base VLM weights again.
    VLM_ARG="$VLM_ARG --policy.load_vlm_weights=false"
  fi
fi
if [ ! -e "$GLOBAL_CAM" ] || [ ! -e "$GRIPPER_CAM" ]; then
  echo "错误：相机不存在：" >&2
  echo "  image:       $GLOBAL_CAM" >&2
  echo "  wrist_image: $GRIPPER_CAM" >&2
  exit 1
fi
if pgrep -f '[x]sarm_robot.py' >/dev/null || pgrep -f '[x]sarm_joy' >/dev/null; then
  echo "错误：手柄遥操作栈正在运行（xsarm_robot.py / xsarm_joy）。" >&2
  echo "推理只允许 xs_sdk 驱动；请先停掉 start_arm_joy.sh，再运行本脚本。" >&2
  exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
  export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "错误：找不到 uv。请先运行 setup_inference.sh。" >&2
  exit 1
fi

# shellcheck disable=SC1090
source /opt/ros/humble/setup.bash
# shellcheck disable=SC1091
source "$WS/install/setup.bash"

# --------------------------------------------------------------- 启动驱动
MODE_ARG=""
if [ "$GRIPPER_MODE" = "linear_position" ]; then
  MODE_ARG="mode_configs:=$MODES_CONFIG"
fi

if pgrep -f '[x]s_sdk' >/dev/null; then
  if [ "$GRIPPER_MODE" = "linear_position" ]; then
    echo "错误：检测到已有 xs_sdk 正在运行。" >&2
    echo "linear_position 夹爪模式必须由本脚本用自定义 modes 启动驱动；" >&2
    echo "请先停止旧驱动（或关闭旧推理/采集终端）再重试。" >&2
    exit 1
  fi
  log "检测到 xs_sdk 已在运行，直接使用"
else
  log "启动 Interbotix 驱动（仅 xs_sdk + robot_state_publisher）"
  setsid bash -lc "source /opt/ros/humble/setup.bash && source '$WS/install/setup.bash' && exec ros2 launch interbotix_xsarm_control xsarm_control.launch.py robot_model:=wx250s $MODE_ARG load_configs:=false use_rviz:=false" >"$LOG_DRIVER" 2>&1 &
  DRIVER_PID=$!
  STARTED_DRIVER=1

  READY=0
  for _ in $(seq 1 60); do
    sleep 0.5
    if timeout 2 ros2 service list 2>/dev/null | grep -q '/wx250s/get_motor_registers'; then
      READY=1
      break
    fi
    if ! kill -0 "$DRIVER_PID" 2>/dev/null; then
      echo "错误：驱动进程退出。日志：" >&2
      tail -30 "$LOG_DRIVER" >&2 || true
      exit 1
    fi
  done
  if [ "$READY" != "1" ]; then
    echo "错误：30 秒内未检测到 /wx250s/get_motor_registers 服务。日志：" >&2
    tail -30 "$LOG_DRIVER" >&2 || true
    exit 1
  fi
  log "驱动已就绪"
fi

# --------------------------------------------------------------- 复位到训练起始位
# 策略是在固定起始位采集的：waist 0, shoulder -1.808, elbow 1.562,
# forearm_roll 0, wrist_angle 0.803, wrist_rotate 0, 夹爪全开。
# 如果推理从别的位姿开始，绝对关节目标会整体偏移，常见表现就是
# 末端在香蕉上方来回徘徊、始终不到位。
if [ "${HOME_POSE:-true}" = "true" ] && [ "${ROBOT_PASSIVE:-false}" != "true" ]; then
  log "移动到训练起始位（HOME_POSE=false 可关闭）"
  ros2 topic pub --once /wx250s/commands/joint_group \
    interbotix_xs_msgs/msg/JointGroupCommand \
    "{name: arm, cmd: [$START_QPOS]}" >/dev/null 2>&1 || true
  if [ "$GRIPPER_MODE" = "linear_position" ]; then
    ros2 topic pub --once /wx250s/commands/joint_single \
      interbotix_xs_msgs/msg/JointSingleCommand \
      "{name: gripper, cmd: $START_GRIPPER_CMD}" >/dev/null 2>&1 || true
  fi
  sleep 4
  log "起始位复位完成"
elif [ "${ROBOT_PASSIVE:-false}" = "true" ]; then
  log "被动模式（Dry-run）：跳过起始位复位，不发送任何运动指令"
fi

# --------------------------------------------------------------- 关节桥
log "启动关节桥（passive=$ROBOT_PASSIVE）"
pkill -f '[w]idowx_joint_bridge.py' 2>/dev/null || true
sleep 0.5
rm -f "$SOCKET"
setsid bash -lc "source /opt/ros/humble/setup.bash && source '$WS/install/setup.bash' && exec /usr/bin/python3 '$TOOLS_DIR/bridge/widowx_joint_bridge.py' --socket '$SOCKET' --passive='$ROBOT_PASSIVE' --data-units='$DATA_UNITS' --gripper-mode='$GRIPPER_MODE' --gripper-control='$GRIPPER_CONTROL' --gripper-target-max-speed='$GRIPPER_TARGET_MAX_SPEED' --gripper-hysteresis='$GRIPPER_HYSTERESIS' --gripper-hysteresis-open-m='$GRIPPER_HYSTERESIS_OPEN_M' --gripper-hysteresis-close-m='$GRIPPER_HYSTERESIS_CLOSE_M' --gripper-open-threshold='$GRIPPER_OPEN_THRESHOLD' --gripper-close-threshold='$GRIPPER_CLOSE_THRESHOLD' --gripper-hold-ms='$GRIPPER_HOLD_MS' --gripper-open-confirm-ms='$GRIPPER_OPEN_CONFIRM_MS' --gripper-action-window-ms='$GRIPPER_ACTION_WINDOW_MS' --gripper-open-pos='$GRIPPER_OPEN_POS' --gripper-close-pos='$GRIPPER_CLOSE_POS' --smooth-alpha='$SMOOTH_ALPHA'" >"$LOG_BRIDGE" 2>&1 &
BRIDGE_PID=$!

BRIDGE_READY=0
for _ in $(seq 1 40); do
  sleep 0.25
  if [ -S "$SOCKET" ] && kill -0 "$BRIDGE_PID" 2>/dev/null; then
    BRIDGE_READY=1
    break
  fi
done
if [ "$BRIDGE_READY" != "1" ]; then
  echo "错误：关节桥未启动。日志：" >&2
  tail -30 "$LOG_BRIDGE" >&2 || true
  exit 1
fi

# --------------------------------------------------------------- 推理
DISPLAY_ARG="--display_data=false"
[ "$DISPLAY_DATA" = "1" ] && DISPLAY_ARG="--display_data=true"

# 如果使用本地 VLM，禁止 LeRobot 去 Hub 下载
if [ -n "$VLM_ARG" ]; then
  export HF_HUB_OFFLINE=1
fi

# Export the resolved run parameters so the robot/video plugin can write them
# into the per-run metadata JSON next to the MP4 files.
export TASK POLICY_PATH DURATION ROBOT_PASSIVE POLICY_DEVICE POLICY_DTYPE \
  N_ACTION_STEPS SMOLVLA_NUM_STEPS NUM_INFERENCE_TIMESTEPS RTC_EXECUTION_HORIZON \
  RTC_QUEUE_THRESHOLD RTC_MAX_GUIDANCE_WEIGHT SMOOTH_ALPHA \
  DATA_UNITS GRIPPER_MODE GRIPPER_CONTROL GRIPPER_TARGET_MAX_SPEED \
  GRIPPER_HYSTERESIS GRIPPER_HYSTERESIS_OPEN_M GRIPPER_HYSTERESIS_CLOSE_M \
  GRIPPER_OPEN_THRESHOLD GRIPPER_CLOSE_THRESHOLD \
  GRIPPER_HOLD_MS GRIPPER_OPEN_CONFIRM_MS GRIPPER_ACTION_WINDOW_MS \
  GRIPPER_OPEN_POS GRIPPER_CLOSE_POS

cd "$LE"
unset PYTHONPATH

echo
echo "============================================================"
echo " 策略      : $POLICY_PATH"
echo " 类型      : ${MODEL_TYPE:-unknown}"
echo " VLM       : ${VLM_PATH:-（使用 checkpoint 配置）}"
echo " 任务      : $TASK"
echo " 时长      : ${DURATION}s"
if [ "$GRIPPER_CONTROL" = "target" ]; then
  echo " 夹爪      : target，action[6] 直接作为 left_finger 目标（限幅 ${GRIPPER_CLOSE_POS}–${GRIPPER_OPEN_POS} m，限速 ${GRIPPER_TARGET_MAX_SPEED} m/s）"
  if [ "$GRIPPER_HYSTERESIS" = "1" ]; then
    echo " 夹爪滞回  : 开 >= ${GRIPPER_HYSTERESIS_OPEN_M} m，关 <= ${GRIPPER_HYSTERESIS_CLOSE_M} m，中间保持"
  fi
else
  echo " 夹爪      : $GRIPPER_MODE，0/1 阈值：action <= ${GRIPPER_OPEN_THRESHOLD} -> ${GRIPPER_OPEN_POS}m；action >= ${GRIPPER_CLOSE_THRESHOLD} -> ${GRIPPER_CLOSE_POS}m；中间保持"
  echo " 夹爪延时  : 保持 ${GRIPPER_HOLD_MS} ms，闭合锁 ${GRIPPER_OPEN_CONFIRM_MS} ms（0 = 关闭）"
fi
echo " 臂关节平滑: SMOOTH_ALPHA=$SMOOTH_ALPHA（1.0=关闭）"
echo " 相机      : $GLOBAL_CAM"
echo "             $GRIPPER_CAM"
if [ "$NEEDS_SIDE" = "1" ]; then
  echo "             $SIDE_CAM  (side, ${SIDE_WIDTH}x${SIDE_HEIGHT})"
fi
echo " 日志      : $LOG_DRIVER"
echo "             $LOG_BRIDGE"
echo " 停止      : Ctrl+C（会清理驱动和关节桥）"
echo "============================================================"
echo

# Build the camera dict in the same order as the dataset features.
CAMERAS_ARG="{ image: {type: opencv, index_or_path: $GLOBAL_CAM, width: 640, height: 480, fps: 30, fourcc: YUYV}, wrist_image: {type: opencv, index_or_path: $GRIPPER_CAM, width: 640, height: 480, fps: 30, fourcc: YUYV}"
if [ "$NEEDS_SIDE" = "1" ]; then
  CAMERAS_ARG+=", side_image: {type: opencv, index_or_path: $SIDE_CAM, width: $SIDE_WIDTH, height: $SIDE_HEIGHT, fps: $SIDE_FPS, fourcc: $SIDE_FOURCC}"
fi
CAMERAS_ARG+=" }"

# 控制/观测节拍必须和采集数据集一致：30 Hz（不要改成 50）。
INFERENCE_ARGS=(--inference.type="$INFERENCE_TYPE")
if [ "$INFERENCE_TYPE" = "rtc" ]; then
  INFERENCE_ARGS+=(
    --inference.queue_threshold="$RTC_QUEUE_THRESHOLD"
    --inference.rtc.execution_horizon="$RTC_EXECUTION_HORIZON"
    --inference.rtc.max_guidance_weight="$RTC_MAX_GUIDANCE_WEIGHT"
  )
elif [ "$INFERENCE_TYPE" != "sync" ]; then
  echo "错误：INFERENCE_TYPE 必须是 rtc 或 sync，当前：$INFERENCE_TYPE" >&2
  exit 1
fi

POLICY_ARGS=(
  --policy.path="$POLICY_PATH"
  --policy.device="$POLICY_DEVICE"
  --policy.dtype="$POLICY_DTYPE"
  --policy.n_action_steps="$N_ACTION_STEPS"
)
# Evo-1-specific fields do not exist on SmolVLAConfig; passing them makes
# draccus reject the whole --policy override set.
if [ "$MODEL_TYPE" = "evo1" ]; then
  POLICY_ARGS+=(
    --policy.use_flash_attn=false
    --policy.num_inference_timesteps="$NUM_INFERENCE_TIMESTEPS"
    --policy.postprocess_action_dim=7
  )
elif [ "$MODEL_TYPE" = "smolvla" ] && [ -n "$SMOLVLA_NUM_STEPS" ]; then
  POLICY_ARGS+=(--policy.num_steps="$SMOLVLA_NUM_STEPS")
fi

# shellcheck disable=SC2086
uv run --no-sync lerobot-rollout \
  --strategy.type=base \
  "${POLICY_ARGS[@]}" \
  $VLM_ARG \
  "${INFERENCE_ARGS[@]}" \
  --rename_map="$RENAME_MAP" \
  --robot.type=widowx250s \
  --robot.id=wx250s \
  --robot.passive="$ROBOT_PASSIVE" \
  --robot.data_units="$DATA_UNITS" \
  --robot.socket_path="$SOCKET" \
  --robot.gripper_open_threshold="$GRIPPER_OPEN_THRESHOLD" \
  --robot.gripper_close_threshold="$GRIPPER_CLOSE_THRESHOLD" \
  --robot.cameras="$CAMERAS_ARG" \
  --task="$TASK" \
  --duration="$DURATION" \
  --fps=30 \
  "$DISPLAY_ARG"

# Give the driver a moment to settle at the returned pose before cleanup
# kills it and disables torque.
sleep 1
