#!/usr/bin/env bash
# WidowX 250s + EO-1（3.8B, Qwen2.5-VL）葡萄模型真机推理
#
# 用法：
#   DURATION=10 bash run_inference_eo1.sh
#
# 默认模型：
#   $HOME/Wn250s-EVO1/eo1_grapes_v2_deploy_20261026/model
#
# 与 run_inference_grapes.sh（Evo-1）的区别：
#   * 模型 3.8B，bf16 权重约 7.1 GiB，显存几乎占满 8 GB；
#   * 不支持 RTC，只能用 sync 推理（chunk=16，每块约 0.3 s）；
#   * 夹爪阈值按 EO-1 输出标定：<=0.2 张开，>=0.6 夹紧；
#   * 启动前检查内存/显存，并用 cgroup 限制内存，避免拖垮系统；
#   * 不传 vlm_model_name：合并权重自带 Qwen，vlm_base 在 config.json 里。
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

POLICY_PATH="${POLICY_PATH:-$TOOLS_DIR/models/eo1_grapes_v2_deploy_20261026/model}"
TASK="${TASK:-Pick up the grapes and place them on the cutting board.}"
DURATION="${DURATION:-30}"
POLICY_DEVICE="${POLICY_DEVICE:-cuda}"
POLICY_DTYPE="${POLICY_DTYPE:-bfloat16}"
DISPLAY_DATA="${DISPLAY_DATA:-0}"
ROBOT_PASSIVE="${ROBOT_PASSIVE:-false}"

# EO-1 训练配置：chunk_size=16，n_action_steps=16，num_denoise_steps=10
N_ACTION_STEPS="${N_ACTION_STEPS:-16}"
NUM_DENOISE_STEPS="${NUM_DENOISE_STEPS:-10}"

# 夹爪：EO-1 的 action[6] 在真实帧上呈 0 附近（张开）/ 0.96~0.99（夹紧）
GRIPPER_MODE="${GRIPPER_MODE:-linear_position}"
GRIPPER_OPEN_THRESHOLD="${GRIPPER_OPEN_THRESHOLD:-0.2}"
GRIPPER_CLOSE_THRESHOLD="${GRIPPER_CLOSE_THRESHOLD:-0.6}"
GRIPPER_HOLD_MS="${GRIPPER_HOLD_MS:-400}"
GRIPPER_OPEN_CONFIRM_MS="${GRIPPER_OPEN_CONFIRM_MS:-800}"
GRIPPER_ACTION_WINDOW_MS="${GRIPPER_ACTION_WINDOW_MS:-300}"
GRIPPER_OPEN_POS="${GRIPPER_OPEN_POS:-0.037}"
GRIPPER_CLOSE_POS="${GRIPPER_CLOSE_POS:-0.0160}"
GRIPPER_CONTROL="${GRIPPER_CONTROL:-auto}"
GRIPPER_TARGET_MAX_SPEED="${GRIPPER_TARGET_MAX_SPEED:-0.05}"
MODES_CONFIG="${MODES_CONFIG:-$BUNDLE_DIR/config/modes_inference_linear_gripper.yaml}"
SMOOTH_ALPHA="${SMOOTH_ALPHA:-0.3}"

# 资源闸门（EO-1 加载峰值约 15.6 GiB 内存；稳态显存 7.1 GiB）
MEM_GIB="${MEM_GIB:-18}"
GPU_MIN_MIB="${GPU_MIN_MIB:-7000}"
USE_GUARD="${USE_GUARD:-1}"

# 当前 EO-1 推理同样是 0/1 阈值夹爪控制；目标开度模型必须显式拒绝，
# 否则 0.02 m 会低于 open 阈值，被误判成“一直张开”。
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
    lo = float(sf.get_tensor("action.min").reshape(-1)[6])
    hi = float(sf.get_tensor("action.max").reshape(-1)[6])
print(f"{lo:.6f} {hi:.6f}")
PYEOF
); then
  echo "错误：无法读取 $POLICY_PATH 的 unnormalizer（夹爪动作范围）。" >&2
  exit 1
fi
read -r AUTO_MIN AUTO_MAX <<< "$MODEL_GRIPPER"
if [ "$GRIPPER_CONTROL" = "auto" ]; then
  if awk -v lo="$AUTO_MIN" -v hi="$AUTO_MAX" \
    'BEGIN { exit !(lo >= 0.005 && hi <= 0.050) }'; then
    GRIPPER_CONTROL=target
  else
    GRIPPER_CONTROL=threshold
  fi
fi
if [ "$GRIPPER_CONTROL" = "target" ]; then
  if [ "$GRIPPER_MODE" != "linear_position" ]; then
    echo "错误：目标位置夹爪需要 GRIPPER_MODE=linear_position。" >&2
    exit 1
  fi
  echo "夹爪控制方式：target（action[6] ∈ [${AUTO_MIN}, ${AUTO_MAX}] m）"
else
  echo "夹爪控制方式：threshold"
fi

if [ "$N_ACTION_STEPS" -gt 16 ]; then
  N_ACTION_STEPS=16
fi

awk -v alpha="$SMOOTH_ALPHA" 'BEGIN { exit !(alpha > 0 && alpha <= 1) }' || {
  echo "错误：SMOOTH_ALPHA 必须满足 0 < alpha <= 1。" >&2; exit 1; }
awk -v o="$GRIPPER_OPEN_THRESHOLD" -v c="$GRIPPER_CLOSE_THRESHOLD" \
  'BEGIN { exit !(o < c) }' || {
  echo "错误：必须满足 GRIPPER_OPEN_THRESHOLD < GRIPPER_CLOSE_THRESHOLD。" >&2; exit 1; }

SOCKET="${WX250S_SOCKET:-/tmp/wx250s.sock}"
LOG_DRIVER=/tmp/wx250s_inference_driver.log
LOG_BRIDGE=/tmp/wx250s_inference_bridge.log

GLOBAL_ALIAS=/dev/wx250s_cam_global
GRIPPER_ALIAS=/dev/wx250s_cam_gripper
GRIPPER_BYID="/dev/v4l/by-id/usb-WCM_USB_WEB_CAM-video-index0"
GLOBAL_CAM="${CAM_GLOBAL:-$GLOBAL_ALIAS}"
GRIPPER_CAM="${CAM_GRIPPER:-$GRIPPER_ALIAS}"
# RealSense RGB is USB interface 1.3; discover it by by-path suffix so a USB
# port change (video4 -> video6) does not break inference.
if [ ! -e "$GLOBAL_CAM" ]; then
  for p in /dev/v4l/by-path/*:1.3-video-index0; do
    [ -e "$p" ] && GLOBAL_CAM="$p" && break
  done
fi
[ -e "$GRIPPER_CAM" ] || GRIPPER_CAM="$GRIPPER_BYID"

DRIVER_PID=""
BRIDGE_PID=""
STARTED_DRIVER=0

log() { echo; echo "==> $*"; }

cleanup() {
  echo
  log "清理：停止关节桥和驱动"
  if [ -n "$BRIDGE_PID" ]; then kill -INT "$BRIDGE_PID" 2>/dev/null || true; fi
  if [ "$STARTED_DRIVER" = "1" ] && [ -n "$DRIVER_PID" ]; then
    kill -INT -"$DRIVER_PID" 2>/dev/null || true
  fi
  sleep 1
  if [ -n "$BRIDGE_PID" ]; then kill -9 "$BRIDGE_PID" 2>/dev/null || true; fi
  if [ "$STARTED_DRIVER" = "1" ] && [ -n "$DRIVER_PID" ]; then
    kill -9 -"$DRIVER_PID" 2>/dev/null || true
  fi
  rm -f "$SOCKET"
}
trap cleanup EXIT

# ------------------------------------------------------------- 前置检查
if [ ! -f /opt/ros/humble/setup.bash ]; then
  echo "错误：未找到 ROS 2 Humble。" >&2; exit 1
fi
if [ ! -f "$POLICY_PATH/config.json" ]; then
  echo "错误：POLICY_PATH 不是有效的 EO-1 checkpoint：" >&2
  echo "  $POLICY_PATH/config.json 不存在" >&2; exit 1
fi

# Fail before touching the driver if LEROBOT_DIR points at an old plugin that
# does not accept --robot.gripper_open_threshold/--robot.gripper_close_threshold.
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
for f in model.safetensors policy_preprocessor.json policy_postprocessor.json; do
  [ -f "$POLICY_PATH/$f" ] || { echo "错误：缺少 $POLICY_PATH/$f" >&2; exit 1; }
done
python3 - "$POLICY_PATH" <<'PY' || exit 1
import json, sys
cfg = json.load(open(f"{sys.argv[1]}/config.json"))
base = cfg.get("vlm_base", "")
if not base.startswith("/") or not base.endswith("model"):
    print(f"错误：config.json 的 vlm_base={base!r} 未指向本地 model 目录。", file=sys.stderr)
    print("请先运行 deploy/install_paths.sh。", file=sys.stderr)
    sys.exit(1)
PY
if [ ! -e "$GLOBAL_CAM" ] || [ ! -e "$GRIPPER_CAM" ]; then
  echo "错误：相机不存在：" >&2
  echo "  image:       $GLOBAL_CAM" >&2
  echo "  wrist_image: $GRIPPER_CAM" >&2; exit 1
fi
if pgrep -f '[x]sarm_robot.py' >/dev/null || pgrep -f '[x]sarm_joy' >/dev/null; then
  echo "错误：手柄遥操作栈正在运行；请先停掉 start_arm_joy.sh。" >&2; exit 1
fi
command -v uv >/dev/null 2>&1 || export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || { echo "错误：找不到 uv。" >&2; exit 1; }

# EO-1 加载峰值 ~15.6 GiB 内存，先确认系统有余量
AVAIL_GIB=$(awk '/MemAvailable/{printf "%d", $2/1024/1024}' /proc/meminfo)
if [ "$AVAIL_GIB" -lt "$MEM_GIB" ]; then
  echo "错误：可用内存 ${AVAIL_GIB} GiB < 要求 ${MEM_GIB} GiB。" >&2
  echo "EO-1 加载需要较大内存，请先关闭浏览器/IDE 再试。" >&2; exit 1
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
    echo "错误：检测到已有 xs_sdk 正在运行；linear_position 夹爪需要本脚本重启驱动。" >&2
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
    if timeout 2 ros2 service list 2>/dev/null | grep -q '/wx250s/get_motor_registers'; then READY=1; break; fi
    if ! kill -0 "$DRIVER_PID" 2>/dev/null; then
      echo "错误：驱动进程退出。日志：" >&2; tail -30 "$LOG_DRIVER" >&2 || true; exit 1
    fi
  done
  if [ "$READY" != "1" ]; then
    echo "错误：30 秒内未检测到驱动服务。日志：" >&2; tail -30 "$LOG_DRIVER" >&2 || true; exit 1
  fi
  log "驱动已就绪"
fi

# --------------------------------------------------------------- 关节桥
log "启动主动关节桥（--passive=false）"
pkill -f '[w]idowx_joint_bridge.py' 2>/dev/null || true
sleep 0.5
rm -f "$SOCKET"
setsid bash -lc "source /opt/ros/humble/setup.bash && source '$WS/install/setup.bash' && exec /usr/bin/python3 '$TOOLS_DIR/bridge/widowx_joint_bridge.py' --socket '$SOCKET' --passive=false --gripper-mode='$GRIPPER_MODE' --gripper-control='$GRIPPER_CONTROL' --gripper-target-max-speed='$GRIPPER_TARGET_MAX_SPEED' --gripper-open-threshold='$GRIPPER_OPEN_THRESHOLD' --gripper-close-threshold='$GRIPPER_CLOSE_THRESHOLD' --gripper-hold-ms='$GRIPPER_HOLD_MS' --gripper-open-confirm-ms='$GRIPPER_OPEN_CONFIRM_MS' --gripper-action-window-ms='$GRIPPER_ACTION_WINDOW_MS' --gripper-open-pos='$GRIPPER_OPEN_POS' --gripper-close-pos='$GRIPPER_CLOSE_POS' --smooth-alpha='$SMOOTH_ALPHA'" >"$LOG_BRIDGE" 2>&1 &
BRIDGE_PID=$!
BRIDGE_READY=0
for _ in $(seq 1 40); do
  sleep 0.25
  if [ -S "$SOCKET" ] && kill -0 "$BRIDGE_PID" 2>/dev/null; then BRIDGE_READY=1; break; fi
done
if [ "$BRIDGE_READY" != "1" ]; then
  echo "错误：关节桥未启动。日志：" >&2; tail -30 "$LOG_BRIDGE" >&2 || true; exit 1
fi

# --------------------------------------------------------------- 推理
DISPLAY_ARG="--display_data=false"
[ "$DISPLAY_DATA" = "1" ] && DISPLAY_ARG="--display_data=true"

export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export TASK POLICY_PATH DURATION ROBOT_PASSIVE POLICY_DEVICE POLICY_DTYPE \
  N_ACTION_STEPS NUM_DENOISE_STEPS SMOOTH_ALPHA \
  GRIPPER_MODE GRIPPER_OPEN_THRESHOLD GRIPPER_CLOSE_THRESHOLD \
  GRIPPER_HOLD_MS GRIPPER_OPEN_CONFIRM_MS GRIPPER_ACTION_WINDOW_MS \
  GRIPPER_OPEN_POS GRIPPER_CLOSE_POS

cd "$LE"
unset PYTHONPATH

echo
echo "============================================================"
echo " 模型      : EO-1 (3.8B, Qwen2.5-VL) 合并权重"
echo " 策略      : $POLICY_PATH"
echo " 任务      : $TASK"
echo " 时长      : ${DURATION}s"
echo " 推理      : sync（EO-1 不支持 RTC），chunk=${N_ACTION_STEPS}, denoise=${NUM_DENOISE_STEPS}"
echo " 夹爪      : action <= ${GRIPPER_OPEN_THRESHOLD} -> ${GRIPPER_OPEN_POS}m；action >= ${GRIPPER_CLOSE_THRESHOLD} -> ${GRIPPER_CLOSE_POS}m"
echo " 臂关节平滑: SMOOTH_ALPHA=$SMOOTH_ALPHA"
echo " 内存闸门  : ${MEM_GIB} GiB（cgroup 限制，超限只杀本进程）"
echo " 相机      : $GLOBAL_CAM"
echo "             $GRIPPER_CAM"
echo " 日志      : $LOG_DRIVER"
echo "             $LOG_BRIDGE"
echo " 停止      : Ctrl+C（会清理驱动和关节桥）"
echo "============================================================"
echo

# Export the resolved gripper/run parameters so the video plugin can write
# them into meta.json (same contract as run_inference_grapes.sh).
export TASK POLICY_PATH DURATION ROBOT_PASSIVE POLICY_DEVICE POLICY_DTYPE \
  N_ACTION_STEPS NUM_DENOISE_STEPS SMOOTH_ALPHA \
  GRIPPER_MODE GRIPPER_OPEN_THRESHOLD GRIPPER_CLOSE_THRESHOLD \
  GRIPPER_HOLD_MS GRIPPER_OPEN_CONFIRM_MS GRIPPER_ACTION_WINDOW_MS GRIPPER_OPEN_POS GRIPPER_CLOSE_POS

ROLLOUT=(uv run --no-sync lerobot-rollout
  --strategy.type=base
  --policy.path="$POLICY_PATH"
  --policy.device="$POLICY_DEVICE"
  --policy.dtype="$POLICY_DTYPE"
  --policy.attn_implementation=sdpa
  --policy.n_action_steps="$N_ACTION_STEPS"
  --policy.num_denoise_steps="$NUM_DENOISE_STEPS"
  --inference.type=sync
  --robot.type=widowx250s
  --robot.id=wx250s
  --robot.passive="$ROBOT_PASSIVE"
  --robot.socket_path="$SOCKET"
  --robot.gripper_open_threshold="$GRIPPER_OPEN_THRESHOLD"
  --robot.gripper_close_threshold="$GRIPPER_CLOSE_THRESHOLD"
  --robot.cameras="{ image: {type: opencv, index_or_path: $GLOBAL_CAM, width: 640, height: 480, fps: 30, fourcc: YUYV}, wrist_image: {type: opencv, index_or_path: $GRIPPER_CAM, width: 640, height: 480, fps: 30, fourcc: YUYV} }"
  --task="$TASK"
  --duration="$DURATION"
  --fps=30
  "$DISPLAY_ARG")

if [ "$USE_GUARD" = "1" ] && [ -x "$TOOLS_DIR/inference/eo1_guard.sh" ]; then
  bash "$TOOLS_DIR/inference/eo1_guard.sh" --mem-gib "$MEM_GIB" --gpu-mib "$GPU_MIN_MIB" -- "${ROLLOUT[@]}"
else
  "${ROLLOUT[@]}"
fi

sleep 1