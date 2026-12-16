#!/usr/bin/env bash
# WidowX 250s 数据采集（命令行）
#
# 前置：另一个终端先运行手柄遥操作栈
#   bash ~/widowx_tools/collection/start_arm_joy.sh
#
# 用法：
#   bash ~/widowx_tools/collection/record_wx250s.sh
#
# 默认新契约：关节 degrees，夹爪完整行程归一化 [0,1]。
#
# 常用覆盖：
#   REPO_ID=Gaojianjun123/evo1_wx250s_chili_bowl_mm_v1 \
#   DATASET_ROOT=$HOME/datasets/evo1_wx250s_chili_bowl_mm_v1 \
#   TASK="Pick up the chili pepper and place it in the iron bowl." \
#   EPISODES=30 EPISODE_TIME=25 RESET_TIME=8 \
#   bash ~/widowx_tools/collection/record_wx250s.sh
#
# 续录（同一个数据集，新增 10 集）：
#   EPISODES=10 RESUME=true bash ~/widowx_tools/collection/record_wx250s.sh
set -eo pipefail

TOOLS_DIR="${TOOLS_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
WORKSPACE_ROOT="$(cd -- "$TOOLS_DIR/.." && pwd)"
WS="${INTERBOTIX_WS:-$HOME/interbotix_ws}"
if [ -d "$WORKSPACE_ROOT/lerobot" ]; then
  LE="${LEROBOT_DIR:-$WORKSPACE_ROOT/lerobot}"
else
  LE="${LEROBOT_DIR:-$HOME/lerobot}"
fi
SOCKET="${WX250S_SOCKET:-/tmp/wx250s.sock}"
LOG_BRIDGE=/tmp/wx250s_record_bridge.log

# 新采集默认写入 target-position 数据集；不要复用旧的
# evo1_wx250s_banana_v1（其 action[6] 是连续速度，混在一起会破坏训练语义）。
REPO_ID="${REPO_ID:-local/evo1_wx250s_chili_bowl_mm_v1}"
DATASET_ROOT="${DATASET_ROOT:-$HOME/datasets/evo1_wx250s_chili_bowl_mm_v1}"
TASK="${TASK:-Pick up the chili pepper and place it in the iron bowl.}"
EPISODES="${EPISODES:-30}"
EPISODE_TIME="${EPISODE_TIME:-25}"
RESET_TIME="${RESET_TIME:-8}"
FPS="${FPS:-30}"
RESUME="${RESUME:-false}"
DISPLAY_DATA="${DISPLAY_DATA:-false}"
PLAY_SOUNDS="${PLAY_SOUNDS:-false}"

GLOBAL_CAM="${CAM_GLOBAL:-/dev/wx250s_cam_global}"
# RealSense RGB is USB interface 1.3; the video number / PCI path changes when
# the camera is moved to another USB port, so discover it by by-path suffix.
if [ ! -e "$GLOBAL_CAM" ]; then
  for p in /dev/v4l/by-path/*:1.3-video-index0; do
    [ -e "$p" ] && GLOBAL_CAM="$p" && break
  done
fi
GRIPPER_BYID="/dev/v4l/by-id/usb-WCM_USB_WEB_CAM-video-index0"
GRIPPER_CAM="${CAM_GRIPPER:-/dev/wx250s_cam_gripper}"
[ -e "$GRIPPER_CAM" ] || GRIPPER_CAM="$GRIPPER_BYID"

# Side RGB camera: Syntek 174f:179a, interface 1.0.  The same device also
# exposes an IR/depth node on interface 1.2, so match the vendor explicitly
# when falling back to by-path.
SIDE_CAM="${CAM_SIDE:-/dev/wx250s_cam_side}"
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
# The Syntek side camera only offers 340x340 in YUYV, but 640x480 / 720p /
# 1080p in MJPG.  Use MJPG so the side view matches the other cameras at
# 640x480; LeRobot decodes frames to RGB either way.
SIDE_WIDTH="${SIDE_WIDTH:-640}"
SIDE_HEIGHT="${SIDE_HEIGHT:-480}"
SIDE_FPS="${SIDE_FPS:-30}"
SIDE_FOURCC="${SIDE_FOURCC:-MJPG}"

log() { echo; echo "==> $*"; }

# ---------------------------------------------------------------- 前置检查
if ! command -v uv >/dev/null 2>&1; then
  export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "错误：找不到 uv。请先安装 uv（见推理部署文档 5.2）。" >&2
  exit 1
fi

if ! pgrep -f '[x]sarm_joy' >/dev/null; then
  echo "错误：没有检测到 xsarm_joy（手柄遥操作栈）。" >&2
  echo "请先在另一个终端运行：" >&2
  echo "  bash $TOOLS_DIR/collection/start_arm_joy.sh" >&2
  exit 1
fi

[ -e "$GLOBAL_CAM" ] || { echo "错误：找不到全局相机 $GLOBAL_CAM" >&2; exit 1; }
[ -e "$GRIPPER_CAM" ] || { echo "错误：找不到夹爪相机 $GRIPPER_CAM" >&2; exit 1; }
[ -e "$SIDE_CAM" ] || { echo "错误：找不到侧视相机 $SIDE_CAM" >&2; exit 1; }

# 续录/覆盖已有数据集时，确认它的 action[6] 也是 left_finger 目标（米）。
# 不要和 0/1、速度或 degrees/[0,1] 数据集混在一起。
if [ -f "$DATASET_ROOT/meta/stats.json" ]; then
  if ! env -u PYTHONPATH /usr/bin/python3 - "$DATASET_ROOT/meta/stats.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
lo = float(s["action"]["min"][6])
hi = float(s["action"]["max"][6])
print(f"已有数据集 action[6] 范围: [{lo:.2f}, {hi:.2f}] mm", file=sys.stderr)
sys.exit(0 if (10.0 <= lo and hi <= 50.0) else 1)
PY
  then
    if [ "${ALLOW_ACTION_MISMATCH:-false}" != "true" ]; then
      echo "错误：$DATASET_ROOT 不是毫米夹爪数据集（action[6] 应为 10–50 mm）。" >&2
      echo "请换一个新的 DATASET_ROOT/REPO_ID，或显式设置 ALLOW_ACTION_MISMATCH=true 继续。" >&2
      exit 1
    fi
  fi
fi

# ---------------------------------------------------------------- 关节桥
BRIDGE_PID=""
STARTED_BRIDGE=0
cleanup() {
  if [ "$STARTED_BRIDGE" = "1" ] && [ -n "$BRIDGE_PID" ]; then
    echo
    log "停止关节桥"
    kill -INT "$BRIDGE_PID" 2>/dev/null || true
    sleep 0.5
    kill -9 "$BRIDGE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if pgrep -f '[w]idowx_joint_bridge.py' >/dev/null; then
  if pgrep -af '[w]idowx_joint_bridge.py' | grep -q -- '--passive=false'; then
    echo "错误：当前关节桥是主动模式（--passive=false），录制需要被动模式。" >&2
    echo "请先停止它，或重新运行本脚本让它启动被动桥。" >&2
    exit 1
  fi
  # Reusing a bridge with a different socket or gripper source silently
  # corrupts the dataset (connection failure or the wrong action[6] semantics
  # instead of the target opening recorded by this workflow).
  BRIDGE_CMDLINE=$(pgrep -af '[w]idowx_joint_bridge.py' || true)
  if printf '%s\n' "$BRIDGE_CMDLINE" | grep -q -- '--socket'; then
    if ! printf '%s\n' "$BRIDGE_CMDLINE" | grep -q -- "--socket[ =]$SOCKET"; then
      echo "错误：已运行的被动桥使用了不同的 socket：" >&2
      printf '%s\n' "$BRIDGE_CMDLINE" >&2
      echo "本脚本需要：$SOCKET。请先停止旧桥再重试。" >&2
      exit 1
    fi
  elif [ "$SOCKET" != "/tmp/wx250s.sock" ]; then
    echo "错误：已运行的被动桥使用默认 socket，但本脚本要求：$SOCKET" >&2
    exit 1
  fi
  if ! printf '%s\n' "$BRIDGE_CMDLINE" | grep -q -- '--gripper-action-source[ =]target'; then
    echo "错误：已运行的被动桥不是 --gripper-action-source target。" >&2
    echo "复用它会把 action[6] 记成错误语义。请先停止旧桥再重试。" >&2
    exit 1
  fi
  if ! printf '%s\n' "$BRIDGE_CMDLINE" | grep -q -- '--data-units[ =]radians_millimeters'; then
    echo "错误：已运行的被动桥不是 --data-units radians_millimeters。" >&2
    echo "本数据集使用 radians + left_finger 毫米。请先停止旧桥再重试。" >&2
    exit 1
  fi
    log "检测到被动关节桥已在运行，复用"
  printf '%s\n' "$BRIDGE_CMDLINE"
else
  log "启动被动关节桥（--passive）"
  # shellcheck disable=SC1090
  source /opt/ros/humble/setup.bash
  # shellcheck disable=SC1091
  source "$WS/install/setup.bash"
  setsid /usr/bin/python3 "$TOOLS_DIR/bridge/widowx_joint_bridge.py" \
    --socket "$SOCKET" --passive --gripper-action-source target --data-units radians_millimeters >"$LOG_BRIDGE" 2>&1 &
  BRIDGE_PID=$!
  STARTED_BRIDGE=1

  for _ in $(seq 1 40); do
    sleep 0.25
    [ -S "$SOCKET" ] && break
  done
  if [ ! -S "$SOCKET" ]; then
    echo "错误：关节桥没有启动，日志：" >&2
    tail -30 "$LOG_BRIDGE" >&2 || true
    exit 1
  fi
fi

# ---------------------------------------------------------------- 录制
cd "$LE"
export HF_HUB_OFFLINE=1
unset PYTHONPATH

log "开始录制"
echo "  repo:       $REPO_ID"
echo "  root:       $DATASET_ROOT"
echo "  task:       $TASK"
echo "  episodes:   $EPISODES（每集 ${EPISODE_TIME}s，复位 ${RESET_TIME}s）"
echo "  resume:     $RESUME"
echo "  cameras:    $GLOBAL_CAM"
echo "              $GRIPPER_CAM"
echo "              $SIDE_CAM  (side, ${SIDE_WIDTH}x${SIDE_HEIGHT})"
echo "  停止方式：按 q，或等当前集结束；不要直接 Ctrl+C（可能破坏保存）"

uv run --no-sync lerobot-record \
  --robot.type=widowx250s \
  --robot.id=wx250s \
  --robot.passive=true \
  --robot.data_units=radians_millimeters \
  --robot.socket_path="$SOCKET" \
  --robot.cameras="{ image: {type: opencv, index_or_path: $GLOBAL_CAM, width: 640, height: 480, fps: 30, fourcc: YUYV}, wrist_image: {type: opencv, index_or_path: $GRIPPER_CAM, width: 640, height: 480, fps: 30, fourcc: YUYV}, side_image: {type: opencv, index_or_path: $SIDE_CAM, width: $SIDE_WIDTH, height: $SIDE_HEIGHT, fps: $SIDE_FPS, fourcc: $SIDE_FOURCC} }" \
  --teleop.type=widowx250s_joy \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --dataset.single_task="$TASK" \
  --dataset.num_episodes="$EPISODES" \
  --dataset.episode_time_s="$EPISODE_TIME" \
  --dataset.reset_time_s="$RESET_TIME" \
  --dataset.fps="$FPS" \
  --dataset.video=true \
  --dataset.rgb_encoder.vcodec=h264 \
  --dataset.rgb_encoder.pix_fmt=yuv420p \
  --dataset.rgb_encoder.crf=30 \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --dataset.push_to_hub=false \
  --dataset.no_stamp=true \
  --resume="$RESUME" \
  --display_data="$DISPLAY_DATA" \
  --play_sounds="$PLAY_SOUNDS"
