#!/usr/bin/env bash
# 一键启动数据采集栈：
#   1) Interbotix 驱动 + 手柄遥操作（start_arm_joy.sh）
#   2) 被动关节桥（供采集面板读取状态/动作）
#
# 用法：
#   bash ~/widowx_tools/collection/start_collect_stack.sh
#
# 停止：在本终端按 Ctrl+C，会同时停掉关节桥、手柄栈和驱动。
# 关闭终端也会触发清理。
set -eo pipefail

TOOLS_DIR="${TOOLS_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
WS="${INTERBOTIX_WS:-$HOME/interbotix_ws}"
SOCKET="${WX250S_SOCKET:-/tmp/wx250s.sock}"
BRIDGE_LOG=/tmp/wx250s_collect_bridge.log
JOY_LOG=/tmp/wx250s_collect_joy.log
JOY_SCRIPT="$TOOLS_DIR/collection/start_arm_joy.sh"

JOY_PID=""
BRIDGE_PID=""

log() { echo; echo "==> $*"; }
die() { echo; echo "错误：$*" >&2; exit 1; }

cleanup() {
  trap - EXIT INT TERM HUP
  echo
  log "正在停止采集栈"
  if [ -n "$BRIDGE_PID" ]; then
    kill -INT "$BRIDGE_PID" 2>/dev/null || true
    sleep 0.5
    kill -9 "$BRIDGE_PID" 2>/dev/null || true
  fi
  if [ -n "$JOY_PID" ]; then
    kill -INT "$JOY_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$JOY_PID" 2>/dev/null || break
      sleep 0.25
    done
    kill -TERM "$JOY_PID" 2>/dev/null || true
    sleep 0.5
    kill -9 "$JOY_PID" 2>/dev/null || true
  fi
  # ros2 launch 的子进程不一定随父进程退出，兜底清理。
  for pat in \
    "interbotix_xsarm_joy/lib/interbotix_xsarm_joy/xsarm_robot.py" \
    "interbotix_xsarm_joy/lib/interbotix_xsarm_joy/xsarm_joy" \
    "joy/joy_node" \
    "interbotix_xs_sdk/lib/interbotix_xs_sdk/xs_sdk" \
    "robot_state_publisher/robot_state_publisher" \
    "ros2 launch interbotix_xsarm_joy"; do
    pkill -TERM -f "$pat" 2>/dev/null || true
  done
  sleep 0.5
  for pat in \
    "interbotix_xsarm_joy/lib/interbotix_xsarm_joy/xsarm_robot.py" \
    "interbotix_xsarm_joy/lib/interbotix_xsarm_joy/xsarm_joy" \
    "joy/joy_node" \
    "interbotix_xs_sdk/lib/interbotix_xs_sdk/xs_sdk" \
    "robot_state_publisher/robot_state_publisher" \
    "ros2 launch interbotix_xsarm_joy"; do
    pkill -KILL -f "$pat" 2>/dev/null || true
  done
  rm -f "$SOCKET"
}

# ------------------------------------------------------------- 前置检查
[ -f /opt/ros/humble/setup.bash ] || die "未找到 ROS 2 Humble。"
[ -f "$JOY_SCRIPT" ] || die "找不到 $JOY_SCRIPT"
[ -f "$TOOLS_DIR/bridge/widowx_joint_bridge.py" ] || die "找不到关节桥脚本。"

if pgrep -f '[l]erobot-rollout' >/dev/null; then
  die "检测到 lerobot-rollout 正在运行；先停止推理，再启动采集栈。"
fi
if pgrep -f '[l]erobot-record' >/dev/null; then
  die "检测到 lerobot-record 正在运行；先结束录制，再重新启动采集栈。"
fi

if [ ! -e /dev/input/js0 ]; then
  die "未检测到 /dev/input/js0，请检查手柄是否插好。"
fi
if [ ! -e /dev/ttyDXL ]; then
  die "未检测到 /dev/ttyDXL，请检查 U2D2 和 udev 别名。"
fi
GRIPPER_CAM_CHECK=/dev/wx250s_cam_gripper
[ -e "$GRIPPER_CAM_CHECK" ] || GRIPPER_CAM_CHECK=/dev/v4l/by-id/usb-WCM_USB_WEB_CAM-video-index0
GLOBAL_CAM_CHECK=/dev/wx250s_cam_global
if [ ! -e "$GLOBAL_CAM_CHECK" ]; then
  for p in /dev/v4l/by-path/*:1.3-video-index0; do
    [ -e "$p" ] && GLOBAL_CAM_CHECK="$p" && break
  done
fi
SIDE_CAM_CHECK=/dev/wx250s_cam_side
if [ ! -e "$SIDE_CAM_CHECK" ]; then
  for p in /dev/v4l/by-path/*:1.0-video-index0; do
    [ -e "$p" ] || continue
    if udevadm info --query=property --name="$p" 2>/dev/null \
      | grep -q '^ID_VENDOR_ID=174f$'; then
      SIDE_CAM_CHECK="$p"
      break
    fi
  done
fi
if [ ! -e "$GLOBAL_CAM_CHECK" ] || [ ! -e "$GRIPPER_CAM_CHECK" ] || [ ! -e "$SIDE_CAM_CHECK" ]; then
  echo "警告：相机未找到："
  echo "  global : $GLOBAL_CAM_CHECK  $([ -e "$GLOBAL_CAM_CHECK" ] && echo OK || echo 缺失)"
  echo "  gripper: $GRIPPER_CAM_CHECK  $([ -e "$GRIPPER_CAM_CHECK" ] && echo OK || echo 缺失)"
  echo "  side   : $SIDE_CAM_CHECK  $([ -e "$SIDE_CAM_CHECK" ] && echo OK || echo 缺失)"
  echo "驱动/手柄/关节桥仍会启动，但采集面板会提示相机缺失。"
fi

# shellcheck disable=SC1090
source /opt/ros/humble/setup.bash
# shellcheck disable=SC1091
source "$WS/install/setup.bash"

# Only install cleanup after the early checks and ROS sourcing. If we abort
# because inference/recording is already running, we must not kill its driver.
trap cleanup EXIT INT TERM HUP

# 清理旧关节桥，避免 passive/active 两套同时存在。
if pgrep -f '[w]idowx_joint_bridge.py' >/dev/null; then
  log "停止旧关节桥"
  pkill -INT -f '[w]idowx_joint_bridge.py' 2>/dev/null || true
  sleep 0.5
  pkill -9 -f '[w]idowx_joint_bridge.py' 2>/dev/null || true
fi
rm -f "$SOCKET"

# ------------------------------------------------------- 驱动 + 手柄遥操作
log "启动 Interbotix 驱动和手柄遥操作"
: >"$JOY_LOG"
bash "$JOY_SCRIPT" > >(tee -a "$JOY_LOG") 2>&1 &
JOY_PID=$!

log "等待驱动就绪（最多 60 秒）"
READY=0
for _ in $(seq 1 120); do
  sleep 0.5
  if ! kill -0 "$JOY_PID" 2>/dev/null; then
    die "手柄/驱动启动脚本已退出，请查看上面的报错。"
  fi
  if timeout 2 ros2 service list 2>/dev/null | grep -q '/wx250s/get_motor_registers'; then
    READY=1
    break
  fi
done
[ "$READY" = "1" ] || die "60 秒内未检测到 /wx250s/get_motor_registers；请查看上面的驱动日志。"

log "等待 /wx250s/joint_states"
STATE_OK=0
for _ in $(seq 1 20); do
  if timeout 2 ros2 topic echo --once /wx250s/joint_states >/dev/null 2>&1; then
    STATE_OK=1
    break
  fi
  sleep 0.5
done
if [ "$STATE_OK" != "1" ]; then
  echo "警告：暂未读到 /wx250s/joint_states；关节桥仍会启动，采集面板可能先显示无数据。"
fi

# xsarm_joy 可能因为控制器映射不匹配而崩溃（ros2 launch 本身不会退出）。
# 在启动关节桥之前确认 joy_node / xsarm_joy / xsarm_robot 都还活着。
log "检查手柄节点"
JOY_OK=0
for _ in $(seq 1 20); do
  if pgrep -f 'interbotix_xsarm_joy/lib/interbotix_xsarm_joy/xsarm_joy' >/dev/null &&
     pgrep -f 'interbotix_xsarm_joy/lib/interbotix_xsarm_joy/xsarm_robot.py' >/dev/null &&
     pgrep -f 'joy/joy_node' >/dev/null; then
    JOY_OK=1
    break
  fi
  if ! kill -0 "$JOY_PID" 2>/dev/null; then
    break
  fi
  sleep 0.5
done
if [ "$JOY_OK" != "1" ]; then
  echo
  echo "手柄/遥操作节点日志（$JOY_LOG）：" >&2
  tail -40 "$JOY_LOG" >&2 || true
  die "手柄节点没有正常运行（xsarm_joy / xsarm_robot / joy_node）。请检查手柄型号或控制器映射。"
fi

log "驱动和手柄节点已就绪，启动被动关节桥"
setsid bash -lc "source /opt/ros/humble/setup.bash && source '$WS/install/setup.bash' && exec /usr/bin/python3 '$TOOLS_DIR/bridge/widowx_joint_bridge.py' --socket '$SOCKET' --passive --gripper-action-source target --data-units radians_millimeters" \
  >"$BRIDGE_LOG" 2>&1 &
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
  echo "关节桥日志：" >&2
  tail -30 "$BRIDGE_LOG" >&2 || true
  die "关节桥启动失败。"
fi

cat <<EOF

============================================================
 采集栈已启动
------------------------------------------------------------
 驱动      : xs_sdk（已就绪）
 手柄      : xsarm_joy + xsarm_robot
 关节桥    : passive，$SOCKET
 手柄日志  : $JOY_LOG
 桥日志    : $BRIDGE_LOG

 下一步：
   1) 上力矩：PS4 按 Options；Xbox 兼容手柄按 Xbox 键。
   2) 另开终端运行采集面板：
        /usr/bin/python3 $TOOLS_DIR/panels/record_panel.py
   3) 夹爪：PS4 用 △/×、○/□；Xbox 用 X/B、A/Y。

 停止：在本终端按 Ctrl+C；会停掉关节桥、手柄栈和驱动。
============================================================

EOF

wait "$JOY_PID" || true
