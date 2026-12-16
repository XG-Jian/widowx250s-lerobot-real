#!/usr/bin/env bash
# WidowX 250s 手柄遥操作启动脚本（PS4 / Xbox 自动识别）
# 用法: bash ~/widowx_tools/collection/start_arm_joy.sh
#       USE_RVIZ=true bash ~/widowx_tools/collection/start_arm_joy.sh   # 同时打开 RViz
set -eo pipefail

source /opt/ros/humble/setup.bash
source "$HOME/interbotix_ws/install/setup.bash"

# USB Hub 重置后手柄可能短暂消失，最多等待 10 秒重新枚举
for _ in $(seq 1 20); do
  if [ -e /dev/input/js0 ]; then
    break
  fi
  sleep 0.5
done
if [ ! -e /dev/input/js0 ]; then
  echo "错误：10 秒内未检测到 /dev/input/js0，请检查手柄是否插好。" >&2
  exit 1
fi

# 手柄型号识别：昨天代码固定 PS4，但当前手柄是 Xbox 兼容；
# PS4 映射会读第 12 个按钮，Xbox 只有 11 个，xsarm_joy 会直接崩溃。
JOY_NAME="$(cat /sys/class/input/js0/device/name 2>/dev/null || true)"
if [ "${CONTROLLER:-auto}" = "auto" ]; then
  case "$JOY_NAME" in
    *PLAYSTATION*3*|*PS3*|*ps3*) CONTROLLER=ps3 ;;
    *X-Box*|*XBOX*|*Xbox*|*xbox*) CONTROLLER=xbox360 ;;
    *Sony*|*PS4*|*ps4*|*Wireless*Controller*|*PLAYSTATION*) CONTROLLER=ps4 ;;
    *) CONTROLLER=xbox360 ;;
  esac
fi
echo "手柄：${JOY_NAME:-未知型号} -> 使用 ${CONTROLLER} 映射"

# 推理/录制期间禁止启动手柄栈：下面的清理会 SIGKILL 共享的 xs_sdk 驱动，
# 并让遥操作和推理同时向 /commands/joint_group 发布目标。
if pgrep -f '[l]erobot-rollout' >/dev/null; then
  echo "错误：检测到 lerobot-rollout 正在运行；请先停止推理，再启动手柄遥操作。" >&2
  exit 1
fi
if pgrep -f '[l]erobot-record' >/dev/null; then
  echo "错误：检测到 lerobot-record 正在运行；请先停止录制，再启动手柄遥操作。" >&2
  exit 1
fi
if pgrep -af '[w]idowx_joint_bridge.py' | grep -q -- '--passive=false'; then
  echo "错误：检测到主动模式关节桥（--passive=false）正在运行；" >&2
  echo "      它属于推理流程，请先停止推理再启动手柄遥操作。" >&2
  exit 1
fi

# 清理所有可能残留的遥操作进程。只结束 launch 外壳不够：多次重启后
# joy_node / xsarm_joy / xsarm_robot / robot_state_publisher 可能残留，
# 多套节点同时发布目标会导致机械臂抖动。
for pat in \
  "interbotix_xs_sdk/lib/interbotix_xs_sdk/xs_sdk" \
  "interbotix_xsarm_joy/lib/interbotix_xsarm_joy/xsarm_joy" \
  "interbotix_xsarm_joy/lib/interbotix_xsarm_joy/xsarm_robot.py" \
  "joy/joy_node" \
  "robot_state_publisher/robot_state_publisher" \
  "ros2 launch interbotix_xsarm_joy"; do
  for pid in $(pgrep -f "$pat" 2>/dev/null || true); do
    if [ "$pid" != "$$" ]; then
      kill -9 "$pid" 2>/dev/null || true
    fi
  done
done
sleep 1

if [ "$CONTROLLER" = "xbox360" ]; then
cat <<EOF
============================================================
 WidowX 250s 手柄控制（Xbox 兼容，检测到：${JOY_NAME:-未知}）
------------------------------------------------------------
 左摇杆 左右 : 末端 X 前后          左摇杆 上下 : 末端 Z 升降
 右摇杆 左右 : 末端 Y +/-           右摇杆 上下 : 末端 roll
 LT / RT     : 末端 pitch / Y -      LB / RB     : 腰部顺/逆时针
 十字键 上下 : 速度 +/-             十字键 左右 : 粗调 / 精调
 Y 张开 / A 闭合 : 夹爪位置（按一次到端点，松开保持）
 注意：夹爪已改为 Y/A 按键控制，不再使用扳机；腰部用 LB/RB。
 Back        : 收臂姿态（sleep）     Start       : 回零位（慎按）
 Xbox 键     : 长按>3秒卸力；短按上力矩
 L3 / R3     : 翻转 X / roll（本手柄无此键时不可用）
------------------------------------------------------------
 注意：松开摇杆即停止；卸力后机械臂可被手动移动。
 周围请留出至少 0.6 m 空间，手边保留电源开关。
============================================================
EOF
else
cat <<EOF
============================================================
 WidowX 250s 手柄控制（PS3/PS4，检测到：${JOY_NAME:-未知}）
------------------------------------------------------------
 左摇杆 左右 : 末端 X 前后          左摇杆 上下 : 末端 Z 升降
 右摇杆 左右 : 末端 roll            右摇杆 上下 : 末端 pitch
 L1 / R1     : 末端 Y 左 / 右
 △ / ×       : 夹爪 张开 / 闭合（Y/A 位置，按一次到端点）
 L2 / R2     : 腰部 顺时针 / 逆时针
 十字键 上下 : 速度 +/-             十字键 左右 : 粗调 / 精调
 Options     : 扭矩开/关（急停，短按）
 PS（如有）  : 扭矩开/关（长按>3秒关 / 短按开）
 Share       : 收臂姿态（sleep）
 Home 全零位 : 已禁用（映射到 L3，避免误触）
 L3 / R3     : 翻转 X / roll（本手柄无此键时不可用）
------------------------------------------------------------
 注意：松开摇杆即停止；Options 卸力后机械臂可被手动移动。
 周围请留出至少 0.6 m 空间，手边保留电源开关。
 面板红色「急停/卸力」按钮同样可用。
============================================================
EOF
fi

# 采集时夹爪走位置模式（linear_position），由 xsarm_robot.py 把 Y/A 按键直接映射成目标位置；
# 不指定该文件时驱动会退回默认 PWM，速度控制会失效。
TOOLS_DIR="${TOOLS_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
MODE_CONFIGS="${MODE_CONFIGS:-$TOOLS_DIR/collection/config/modes_collect_linear_gripper.yaml}"
exec ros2 launch interbotix_xsarm_joy xsarm_joy.launch.py \
  robot_model:=wx250s \
  controller:="$CONTROLLER" \
  mode_configs:="$MODE_CONFIGS" \
  load_configs:=false \
  use_rviz:="${USE_RVIZ:-false}"
