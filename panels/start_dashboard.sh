#!/usr/bin/env bash
# 启动 WidowX 250s 状态面板
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

source /opt/ros/humble/setup.bash
source "$HOME/interbotix_ws/install/setup.bash"

# 保证只运行一个面板实例（精确匹配，避免误杀启动脚本）
for pid in $(pgrep -f "^python3 $SCRIPT_DIR/arm_dashboard.py( |$)" || true); do
  if [ "$pid" != "$$" ]; then
    # SIGTERM is intercepted by rclpy and only shuts down the ROS context,
    # leaving the Qt loop alive; use SIGKILL to fully stop the old instance.
    kill -9 "$pid" 2>/dev/null || true
  fi
done
sleep 0.5

exec python3 "$SCRIPT_DIR/arm_dashboard.py" "$@"
