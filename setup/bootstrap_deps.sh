#!/usr/bin/env bash
# 安装 Interbotix 所需的系统依赖（需要 sudo 密码）
set -euo pipefail

WS="$HOME/interbotix_ws"
SRC="$WS/src"

echo "==> [1/3] 初始化 rosdep"
if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  sudo rosdep init
else
  echo "    已初始化，跳过"
fi

echo "==> [2/3] 更新 rosdep 索引"
rosdep update

echo "==> [3/3] 安装缺失的 apt 依赖（可能需要几分钟）"
source /opt/ros/humble/setup.bash
rosdep install --from-paths "$SRC" --ignore-src -r -y

echo
echo "依赖安装完成。接下来编译："
echo "  cd $WS && colcon build"
