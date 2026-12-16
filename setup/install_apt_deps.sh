#!/usr/bin/env bash
# 安装 Interbotix / MoveIt / ros2_control 所需的 29 个 apt 包
set -euo pipefail

export ROSDISTRO_INDEX_URL=https://mirrors.ustc.edu.cn/rosdistro/index-v4.yaml

PKGS=(
  ros-humble-controller-manager
  ros-humble-dynamixel-sdk
  ros-humble-effort-controllers
  ros-humble-gazebo-ros
  ros-humble-gazebo-ros2-control
  ros-humble-geometric-shapes
  ros-humble-graph-msgs
  ros-humble-hardware-interface
  ros-humble-joint-state-publisher
  ros-humble-joint-state-publisher-gui
  ros-humble-joint-trajectory-controller
  ros-humble-joy
  ros-humble-moveit-common
  ros-humble-moveit-core
  ros-humble-moveit-kinematics
  ros-humble-moveit-msgs
  ros-humble-moveit-planners-ompl
  ros-humble-moveit-ros-move-group
  ros-humble-moveit-ros-planning
  ros-humble-moveit-ros-planning-interface
  ros-humble-moveit-ros-visualization
  ros-humble-moveit-setup-assistant
  ros-humble-moveit-simple-controller-manager
  ros-humble-nav2-msgs
  ros-humble-ros2controlcli
  ros-humble-ros2-controllers
  ros-humble-ros2-control-test-assets
  ros-humble-rviz-visual-tools
  ros-humble-tf-transformations
  ros-humble-xacro
  # 状态面板（PyQt5）与中文字体
  python3-pyqt5
  python3-pip
  fonts-noto-cjk
)

echo "==> 更新 apt 索引"
sudo apt-get update

echo "==> 安装 ${#PKGS[@]} 个依赖包（下载量较大，请耐心等待）"
sudo apt-get install -y "${PKGS[@]}"

echo "==> 安装 Python 依赖 transforms3d / modern-robotics"
python3 -m pip install --user -U transforms3d modern-robotics

echo
echo "全部依赖安装完成。"
