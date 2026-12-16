#!/usr/bin/env bash
# WidowX 250s + Evo-1 推理机一键安装（Ubuntu 22.04 + ROS 2 Humble）
set -eo pipefail

BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="${TOOLS_DIR:-$(cd -- "$BUNDLE_DIR/../.." && pwd)}"
WORKSPACE_ROOT="$(cd -- "$TOOLS_DIR/.." && pwd)"
WS="${INTERBOTIX_WS:-$HOME/interbotix_ws}"
if [ -d "$WORKSPACE_ROOT/lerobot" ]; then
  LE="${LEROBOT_DIR:-$WORKSPACE_ROOT/lerobot}"
else
  LE="${LEROBOT_DIR:-$HOME/lerobot}"
fi
ROS_SETUP=/opt/ros/humble/setup.bash

log() { echo; echo "==> $*"; }

if ! grep -q '22.04' /etc/os-release 2>/dev/null; then
  echo "警告：本脚本按 Ubuntu 22.04 编写；当前系统："
  grep PRETTY_NAME /etc/os-release 2>/dev/null || true
fi

if [ ! -f "$ROS_SETUP" ]; then
  cat <<'EOF'
错误：未找到 ROS 2 Humble。

请先安装 ROS 2 Humble Desktop（需要网络）：
  sudo apt update
  sudo apt install -y software-properties-common curl
  sudo add-apt-repository universe
  sudo apt install -y ros-humble-desktop
  echo 'source /opt/ros/humble/setup.bash' >> ~/.bashrc

安装完成后重新运行：
  bash setup_inference.sh
EOF
  exit 1
fi

# shellcheck disable=SC1090
source "$ROS_SETUP"

log "检查 NVIDIA GPU"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "警告：找不到 nvidia-smi。推理需要 NVIDIA 驱动和 CUDA。" >&2
else
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
fi

log "检查 python3-pip"
if ! command -v pip3 >/dev/null 2>&1 && ! python3 -m pip --version >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y python3-pip
fi

log "安装 uv（如果缺失）"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user -U uv || {
    echo "pip 安装 uv 失败。请手动安装：" >&2
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
  }
fi
export PATH="$HOME/.local/bin:$PATH"
uv --version

log "复制工具文件到 $TOOLS_DIR"
if [ ! -d "$BUNDLE_DIR/tools" ]; then
  echo "错误：当前推理包是精简版，缺少 tools/ 目录，无法执行安装。" >&2
  echo "      请使用完整部署包，或先把 tools/ 恢复到 $BUNDLE_DIR/tools。" >&2
  exit 1
fi
mkdir -p "$TOOLS_DIR"
cp -a "$BUNDLE_DIR/tools/." "$TOOLS_DIR/"
mkdir -p "$TOOLS_DIR/docs"
cp -a "$BUNDLE_DIR/docs/." "$TOOLS_DIR/docs/" 2>/dev/null || true
find "$TOOLS_DIR" -name "*.sh" -exec chmod +x {} + 2>/dev/null || true
find "$TOOLS_DIR" -name "*.py" -exec chmod +x {} + 2>/dev/null || true

log "复制 Interbotix 源码到 $WS/src"
if [ -d "$WS/src" ] && [ -n "$(ls -A "$WS/src" 2>/dev/null)" ]; then
  echo "警告：$WS/src 非空，跳过复制。"
  echo "      请确认它已经是和本包一致的源码；否则请先备份/清空。"
else
  if [ ! -d "$BUNDLE_DIR/interbotix_ws_src" ]; then
    echo "错误：推理包缺少 interbotix_ws_src/，无法初始化 $WS/src。" >&2
    exit 1
  fi
  mkdir -p "$WS/src"
  cp -a "$BUNDLE_DIR/interbotix_ws_src/." "$WS/src/"
fi

log "复制 LeRobot 源码到 $LE"
if [ -d "$LE" ] && [ -n "$(ls -A "$LE" 2>/dev/null)" ]; then
  echo "警告：$LE 非空，跳过复制。"
  echo "      请确认它是 LeRobot 0.6.2 commit 11c2480d。"
else
  if [ ! -d "$BUNDLE_DIR/lerobot_src" ]; then
    echo "错误：推理包缺少 lerobot_src/，无法初始化 $LE。" >&2
    exit 1
  fi
  mkdir -p "$LE"
  cp -a "$BUNDLE_DIR/lerobot_src/." "$LE/"
fi

log "安装 Interbotix 依赖并编译驱动"
cd "$WS"
if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  sudo rosdep init || true
fi
rosdep update
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-up-to interbotix_xsarm_control
# shellcheck disable=SC1091
source "$WS/install/setup.bash"

log "安装 LeRobot（Python 3.12 venv）"
unset PYTHONPATH
cd "$LE"
uv sync --locked --extra core_scripts --extra training --extra evo1
uv pip install -e "$TOOLS_DIR/plugin/lerobot_robot_widowx250s"
uv run python - <<'EOF'
import torch
print('torch:', torch.__version__)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0))
EOF

log "安装 udev 规则"
sudo cp "$TOOLS_DIR/setup/99-interbotix-udev.rules" /etc/udev/rules.d/
sudo cp "$TOOLS_DIR/setup/99-wx250s-cameras.rules" /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger --action=add --subsystem-match=usb-serial
sudo udevadm trigger --subsystem-match=video4linux
bash "$TOOLS_DIR/setup/fix_latency.sh" || \
  echo "警告：U2D2 latency_timer 设置失败；插好 U2D2 后可重跑 $TOOLS_DIR/setup/fix_latency.sh"

cat <<EOF

============================================================
 安装完成。

 下一步：
 1. 把训练好的 policy 放到：
      $HOME/models/evo1_stage2/checkpoints/050000/pretrained_model
 2. 把 InternVL3-1B-hf 放到：
      $HOME/models/InternVL3-1B-hf
 3. 检查设备：
      ls -l /dev/ttyDXL /dev/wx250s_cam_global /dev/wx250s_cam_gripper
      cd $LE && uv run --no-sync python $TOOLS_DIR/diagnostics/check_cameras.py
 4. 运行推理：
      POLICY_PATH=... VLM_PATH=... bash $BUNDLE_DIR/run_inference_grapes.sh
      # EO-1：POLICY_PATH=... bash $BUNDLE_DIR/run_inference_eo1.sh

 详细说明见：$BUNDLE_DIR/README_INFERENCE.md
============================================================
EOF
