#!/usr/bin/env bash
# 将 U2D2 的 FTDI latency timer 从 16ms 改为 1ms，并安装永久 udev 规则
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# USB 重新枚举后设备名可能变成 ttyUSB1，优先跟随 /dev/ttyDXL
DEV="$(readlink -f /dev/ttyDXL 2>/dev/null || true)"
[ -n "$DEV" ] || DEV="/dev/ttyUSB0"
PORT="$(basename "$DEV")"
LATENCY="/sys/bus/usb-serial/devices/$PORT/latency_timer"

if [ ! -e "$LATENCY" ]; then
  echo "未找到 $LATENCY：请确认 U2D2 已插好、机械臂 12V 电源已打开。" >&2
  exit 1
fi

echo "==> $PORT 当前 latency_timer: $(cat "$LATENCY")"
echo "1" | sudo tee "$LATENCY" >/dev/null

sudo cp "$SCRIPT_DIR/99-interbotix-udev.rules" \
  /etc/udev/rules.d/99-interbotix-udev.rules
sudo udevadm control --reload-rules
sudo udevadm trigger --action=add --subsystem-match=usb-serial

echo "==> 修改后 latency_timer: $(cat "$LATENCY")"
echo "完成。"
