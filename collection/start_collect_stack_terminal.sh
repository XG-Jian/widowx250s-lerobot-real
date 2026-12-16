#!/usr/bin/env bash
# 桌面快捷方式入口：在新 GNOME 终端里运行采集栈，退出后保留窗口看日志。
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

exec gnome-terminal --title="Evo-1 采集启动" -- bash -lc "
  '$SCRIPT_DIR/start_collect_stack.sh'
  rc=\$?
  echo
  echo \"采集栈已退出（code=\$rc）。按回车关闭窗口。\"
  read -r
"
