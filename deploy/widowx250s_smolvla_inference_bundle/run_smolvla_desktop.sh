#!/usr/bin/env bash
# Desktop launcher for SmolVLA real-robot inference.
# Keeps the terminal open after the run so errors and logs are readable.
set -u

BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$BUNDLE_DIR" || exit 1

finish() {
  rc=$?
  echo
  echo "SmolVLA 推理窗口结束（code=$rc）。"
  if [ -t 0 ]; then
    read -r -p "按 Enter 关闭窗口..." _
  fi
}
trap finish EXIT

export DURATION="${DURATION:-60}"
export SMOLVLA_CHECKPOINT="${SMOLVLA_CHECKPOINT:-009000}"

echo "WX_SmolVLA · WidowX 250s"
echo "checkpoint=${SMOLVLA_CHECKPOINT} duration=${DURATION}s"
echo "启动前请确认 WX_V1 / Evo-1 推理和手柄栈都已停止。"
echo

bash "$BUNDLE_DIR/run_inference_smolvla.sh"