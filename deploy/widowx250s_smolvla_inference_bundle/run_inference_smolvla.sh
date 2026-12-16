#!/usr/bin/env bash
# WidowX 250s + SmolVLA（chili bowl，三路相机）真机推理入口。
#
# 该脚本只负责设置 SmolVLA 默认值，然后复用 Evo-1 推理包的驱动、起始位、
# 关节桥、相机和 lerobot-rollout 逻辑。
#
# 用法：
#   DURATION=30 bash run_inference_smolvla.sh
#   SMOLVLA_CHECKPOINT=006000 DURATION=30 bash run_inference_smolvla.sh
#
# 默认：
#   model = checkpoints/009000/pretrained_model
#   VLM   = vlm_stub（只含配置和分词器，加载时不加载基座权重）
#   task  = Pick up the chili pepper and place it in the iron bowl.
set -eo pipefail

BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="${TOOLS_DIR:-$(cd -- "$BUNDLE_DIR/../.." && pwd)}"
WORKSPACE_ROOT="$(cd -- "$TOOLS_DIR/.." && pwd)"

SMOLVLA_BUNDLE="${SMOLVLA_BUNDLE:-$WORKSPACE_ROOT/smolvla_chili_bundle}"
BASE_RUNNER="$TOOLS_DIR/deploy/widowx250s_inference_bundle/run_inference_grapes.sh"

SMOLVLA_CHECKPOINT="${SMOLVLA_CHECKPOINT:-009000}"
POLICY_PATH="${POLICY_PATH:-$SMOLVLA_BUNDLE/checkpoints/$SMOLVLA_CHECKPOINT/pretrained_model}"
VLM_PATH="${VLM_PATH:-$SMOLVLA_BUNDLE/vlm_stub}"

TASK="${TASK:-Pick up the chili pepper and place it in the iron bowl.}"
DURATION="${DURATION:-60}"
POLICY_DEVICE="${POLICY_DEVICE:-cuda}"
POLICY_DTYPE="${POLICY_DTYPE:-bfloat16}"

# RTC runs policy inference in a background thread, so chunk generation does not
# block the 30 Hz control loop.  sync is available for comparison but produces
# a short stall each time a 50-step chunk is regenerated.
INFERENCE_TYPE="${INFERENCE_TYPE:-rtc}"
N_ACTION_STEPS="${N_ACTION_STEPS:-50}"
SMOLVLA_NUM_STEPS="${SMOLVLA_NUM_STEPS:-10}"

# SmolVLA action[6] is an absolute left-finger target in millimetres (16–37).
GRIPPER_CLOSE_POS="${GRIPPER_CLOSE_POS:-0.016}"
GRIPPER_OPEN_POS="${GRIPPER_OPEN_POS:-0.037}"
DATA_UNITS="${DATA_UNITS:-auto}"
GRIPPER_CONTROL="${GRIPPER_CONTROL:-auto}"

if [ ! -f "$BASE_RUNNER" ]; then
  echo "错误：找不到共用推理启动脚本：" >&2
  echo "  $BASE_RUNNER" >&2
  exit 1
fi
if [ ! -f "$POLICY_PATH/config.json" ]; then
  echo "错误：SmolVLA checkpoint 不完整：" >&2
  echo "  $POLICY_PATH/config.json 不存在" >&2
  echo "可用 checkpoint：006000 或 009000（默认 009000）。" >&2
  exit 1
fi
if [ ! -f "$VLM_PATH/config.json" ]; then
  echo "错误：SmolVLA 需要 vlm_stub 目录：" >&2
  echo "  $VLM_PATH/config.json 不存在" >&2
  exit 1
fi

export POLICY_PATH VLM_PATH TASK DURATION POLICY_DEVICE POLICY_DTYPE
export INFERENCE_TYPE N_ACTION_STEPS SMOLVLA_NUM_STEPS
export GRIPPER_CLOSE_POS GRIPPER_OPEN_POS DATA_UNITS GRIPPER_CONTROL
export ROBOT_PASSIVE="${ROBOT_PASSIVE:-false}"
export HOME_POSE="${HOME_POSE:-true}"

echo "SmolVLA 配置："
echo "  model      : $POLICY_PATH"
echo "  vlm_stub   : $VLM_PATH"
echo "  task       : $TASK"
echo "  duration   : ${DURATION}s"
echo "  inference  : $INFERENCE_TYPE (num_steps=$SMOLVLA_NUM_STEPS, n_action_steps=$N_ACTION_STEPS)"
echo "  gripper    : target ${GRIPPER_CLOSE_POS}–${GRIPPER_OPEN_POS} m (action 16–37 mm)"
echo

exec bash "$BASE_RUNNER" "$@"