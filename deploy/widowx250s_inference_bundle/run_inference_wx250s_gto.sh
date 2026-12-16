#!/usr/bin/env bash
# WX250s + full-fine-tuned GTO Evo-1 inference.
#
# Usage:
#   bash run_inference_wx250s_gto.sh                 # default: box -> mug, 60s
#   bash run_inference_wx250s_gto.sh --list-tasks
#   bash run_inference_wx250s_gto.sh popcorn
#   bash run_inference_wx250s_gto.sh --duration 30 chili
#   bash run_inference_wx250s_gto.sh --dry-run box   # no arm motion
#   TASK="Pick up the box..." bash run_inference_wx250s_gto.sh
#
# The script reuses run_inference_grapes.sh for the ROS driver, active joint
# bridge, cameras, RTC rollout and cleanup.  It only sets the new checkpoint,
# new training-start pose, task, and gripper range.
set -euo pipefail

BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="${TOOLS_DIR:-$(cd -- "$BUNDLE_DIR/../.." && pwd)}"
WORKSPACE_ROOT="$(cd -- "$TOOLS_DIR/.." && pwd)"
if [ -d "$WORKSPACE_ROOT/lerobot" ]; then
  LE="${LEROBOT_DIR:-$WORKSPACE_ROOT/lerobot}"
else
  LE="${LEROBOT_DIR:-$HOME/lerobot}"
fi

POLICY_PATH="${POLICY_PATH:-$TOOLS_DIR/models/wx250s_gto_stage2_030000/pretrained_model}"
VLM_PATH="${VLM_PATH:-$HOME/evo1_deploy/models/InternVL3-1B-hf}"
SCRIPT="$BUNDLE_DIR/run_inference_grapes.sh"

# Training start pose from wx250s_rgb_grasp_suite_v1 (median first state).
START_QPOS="${START_QPOS:-0.00035, -0.36866, 0.16290, 0.000024, 1.79000, 0.000378}"
# Interbotix linear_position command is total finger separation; dataset
# observation.state[6] is left_finger = 0.0324 m -> total 0.0648 m.
START_GRIPPER_CMD="${START_GRIPPER_CMD:-0.0648}"

# Model gripper action range is 0.009–0.037 m left_finger.  The bridge
# validation requires close >= 0.010 m, so use 0.010 as the practical close.
GRIPPER_CLOSE_POS="${GRIPPER_CLOSE_POS:-0.0100}"
GRIPPER_OPEN_POS="${GRIPPER_OPEN_POS:-0.0370}"
GRIPPER_TARGET_MAX_SPEED="${GRIPPER_TARGET_MAX_SPEED:-0.05}"
SMOOTH_ALPHA="${SMOOTH_ALPHA:-1.0}"

DURATION="${DURATION:-60}"
INFERENCE_TYPE="${INFERENCE_TYPE:-rtc}"
RTC_EXECUTION_HORIZON="${RTC_EXECUTION_HORIZON:-16}"
RTC_QUEUE_THRESHOLD="${RTC_QUEUE_THRESHOLD:-10}"
RTC_MAX_GUIDANCE_WEIGHT="${RTC_MAX_GUIDANCE_WEIGHT:-2.0}"
ROBOT_PASSIVE="${ROBOT_PASSIVE:-false}"

TASK="${TASK:-Pick up the box and place it on the white and yellow mug.}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --list-tasks)
      cat <<'EOF'
box        Pick up the box and place it on the white and yellow mug.
popcorn    Pick up the popcorn and place it on the basket.
popcorn2   Pick up the popcorn and cream cheese and put them on the basket.
bottles    First, pick up the orange bottle and put it in the organizer. Then, pick up the yellow bottle and place it there.
biscuit    Pick up the biscuit and place it in the frying pan.
chili      Pick up the chili and place it on the chefmate.
EOF
      exit 0
      ;;
    --dry-run)
      ROBOT_PASSIVE=true
      shift
      ;;
    --duration)
      DURATION="$2"
      shift 2
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

case "${1:-}" in
  box)      TASK="Pick up the box and place it on the white and yellow mug." ;;
  popcorn)  TASK="Pick up the popcorn and place it on the basket." ;;
  popcorn2) TASK="Pick up the popcorn and cream cheese and put them on the basket." ;;
  bottles)  TASK="First, pick up the orange bottle and put it in the organizer. Then, pick up the yellow bottle and place it there." ;;
  biscuit)  TASK="Pick up the biscuit and place it in the frying pan." ;;
  chili)    TASK="Pick up the chili and place it on the chefmate." ;;
  "")       : ;;
  *)        TASK="$*" ;;
esac

if [ ! -f "$POLICY_PATH/config.json" ]; then
  echo "ERROR: checkpoint not found: $POLICY_PATH" >&2
  exit 1
fi
if [ ! -d "$VLM_PATH" ]; then
  echo "ERROR: local VLM not found: $VLM_PATH" >&2
  echo "Set VLM_PATH to your local InternVL3-1B-hf directory." >&2
  exit 1
fi
if [ ! -f "$LE/src/lerobot/policies/evo1/latent_planner.py" ]; then
  echo "ERROR: GTO code is not installed in $LE/src/lerobot/policies/evo1" >&2
  echo "Install the GTO source before running this checkpoint." >&2
  exit 1
fi

export POLICY_PATH VLM_PATH TASK DURATION ROBOT_PASSIVE \
  START_QPOS START_GRIPPER_CMD \
  GRIPPER_CLOSE_POS GRIPPER_OPEN_POS GRIPPER_TARGET_MAX_SPEED SMOOTH_ALPHA \
  INFERENCE_TYPE RTC_EXECUTION_HORIZON RTC_QUEUE_THRESHOLD RTC_MAX_GUIDANCE_WEIGHT

exec bash "$SCRIPT"