# WidowX 250s + LeRobot Real-Robot Stack

Real-robot teleoperation, dataset collection, hardware diagnostics, PyQt control panels, and VLA/VLM policy inference deployment for the **Interbotix WidowX 250s** arm on **ROS 2 Humble** + **LeRobot 0.6.2**.

## Architecture: Dual-Process Unix Socket Bridge

ROS 2 Humble (`rclpy`) uses system Python 3.10, while LeRobot 0.6.2 requires Python >= 3.12. This stack decouples them cleanly across two processes communicating over a newline-delimited JSON Unix socket (`/tmp/wx250s.sock`):

```text
PS4/Xbox -> xsarm_joy (C++) -> /wx250s/commands/* -> xs_sdk -> Dynamixel bus
                 ^
          xsarm_robot.py (Python 3.10, 30 Hz joint + gripper target control)
                 | ROS topics
        widowx_joint_bridge.py (Python 3.10)
                 | Unix socket (/tmp/wx250s.sock)
   lerobot_robot_widowx250s (Python 3.12 LeRobot plugin)
                 |
   lerobot-record (collection)  |  lerobot-rollout (RTC / sync inference)
```

- **Passive mode (`--passive`)**: Teleoperation & data collection (`xsarm_joy` drives the arm, bridge only reads state and records targets).
- **Active mode (`--passive=false`)**: Closed-loop inference with auto-detected gripper control (`threshold`, `target` in meters/millimeters/normalized) and contact stall latching.

## Repository Layout

```text
widowx250s-lerobot-real/
├── bridge/         # ROS 2 <-> Unix socket bridge (widowx_joint_bridge.py)
├── plugin/         # Installable LeRobot 0.6.2 plugin (lerobot_robot_widowx250s)
├── collection/     # Teleop stack & lerobot-record launchers + YAML mode configs
├── panels/         # PyQt5 GUI panels (record, infer, dashboard, dataset viz)
├── deploy/         # Real-robot rollout bundles (Evo-1 / GTO / EO-1 / SmolVLA)
├── diagnostics/    # Dynamixel servo, camera, ROS, and action inspection tools
├── finetune/       # Dataset inspection, binary gripper relabeling, HF upload
├── inference/      # EO-1 VRAM/RAM guard wrapper
├── setup/          # udev rules, dependency installers, Interbotix ROS overlay
└── patches/        # Optional LeRobot 0.6.2 patch for clean camera timeout handling
```

## Setup

1. **System & ROS 2 Humble setup** (Python 3.10):
   - Apply udev rules and Interbotix ROS overlay from `setup/`.
   - Build `interbotix_xsarm_joy` in `$INTERBOTIX_WS` (defaults to `~/interbotix_ws`).
2. **Install the LeRobot plugin** into your LeRobot 0.6.2 environment (`$LEROBOT_DIR`, defaults to `~/lerobot`):
   ```bash
   cd "$LEROBOT_DIR"
   env -u PYTHONPATH uv pip install -e /path/to/widowx250s-lerobot-real/plugin/lerobot_robot_widowx250s
   ```
3. *(Optional)* Apply the camera timeout safety patch to LeRobot 0.6.2:
   ```bash
   cd "$LEROBOT_DIR"
   git apply /path/to/widowx250s-lerobot-real/patches/lerobot_0.6.2_record_camera_timeout.patch
   ```

## Quickstart

```bash
# Teleoperation + passive bridge + recording GUI
bash collection/start_collect_stack.sh
/usr/bin/python3 panels/record_panel.py

# Real-robot inference GUI
/usr/bin/python3 panels/infer_panel.py

# Or CLI rollout (Evo-1 / GTO)
LEROBOT_DIR=/path/to/lerobot POLICY_PATH=/path/to/pretrained_model \
  TASK="Pick up the chili pepper and place it in the iron bowl." \
  bash deploy/widowx250s_inference_bundle/run_inference_grapes.sh
```

See `docs/WIDOWX_TOOLS_NOTES.md` for detailed hardware wiring, gripper semantics, and diagnostic commands.
