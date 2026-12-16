#!/usr/bin/env python3
"""Open the two WidowX cameras and save a labeled snapshot.

Run with the LeRobot venv (Python 3.12, OpenCV available):

    cd ~/文档/LeRobot/lerobot
    uv run python ~/widowx_tools/diagnostics/check_cameras.py

The default paths are the stable /dev/v4l/by-id symlinks:
  global  = Intel RealSense D435 RGB node (alias, color interface)
  gripper = WCM USB WEB CAM (1b3f:1147)

If the physical assignment is reversed, swap --global-cam/--gripper-cam.
Snapshots are written to outputs/camera_check/.
"""

import argparse
import os
import subprocess
from pathlib import Path

import cv2

REALSENSE_ALIAS = "/dev/wx250s_cam_global"


def _find_realsense_global() -> str:
    if os.path.exists(REALSENSE_ALIAS):
        return REALSENSE_ALIAS
    # RealSense RGB is USB interface 1.3; the video number / PCI path changes
    # when the camera is moved to another USB port.
    for path in sorted(Path("/dev/v4l/by-path").glob("*:1.3-video-index0")):
        return str(path)
    return REALSENSE_ALIAS


REALSENSE_GLOBAL = _find_realsense_global()
WCM_GRIPPER = (
    "/dev/v4l/by-id/usb-WCM_USB_WEB_CAM-video-index0"
)


def _find_side_camera() -> str:
    alias = "/dev/wx250s_cam_side"
    if os.path.exists(alias):
        return alias
    for path in sorted(Path("/dev/v4l/by-path").glob("*:1.0-video-index0")):
        try:
            out = subprocess.run(
                ["udevadm", "info", "--query=property", "--name", str(path)],
                capture_output=True,
                text=True,
                timeout=1,
            ).stdout
        except Exception:
            out = ""
        if "ID_VENDOR_ID=174f" in out:
            return str(path)
    return alias


SIDE_CAM = _find_side_camera()


def snapshot(
    path: str,
    label: str,
    out_dir: Path,
    width: int,
    height: int,
    fps: int,
    fourcc: str = "YUYV",
):
    print(f"\n=== {label} ===")
    print(f"path: {path}")
    if not os.path.exists(path):
        print("ERROR: path does not exist")
        return None

    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    if not cap.isOpened():
        print("ERROR: cv2.VideoCapture failed to open the device")
        return None

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    frame = None
    for _ in range(10):
        ok, frame = cap.read()
        if not ok:
            frame = None
            break

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    if frame is None:
        print("ERROR: could not read a frame")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{label}.jpg"
    cv2.imwrite(str(out_path), frame)
    print(f"frame: {frame.shape[1]}x{frame.shape[0]}, requested {actual_w}x{actual_h} @ {actual_fps:.1f} fps")
    print(f"saved: {out_path}")
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--global-cam", default=REALSENSE_GLOBAL)
    parser.add_argument("--gripper-cam", default=WCM_GRIPPER)
    parser.add_argument("--side-cam", default=SIDE_CAM)
    parser.add_argument("--out-dir", default="outputs/camera_check")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--side-width", type=int, default=640)
    parser.add_argument("--side-height", type=int, default=480)
    parser.add_argument("--side-fourcc", default="MJPG")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    g = snapshot(args.global_cam, "global", out_dir, args.width, args.height, args.fps)
    w = snapshot(args.gripper_cam, "gripper", out_dir, args.width, args.height, args.fps)
    s = snapshot(
        args.side_cam,
        "side",
        out_dir,
        args.side_width,
        args.side_height,
        args.fps,
        args.side_fourcc,
    )

    print("\n=== 结果 ===")
    print(f"global : {'OK' if g is not None else 'FAILED'}")
    print(f"gripper: {'OK' if w is not None else 'FAILED'}")
    print(f"side   : {'OK' if s is not None else 'FAILED'}")
    print(f"请打开 {out_dir}/global.jpg、gripper.jpg、side.jpg 确认画面。")
    print("如果画面接反，交换对应的 --*-cam 参数即可。")


if __name__ == "__main__":
    main()
