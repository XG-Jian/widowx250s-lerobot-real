"""Optional two-camera MP4 recorder for WidowX 250s inference runs.

The recorder is disabled unless SAVE_VIDEO is truthy.  It writes one MP4 per
camera plus a small JSON metadata file, so inference can continue even if a
camera or video writer fails.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

CAMERA_LABELS = {
    "image": "global",
    "wrist_image": "wrist",
}


def env_truthy(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def env_number(name: str):
    """Return an integer/float when possible, otherwise the raw string."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        return raw
    if value.is_integer() and "." not in raw and "e" not in raw.lower():
        return int(value)
    return value


class CameraVideoRecorder:
    """Write each camera's frames to a timestamped MP4 file.

    Recording is intentionally best-effort: a failure to open a writer logs a
    warning and drops that camera instead of stopping robot inference.
    """

    def __init__(
        self,
        enabled: bool | None = None,
        output_dir: str | Path | None = None,
        fps: float | None = None,
    ) -> None:
        self.enabled = (
            env_truthy("SAVE_VIDEO") if enabled is None else bool(enabled)
        )
        self.out_dir = Path(
            output_dir
            or os.getenv("VIDEO_DIR")
            or (Path.home() / "Wn250s-EVO1" / "video_tui")
        ).expanduser()
        self.fps = float(fps if fps is not None else os.getenv("VIDEO_FPS", "30"))
        if not np.isfinite(self.fps) or self.fps <= 0:
            self.fps = 30.0
        self.fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        self.writers: dict[str, cv2.VideoWriter | None] = {}
        self.paths: dict[str, Path] = {}
        self.sizes: dict[str, tuple[int, int]] = {}
        self.frames: dict[str, int] = {}
        self._closed = False

        now = time.time()
        self.started_at = time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(now)
        )
        stamp = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(now))
        stamp += f"_{int((now % 1) * 1000):03d}"
        self.stamp = stamp
        self.run_dir = self.out_dir / stamp
        self.meta_path = self.run_dir / "meta.json"

        if not self.enabled:
            return
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            if self.run_dir.exists():
                self.stamp = f"{stamp}_{os.getpid()}"
                self.run_dir = self.out_dir / self.stamp
            self.run_dir.mkdir(parents=True, exist_ok=False)
            self.meta_path = self.run_dir / "meta.json"
        except OSError as exc:
            logger.warning("Cannot create video directory %s: %s", self.run_dir, exc)
            self.enabled = False
            return
        logger.info(
            "Video recording enabled: %s (%.1f fps, timestamp=%s)",
            self.run_dir,
            self.fps,
            self.stamp,
        )
        print(
            f"[video] 保存开启: {self.run_dir} "
            f"({self.fps:.1f} fps, {self.stamp})",
            flush=True,
        )

    @staticmethod
    def _safe_label(camera_name: str) -> str:
        return CAMERA_LABELS.get(
            camera_name, re.sub(r"[^A-Za-z0-9_.-]+", "_", camera_name)
        )

    def add_frame(self, camera_name: str, frame, rgb: bool = True) -> None:
        if not self.enabled or self._closed:
            return
        try:
            frame = np.asarray(frame)
            if frame.ndim != 3 or frame.shape[2] != 3:
                return
            if frame.dtype != np.uint8:
                frame = frame.astype(np.uint8)
            # LeRobot OpenCV cameras default to RGB; VideoWriter expects BGR.
            if rgb:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            if not frame.flags.c_contiguous:
                frame = np.ascontiguousarray(frame)
            height, width = frame.shape[:2]
            if height <= 0 or width <= 0:
                return

            if camera_name not in self.writers:
                label = self._safe_label(camera_name)
                path = self.run_dir / f"{label}.mp4"
                writer = cv2.VideoWriter(
                    str(path), self.fourcc, self.fps, (width, height)
                )
                if not writer.isOpened():
                    logger.warning(
                        "Cannot open video writer for %s at %s",
                        camera_name,
                        path,
                    )
                    self.writers[camera_name] = None
                    self.paths[camera_name] = path
                    return
                self.writers[camera_name] = writer
                self.paths[camera_name] = path
                self.sizes[camera_name] = (width, height)
                self.frames[camera_name] = 0
                logger.info("Recording %s -> %s", camera_name, path)
                print(f"[video] 写入 {camera_name} -> {path}", flush=True)

            writer = self.writers.get(camera_name)
            if writer is None:
                return
            target_w, target_h = self.sizes[camera_name]
            if (width, height) != (target_w, target_h):
                frame = cv2.resize(frame, (target_w, target_h))
            writer.write(frame)
            self.frames[camera_name] += 1
        except Exception:
            logger.exception("Video recording failed for camera %s", camera_name)
            writer = self.writers.get(camera_name)
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
            self.writers[camera_name] = None

    def close(self) -> None:
        if not self.enabled or self._closed:
            return
        self._closed = True

        for camera_name, writer in list(self.writers.items()):
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    logger.exception("Failed to close video writer for %s", camera_name)

        # Drop failed/empty files, then write metadata only for real videos.
        files: dict[str, str] = {}
        counts: dict[str, int] = {}
        for camera_name, path in self.paths.items():
            try:
                if path.exists() and path.stat().st_size > 0 and self.frames.get(camera_name, 0) > 0:
                    files[camera_name] = str(path)
                    counts[camera_name] = self.frames[camera_name]
                elif path.exists() and path.stat().st_size == 0:
                    path.unlink()
            except OSError:
                logger.exception("Failed to finalize video file %s", path)

        if not files:
            logger.warning("Video recording requested, but no frames were written")
            print("[video] 没有写入任何帧", flush=True)
            try:
                self.run_dir.rmdir()
            except OSError:
                pass
            return

        policy_path = os.getenv("POLICY_PATH", "")
        resolution = {
            camera_name: list(size)
            for camera_name, size in self.sizes.items()
            if camera_name in files
        }
        camera_labels = {
            camera_name: self._safe_label(camera_name) for camera_name in files
        }
        robot_passive = os.getenv("ROBOT_PASSIVE", "")
        meta = {
            "started_at": self.started_at,
            "ended_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "fps": self.fps,
            "timestamp": self.stamp,
            "run_dir": str(self.run_dir),
            "camera_labels": camera_labels,
            "resolution": resolution,
            "files": files,
            "frames": counts,
            "parameters": {
                "task": os.getenv("TASK", ""),
                "policy_path": policy_path,
                "model_name": (
                    Path(policy_path).parent.name if policy_path else ""
                ),
                "duration_s": env_number("DURATION"),
                "robot_passive": robot_passive,
                "run_mode": (
                    "dry_run"
                    if robot_passive.strip().lower() in ("1", "true", "yes", "on")
                    else "active"
                ),
                "policy_device": os.getenv("POLICY_DEVICE", ""),
                "policy_dtype": os.getenv("POLICY_DTYPE", ""),
                "inference": {
                    "n_action_steps": env_number("N_ACTION_STEPS"),
                    "num_inference_timesteps": env_number(
                        "NUM_INFERENCE_TIMESTEPS"
                    ),
                    "rtc_execution_horizon": env_number(
                        "RTC_EXECUTION_HORIZON"
                    ),
                    "rtc_queue_threshold": env_number(
                        "RTC_QUEUE_THRESHOLD"
                    ),
                    "rtc_max_guidance_weight": env_number(
                        "RTC_MAX_GUIDANCE_WEIGHT"
                    ),
                    "arm_smooth_alpha": env_number("SMOOTH_ALPHA"),
                },
                "data_units": os.getenv("DATA_UNITS", ""),
                "gripper": {
                    "mode": os.getenv("GRIPPER_MODE", ""),
                    "control": os.getenv("GRIPPER_CONTROL", "auto"),
                    "open_threshold": env_number("GRIPPER_OPEN_THRESHOLD"),
                    "close_threshold": env_number("GRIPPER_CLOSE_THRESHOLD"),
                    "hold_ms": env_number("GRIPPER_HOLD_MS"),
                    "open_confirm_ms": env_number(
                        "GRIPPER_OPEN_CONFIRM_MS"
                    ),
                    "action_window_ms": env_number(
                        "GRIPPER_ACTION_WINDOW_MS"
                    ),
                    "open_pos_m": env_number("GRIPPER_OPEN_POS"),
                    "close_pos_m": env_number("GRIPPER_CLOSE_POS"),
                },
                "video": {
                    "fps": self.fps,
                    "dir": str(self.run_dir),
                    "root_dir": str(self.out_dir),
                    "resolution": resolution,
                },
            },
        }
        try:
            with self.meta_path.open("w", encoding="utf-8") as fp:
                json.dump(meta, fp, ensure_ascii=False, indent=2)
        except OSError:
            logger.exception("Failed to write video metadata %s", self.meta_path)

        for camera_name, path in files.items():
            logger.info(
                "Video saved: %s (%d frames)", path, counts[camera_name]
            )
            print(
                f"[video] 已保存 {path} ({counts[camera_name]} 帧)",
                flush=True,
            )
        if self.meta_path.exists():
            logger.info("Video metadata saved: %s", self.meta_path)
            print(f"[video] 元数据 {self.meta_path}", flush=True)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
