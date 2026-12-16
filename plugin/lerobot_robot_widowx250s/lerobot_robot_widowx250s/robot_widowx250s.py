"""LeRobot Robot implementation for the classic WidowX 250s."""

from __future__ import annotations

import logging
import math
import time

from lerobot.cameras import make_cameras_from_configs
from lerobot.robots import Robot

from .config_widowx250s import WidowX250sRobotConfig
from .socket_client import acquire_client, release_client
from .video_recorder import CameraVideoRecorder

logger = logging.getLogger(__name__)

# URDF limits (rad), with a ~0.01 rad safety margin.
JOINT_LIMITS = (
    (-3.13, 3.13),      # waist
    (-1.875, 1.980),    # shoulder (-108..114 deg)
    (-2.137, 1.596),    # elbow (-123..92 deg)
    (-3.13, 3.13),      # forearm_roll
    (-1.735, 2.137),    # wrist_angle (-100..123 deg)
    (-3.13, 3.13),      # wrist_rotate
)
JOINT_LIMITS_DEG = tuple((math.degrees(lo), math.degrees(hi)) for lo, hi in JOINT_LIMITS)


class WidowX250sRobot(Robot):
    """WidowX 250s robot client.

    Observations come from two sources:
      * joint state / joint command: Unix socket served by
        ``widowx_joint_bridge.py`` (Python 3.10 + ROS 2);
      * RGB images: OpenCV cameras opened in this Python 3.12 process.

    In ``passive`` mode (recording), ``send_action`` does not publish anything:
    the Interbotix joystick stack already drives the arm. In active mode
    (policy deployment), actions are sent to the bridge, which publishes the
    ROS 2 joint commands.
    """

    config_class = WidowX250sRobotConfig
    name = "widowx250s"

    # Must match widowx_joint_bridge.py --finger-threshold (default 0.026 m).
    GRIPPER_POS_THRESHOLD_M = 0.026

    def __init__(self, config: WidowX250sRobotConfig):
        super().__init__(config)
        self.config = config
        self.cameras = make_cameras_from_configs(config.cameras)
        self._client = None
        self._last_valid_action: dict[str, float] | None = None
        self._video: CameraVideoRecorder | None = None

    # ------------------------------------------------------------- features
    @property
    def _state_keys(self) -> list[str]:
        return [f"{name}.pos" for name in self.config.joint_names] + ["gripper.pos"]

    @property
    def _action_keys(self) -> list[str]:
        return [f"{name}.pos" for name in self.config.joint_names] + ["gripper.cmd"]

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            name: (cam.height, cam.width, 3)
            for name, cam in self.cameras.items()
        }

    @property
    def observation_features(self) -> dict:
        return {key: float for key in self._state_keys} | self._cameras_ft

    @property
    def action_features(self) -> dict:
        return {key: float for key in self._action_keys}

    # -------------------------------------------------------------- lifecycle
    @property
    def is_connected(self) -> bool:
        return (
            self._client is not None
            and self._client.connected
            and all(cam.is_connected for cam in self.cameras.values())
        )

    def connect(self, calibrate: bool = True) -> None:
        if self.is_connected:
            return
        self._client = acquire_client(
            self.config.socket_path, timeout=max(1.0, self.config.command_timeout_s * 4)
        )
        try:
            for cam in self.cameras.values():
                if not cam.is_connected:
                    cam.connect()
        except Exception:
            release_client(self.config.socket_path)
            self._client = None
            raise
        self._video = CameraVideoRecorder()
        logger.info("WidowX 250s connected (socket=%s)", self.config.socket_path)

    @property
    def is_calibrated(self) -> bool:
        # The Interbotix driver owns calibration and joint limits.
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def disconnect(self) -> None:
        if self._video is not None:
            self._video.close()
            self._video = None
        for cam in self.cameras.values():
            try:
                if cam.is_connected:
                    cam.disconnect()
            except Exception:
                logger.exception("Failed to disconnect camera")
        if self._client is not None:
            release_client(self.config.socket_path)
            self._client = None

    # ----------------------------------------------------------- observation
    def get_observation(self) -> dict:
        if self._client is None:
            raise RuntimeError("WidowX 250s is not connected")

        msg = self._client.latest(max_age_s=self.config.command_timeout_s)
        if msg is None:
            raise RuntimeError(
                "No fresh data from the WidowX joint bridge. Is "
                "widowx_joint_bridge.py running and the robot stack up?"
            )

        if float(msg.get("state_age", 1e9)) > self.config.command_timeout_s:
            raise RuntimeError(
                "Joint state from the bridge is stale; is the Interbotix "
                "driver still publishing /wx250s/joint_states?"
            )

        state = msg.get("state")
        if not isinstance(state, list) or len(state) != 7:
            raise RuntimeError(f"Malformed joint state from bridge: {state!r}")

        obs = {
            key: float(state[i])
            for i, key in enumerate(self._state_keys)
        }
        for name, cam in self.cameras.items():
            frame = self._read_camera_frame(name, cam)
            obs[name] = frame
            if self._video is not None:
                color_mode = getattr(cam, "color_mode", None)
                mode_value = getattr(color_mode, "value", color_mode)
                is_rgb = mode_value is None or str(mode_value).lower() == "rgb"
                self._video.add_frame(name, frame, rgb=is_rgb)
        return obs

    def _read_camera_frame(self, name: str, cam):
        """Read a fresh frame, tolerating a short USB/camera hiccup.

        A single 1 s USB stall used to abort ``lerobot-record`` with a
        ``TimeoutError``.  Wait briefly for the capture thread to recover
        before propagating a timeout; the caller stops the episode cleanly.
        """
        try:
            return cam.read_latest(max_age_ms=self.config.camera_max_age_ms)
        except TimeoutError as exc:
            logger.warning(
                "Camera %s frame is stale (%s); waiting up to %d ms for recovery",
                name,
                exc,
                self.config.camera_retry_ms,
            )
            deadline = time.monotonic() + self.config.camera_retry_ms / 1000.0
            last_exc: Exception = exc
            while time.monotonic() < deadline:
                time.sleep(0.02)
                try:
                    return cam.read_latest(
                        max_age_ms=self.config.camera_max_age_ms
                    )
                except TimeoutError as retry_exc:
                    last_exc = retry_exc
                except RuntimeError as retry_exc:
                    last_exc = retry_exc
                    break
            raise TimeoutError(
                f"Camera {name} stopped delivering frames: {last_exc}. "
                "Check the USB port/hub and power, then restart the recording stack."
            ) from last_exc

    # --------------------------------------------------------------- action
    def _clip_action(self, vec: list[float]) -> list[float]:
        out = []
        if self.config.data_units == "degrees_normalized":
            for value, (low, high) in zip(vec[:6], JOINT_LIMITS_DEG):
                out.append(min(high, max(low, value)))
            out.append(min(1.0, max(0.0, float(vec[6]))))
            return out
        for value, (low, high) in zip(vec[:6], JOINT_LIMITS):
            out.append(min(high, max(low, value)))
        if self.config.data_units == "radians_millimeters":
            out.append(min(37.0, max(16.0, float(vec[6]))))
        else:
            # Keep the gripper action continuous here.  The joint bridge owns
            # the action -> open/close threshold (default 0.4) so changing it
            # in one place is sufficient.
            out.append(float(vec[6]))
        return out

    def send_action(self, action: dict) -> dict:
        if self._client is None:
            raise RuntimeError("WidowX 250s is not connected")

        vec = []
        for key in self._action_keys:
            if key in action:
                vec.append(float(action[key]))
            elif key == "gripper.cmd" and "gripper.pos" in action:
                # ``lerobot-rollout``'s return-to-initial path builds a dict from
                # observation keys (gripper.pos), not action keys.
                if self.config.data_units == "degrees_normalized":
                    # Observation is already normalized [0,1].
                    vec.append(min(1.0, max(0.0, float(action["gripper.pos"]))))
                elif self.config.data_units == "radians_millimeters":
                    # Observation and action are both left_finger in mm.
                    vec.append(min(37.0, max(16.0, float(action["gripper.pos"]))))
                else:
                    # Legacy: emit a deadband value between the thresholds so
                    # the bridge holds instead of forcing the gripper open.
                    low = float(self.config.gripper_open_threshold)
                    high = float(self.config.gripper_close_threshold)
                    vec.append((low + high) / 2.0 if high > low else 0.0)
            else:
                raise KeyError(key)

        if any(value != value for value in vec):  # NaN
            logger.warning("NaN in policy action; holding the last valid action")
            if self._last_valid_action is not None:
                return dict(self._last_valid_action)
            return dict(action)

        vec = self._clip_action(vec)

        # Always forward the 7-D action to the bridge.  In passive mode the
        # bridge only records it for the monitoring panel and never publishes
        # a command, so this is safe during recording and Dry-run.
        self._client.send_action(vec)

        result = {
            key: vec[i] for i, key in enumerate(self._action_keys)
        }
        self._last_valid_action = result
        return result
