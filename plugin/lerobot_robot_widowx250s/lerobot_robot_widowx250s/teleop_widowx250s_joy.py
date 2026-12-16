"""LeRobot Teleoperator backed by the Interbotix PS4 joystick stack.

The actual PS4 -> Cartesian IK -> joint command conversion is done by the
existing ``interbotix_xsarm_joy`` stack (Python 3.10). The ROS 2 joint bridge
mirrors the resulting joint commands over a Unix socket; this class only reads
the latest 7-D action from that socket.
"""

from __future__ import annotations

import logging

from lerobot.teleoperators import Teleoperator

from .config_widowx250s import ARM_JOINTS, WidowX250sJoyTeleopConfig
from .socket_client import acquire_client, release_client

logger = logging.getLogger(__name__)


class WidowX250sJoyTeleop(Teleoperator):
    config_class = WidowX250sJoyTeleopConfig
    name = "widowx250s_joy"

    def __init__(self, config: WidowX250sJoyTeleopConfig):
        super().__init__(config)
        self.config = config
        self._client = None
        self._last_action: dict[str, float] | None = None

    @property
    def _action_keys(self) -> list[str]:
        # Must match WidowX250sRobot.action_features exactly.
        return [f"{name}.pos" for name in ARM_JOINTS] + ["gripper.cmd"]

    @property
    def action_features(self) -> dict:
        return {key: float for key in self._action_keys}

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._client is not None and self._client.connected

    def connect(self, calibrate: bool = True) -> None:
        if self.is_connected:
            return
        self._client = acquire_client(
            self.config.socket_path, timeout=max(1.0, self.config.command_timeout_s * 4)
        )
        logger.info("WidowX 250s joystick teleop connected (socket=%s)", self.config.socket_path)

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_action(self) -> dict:
        if self._client is None:
            raise RuntimeError("WidowX joystick teleop is not connected")

        msg = self._client.latest(max_age_s=self.config.command_timeout_s)
        if msg is None:
            if self._last_action is not None:
                return dict(self._last_action)
            raise RuntimeError(
                "No fresh action from the WidowX joint bridge. Is "
                "widowx_joint_bridge.py running and the joystick stack up?"
            )

        action = msg.get("action")
        if not isinstance(action, list) or len(action) != 7:
            raise RuntimeError(f"Malformed action from bridge: {action!r}")

        result = {
            key: float(action[i]) for i, key in enumerate(self._action_keys)
        }
        self._last_action = result
        return result

    def send_feedback(self, feedback: dict) -> None:
        pass

    def disconnect(self) -> None:
        if self._client is not None:
            release_client(self.config.socket_path)
            self._client = None
