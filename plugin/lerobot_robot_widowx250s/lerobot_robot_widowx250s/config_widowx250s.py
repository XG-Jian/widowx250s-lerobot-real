"""Configuration classes for the WidowX 250s LeRobot plugin."""

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

# Importing this registers the "opencv" camera choice with draccus.
from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.robots import RobotConfig
from lerobot.teleoperators import TeleoperatorConfig

ARM_JOINTS = (
    "waist",
    "shoulder",
    "elbow",
    "forearm_roll",
    "wrist_angle",
    "wrist_rotate",
)


@RobotConfig.register_subclass("widowx250s")
@dataclass
class WidowX250sRobotConfig(RobotConfig):
    """Configuration for the WidowX 250s robot client.

    The plugin itself only talks to the Python 3.10 joint bridge over a Unix
    socket; it never imports rclpy.
    """

    socket_path: str = "/tmp/wx250s.sock"
    # Passive during recording: the Interbotix joy stack drives the arm.
    # Set to false for policy deployment; the bridge then publishes commands.
    passive: bool = True
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    joint_names: list[str] = field(default_factory=lambda: list(ARM_JOINTS))
    command_timeout_s: float = 0.5
    # Camera freshness.  A frame older than camera_max_age_ms is treated as a
    # stall; the plugin then waits camera_retry_ms for a fresh frame before
    # declaring the camera dead.  The defaults tolerate a short USB hiccup
    # without recording a stale image.
    camera_max_age_ms: int = 1000
    camera_retry_ms: int = 500
    # Dataset/socket contract:
    #   radians_meters      -> arm angles in rad, gripper opening in metres
    #   degrees_normalized  -> arm angles in deg, gripper opening in [0, 1]
    data_units: str = "radians_meters"
    # Only used by the legacy 0/1 threshold return-to-initial path.
    gripper_open_threshold: float = 0.1
    gripper_close_threshold: float = 0.5


@TeleoperatorConfig.register_subclass("widowx250s_joy")
@dataclass
class WidowX250sJoyTeleopConfig(TeleoperatorConfig):
    """Configuration for the PS4 -> Interbotix joy teleoperator bridge."""

    socket_path: str = "/tmp/wx250s.sock"
    command_timeout_s: float = 0.5
