"""LeRobot plugin for the classic WidowX 250s (Dynamixel/U2D2).

Importing this package registers:
    robot type:       widowx250s
    teleoperator type: widowx250s_joy
"""

from .config_widowx250s import (
    ARM_JOINTS,
    WidowX250sJoyTeleopConfig,
    WidowX250sRobotConfig,
)
from .robot_widowx250s import WidowX250sRobot
from .teleop_widowx250s_joy import WidowX250sJoyTeleop

__all__ = [
    "ARM_JOINTS",
    "WidowX250sRobot",
    "WidowX250sRobotConfig",
    "WidowX250sJoyTeleop",
    "WidowX250sJoyTeleopConfig",
]
