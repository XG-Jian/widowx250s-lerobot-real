"""Unit contract shared by collection, the joint bridge, and inference.

Dataset contract (``degrees_normalized``)
-----------------------------------------
* ``observation.state[0:6]`` and ``action[0:6]``:
  arm joint angles in **degrees**.
* ``observation.state[6]`` and ``action[6]``:
  gripper opening normalized to ``[0, 1]`` over the full finger travel.

The WidowX 250s URDF defines the left finger prismatic joint as
``0.015 .. 0.037 m``; the right finger mirrors it.  Therefore:

    0.0 -> left_finger 0.015 m -> total finger gap 0.030 m
    1.0 -> left_finger 0.037 m -> total finger gap 0.074 m

The Interbotix driver's ``linear_position`` gripper command expects the
**total gap**, while ``joint_states.left_finger`` is one finger's position.
The bridge is the only place that converts between the two.

Legacy datasets/models use ``radians_meters``: arm angles in radians and
left-finger opening in metres.  Keep the two contracts separate; never mix
them in one dataset or training run.
"""

from __future__ import annotations

import math

# Physical URDF travel of the left finger.
FINGER_MIN_M = 0.015
FINGER_MAX_M = 0.037
FINGER_SPAN_M = FINGER_MAX_M - FINGER_MIN_M

# Total gap between the two fingers.
TOTAL_GAP_MIN_M = 2.0 * FINGER_MIN_M
TOTAL_GAP_MAX_M = 2.0 * FINGER_MAX_M

DATA_UNITS_RADIANS_METERS = "radians_meters"
DATA_UNITS_RADIANS_MILLIMETERS = "radians_millimeters"
DATA_UNITS_DEGREES_NORMALIZED = "degrees_normalized"
DATA_UNITS_CHOICES = (
    DATA_UNITS_RADIANS_METERS,
    DATA_UNITS_RADIANS_MILLIMETERS,
    DATA_UNITS_DEGREES_NORMALIZED,
)


def clamp(value, low: float, high: float):
    # Keep the scalar path dependency-free; support numpy arrays for analysis
    # scripts without importing numpy in the ROS bridge.
    if hasattr(value, "clip"):
        return value.clip(low, high)
    return min(high, max(low, float(value)))


def rad_to_deg(value: float) -> float:
    return math.degrees(float(value))


def deg_to_rad(value: float) -> float:
    return math.radians(float(value))


def finger_to_norm(finger_m: float) -> float:
    """Map left-finger position (m) to the full-range [0, 1] opening."""
    return clamp((float(finger_m) - FINGER_MIN_M) / FINGER_SPAN_M, 0.0, 1.0)


def norm_to_finger(norm: float) -> float:
    """Map [0, 1] opening back to the left-finger position (m)."""
    return FINGER_MIN_M + clamp(norm, 0.0, 1.0) * FINGER_SPAN_M


def norm_to_total_gap(norm: float) -> float:
    """Map [0, 1] opening to the driver-side total finger gap (m)."""
    return 2.0 * norm_to_finger(norm)


def finger_to_total_gap(finger_m: float) -> float:
    return 2.0 * float(finger_m)


def total_gap_to_finger(total_gap_m: float) -> float:
    return 0.5 * float(total_gap_m)


def norm_to_mm(norm: float) -> float:
    return norm_to_finger(norm) * 1000.0


def finger_to_mm(finger_m: float) -> float:
    return float(finger_m) * 1000.0


def mm_to_finger(mm: float) -> float:
    return float(mm) / 1000.0


def is_degrees_normalized(arm_values, gripper_value: float) -> bool:
    """Heuristic for legacy checkpoints/datasets.

    Arm angles in degrees are typically tens of degrees, while the legacy
    contract stores radians in roughly [-3.2, 3.2].  A gripper value in
    [0, 1] alone is ambiguous (legacy binary data also uses 0/1), so the arm
    magnitude disambiguates the two contracts.
    """
    try:
        arm_max = max(abs(float(v)) for v in arm_values)
    except (TypeError, ValueError):
        return False
    return arm_max > 6.0 and -0.001 <= float(gripper_value) <= 1.001