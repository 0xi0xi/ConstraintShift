"""Shared data contracts for pose, robot state, force commands, and corrections."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PinPose:
    """Pin pose in the named frame, using metres and a unit quaternion."""

    frame_id: str
    position_m: tuple[float, float, float]
    orientation_wxyz: tuple[float, float, float, float]
