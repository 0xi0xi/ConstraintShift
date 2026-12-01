"""Pin pose sources for fixed-pose and vision-based assembly."""

from typing import Protocol

from ..contracts import PinPose


class PoseSource(Protocol):
    """Provide a pin pose expressed in the robot base frame."""

    def get_pose(self) -> PinPose:
        """Return the current estimate of the pin pose."""
        ...


class FixedPoseSource:
    """Return the same configured pin pose on each call."""

    def __init__(self, pose: PinPose) -> None:
        self._pose = pose

    def get_pose(self) -> PinPose:
        return self._pose
