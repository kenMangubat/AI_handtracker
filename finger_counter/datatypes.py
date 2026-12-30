"""Shared plain-data types passed between modules.

Foundation layer module (depends on Python standard library only).
All inter-module data contracts live here so raw MediaPipe or OpenCV objects
never leak across module boundaries.
"""

from dataclasses import dataclass

Point3D = tuple[float, float, float]


@dataclass(frozen=True)
class HandResult:
    """Plain detection result for a single hand from ``hand_tracker``.

    Attributes:
        handedness: User's real hand label (``"Left"`` or ``"Right"``).
        score: Handedness classification confidence in ``[0.0, 1.0]``.
        landmarks: 21 normalized image coordinates ``(x, y, z)`` for drawing.
        world_landmarks: 21 metric 3D points in meters, or empty if unavailable.
        image_aspect_ratio: Actual frame width divided by height. Square by
            default for callers with equally scaled image axes.
    """

    handedness: str
    score: float
    landmarks: list[Point3D]
    world_landmarks: list[Point3D]
    image_aspect_ratio: float = 1.0


@dataclass(frozen=True)
class FingerState:
    """Raised/lowered status of all five fingers for one hand.

    Attributes:
        handedness: Hand label (``"Left"`` or ``"Right"``).
        raised: Mapping of finger name (``"Thumb"`` .. ``"Pinky"``) to bool.
    """

    handedness: str
    raised: dict[str, bool]

    @property
    def count(self) -> int:
        """Return the number of raised fingers on this hand (0-5)."""
        return sum(1 for is_up in self.raised.values() if is_up)

    @property
    def raised_names(self) -> list[str]:
        """Return the names of all raised fingers in canonical order."""
        return [name for name, is_up in self.raised.items() if is_up]


@dataclass(frozen=True)
class HoldEvent:
    """Output of ``HoldTracker.update`` for the current frame.

    Attributes:
        value: Current smoothed total finger count (0-10).
        progress: Hold completion ratio in ``[0.0, 1.0]``.
        triggered: ``True`` only on the single frame the hold completes.
    """

    value: int
    progress: float
    triggered: bool


@dataclass
class AppState:
    """Mutable runtime state owned by ``main.py`` and displayed by ``hud.py``.

    Attributes:
        show_skeleton: Whether to draw the 21-point hand skeleton overlay.
        muted: Whether musical tone playback is muted by the user.
        fps: Smoothed frames-per-second measurement.
        running: Main loop control flag.
        sound_available: Whether an audio playback backend is available.
    """

    show_skeleton: bool = True
    muted: bool = False
    fps: float = 0.0
    running: bool = True
    sound_available: bool = True
