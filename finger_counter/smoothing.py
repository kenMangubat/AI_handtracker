"""Flicker smoothing and hold-to-trigger timing.

Pure logic module (Layer 3): depends only on Python stdlib, ``config``, and
``datatypes`` (no OpenCV, MediaPipe, or wall-clock calls). Timestamps are
passed into ``HoldTracker.update`` so the state machine can be unit-tested
deterministically without sleeping.
"""

from collections import deque
from collections.abc import Sequence

from finger_counter import config
from finger_counter.datatypes import FingerState, HoldEvent


class HandSmoother:
    """Per-hand majority-vote smoother over a rolling frame window.

    Smooths each finger's raised/folded boolean independently over the last
    ``window`` frames. When a hand disappears from the frame, its history is
    cleared immediately so stale frames never bleed into future detections.
    """

    def __init__(self, window: int = config.SMOOTHING_WINDOW) -> None:
        """Initialize the smoother.

        Args:
            window: Number of recent frames used for majority voting (>= 1).

        Raises:
            ValueError: If ``window`` is less than 1.
        """
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}.")
        self._window = window
        self._history: dict[str, deque[dict[str, bool]]] = {}

    def update(self, states: Sequence[FingerState]) -> dict[str, FingerState]:
        """Update frame history with current detections and return smoothed states.

        Args:
            states: Raw ``FingerState`` objects for hands detected in this frame.

        Returns:
            Mapping from handedness (``"Left"`` / ``"Right"``) to smoothed
            ``FingerState`` for currently visible hands only.
        """
        visible = {state.handedness: state for state in states}

        # Clear history for any hand no longer visible.
        for label in list(self._history.keys()):
            if label not in visible:
                del self._history[label]

        smoothed: dict[str, FingerState] = {}
        ordered_labels = [
            label for label in config.HAND_LABELS if label in visible
        ] + [
            label for label in visible if label not in config.HAND_LABELS
        ]

        for label in ordered_labels:
            state = visible[label]
            history = self._history.setdefault(label, deque(maxlen=self._window))
            history.append(dict(state.raised))

            total_frames = len(history)
            voted: dict[str, bool] = {}
            for finger in config.FINGER_NAMES:
                true_votes = sum(1 for frame_map in history if frame_map.get(finger, False))
                if true_votes * 2 > total_frames:
                    voted[finger] = True
                elif true_votes * 2 < total_frames:
                    voted[finger] = False
                else:
                    # Break exact ties (only on even buffer sizes) with the latest frame.
                    voted[finger] = history[-1].get(finger, False)

            smoothed[label] = FingerState(handedness=label, raised=voted)

        return smoothed

    def reset(self) -> None:
        """Clear all stored per-hand frame histories."""
        self._history.clear()


class HoldTracker:
    """Tracks whether the smoothed finger total is held steady for ``hold_seconds``.

    State machine (see ``docs/ARCHITECTURE.md`` §6.2):
    - **Idle**: No hands visible. Never triggers (prevents playing tone 0 when
      the user steps away).
    - **Holding**: Hands visible and total has remained unchanged for less than
      ``hold_seconds``. ``progress`` ramps from ``0.0`` to ``1.0``.
    - **Fired**: Hold reached ``hold_seconds``. Emits ``triggered=True`` on the
      exact transition frame, then stays armed-off until the total changes or
      hands leave the frame.
    """

    def __init__(self, hold_seconds: float = config.HOLD_SECONDS) -> None:
        """Initialize the hold tracker.

        Args:
            hold_seconds: Duration in seconds a count must be held (> 0).

        Raises:
            ValueError: If ``hold_seconds`` is not positive.
        """
        if hold_seconds <= 0.0:
            raise ValueError(f"hold_seconds must be > 0, got {hold_seconds}.")
        self._hold_seconds = hold_seconds
        self._value: int | None = None
        self._start_time: float | None = None
        self._fired: bool = False

    def update(self, total: int, hands_visible: bool, now: float) -> HoldEvent:
        """Advance the hold state machine with the current frame's total.

        Args:
            total: Smoothed total finger count across visible hands (0-10).
            hands_visible: ``True`` if at least one hand is currently detected.
            now: Monotonic timestamp in seconds.

        Returns:
            ``HoldEvent`` describing the current value, hold progress, and
            whether a tone should trigger on this frame.
        """
        if not hands_visible:
            self.reset()
            return HoldEvent(value=total, progress=0.0, triggered=False)

        if self._value != total or self._start_time is None:
            self._value = total
            self._start_time = now
            self._fired = False
            return HoldEvent(value=total, progress=0.0, triggered=False)

        if self._fired:
            return HoldEvent(value=total, progress=1.0, triggered=False)

        elapsed = max(0.0, now - self._start_time)
        progress = min(elapsed / self._hold_seconds, 1.0)
        if elapsed >= self._hold_seconds:
            self._fired = True
            return HoldEvent(value=total, progress=1.0, triggered=True)

        return HoldEvent(value=total, progress=progress, triggered=False)

    def reset(self) -> None:
        """Reset tracker back to the Idle state."""
        self._value = None
        self._start_time = None
        self._fired = False
