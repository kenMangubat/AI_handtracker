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
    ``window`` frames. A missing hand immediately loses its votes. With
    timestamps, its last display state can bridge a brief tracking gap.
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
        self._display: dict[str, FingerState] = {}
        self._last_seen: dict[str, float] = {}

    @property
    def tracking_gap(self) -> bool:
        """Whether any displayed hand lacks a current detection."""
        return len(self._display) > len(self._history)

    def update(
        self, states: Sequence[FingerState], *, now: float | None = None
    ) -> dict[str, FingerState]:
        """Update frame history with current detections and return smoothed states.

        Args:
            states: Raw ``FingerState`` objects for hands detected in this frame.
            now: Monotonic seconds. Omit to remove missing hands immediately.

        Returns:
            Smoothed display states by hand. Check ``tracking_gap`` before
            advancing a hold when using timed updates.
        """
        visible = {state.handedness: state for state in states}

        smoothed: dict[str, FingerState] = {}
        # A newly seen label may replace the old one. Never duplicate a
        # single hand by carrying its old label across that transition.
        new_labels = visible.keys() - self._display.keys()
        for label in self._display.keys() - visible.keys():
            self._history.pop(label, None)
            last = self._last_seen.get(label)
            if (
                not new_labels
                and now is not None
                and last is not None
                and now < last + config.TRACKING_GRACE_SECONDS
            ):
                smoothed[label] = self._display[label]
            else:
                self._last_seen.pop(label, None)

        if now is None:
            self._last_seen.clear()
        for label, state in visible.items():
            if now is not None:
                self._last_seen[label] = now
            history = self._history.setdefault(label, deque(maxlen=self._window))
            full = len(history) == self._window
            history.append(dict(state.raised))

            total_frames = len(history)
            voted: dict[str, bool] = {}
            for finger in config.FINGER_NAMES:
                true_votes = sum(frame.get(finger, False) for frame in history)
                margin = 2 * true_votes - total_frames
                latest = history[-1].get(finger, False)
                # A 3-2 vote can alternate forever. Accept a narrow change
                # only when the two newest readings support the majority.
                vote = latest if margin == 0 else margin > 0
                if full and total_frames > 1 and abs(margin) == 1:
                    previous = history[-2].get(finger, False)
                    if previous != vote or latest != vote:
                        vote = self._display[label].raised[finger]
                voted[finger] = vote

            smoothed[label] = FingerState(handedness=label, raised=voted)

        self._display = smoothed
        return {label: smoothed[label] for label in sorted(smoothed)}

    def reset(self) -> None:
        """Clear all stored per-hand frame histories."""
        self._history.clear()
        self._display.clear()
        self._last_seen.clear()


class HoldTracker:
    """Tracks whether the smoothed finger total is held steady for ``hold_seconds``.

    State machine (see ``docs/ARCHITECTURE.md`` §6.2):
    - **Idle**: No tracked hands. Never triggers (prevents playing tone 0 when
      the user steps away).
    - **Holding**: Hands visible and total has remained unchanged for less than
      ``hold_seconds``. ``progress`` ramps from ``0.0`` to ``1.0``.
    - **Fired**: Hold reached ``hold_seconds``. Emits ``triggered=True`` on the
      exact transition frame, then stays armed-off until the total changes or
      hands leave the frame.
    - **Paused**: Brief detection gaps freeze progress and suppress playback.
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
        self.reset()

    def update(
        self, total: int, hands_visible: bool, now: float, *, tracking_gap: bool = False
    ) -> HoldEvent:
        """Advance the hold state machine with the current frame's total.

        Args:
            total: Smoothed total finger count across visible hands (0-10).
            hands_visible: ``True`` if at least one hand is currently detected.
            now: Monotonic timestamp in seconds.
            tracking_gap: A displayed hand is temporarily unconfirmed.

        Returns:
            ``HoldEvent`` describing the current value, hold progress, and
            whether a tone should trigger on this frame.
        """
        if tracking_gap or self._paused:
            # Only fully observed intervals count toward the deadline.
            # Losing just a closed fist leaves the other hand's total intact.
            self._lost_all |= not hands_visible
            expired = now >= self._last_confirmed + config.TRACKING_GRACE_SECONDS
            if self._value != total or (self._lost_all and expired):
                self.reset()
                if tracking_gap:
                    return HoldEvent(total, 0.0, False)
            elif tracking_gap:
                self._paused = True
                elapsed = max(0.0, self._last_confirmed - self._start_time)
                return HoldEvent(total, min(1.0, elapsed / self._hold_seconds), False)
            else:
                self._start_time += now - self._last_confirmed
                self._paused = False
                self._lost_all = False

        if not hands_visible:
            self.reset()
            return HoldEvent(value=total, progress=0.0, triggered=False)

        self._last_confirmed = now
        if self._value != total:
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
        self._value: int | None = None
        self._start_time = 0.0
        self._fired = False
        self._last_confirmed = 0.0
        self._paused = False
        self._lost_all = False
