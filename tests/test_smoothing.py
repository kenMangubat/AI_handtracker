"""Deterministic tests for per-finger voting and hold-to-play timing."""

import pytest

from finger_counter import config
from finger_counter.datatypes import FingerState, HoldEvent
from finger_counter.smoothing import HandSmoother, HoldTracker


def _hand(side: str, *raised: str) -> FingerState:
    return FingerState(side, {name: name in raised for name in config.FINGER_NAMES})


def test_majority_filters_flicker_then_accepts_a_sustained_change() -> None:
    """A five-frame window switches on the third consecutive changed frame."""
    smoother = HandSmoother(window=5)
    palm = _hand("Left", *config.FINGER_NAMES)
    peace = _hand("Left", "Index", "Middle")
    for _ in range(5):
        smoother.update([palm])

    frames = [peace, palm, palm, palm, palm, peace, peace, peace]
    result = [smoother.update([frame])["Left"] for frame in frames]
    assert result == [palm] * 7 + [peace]


def test_fingers_vote_individually() -> None:
    """Keep the consistently raised finger even if every raw count is two."""
    smoother = HandSmoother(window=3)
    for extra in ("Thumb", "Middle", "Pinky"):
        result = smoother.update([_hand("Right", "Index", extra)])
    assert result == {"Right": _hand("Right", "Index")}


def test_tied_votes_use_the_latest_frame() -> None:
    """Ties can occur before the default window fills."""
    smoother = HandSmoother()
    fist = _hand("Left")
    thumb = _hand("Left", "Thumb")
    smoother.update([fist])
    assert smoother.update([thumb])["Left"] == thumb
    smoother.update([thumb])
    assert smoother.update([fist])["Left"] == fist


def test_hands_keep_separate_histories_across_reordering_and_disappearance() -> None:
    """Discard a missing hand's votes while retaining the other hand's votes."""
    smoother = HandSmoother(window=5)
    left = _hand("Left", "Index")
    right = _hand("Right", "Thumb")
    left_fist, right_fist = _hand("Left"), _hand("Right")
    for _ in range(3):
        smoother.update([left, right])

    assert smoother.update([right_fist, left_fist]) == {"Left": left, "Right": right}
    assert smoother.update([right_fist]) == {"Right": right}
    assert smoother.update([left_fist, right]) == {"Left": left_fist, "Right": right}
    assert smoother.update([]) == {}
    assert smoother.update([right_fist]) == {"Right": right_fist}


def test_smoother_reset_discards_old_votes() -> None:
    """An explicit reset starts a fresh window even for the same hand."""
    smoother = HandSmoother(window=3)
    for _ in range(3):
        smoother.update([_hand("Right", "Ring")])
    smoother.reset()
    assert smoother.update([_hand("Right")]) == {"Right": _hand("Right")}


@pytest.mark.parametrize("invalid", [0, -1])
def test_invalid_settings_are_rejected(invalid: int) -> None:
    """Neither a vote window nor a hold duration can be zero or negative."""
    with pytest.raises(ValueError):
        HandSmoother(window=invalid)
    with pytest.raises(ValueError):
        HoldTracker(hold_seconds=invalid)


@pytest.mark.parametrize("total", range(11))
def test_visible_count_fires_once_at_the_threshold(total: int) -> None:
    """Every total, including a visible fist, triggers on exactly one frame."""
    tracker = HoldTracker()
    duration = config.HOLD_SECONDS
    assert tracker.update(total, True, 0) == HoldEvent(total, 0, False)
    assert tracker.update(total, True, duration / 2) == HoldEvent(total, 0.5, False)
    assert not tracker.update(total, True, duration - 0.001).triggered
    assert tracker.update(total, True, duration) == HoldEvent(total, 1, True)
    assert tracker.update(total, True, duration + 10) == HoldEvent(total, 1, False)


def test_changing_count_restarts_pending_and_completed_holds() -> None:
    """Time spent on a previous count never carries over to a new count."""
    tracker = HoldTracker(hold_seconds=0.5)
    tracker.update(5, True, 0)
    assert tracker.update(3, True, 0.375) == HoldEvent(3, 0, False)
    assert tracker.update(3, True, 0.5) == HoldEvent(3, 0.25, False)
    assert tracker.update(3, True, 0.875).triggered
    assert tracker.update(5, True, 1) == HoldEvent(5, 0, False)
    assert tracker.update(5, True, 1.5) == HoldEvent(5, 1, True)


@pytest.mark.parametrize("previously_fired", [False, True])
def test_no_hands_cancels_the_hold_and_rearms_a_fist(previously_fired: bool) -> None:
    """An empty view stays silent and a returning fist needs a full hold."""
    tracker = HoldTracker(hold_seconds=0.5)
    tracker.update(0, True, 0)
    if previously_fired:
        assert tracker.update(0, True, 0.5).triggered
    assert tracker.update(0, False, 0.75) == HoldEvent(0, 0, False)
    assert tracker.update(0, False, 5) == HoldEvent(0, 0, False)
    assert tracker.update(0, True, 6) == HoldEvent(0, 0, False)
    assert tracker.update(0, True, 6.5).triggered


def test_irregular_frames_trigger_on_first_sample_after_deadline() -> None:
    """Elapsed time controls the hold even when frame intervals vary."""
    tracker = HoldTracker(hold_seconds=0.75)
    tracker.update(7, True, 1)
    assert tracker.update(7, True, 1.5).progress == pytest.approx(2 / 3)
    assert tracker.update(7, True, 1.91) == HoldEvent(7, 1, True)
    assert tracker.update(7, True, 2.03) == HoldEvent(7, 1, False)


def test_explicit_hold_reset_allows_same_count_to_fire_again() -> None:
    """Reset clears both the old deadline and the fired flag."""
    tracker = HoldTracker(hold_seconds=0.5)
    tracker.update(2, True, 0)
    assert tracker.update(2, True, 0.5).triggered
    tracker.reset()
    assert tracker.update(2, True, 1) == HoldEvent(2, 0, False)
    assert tracker.update(2, True, 1.5).triggered


@pytest.mark.parametrize("initially_up", [False, True])
def test_alternating_votes_keep_last_stable_finger(initially_up: bool) -> None:
    """Suppress 3-2 oscillations in both directions without locking the finger."""
    smoother = HandSmoother(window=5)
    fist, thumb = _hand("Left"), _hand("Left", "Thumb")
    initial, changed = (thumb, fist) if initially_up else (fist, thumb)
    for _ in range(5):
        smoother.update([initial])
    for frame in [changed, initial] * 10:
        assert smoother.update([frame])["Left"] == initial
    for _ in range(3):
        result = smoother.update([changed])
    assert result["Left"] == changed


def test_one_frame_window_remains_immediate() -> None:
    """A window of one explicitly disables smoothing."""
    smoother = HandSmoother(window=1)
    for state in [_hand("Right"), _hand("Right", "Thumb")] * 3:
        assert smoother.update([state])["Right"] == state


def test_display_grace_expires_per_hand_without_extending_itself() -> None:
    """The last actual sighting sets the deadline, even over several misses."""
    smoother = HandSmoother()
    left = _hand("Left", "Index")
    right = _hand("Right", "Ring")
    grace = config.TRACKING_GRACE_SECONDS
    both = smoother.update([left, right], now=0)
    assert smoother.update([right], now=grace / 2) == both
    assert smoother.tracking_gap
    assert smoother.update([right], now=grace * 0.9) == both
    assert smoother.update([right], now=grace) == {"Right": right}
    assert not smoother.tracking_gap
    assert smoother.update([], now=grace * 2) == {}
    assert not smoother.tracking_gap


def test_reacquisition_uses_fresh_votes_and_never_duplicates_a_hand() -> None:
    """Only display data survives a dropout. A new label replaces the old one."""
    smoother = HandSmoother()
    left = _hand("Left", "Thumb")
    right = _hand("Right", "Index")
    for i in range(5):
        smoother.update([left], now=i / 32)
    assert smoother.update([], now=5 / 32) == {"Left": left}
    assert smoother.tracking_gap
    assert smoother.update([_hand("Left")], now=6 / 32)["Left"].count == 0
    assert not smoother.tracking_gap
    assert smoother.update([right], now=7 / 32) == {"Right": right}
    assert not smoother.tracking_gap
    smoother.reset()
    assert smoother.update([], now=8 / 32) == {}


@pytest.mark.parametrize("partial", [False, True])
def test_gap_pauses_hold_and_preserves_fired_state(partial: bool) -> None:
    """Missing time cannot earn a tone or re-arm one that already played."""
    tracker = HoldTracker(hold_seconds=0.5)
    tracker.update(4, True, 0)
    before = tracker.update(4, True, 0.46875)
    assert tracker.update(4, partial, 0.5, tracking_gap=True) == before
    assert tracker.update(4, True, 0.53125) == before
    assert tracker.update(4, True, 0.5625) == HoldEvent(4, 1, True)
    paused = tracker.update(4, partial, 0.59375, tracking_gap=True)
    assert paused == HoldEvent(4, 1, False)
    assert tracker.update(4, True, 0.625) == HoldEvent(4, 1, False)
    assert not tracker.update(4, True, 3).triggered


def test_gap_cannot_bridge_a_long_interruption_or_a_different_total() -> None:
    """Restart on late reacquisition even if no frame arrived at the deadline."""
    tracker = HoldTracker(hold_seconds=0.5)
    tracker.update(2, True, 0)
    tracker.update(2, True, 0.375)
    tracker.update(2, False, 0.4, tracking_gap=True)
    assert tracker.update(2, True, 2) == HoldEvent(2, 0, False)
    tracker.update(2, True, 2.375)
    tracker.update(2, False, 2.4, tracking_gap=True)
    assert tracker.update(3, True, 2.45) == HoldEvent(3, 0, False)


def test_removing_a_fist_does_not_replay_an_unchanged_total() -> None:
    """One hand still shows two fingers while the other hand leaves."""
    tracker = HoldTracker(hold_seconds=0.5)
    tracker.update(2, True, 0)
    assert tracker.update(2, True, 0.5).triggered
    tracker.update(2, True, 0.55, tracking_gap=True)
    assert tracker.update(2, True, 0.7) == HoldEvent(2, 1, False)
    assert not tracker.update(2, True, 1.5).triggered
