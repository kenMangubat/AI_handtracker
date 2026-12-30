"""Check the scoring rules without a camera."""

from finger_counter import config
from finger_counter.datatypes import FingerState, HandResult
from tests.live_accuracy import Score, Trial, TrialClock, trials


def test_guided_coverage() -> None:
    """Both sides get checked independently and all four views include 0-10."""
    checks = trials()
    assert [trial.target for trial in checks[:2]] == [{"Left": 5}, {"Right": 5}]
    views = {step.view for step in checks[2:]}
    assert len(views) == 4
    for view in views:
        totals = [sum(step.target.values()) for step in checks if step.view == view]
        assert totals == list(range(11))


def test_missing_hand_never_scores_as_a_fist() -> None:
    """The HUD may retain zero fingers during a gap. Require a real detection."""
    score = Score()
    fist = FingerState("Right", dict.fromkeys(config.FINGER_NAMES, False))
    step = Trial("Palm", {"Right": 0})
    score.add(step, [], {"Right": fist})
    assert score.count_ok == score.exact == 0
    assert score.errors["missing hand"] == 1
    score.add(step, [HandResult("Right", 1, [], [])], {"Right": fist})
    assert score.frames == 2
    assert score.count_ok == score.labels_ok == score.exact == 1


def test_correct_total_does_not_hide_incorrect_finger_or_side() -> None:
    """Separate raw labels, smoothed totals, and exact gestures."""
    score = Score()
    trial = Trial("Palm", {"Left": 1})
    for side in ("Left", "Right"):
        thumb = FingerState(side, {"Thumb": True})
        score.add(trial, [HandResult(side, 1, [], [])], {side: thumb})
    assert score.count_ok == 2
    assert score.labels_ok == 1
    assert score.exact == 0
    assert score.errors == {"Left extra Thumb": 1, "Left missed Index": 1, "wrong side": 1}


def test_measurement_waits_for_hands_but_does_not_filter_later_misses() -> None:
    """Preparation can take longer than the countdown and never scores by itself."""
    clock = TrialClock(start=10)
    clock.update(5, True)
    clock.update(11, True)
    clock.update(14, False)
    clock.update(20, True)
    assert clock.measuring is None
    clock.update(21, True)
    assert clock.measuring == 21
    clock.update(21.5, False)
    assert clock.measuring == 21
