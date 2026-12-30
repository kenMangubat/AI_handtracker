"""Exercise the real smoothing, hold timer and mute shortcut in the app loop."""

from unittest.mock import Mock, call

import pytest

import main
from finger_counter import config
from finger_counter.datatypes import FingerState


def test_playback_follows_smoothed_total_and_mute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A brief miscount leaves the hold intact, and muted holds stay silent."""
    palm = FingerState("Left", dict.fromkeys(config.FINGER_NAMES, True))
    fist = FingerState("Left", dict.fromkeys(config.FINGER_NAMES, False))
    peace = FingerState(
        "Right", {name: name in ("Index", "Middle") for name in config.FINGER_NAMES}
    )
    both = [palm, peace]
    # Each key takes effect after the current frame. A one-frame drop from
    # seven to two must not delay the first trigger or change the tone.
    frames = [
        # time, raw states, key, expected displayed total
        (0.000, both, -1, 7),
        (0.125, both, -1, 7),
        (0.250, both, -1, 7),
        (0.375, [fist, peace], -1, 7),
        (0.500, both, -1, 7),
        (0.53125, [], -1, 7),
        (0.56250, both, -1, 7),
        (0.750, both, ord("m"), 7),
        (1.000, [peace], -1, 2),
        (1.500, [peace], ord("m"), 2),
        (1.750, [peace], -1, 2),
        (2.000, [], -1, 0),
        (2.750, [], -1, 0),
        (3.000, [fist], -1, 0),
        (3.500, [fist], ord("q"), 0),
    ]

    # Inject raw finger states at the boundary just before smoothing.
    tracker = Mock()
    tracker.detect.side_effect = [states for _, states, _, _ in frames]
    monkeypatch.setattr(main, "HandTracker", lambda: tracker)
    monkeypatch.setattr(main, "finger_logic", Mock(evaluate=lambda state: state))
    monkeypatch.setattr(main, "Camera", lambda: Mock(width=640, height=480))
    player = Mock(available=True)
    monkeypatch.setattr(main, "TonePlayer", lambda: player)
    clock = Mock()
    clock.monotonic.side_effect = [0.0] + [t for t, *_ in frames]
    monkeypatch.setattr(main, "time", clock)
    window = Mock()
    window.getWindowProperty.return_value = 1
    window.waitKey.side_effect = [key for _, _, key, _ in frames]
    monkeypatch.setattr(main, "cv2", window)
    hud = Mock()
    monkeypatch.setattr(main, "hud", hud)

    assert main.main() == 0
    draws = hud.draw.call_args_list
    assert [draw.kwargs["total"] for draw in draws] == [row[3] for row in frames]
    # Retain the count through the short gap without inventing skeletons
    # or restarting a completed hold when the hands return.
    gap, resumed = draws[5:7]
    assert gap.kwargs["hands"] == []
    assert gap.kwargs["hold"].progress == resumed.kwargs["hold"].progress == 1
    triggers = [
        (t, draw.kwargs["total"])
        for (t, *_), draw in zip(frames, draws)
        if draw.kwargs["hold"].triggered
    ]
    assert triggers == [(0.5, 7), (1.5, 2), (3.5, 0)]
    assert player.play.call_args_list == [call(7), call(0)]
