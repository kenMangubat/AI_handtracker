"""Check the mirror and label boundary without opening a camera or model."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from finger_counter import config, hand_tracker
from finger_counter.camera import Camera


def _detect(labels, frame):
    """Feed known classifications through the tracker adapter."""
    points = [SimpleNamespace(x=0.2, y=0.4, z=0.0)] * config.LANDMARK_COUNT
    detector = Mock()
    detector.detect_for_video.return_value = SimpleNamespace(
        hand_landmarks=[points for _ in labels],
        hand_world_landmarks=[],
        handedness=[
            [SimpleNamespace(category_name=name, score=score)] for name, score in labels
        ],
    )
    with (
        patch.object(hand_tracker, "ensure_model", return_value=config.MODEL_PATH),
        patch.object(
            hand_tracker.HandLandmarker, "create_from_options", return_value=detector
        ),
        hand_tracker.HandTracker() as tracker,
    ):
        hands = tracker.detect(frame, 1)
    # Inference must see the same orientation as the displayed BGR frame.
    image = detector.detect_for_video.call_args.args[0]
    np.testing.assert_array_equal(image.numpy_view(), frame[:, :, ::-1])
    return hands


@pytest.mark.parametrize("source,expected", [("Left", "Right"), ("Right", "Left")])
def test_one_mirror_and_label_correction(monkeypatch, source, expected):
    """Correct the label without reversing the camera view a second time."""
    monkeypatch.setattr(config, "SWAP_HANDEDNESS", True)
    raw = np.arange(4 * 7 * 3, dtype=np.uint8).reshape(4, 7, 3)
    capture = Mock()
    capture.read.return_value = (True, raw)
    with (
        patch.object(Camera, "_open_capture", return_value=capture),
        Camera() as camera,
    ):
        frame = camera.read()
    np.testing.assert_array_equal(frame, raw[:, ::-1])
    (hand,) = _detect([(source, 0.99)], frame)
    assert hand.handedness == expected
    assert hand.image_aspect_ratio == 7 / 4
    assert hand.world_landmarks == []
    assert hand.landmarks[0] == (0.2, 0.4, 0.0)


def test_duplicate_labels_keep_stronger_match(monkeypatch):
    """Both labels and aspect ratios survive duplicate resolution."""
    monkeypatch.setattr(config, "SWAP_HANDEDNESS", True)
    hands = _detect([("Left", 0.6), ("Left", 0.9)], np.zeros((9, 16, 3), np.uint8))
    assert [hand.handedness for hand in hands] == ["Left", "Right"]
    assert all(hand.image_aspect_ratio == 16 / 9 for hand in hands)


def test_label_correction_can_be_disabled(monkeypatch):
    """Other cameras can keep the original model labels."""
    monkeypatch.setattr(config, "SWAP_HANDEDNESS", False)
    hands = _detect([("Left", 0.9), ("Right", 0.9)], np.zeros((9, 16, 3), np.uint8))
    assert [hand.handedness for hand in hands] == ["Left", "Right"]
