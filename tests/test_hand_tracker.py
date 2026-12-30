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


def _tracked_labels(frames):
    """Run timestamped label and palm-position pairs through the adapter."""
    detector = Mock()
    frame = np.zeros((100, 100, 3), np.uint8)
    labels = []
    with (
        patch.object(config, "SWAP_HANDEDNESS", False),
        patch.object(hand_tracker, "ensure_model", return_value=config.MODEL_PATH),
        patch.object(
            hand_tracker.HandLandmarker, "create_from_options", return_value=detector
        ),
        hand_tracker.HandTracker() as tracker,
    ):
        for timestamp, detections in frames:
            landmarks = []
            categories = []
            for label, x in detections:
                points = [SimpleNamespace(x=x, y=0.6, z=0)] * config.LANDMARK_COUNT
                points[config.MIDDLE_MCP_INDEX] = SimpleNamespace(x=x, y=0.4, z=0)
                landmarks.append(points)
                categories.append([SimpleNamespace(category_name=label, score=0.9)])
            detector.detect_for_video.return_value = SimpleNamespace(
                hand_landmarks=landmarks, hand_world_landmarks=[], handedness=categories
            )
            labels.append([hand.handedness for hand in tracker.detect(frame, timestamp)])
    return labels


def test_nearby_label_glitch_is_ignored_but_repeated_change_is_accepted():
    """Brief flicker is rejected without permanently locking in a wrong label."""
    labels = _tracked_labels([
        (0, [("Left", 0.3)]),
        (33, [("Right", 0.31)]),
        (66, [("Left", 0.32)]),
        (99, [("Right", 0.33)]),
        (132, [("Right", 0.34)]),
    ])
    assert labels == [["Left"], ["Left"], ["Left"], ["Left"], ["Right"]]


def test_distant_or_expired_palms_start_with_fresh_labels():
    """Different hands and long absences must not inherit the last label."""
    labels = _tracked_labels([
        (0, [("Left", 0.2)]),
        (33, [("Right", 0.8)]),
        (66, []),
        (500, [("Left", 0.8)]),
    ])
    assert labels == [["Left"], ["Right"], [], ["Left"]]


def test_two_hand_matching_uses_position_across_detection_order_changes():
    """Correct a simultaneous label flip without relying on detection order."""
    labels = _tracked_labels([
        (0, [("Left", 0.8), ("Right", 0.2)]),
        (33, [("Left", 0.2), ("Right", 0.8)]),
        (66, [("Left", 0.8), ("Right", 0.2)]),
    ])
    assert labels == [["Left", "Right"], ["Right", "Left"], ["Left", "Right"]]


def test_overlapping_palms_do_not_force_an_identity_match():
    """Ambiguous spatial matches leave the detector's distinct labels intact."""
    labels = _tracked_labels([
        (0, [("Left", 0.49), ("Right", 0.51)]),
        (33, [("Right", 0.49), ("Left", 0.51)]),
    ])
    assert labels[1] == ["Right", "Left"]
