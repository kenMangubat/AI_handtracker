"""MediaPipe Hand Landmarker wrapper.

I/O layer module (Layer 2) and the **only** module permitted to import
``mediapipe``. Handles automatic model download, runs ``HandLandmarker`` in
``RunningMode.VIDEO``, resolves duplicate handedness labels, and converts
MediaPipe results into plain ``HandResult`` dataclasses.
"""

from dataclasses import replace
from math import dist
from pathlib import Path
from types import TracebackType
import urllib.error
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
import numpy as np

from finger_counter import config
from finger_counter.datatypes import HandResult, Point3D


class ModelDownloadError(RuntimeError):
    """Raised when the MediaPipe hand landmarker model cannot be downloaded."""


def ensure_model(
    model_path: Path = config.MODEL_PATH,
    model_url: str = config.MODEL_URL,
    timeout: float = config.MODEL_DOWNLOAD_TIMEOUT,
) -> Path:
    """Ensure the MediaPipe ``.task`` model exists on disk, downloading if needed.

    Args:
        model_path: Local destination path for ``hand_landmarker.task``.
        model_url: Remote HTTPS URL to download the model from.
        timeout: Network timeout in seconds.

    Returns:
        Path to the verified local model file.

    Raises:
        ModelDownloadError: If the download fails or produces an empty file.
    """
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(f"{model_path.suffix}.tmp")

    try:
        with urllib.request.urlopen(model_url, timeout=timeout) as response:
            data = response.read()
        if not data:
            raise ModelDownloadError("Downloaded model file is empty.")
        tmp_path.write_bytes(data)
        tmp_path.replace(model_path)
    except (urllib.error.URLError, OSError, ModelDownloadError) as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"Failed to download MediaPipe hand model: {exc}\n"
            f"Please download it manually from:\n  {model_url}\n"
            f"and save it to:\n  {model_path}"
        ) from exc

    return model_path


def _opposite_hand(label: str) -> str:
    """Return the opposite hand label for ``"Left"`` / ``"Right"``."""
    return "Right" if label == "Left" else "Left"


def _resolve_duplicate_handedness(results: list[HandResult]) -> list[HandResult]:
    """Deduplicate identical handedness labels when two hands are detected.

    MediaPipe occasionally assigns the same label (e.g., two ``"Left"`` hands)
    to both hands. Keep the label with higher confidence and flip the other.
    """
    if len(results) != 2 or results[0].handedness != results[1].handedness:
        return results

    keep_idx = 0 if results[0].score >= results[1].score else 1
    flip_idx = 1 - keep_idx
    flipped = results[flip_idx]
    updated = list(results)
    updated[flip_idx] = replace(flipped, handedness=_opposite_hand(flipped.handedness))
    return updated


def _palm_center(hand: HandResult) -> tuple[float, float]:
    """Locate the palm in frame-height units without using fingertip positions."""
    wrist = hand.landmarks[config.WRIST_INDEX]
    middle = hand.landmarks[config.MIDDLE_MCP_INDEX]
    return (
        (wrist[0] + middle[0]) * hand.image_aspect_ratio / 2,
        (wrist[1] + middle[1]) / 2,
    )


def _nearby_hand(hand: HandResult, previous: list[HandResult]) -> str | None:
    """Match only an unambiguous nearby palm, never a fixed screen side."""
    center = _palm_center(hand)
    wrist = hand.landmarks[config.WRIST_INDEX]
    base = (wrist[0] * hand.image_aspect_ratio, wrist[1])
    radius = 2 * dist(center, base) * config.LABEL_MATCH_PALM_FRACTION
    matches = [
        old.handedness for old in previous if dist(center, _palm_center(old)) < radius
    ]
    return matches[0] if len(matches) == 1 else None


class HandTracker:
    """Tracks up to two hands in mirrored video frames using MediaPipe Tasks."""

    def __init__(
        self,
        model_path: Path = config.MODEL_PATH,
        num_hands: int = config.NUM_HANDS,
        min_detection_confidence: float = config.MIN_HAND_DETECTION_CONFIDENCE,
        min_presence_confidence: float = config.MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = config.MIN_TRACKING_CONFIDENCE,
    ) -> None:
        """Initialize the MediaPipe ``HandLandmarker`` in ``VIDEO`` mode.

        Args:
            model_path: Path to ``hand_landmarker.task`` (auto-downloaded if absent).
            num_hands: Maximum number of hands to track (default 2).
            min_detection_confidence: Palm detection threshold.
            min_presence_confidence: Hand presence threshold.
            min_tracking_confidence: Landmark tracking threshold.
        """
        resolved_model = ensure_model(model_path=model_path)
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._last_timestamp_ms: int = -1
        self._previous_hands: list[HandResult] = []
        self._previous_time_ms = -1
        self._pending_switches: set[str] = set()

    def _stabilize_labels(
        self, hands: list[HandResult], timestamp_ms: int
    ) -> list[HandResult]:
        """Defer a nearby label change for one frame, then accept it if repeated."""
        if not hands:
            return []

        pending: set[str] = set()
        stable = []
        elapsed_ms = timestamp_ms - self._previous_time_ms
        recent = elapsed_ms < config.TRACKING_GRACE_SECONDS * 1000
        for hand in hands:
            old = _nearby_hand(hand, self._previous_hands) if recent else None
            if old and old != hand.handedness and old not in self._pending_switches:
                pending.add(old)
                hand = replace(hand, handedness=old)
            stable.append(hand)

        # Never assign a previous identity to two current detections.
        if len({hand.handedness for hand in stable}) != len(hands):
            stable = hands
            pending.clear()

        self._previous_hands = stable
        self._previous_time_ms = timestamp_ms
        self._pending_switches = pending
        return stable

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[HandResult]:
        """Run hand landmark detection on an already-mirrored BGR frame.

        Note:
            The camera has already mirrored the image. Apply the configured
            label correction once, before resolving duplicates and smoothing.

        Args:
            frame_bgr: Mirrored BGR image from OpenCV.
            timestamp_ms: Monotonic timestamp in milliseconds.

        Returns:
            List of 0 to ``num_hands`` plain ``HandResult`` objects.
        """
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        raw = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not raw.hand_landmarks:
            return []

        results: list[HandResult] = []
        world_sets = raw.hand_world_landmarks or []
        handedness_sets = raw.handedness or []
        height, width = frame_bgr.shape[:2]

        for idx, norm_landmarks in enumerate(raw.hand_landmarks):
            if len(norm_landmarks) != config.LANDMARK_COUNT:
                continue
            landmarks: list[Point3D] = [
                (float(lm.x), float(lm.y), float(lm.z)) for lm in norm_landmarks
            ]
            world_landmarks: list[Point3D] = []
            if idx < len(world_sets) and len(world_sets[idx]) == config.LANDMARK_COUNT:
                world_landmarks = [
                    (float(lm.x), float(lm.y), float(lm.z)) for lm in world_sets[idx]
                ]

            if idx < len(handedness_sets) and handedness_sets[idx]:
                category = handedness_sets[idx][0]
                label = str(category.category_name)
                if config.SWAP_HANDEDNESS and label in config.HAND_LABELS:
                    label = _opposite_hand(label)
                score = float(category.score)
            else:
                label = config.HAND_LABELS[idx % len(config.HAND_LABELS)]
                score = 0.0

            results.append(
                HandResult(
                    handedness=label,
                    score=score,
                    landmarks=landmarks,
                    world_landmarks=world_landmarks,
                    image_aspect_ratio=width / height,
                )
            )

        unique = _resolve_duplicate_handedness(results)
        return self._stabilize_labels(unique, timestamp_ms)

    def close(self) -> None:
        """Release MediaPipe landmarker resources."""
        if self._landmarker is not None:
            self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
