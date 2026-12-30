"""Any-angle finger state logic.

Pure logic module (Layer 3): depends only on ``numpy``, ``config``, and
``datatypes`` (no OpenCV or MediaPipe imports). Uses 3D joint angles and
relative palm distances from metric world landmarks so counting stays accurate
whether a hand is upright, tilted, sideways, or upside down.
"""

from collections.abc import Sequence

import numpy as np

from finger_counter import config
from finger_counter.datatypes import FingerState, HandResult, Point3D

_EPSILON: float = 1e-9


def distance(a: Point3D, b: Point3D) -> float:
    """Compute the Euclidean distance between two 3D points."""
    vec = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(vec))


def angle(a: Point3D, b: Point3D, c: Point3D) -> float:
    """Compute the angle in degrees at vertex ``b`` between ``b->a`` and ``b->c``.

    A straight joint returns ``180.0`` degrees; a completely folded joint
    approaches ``0.0`` degrees. Returns ``0.0`` if either vector has zero length.
    """
    ba = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    bc = np.asarray(c, dtype=np.float64) - np.asarray(b, dtype=np.float64)

    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba <= _EPSILON or norm_bc <= _EPSILON:
        return 0.0

    cosine = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _is_thumb_raised(world_landmarks: Sequence[Point3D]) -> bool:
    """Return ``True`` if the thumb is straight and extended away from the palm."""
    cmc, mcp, ip, tip = config.THUMB_INDICES
    index_mcp = config.INDEX_MCP_INDEX
    pinky_mcp = config.PINKY_MCP_INDEX

    mcp_angle = angle(world_landmarks[cmc], world_landmarks[mcp], world_landmarks[ip])
    ip_angle = angle(world_landmarks[mcp], world_landmarks[ip], world_landmarks[tip])
    is_straight = (
        mcp_angle > config.THUMB_STRAIGHT_ANGLE
        and ip_angle > config.THUMB_STRAIGHT_ANGLE_IP
    )

    tip_to_index = distance(world_landmarks[tip], world_landmarks[index_mcp])
    ip_to_index = distance(world_landmarks[ip], world_landmarks[index_mcp])
    tip_to_pinky = distance(world_landmarks[tip], world_landmarks[pinky_mcp])
    palm_width = distance(world_landmarks[index_mcp], world_landmarks[pinky_mcp])

    is_away_from_palm = (
        tip_to_index > ip_to_index * config.THUMB_EXTEND_RATIO
        and tip_to_pinky > palm_width * config.THUMB_PALM_RATIO
    )
    return is_straight and is_away_from_palm


def _is_finger_raised(
    world_landmarks: Sequence[Point3D],
    indices: tuple[int, int, int, int],
) -> bool:
    """Return ``True`` if a non-thumb finger is straight and extended from the wrist."""
    mcp, pip, dip, tip = indices
    wrist = config.WRIST_INDEX

    pip_angle = angle(world_landmarks[mcp], world_landmarks[pip], world_landmarks[dip])
    dip_angle = angle(world_landmarks[pip], world_landmarks[dip], world_landmarks[tip])
    is_straight = (
        pip_angle > config.FINGER_STRAIGHT_ANGLE
        and dip_angle > config.FINGER_STRAIGHT_ANGLE_DIP
    )

    wrist_to_tip = distance(world_landmarks[wrist], world_landmarks[tip])
    wrist_to_pip = distance(world_landmarks[wrist], world_landmarks[pip])
    is_extended = wrist_to_tip > wrist_to_pip * config.FINGER_EXTEND_RATIO
    return is_straight and is_extended


def fingers_raised(world_landmarks: Sequence[Point3D]) -> dict[str, bool]:
    """Determine which of the five fingers are raised from 21 3D hand landmarks.

    Args:
        world_landmarks: Sequence of 21 ``(x, y, z)`` points in MediaPipe order.

    Returns:
        Dictionary mapping each canonical finger name in ``config.FINGER_NAMES``
        to ``True`` (raised) or ``False`` (folded).

    Raises:
        ValueError: If ``world_landmarks`` does not contain exactly 21 points.
    """
    if len(world_landmarks) != config.LANDMARK_COUNT:
        raise ValueError(
            f"Expected {config.LANDMARK_COUNT} landmarks, got {len(world_landmarks)}."
        )

    result: dict[str, bool] = {"Thumb": _is_thumb_raised(world_landmarks)}
    for name, indices in config.FINGER_INDICES.items():
        result[name] = _is_finger_raised(world_landmarks, indices)
    return result


def evaluate(hand: HandResult) -> FingerState:
    """Evaluate a detected hand and return its ``FingerState``.

    Uses metric 3D ``world_landmarks`` for rotation-invariant geometry math.
    """
    landmarks = hand.world_landmarks if hand.world_landmarks else hand.landmarks
    return FingerState(
        handedness=hand.handedness,
        raised=fingers_raised(landmarks),
    )
