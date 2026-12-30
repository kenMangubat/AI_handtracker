"""Any-angle finger state logic.

Pure logic module (Layer 3): depends only on ``numpy``, ``config``, and
``datatypes`` (no OpenCV or MediaPipe imports). Uses 3D joint angles and
relative palm distances from metric world landmarks. The visible skeleton
can recover clearly extended fingers when the depth estimate is unreliable.
"""

from collections.abc import Sequence
from math import dist

import numpy as np

from finger_counter import config
from finger_counter.datatypes import FingerState, HandResult, Point3D

_EPSILON: float = 1e-9


def distance(a: Point3D, b: Point3D) -> float:
    """Compute the Euclidean distance between two 3D points."""
    return dist(a, b)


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


def _projected_palm_size(points: Sequence[Point3D]) -> float:
    """Return a scale for a visible palm, or zero for an edge-on projection."""
    wrist = points[config.WRIST_INDEX]
    index = points[config.INDEX_MCP_INDEX]
    pinky = points[config.PINKY_MCP_INDEX]
    size = max(distance(wrist, points[config.MIDDLE_MCP_INDEX]), distance(index, pinky))
    # Magnitude of the cross product is independent of rotation and mirroring.
    area = abs(
        (index[0] - wrist[0]) * (pinky[1] - wrist[1])
        - (index[1] - wrist[1]) * (pinky[0] - wrist[0])
    )
    return size if area >= config.PROJECTED_PALM_MIN_AREA * size**2 else 0.0


def _recover_visible_fingers(hand: HandResult, raised: dict[str, bool]) -> None:
    """Check missed fingers against the skeleton, independent of image depth."""
    # MediaPipe normalizes x by width and y by height. Express both in units
    # of frame height before measuring angles, including on widescreen feeds.
    points = [(x * hand.image_aspect_ratio, y, 0.0) for x, y, _ in hand.landmarks]
    palm = _projected_palm_size(points)
    if palm <= _EPSILON:
        return

    for name, is_up in raised.items():
        if is_up:
            continue
        indices = (
            config.THUMB_INDICES if name == "Thumb" else config.FINGER_INDICES[name]
        )
        base, joint, _, tip = indices
        # A curled finger seen end-on can look straight in projection. Require
        # substantial reach along the whole finger and beyond its first joint.
        reach = distance(points[base], points[tip])
        outer_reach = distance(points[joint], points[tip])
        if reach < palm * config.PROJECTED_FINGER_MIN_REACH:
            continue
        if outer_reach < palm * config.PROJECTED_OUTER_MIN_REACH:
            continue
        raised[name] = (
            _is_thumb_raised(points)
            if name == "Thumb"
            else _is_finger_raised(points, indices)
        )


def evaluate(hand: HandResult) -> FingerState:
    """Prefer metric 3D, then recover clearly extended fingers in the image."""
    if len(hand.world_landmarks) == config.LANDMARK_COUNT:
        raised = fingers_raised(hand.world_landmarks)
    else:
        raised = dict.fromkeys(config.FINGER_NAMES, False)

    if not all(raised.values()) and len(hand.landmarks) == config.LANDMARK_COUNT:
        _recover_visible_fingers(hand, raised)
    return FingerState(handedness=hand.handedness, raised=raised)
