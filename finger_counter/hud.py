"""On-screen overlay (HUD) drawn with OpenCV.

I/O layer module (Layer 2): draws the 21-point hand skeleton (using its own
bone connection list, with no dependency on MediaPipe drawing utilities),
per-hand labels, semi-transparent counter panel, hold progress bar, and bottom
status strip. Stateless: all drawing happens in place on the provided frame.
"""

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from finger_counter import config
from finger_counter.datatypes import AppState, FingerState, HandResult, HoldEvent

# MediaPipe 21-landmark hand bone topology
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    # Thumb
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    # Index
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    # Middle
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    # Ring
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    # Pinky & palm base
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _hand_color(handedness: str) -> tuple[int, int, int]:
    """Return the BGR accent color assigned to ``Left`` or ``Right``."""
    if handedness == "Left":
        return config.COLOR_LEFT_HAND
    return config.COLOR_RIGHT_HAND


def _blend_rect(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    """Draw a semi-transparent filled rectangle in place onto ``frame``."""
    height, width = frame.shape[:2]
    rx1 = max(0, min(width, x1))
    ry1 = max(0, min(height, y1))
    rx2 = max(0, min(width, x2))
    ry2 = max(0, min(height, y2))
    if rx2 <= rx1 or ry2 <= ry1:
        return

    roi = frame[ry1:ry2, rx1:rx2]
    overlay = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _draw_skeleton(
    frame: np.ndarray,
    hands: Sequence[HandResult],
    states: Mapping[str, FingerState],
) -> None:
    """Draw bone lines, joint dots, raised fingertips, and wrist labels."""
    height, width = frame.shape[:2]

    for hand in hands:
        if len(hand.landmarks) < config.LANDMARK_COUNT:
            continue

        color = _hand_color(hand.handedness)
        points = [
            (int(round(lm[0] * width)), int(round(lm[1] * height)))
            for lm in hand.landmarks
        ]

        # Bone connections
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                frame,
                points[start_idx],
                points[end_idx],
                color,
                config.SKELETON_LINE_THICKNESS,
                cv2.LINE_AA,
            )

        # Landmark joints
        for px, py in points:
            cv2.circle(
                frame,
                (px, py),
                config.LANDMARK_RADIUS,
                config.COLOR_JOINT,
                -1,
                cv2.LINE_AA,
            )
            cv2.circle(
                frame,
                (px, py),
                config.LANDMARK_RADIUS,
                color,
                1,
                cv2.LINE_AA,
            )

        # Highlight raised fingertips
        state = states.get(hand.handedness)
        if state is not None:
            for finger_name in state.raised_names:
                tip_idx = config.FINGERTIP_INDICES.get(finger_name)
                if tip_idx is not None and tip_idx < len(points):
                    cv2.circle(
                        frame,
                        points[tip_idx],
                        config.RAISED_TIP_RADIUS,
                        config.COLOR_RAISED_TIP,
                        -1,
                        cv2.LINE_AA,
                    )
                    cv2.circle(
                        frame,
                        points[tip_idx],
                        config.RAISED_TIP_RADIUS,
                        config.COLOR_PANEL_BG,
                        1,
                        cv2.LINE_AA,
                    )

        # Hand label near wrist
        wrist_x, wrist_y = points[config.WRIST_INDEX]
        label_pos = (
            max(8, min(width - 70, wrist_x - 24)),
            min(height - config.STATUS_BAR_HEIGHT - 8, wrist_y + config.WRIST_LABEL_OFFSET_Y),
        )
        cv2.putText(
            frame,
            hand.handedness,
            (label_pos[0] + 1, label_pos[1] + 1),
            _FONT,
            config.FONT_SCALE_LABEL,
            config.COLOR_PANEL_BG,
            config.FONT_THICKNESS_LABEL + 1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            hand.handedness,
            label_pos,
            _FONT,
            config.FONT_SCALE_LABEL,
            color,
            config.FONT_THICKNESS_LABEL,
            cv2.LINE_AA,
        )


def _draw_counter_panel(
    frame: np.ndarray,
    states: Mapping[str, FingerState],
    total: int,
    hold: HoldEvent,
) -> None:
    """Draw the top-left semi-transparent counter panel and hold progress bar."""
    _, width = frame.shape[:2]
    margin = config.PANEL_MARGIN
    pad = config.PANEL_PADDING

    hands_visible = bool(states)
    if hands_visible:
        note = config.NOTE_NAMES.get(total, "")
        total_text = f"TOTAL: {total}" + (f"  ({note})" if note else "")
    else:
        total_text = "TOTAL: -"

    hand_rows: list[tuple[str, tuple[int, int, int]]] = []
    for label in config.HAND_LABELS:
        state = states.get(label)
        if state is not None:
            names = ", ".join(state.raised_names) if state.raised_names else "none"
            row_text = f"{label:<5} ({state.count}): {names}"
            row_color = _hand_color(label)
        else:
            row_text = f"{label:<5} (-): not detected"
            row_color = config.COLOR_TEXT_MUTED
        hand_rows.append((row_text, row_color))

    # Measure text so long finger lists never clip outside the panel
    max_text_w = 0
    for text, _ in hand_rows:
        (tw, _), _ = cv2.getTextSize(text, _FONT, config.FONT_SCALE_BODY, config.FONT_THICKNESS_BODY)
        max_text_w = max(max_text_w, tw)

    panel_w = min(
        width - 2 * margin,
        max(config.PANEL_MIN_WIDTH, max_text_w + 2 * pad),
    )
    panel_h = config.PANEL_HEIGHT
    x1, y1 = margin, margin
    x2, y2 = x1 + panel_w, y1 + panel_h

    _blend_rect(frame, x1, y1, x2, y2, config.COLOR_PANEL_BG, config.PANEL_ALPHA)
    cv2.rectangle(frame, (x1, y1), (x2, y2), config.COLOR_PANEL_BORDER, 1, cv2.LINE_AA)

    # Total header
    total_y = y1 + pad + 28
    cv2.putText(
        frame,
        total_text,
        (x1 + pad, total_y),
        _FONT,
        config.FONT_SCALE_TOTAL,
        config.COLOR_TEXT,
        config.FONT_THICKNESS_TOTAL,
        cv2.LINE_AA,
    )

    # Hold progress bar right under TOTAL
    bar_x1 = x1 + pad
    bar_y1 = total_y + 12
    bar_w = panel_w - 2 * pad
    bar_x2 = bar_x1 + bar_w
    bar_y2 = bar_y1 + config.HOLD_BAR_HEIGHT
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), config.COLOR_HOLD_BG, -1)

    clamped_progress = max(0.0, min(1.0, hold.progress))
    fill_w = int(round(bar_w * clamped_progress))
    if fill_w > 0:
        bar_color = (
            config.COLOR_HOLD_TRIGGERED
            if hold.triggered or clamped_progress >= 1.0
            else config.COLOR_HOLD_FILL
        )
        cv2.rectangle(
            frame,
            (bar_x1, bar_y1),
            (bar_x1 + fill_w, bar_y2),
            bar_color,
            -1,
        )

    # Per-hand breakdown rows
    row_y = bar_y2 + 28
    for row_text, row_color in hand_rows:
        cv2.putText(
            frame,
            row_text,
            (x1 + pad, row_y),
            _FONT,
            config.FONT_SCALE_BODY,
            row_color,
            config.FONT_THICKNESS_BODY,
            cv2.LINE_AA,
        )
        row_y += 26


def _draw_status_bar(frame: np.ndarray, app_state: AppState) -> None:
    """Draw the bottom keyboard shortcut and FPS status strip."""
    height, width = frame.shape[:2]
    bar_y1 = max(0, height - config.STATUS_BAR_HEIGHT)
    _blend_rect(frame, 0, bar_y1, width, height, config.COLOR_PANEL_BG, config.PANEL_ALPHA)

    skeleton_status = "ON" if app_state.show_skeleton else "OFF"
    if not app_state.sound_available:
        sound_status = "N/A"
    elif app_state.muted:
        sound_status = "OFF"
    else:
        sound_status = "ON"

    left_text = (
        f"[s] Skeleton: {skeleton_status}   "
        f"[m] Sound: {sound_status}   "
        "[q] Quit"
    )
    fps_text = f"FPS: {app_state.fps:4.1f}"

    text_y = height - 11
    cv2.putText(
        frame,
        left_text,
        (config.PANEL_MARGIN, text_y),
        _FONT,
        config.FONT_SCALE_STATUS,
        config.COLOR_TEXT,
        config.FONT_THICKNESS_BODY,
        cv2.LINE_AA,
    )

    (fps_w, _), _ = cv2.getTextSize(
        fps_text, _FONT, config.FONT_SCALE_STATUS, config.FONT_THICKNESS_BODY
    )
    cv2.putText(
        frame,
        fps_text,
        (max(config.PANEL_MARGIN, width - config.PANEL_MARGIN - fps_w), text_y),
        _FONT,
        config.FONT_SCALE_STATUS,
        config.COLOR_TEXT_MUTED,
        config.FONT_THICKNESS_BODY,
        cv2.LINE_AA,
    )


def draw(
    frame: np.ndarray,
    hands: Sequence[HandResult],
    states: Mapping[str, FingerState],
    total: int,
    hold: HoldEvent,
    app_state: AppState,
) -> None:
    """Render the skeleton overlay, counter panel, hold bar, and status line.

    Modifies ``frame`` in place.

    Args:
        frame: Mirrored BGR video frame.
        hands: Detected hands from ``HandTracker.detect``.
        states: Smoothed ``FingerState`` map keyed by ``"Left"`` / ``"Right"``.
        total: Smoothed total finger count (0-10).
        hold: Current ``HoldEvent`` from ``HoldTracker.update``.
        app_state: Current UI flags and FPS from ``main.py``.
    """
    if app_state.show_skeleton:
        _draw_skeleton(frame, hands, states)
    _draw_counter_panel(frame, states, total, hold)
    _draw_status_bar(frame, app_state)
