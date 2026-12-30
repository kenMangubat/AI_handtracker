"""Live finger counter, hand overlays and keyboard shortcuts.

The panel artwork is cached by display state. Only the hold bar, skeleton
and compositing onto the current camera frame need work on every update.
Pillow provides the typography, with an OpenCV fallback.
"""

from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from finger_counter import config
from finger_counter.datatypes import AppState, FingerState, HandResult, HoldEvent

try:
    from PIL import Image, ImageDraw, ImageFont

    _HAS_PIL = True
except Exception:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]
    _HAS_PIL = False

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

_CV_FONT = cv2.FONT_HERSHEY_SIMPLEX

_REGULAR_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_BOLD_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

_Color = tuple[int, int, int]
_Patch = tuple[np.ndarray, np.ndarray]  # Premultiplied BGR and inverse opacity.
_S = config.HUD_SUPERSAMPLE


def _hand_color_bgr(handedness: str) -> _Color:
    """Match the hand's label, finger chips and skeleton."""
    return config.COLOR_LEFT_HAND if handedness == "Left" else config.COLOR_RIGHT_HAND


@lru_cache
def _get_font(size: int, bold: bool = False) -> Any:
    """Load one typeface per logical size and weight."""
    candidates = _BOLD_FONT_CANDIDATES if bold else _REGULAR_FONT_CANDIDATES
    for candidate in candidates:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size * _S)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size * _S)
    except TypeError:  # Pillow 10.0
        return ImageFont.load_default()


def _scale(frame: np.ndarray) -> float:
    """Keep the card and the dock on screen even on narrow camera feeds."""
    height, width = frame.shape[:2]
    widest = max(config.DOCK_WIDTH, config.PANEL_WIDTH) + 2 * config.PANEL_MARGIN
    tallest = (
        config.PANEL_MARGIN + config.PANEL_HEIGHT
        + config.DOCK_HEIGHT + config.DOCK_MARGIN_BOTTOM
    )
    preferred = max(config.HUD_MIN_SCALE, height / config.HUD_REFERENCE_HEIGHT)
    return min(preferred, config.HUD_MAX_SCALE, width / widest, height / tallest)


@lru_cache(maxsize=3)
def _surface(width: int, height: int, radius: int) -> Any:
    """Make a gently shaded base. Only the background lets video through."""
    size = (width * _S, height * _S)
    bounds = (0, 0, size[0] - 1, size[1] - 1)
    mask = Image.new("L", size)
    ImageDraw.Draw(mask).rounded_rectangle(
        bounds, radius * _S, fill=round(255 * config.PANEL_ALPHA)
    )
    gradient = Image.new("RGB", (1, 2))
    gradient.putdata([config.COLOR_PANEL_TOP[::-1], config.COLOR_PANEL_BG[::-1]])
    base = gradient.resize(size, Image.Resampling.BILINEAR)
    base.putalpha(mask)
    ImageDraw.Draw(base).rounded_rectangle(
        bounds, radius * _S, outline=config.COLOR_PANEL_BORDER[::-1], width=_S
    )
    return base


class _Panel:
    """Draw in logical pixels, then antialias the finished overlay once."""

    def __init__(
        self, width: int, height: int, radius: int,
        *, band: tuple[int, int] | None = None,
    ) -> None:
        surface = _surface(width, height, radius)
        self.top, self.bottom = band or (0, height)
        if band is None:
            self.image = surface.copy()
        else:
            # Crop the original gradient so bands share the same border and shading.
            self.image = surface.crop((0, self.top * _S, width * _S, self.bottom * _S))
        self.pen = ImageDraw.Draw(self.image)

    def box(
        self, x: float, y: float, w: float, h: float, radius: float, color: _Color
    ) -> None:
        bounds = (
            round(x * _S), round(y * _S),
            round((x + w) * _S) - 1, round((y + h) * _S) - 1,
        )
        self.pen.rounded_rectangle(bounds, round(radius * _S), fill=color[::-1])

    def text(
        self, x: float, y: float, value: str, size: int,
        color: _Color, *, bold: bool = False, align: str = "left",
    ) -> float:
        """Align by cap height and return the right edge for adjacent labels."""
        font = _get_font(size, bold)
        left, _, right, _ = font.getbbox(value)
        _, top, _, bottom = font.getbbox(value if value == "\u2013" else "H")
        offset = {"left": left, "center": (left + right) / 2, "right": right}
        self.pen.text(
            (round(x * _S - offset[align]), round(y * _S - (top + bottom) / 2)),
            value, fill=color[::-1], font=font,
        )
        return x + (right - offset[align]) / _S

    def patch(self, scale: float) -> _Patch:
        # Premultiply before shrinking to keep rounded corners free of dark fringes.
        # Round shared edges, not individual heights, at fractional display scales.
        height = round(self.bottom * scale) - round(self.top * scale)
        size = (max(1, round(self.image.width * scale / _S)), max(1, height))
        rgba = cv2.resize(
            np.asarray(self.image.convert("RGBa")), size, interpolation=cv2.INTER_AREA
        )
        return (
            cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR),
            cv2.cvtColor(255 - rgba[:, :, 3], cv2.COLOR_GRAY2BGR),
        )


def _place(frame: np.ndarray, patch: _Patch, x: int, y: int) -> None:
    """Composite a small cached overlay without retaining any camera pixels."""
    color, inverse = patch
    h, w = color.shape[:2]
    x = max(0, min(frame.shape[1] - w, x))
    y = max(0, min(frame.shape[0] - h, y))
    roi = frame[y:y + h, x:x + w]
    cv2.multiply(roi, inverse, dst=roi, scale=1 / 255)
    cv2.add(roi, color, dst=roi)


@lru_cache(maxsize=16)
def _wrist_badge(label: str, count: int | None, scale: float) -> _Patch:
    width, height = config.WRIST_LABEL_SIZE
    badge = _Panel(width, height, height // 2)
    accent = _hand_color_bgr(label)
    badge.text(height / 2, height / 2, label, config.FONT_CAPTION, config.COLOR_TEXT,
               bold=True)
    if count is not None:
        diameter = height - config.WRIST_LABEL_MARGIN
        cx = width - height / 2
        badge.box(cx - diameter / 2, (height - diameter) / 2, diameter, diameter,
                  diameter / 2, accent)
        badge.text(cx, height / 2, str(count), config.FONT_CAPTION,
                   config.COLOR_PANEL_BG, bold=True, align="center")
    return badge.patch(scale)


def _draw_wrist_pill(
    frame: np.ndarray, label: str, count: int | None, center_x: int, top_y: int,
) -> None:
    """Keep wrist labels inside the viewport and above the keyboard dock."""
    height, width = frame.shape[:2]
    scale = _scale(frame)
    margin = round(config.WRIST_LABEL_MARGIN * scale)
    bottom = height - round((config.DOCK_HEIGHT + config.DOCK_MARGIN_BOTTOM) * scale)
    if not _HAS_PIL:
        text = label if count is None else f"{label}  {count}"
        (tw, th), _ = cv2.getTextSize(
            text, _CV_FONT, config.FONT_SCALE_LABEL, config.FONT_THICKNESS_LABEL
        )
        x = max(margin, min(width - tw - margin, center_x - tw // 2))
        y = min(bottom - margin, top_y + th)
        cv2.putText(frame, text, (x, y), _CV_FONT, config.FONT_SCALE_LABEL,
                    _hand_color_bgr(label), config.FONT_THICKNESS_LABEL, cv2.LINE_AA)
        return

    badge = _wrist_badge(label, count, scale)
    h, w = badge[0].shape[:2]
    x = max(margin, min(width - w - margin, center_x - w // 2))
    y = max(margin, min(bottom - h - margin, top_y))
    _place(frame, badge, x, y)


def _draw_skeleton(
    frame: np.ndarray,
    hands: Sequence[HandResult],
    states: Mapping[str, FingerState],
) -> None:
    """Draw anti-aliased bone lines, clean joints, glowing fingertips, and wrist pills."""
    height, width = frame.shape[:2]

    for hand in hands:
        if len(hand.landmarks) < config.LANDMARK_COUNT:
            continue

        color = _hand_color_bgr(hand.handedness)
        points = [
            (int(round(lm[0] * width)), int(round(lm[1] * height)))
            for lm in hand.landmarks
        ]

        # Subtle dark under-stroke so lines remain crisp on bright backgrounds
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                frame,
                points[start_idx],
                points[end_idx],
                config.COLOR_PANEL_BG,
                config.SKELETON_GLOW_THICKNESS,
                cv2.LINE_AA,
            )
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                frame,
                points[start_idx],
                points[end_idx],
                color,
                config.SKELETON_LINE_THICKNESS,
                cv2.LINE_AA,
            )

        # Clean joint dots
        for px, py in points:
            cv2.circle(
                frame,
                (px, py),
                config.LANDMARK_RADIUS + 1,
                config.COLOR_PANEL_BG,
                -1,
                cv2.LINE_AA,
            )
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

        # Glowing amber-gold highlight on raised fingertips
        state = states.get(hand.handedness)
        if state is not None:
            for finger_name in state.raised_names:
                tip_idx = config.FINGERTIP_INDICES.get(finger_name)
                if tip_idx is None or tip_idx >= len(points):
                    continue
                tx, ty = points[tip_idx]
                cv2.circle(
                    frame,
                    (tx, ty),
                    config.RAISED_TIP_HALO_RADIUS,
                    config.COLOR_RAISED_TIP,
                    1,
                    cv2.LINE_AA,
                )
                cv2.circle(
                    frame,
                    (tx, ty),
                    config.RAISED_TIP_RADIUS,
                    config.COLOR_RAISED_TIP,
                    -1,
                    cv2.LINE_AA,
                )
                cv2.circle(
                    frame,
                    (tx, ty),
                    3,
                    config.COLOR_JOINT,
                    -1,
                    cv2.LINE_AA,
                )

        wrist_x, wrist_y = points[config.WRIST_INDEX]
        _draw_wrist_pill(
            frame, hand.handedness, state.count if state is not None else None,
            wrist_x, wrist_y + config.WRIST_LABEL_OFFSET_Y,
        )


# Vector outlines on a 24-unit grid. Mirror the palm for the opposite hand.
_PALM = (
    (8, 22), (2, 13), (2, 11.5), (3.5, 11), (5, 11.5), (8, 15),
    (8, 5), (9, 4), (10, 4), (11, 5), (11, 11),
    (11, 2.5), (12, 1.5), (13.5, 1.5), (14.5, 2.5), (14.5, 11),
    (14.5, 4), (15.5, 3), (17, 3), (18, 4), (18, 12),
    (18, 7), (19, 6), (20.5, 6), (21.5, 7), (21.5, 16),
    (21, 18.5), (19, 21), (16.5, 22), (8, 22),
)
_PULSE = ((0, 12), (6, 12), (10, 3), (14, 21), (18, 12), (24, 12))


def _icon(
    panel: _Panel, path: Sequence[tuple[float, float]], x: float, y: float,
    size: int, color: _Color, mirror: bool = False,
) -> None:
    unit = size / 24
    points = [
        (round((x + (24 - u if mirror else u) * unit) * _S),
         round((y + (v - 12) * unit) * _S))
        for u, v in path
    ]
    panel.pen.line(points, fill=color[::-1], width=round(config.ICON_STROKE * _S),
                   joint="curve")


def _note_badge(
    panel: _Panel, total: int, visible: bool, held: bool, muted: bool, audio: bool,
) -> None:
    """Show the note when audible and a clear status when playback is disabled."""
    width, height = config.NOTE_BADGE_SIZE
    x = config.PANEL_WIDTH - config.PANEL_PADDING - width
    y = config.HEADER_CENTER_Y
    if not audio or muted or not visible:
        if not audio:
            label, color = "No audio", config.COLOR_STATUS_ERROR
        elif muted:
            label, color = "Muted", config.COLOR_STATUS_MUTED
        else:
            label, color = "Ready", config.COLOR_TEXT_SECONDARY
        panel.box(x, y - height / 2, width, height, config.NOTE_BADGE_RADIUS,
                  config.COLOR_SURFACE)
        panel.text(x + width / 2, y, label, config.FONT_CAPTION, color,
                   bold=True, align="center")
        return

    accent = config.COLOR_HOLD_TRIGGERED if held else config.COLOR_HOLD_FILL
    panel.box(x, y - height / 2, width, height, config.NOTE_BADGE_RADIUS, accent)
    bar_w = config.NOTE_WAVE_WIDTH
    for i, bar_h in enumerate(config.NOTE_WAVE_HEIGHTS):
        offset = i - len(config.NOTE_WAVE_HEIGHTS) // 2
        bar_x = x + width / 4 + offset * config.NOTE_WAVE_STEP
        panel.box(bar_x, y - bar_h / 2, bar_w, bar_h, bar_w / 2, config.COLOR_PANEL_BG)
    panel.text(x + width * 2 / 3, y, config.NOTE_NAMES[total], config.FONT_NOTE,
               config.COLOR_PANEL_BG, bold=True, align="center")


def _hand_row(
    panel: _Panel, y: int, label: str, raised: tuple[str, ...] | None,
) -> None:
    """Keep finger positions fixed so a change of state is easy to follow."""
    pad = config.PANEL_PADDING
    accent = _hand_color_bgr(label) if raised is not None else config.COLOR_TEXT_MUTED
    _icon(panel, _PALM, pad, y, config.HAND_ICON_SIZE, accent, mirror=label == "Right")
    panel.text(pad + config.HAND_LABEL_OFFSET, y, label, config.FONT_BODY,
               config.COLOR_TEXT if raised is not None else accent, bold=True)
    panel.text(pad + config.HAND_COUNT_OFFSET, y,
               str(len(raised)) if raised is not None else "\u2013",
               config.FONT_NOTE, accent, bold=True, align="center")
    if raised is None:
        panel.text(config.FINGER_CHIPS_X, y, "Not detected", config.FONT_CAPTION,
                   config.COLOR_TEXT_MUTED)
        return

    gap = config.FINGER_CHIP_GAP
    h = config.FINGER_CHIP_HEIGHT
    n = len(config.FINGER_NAMES)
    w = (config.PANEL_WIDTH - pad - config.FINGER_CHIPS_X - (n - 1) * gap) / n
    for i, name in enumerate(config.FINGER_NAMES):
        x = config.FINGER_CHIPS_X + i * (w + gap)
        active = name in raised
        panel.box(x, y - h / 2, w, h, config.FINGER_CHIP_RADIUS,
                  accent if active else config.COLOR_SURFACE)
        panel.text(x + w / 2, y, name, config.FONT_CHIP,
                   config.COLOR_PANEL_BG if active else config.COLOR_TEXT_MUTED,
                   bold=True, align="center")


# Split in the blank space between rows. Each part can now be reused
# independently of the fingers on the other hand or the hold timer.
_HEADER_END = config.HAND_ROW_Y - config.HAND_ROW_STEP // 2


@lru_cache(maxsize=24)
def _counter_header(
    scale: float, count: int, total: int,
    held: bool, muted: bool, audio: bool,
) -> _Patch:
    panel = _Panel(config.PANEL_WIDTH, config.PANEL_HEIGHT, config.PANEL_RADIUS,
                   band=(0, _HEADER_END))
    pad = config.PANEL_PADDING
    y = config.HEADER_CENTER_Y
    accent = config.COLOR_HOLD_TRIGGERED if held else config.COLOR_TEXT
    panel.text(config.HEADER_TEXT_X / 2, y,
               str(total) if count else "\u2013", config.FONT_TOTAL,
               accent if count else config.COLOR_TEXT_MUTED, bold=True, align="center")
    panel.text(config.HEADER_TEXT_X, y - config.HEADER_LINE_OFFSET, "Fingers raised",
               config.FONT_HEADING, config.COLOR_TEXT, bold=True)
    subtitle = ("Show a hand to start", "1 hand detected", "2 hands detected")[count]
    status_y = y + config.HEADER_LINE_OFFSET
    r = config.STATUS_DOT_RADIUS
    panel.box(config.HEADER_TEXT_X, status_y - r, r * 2, r * 2, r,
              config.COLOR_STATUS_ON if count else config.COLOR_TEXT_MUTED)
    panel.text(config.HEADER_TEXT_X + 4 * r, status_y, subtitle,
               config.FONT_BODY, config.COLOR_TEXT_SECONDARY)
    _note_badge(panel, total, bool(count), held, muted, audio)

    panel.box(pad, config.HOLD_BAR_Y, config.PANEL_WIDTH - 2 * pad,
              config.HOLD_BAR_HEIGHT, config.HOLD_BAR_HEIGHT / 2,
              config.COLOR_HOLD_TRIGGERED if held else config.COLOR_HOLD_BG)
    return panel.patch(scale)


@lru_cache(maxsize=32)
def _counter_row(scale: float, label: str, raised: tuple[str, ...] | None) -> _Patch:
    index = config.HAND_LABELS.index(label)
    top = _HEADER_END + index * config.HAND_ROW_STEP
    bottom = top + config.HAND_ROW_STEP if index == 0 else config.PANEL_HEIGHT
    panel = _Panel(config.PANEL_WIDTH, config.PANEL_HEIGHT, config.PANEL_RADIUS,
                   band=(top, bottom))
    _hand_row(panel, config.HAND_ROW_STEP // 2, label, raised)
    return panel.patch(scale)


def _draw_counter_card_pil(
    frame: np.ndarray, states: Mapping[str, FingerState], total: int,
    hold: HoldEvent, app_state: AppState,
) -> None:
    """Overlay live hold progress without rerendering the entire panel."""
    scale = _scale(frame)
    margin = round(config.PANEL_MARGIN * scale)
    held = bool(states) and (hold.triggered or hold.progress >= 1.0)
    header = _counter_header(
        scale, len(states), total, held, app_state.muted, app_state.sound_available
    )
    _place(frame, header, margin, margin)
    row_y = margin + header[0].shape[0]
    for label in config.HAND_LABELS:
        raised = tuple(states[label].raised_names) if label in states else None
        row = _counter_row(scale, label, raised)
        _place(frame, row, margin, row_y)
        row_y += row[0].shape[0]

    progress = max(0.0, min(hold.progress, 1.0))
    if not states or not progress or held:
        return
    pad = config.PANEL_PADDING
    length = round((config.PANEL_WIDTH - 2 * pad) * progress * scale)
    radius = max(1, int(config.HOLD_BAR_HEIGHT * scale / 2))
    x = margin + round(pad * scale) + radius
    y = margin + round(config.HOLD_BAR_Y * scale) + radius
    cv2.line(frame, (x, y), (x + max(0, length - 2 * radius), y),
             config.COLOR_HOLD_FILL, 2 * radius, cv2.LINE_AA)


@lru_cache(maxsize=32)
def _dock(scale: float, skeleton: bool, muted: bool, audio: bool, fps: int) -> _Patch:
    """Keep keycaps and readouts aligned as FPS and control states change."""
    dock = _Panel(config.DOCK_WIDTH, config.DOCK_HEIGHT, config.DOCK_RADIUS)
    mid = config.DOCK_HEIGHT // 2
    size = config.DOCK_KEY_SIZE
    if not audio:
        sound, tint = "N/A", config.COLOR_STATUS_ERROR
    elif muted:
        sound, tint = "Off", config.COLOR_STATUS_MUTED
    else:
        sound, tint = "On", config.COLOR_STATUS_ON
    skel_tint = config.COLOR_STATUS_ON if skeleton else config.COLOR_TEXT_MUTED
    keys = (
        (config.KEY_TOGGLE_SKELETON, "Skeleton", "On" if skeleton else "Off", skel_tint),
        (config.KEY_TOGGLE_MUTE, "Sound", sound, tint),
        (config.KEY_QUIT[0], "Quit", "", config.COLOR_TEXT),
    )
    for x, (key, label, status, color) in zip(config.DOCK_KEY_POSITIONS, keys):
        dock.box(x, mid - size / 2, size, size,
                 config.DOCK_KEY_RADIUS, config.COLOR_HOLD_BG)
        dock.text(x + size / 2, mid, chr(key).upper(), config.FONT_CAPTION,
                  config.COLOR_TEXT, bold=True, align="center")
        end = dock.text(x + size + config.DOCK_LABEL_GAP, mid, label,
                        config.FONT_BODY, config.COLOR_TEXT)
        if status:
            dock.text(end + config.DOCK_STATE_GAP, mid, status,
                      config.FONT_CAPTION, color, bold=True)

    dock.box(config.DOCK_DIVIDER_X, mid - size / 2, 1, size, 0,
             config.COLOR_PANEL_BORDER)
    _icon(dock, _PULSE, config.DOCK_DIVIDER_X + config.DOCK_LABEL_GAP, mid,
          config.DOCK_PULSE_SIZE, config.COLOR_STATUS_ON)
    fps_text = f"{fps} FPS" if fps < 1000 else "999+ FPS"
    dock.text(config.DOCK_WIDTH - config.DOCK_FPS_PADDING, mid, fps_text,
              config.FONT_CAPTION, config.COLOR_TEXT_SECONDARY, bold=True, align="right")
    return dock.patch(scale)


def _draw_dock_pil(frame: np.ndarray, app_state: AppState) -> None:
    height, width = frame.shape[:2]
    scale = _scale(frame)
    dock = _dock(scale, app_state.show_skeleton, app_state.muted,
                 app_state.sound_available, round(app_state.fps))
    h, w = dock[0].shape[:2]
    bottom = height - round(config.DOCK_MARGIN_BOTTOM * scale)
    _place(frame, dock, (width - w) // 2, bottom - h)


def _draw_fallback_cv(
    frame: np.ndarray,
    states: Mapping[str, FingerState],
    total: int,
    hold: HoldEvent,
    app_state: AppState,
) -> None:
    """Minimal OpenCV-only HUD fallback used only if Pillow is unavailable."""
    height, width = frame.shape[:2]
    margin = config.PANEL_MARGIN
    x1, y1 = margin, margin
    x2, y2 = min(width - margin, x1 + config.PANEL_WIDTH), y1 + 136
    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, config.COLOR_PANEL_BG, dtype=np.uint8)
    cv2.addWeighted(overlay, config.PANEL_ALPHA, roi, 1.0 - config.PANEL_ALPHA, 0.0, dst=roi)

    total_str = f"TOTAL: {total}" if states else "TOTAL: -"
    cv2.putText(
        frame, total_str, (x1 + 14, y1 + 38), _CV_FONT, 1.0, config.COLOR_TEXT, 2, cv2.LINE_AA
    )
    row_y = y1 + 78
    for label in config.HAND_LABELS:
        state = states.get(label)
        if state is not None:
            names = ", ".join(state.raised_names) if state.raised_names else "none"
            text = f"{label:<5} ({state.count}): {names}"
            color = _hand_color_bgr(label)
        else:
            text = f"{label:<5} (-): not detected"
            color = config.COLOR_TEXT_MUTED
        cv2.putText(frame, text, (x1 + 14, row_y), _CV_FONT, 0.54, color, 1, cv2.LINE_AA)
        row_y += 28

    status = (
        f"[S] Skeleton: {'ON' if app_state.show_skeleton else 'OFF'}  "
        f"[M] Sound: {'N/A' if not app_state.sound_available else ('OFF' if app_state.muted else 'ON')}  "
        f"[Q] Quit   FPS: {app_state.fps:4.1f}"
    )
    cv2.putText(
        frame, status, (margin, height - 14), _CV_FONT, 0.5, config.COLOR_TEXT, 1, cv2.LINE_AA
    )


def draw(
    frame: np.ndarray,
    hands: Sequence[HandResult],
    states: Mapping[str, FingerState],
    total: int,
    hold: HoldEvent,
    app_state: AppState,
) -> None:
    """Render the skeleton overlay, counter card, hold bar, and control dock.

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

    if _HAS_PIL:
        _draw_counter_card_pil(frame, states, total, hold, app_state)
        _draw_dock_pil(frame, app_state)
    else:
        _draw_fallback_cv(frame, states, total, hold, app_state)
