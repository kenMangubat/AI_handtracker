"""Crisp, native-resolution modern dark-tech HUD for live finger counting.

Vector shapes (rounded glass cards, borders, pills, and icons) are rendered at
4x supersampling and downsampled once for silky anti-aliased edges, while all
typography is rendered directly at **1:1 native output pixels** using
``Segoe UI Variable`` (with optical sizing) so text is never blurred by image
resizing. Also adapts the camera frame to the live window size so OpenCV never
stretches low-resolution HUD pixels across a maximized or HiDPI display.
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

_VARIABLE_FONT_PATH = r"C:\Windows\Fonts\SegUIVar.ttf"
_REGULAR_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\seguisb.ttf",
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
_TextItem = tuple[float, float, str, int, _Color, int, str]
_S = config.HUD_SUPERSAMPLE


def _hand_color_bgr(handedness: str) -> _Color:
    """Match the hand's label, finger chips, and skeleton."""
    return config.COLOR_LEFT_HAND if handedness == "Left" else config.COLOR_RIGHT_HAND


def _blend_bgr(fg: _Color, bg: _Color, ratio: float) -> _Color:
    """Return a solid BGR tint blending ``fg`` over ``bg`` by ``ratio``."""
    inv = 1.0 - ratio
    return (
        round(fg[0] * ratio + bg[0] * inv),
        round(fg[1] * ratio + bg[1] * inv),
        round(fg[2] * ratio + bg[2] * inv),
    )


@lru_cache(maxsize=64)
def _get_native_font(pixel_size: int, weight: int = 600) -> Any:
    """Load a crisp 1:1 native-pixel font using optical sizing when available."""
    px = max(9, pixel_size)
    if Path(_VARIABLE_FONT_PATH).is_file():
        try:
            font = ImageFont.truetype(_VARIABLE_FONT_PATH, size=px)
            optical = max(5.0, min(36.0, px * 0.75))
            clamped_weight = max(300, min(700, weight))
            font.set_variation_by_axes([clamped_weight, optical])
            return font
        except Exception:
            pass

    candidates = _BOLD_FONT_CANDIDATES if weight >= 650 else _REGULAR_FONT_CANDIDATES
    for candidate in candidates:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=px)
            except OSError:
                continue

    try:
        return ImageFont.load_default(size=px)
    except TypeError:  # Pillow 10.0
        return ImageFont.load_default()


def fit_viewport(
    frame: np.ndarray,
    hands: Sequence[HandResult],
    target_w: int,
    target_h: int,
) -> tuple[np.ndarray, list[HandResult]]:
    """Scale and cover-crop the video frame to exact window pixels (1:1 HUD).

    Prevents OpenCV's Win32 GDI backend from nearest-neighbor stretching a
    720p frame across a 1080p/HiDPI maximized window.
    """
    src_h, src_w = frame.shape[:2]
    if target_w <= 0 or target_h <= 0 or (src_w == target_w and src_h == target_h):
        return frame, list(hands)

    scale = max(target_w / src_w, target_h / src_h)
    scaled_w = max(target_w, round(src_w * scale))
    scaled_h = max(target_h, round(src_h * scale))
    interp = cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA
    resized = cv2.resize(frame, (scaled_w, scaled_h), interpolation=interp)

    x0 = (scaled_w - target_w) // 2
    y0 = (scaled_h - target_h) // 2
    canvas = np.ascontiguousarray(resized[y0 : y0 + target_h, x0 : x0 + target_w])

    if not hands:
        return canvas, []

    remapped: list[HandResult] = []
    for hand in hands:
        new_lms = [
            ((lm[0] * scaled_w - x0) / target_w, (lm[1] * scaled_h - y0) / target_h, lm[2])
            for lm in hand.landmarks
        ]
        remapped.append(
            HandResult(
                handedness=hand.handedness,
                score=hand.score,
                landmarks=new_lms,
                world_landmarks=hand.world_landmarks,
            )
        )
    return canvas, remapped


def _scale(frame: np.ndarray) -> float:
    """Keep the card and the dock cleanly proportioned for any viewport size."""
    height, width = frame.shape[:2]
    widest = max(config.DOCK_WIDTH, config.PANEL_WIDTH) + 2 * config.PANEL_MARGIN
    tallest = (
        config.PANEL_MARGIN + config.PANEL_HEIGHT
        + config.DOCK_HEIGHT + config.DOCK_MARGIN_BOTTOM
    )
    preferred = max(config.HUD_MIN_SCALE, height / config.HUD_REFERENCE_HEIGHT)
    resolved = min(preferred, config.HUD_MAX_SCALE, width / widest, height / tallest)
    return round(resolved, 2)


@lru_cache(maxsize=4)
def _surface(width: int, height: int, radius: int) -> Any:
    """Render a smooth dark-slate glass card base at supersampled vector resolution."""
    size = (width * _S, height * _S)
    bounds = (0, 0, size[0] - 1, size[1] - 1)
    r = radius * _S

    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        bounds, r, fill=round(255 * config.PANEL_ALPHA)
    )

    gradient = Image.new("RGB", (1, 2))
    gradient.putdata([config.COLOR_PANEL_TOP[::-1], config.COLOR_PANEL_BG[::-1]])
    base = gradient.resize(size, Image.Resampling.BILINEAR)
    base.putalpha(mask)

    pen = ImageDraw.Draw(base)
    pen.rounded_rectangle(
        bounds, r, outline=config.COLOR_PANEL_BORDER[::-1], width=max(1, round(1.15 * _S))
    )
    return base


class _Panel:
    """Supersample vector shapes for smooth edges; draw text at 1:1 native pixels."""

    def __init__(
        self,
        width: int,
        height: int,
        radius: int,
        *,
        band: tuple[int, int] | None = None,
    ) -> None:
        surface = _surface(width, height, radius)
        self.top, self.bottom = band or (0, height)
        if band is None:
            self.image = surface.copy()
        else:
            # Crop the original surface so bands share seamless borders and shading.
            self.image = surface.crop((0, self.top * _S, width * _S, self.bottom * _S))
        self.pen = ImageDraw.Draw(self.image)
        self._texts: list[_TextItem] = []

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        radius: float,
        color: _Color,
        *,
        outline: _Color | None = None,
        outline_width: float = 1.0,
    ) -> None:
        """Draw a smooth anti-aliased rounded rectangle on the vector layer."""
        bounds = (
            round(x * _S),
            round(y * _S),
            max(round(x * _S), round((x + w) * _S) - 1),
            max(round(y * _S), round((y + h) * _S) - 1),
        )
        if outline is not None:
            self.pen.rounded_rectangle(
                bounds,
                round(radius * _S),
                fill=color[::-1],
                outline=outline[::-1],
                width=max(1, round(outline_width * _S)),
            )
        else:
            self.pen.rounded_rectangle(bounds, round(radius * _S), fill=color[::-1])

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: _Color,
        width: float = 1.0,
    ) -> None:
        """Draw a crisp line on the supersampled vector layer."""
        self.pen.line(
            [(round(x1 * _S), round(y1 * _S)), (round(x2 * _S), round(y2 * _S))],
            fill=color[::-1],
            width=max(1, round(width * _S)),
        )

    def text(
        self,
        x: float,
        y: float,
        value: str,
        size: int,
        color: _Color,
        *,
        bold: bool = False,
        weight: int | None = None,
        align: str = "left",
        scale_hint: float = 1.0,
    ) -> float:
        """Queue crisp 1:1 native-pixel text and return logical right-edge X."""
        resolved_weight = weight if weight is not None else (700 if bold else 520)
        self._texts.append((x, y, value, size, color, resolved_weight, align))

        px_size = max(9, round(size * scale_hint))
        font = _get_native_font(px_size, resolved_weight)
        left, _, right, _ = font.getbbox(value)
        offset = {"left": left, "center": (left + right) / 2, "right": right}
        return x + (right - offset[align]) / max(scale_hint, 1e-6)

    def patch(self, scale: float) -> _Patch:
        """Downsample vector shapes cleanly, then composite 1:1 native-pixel text."""
        out_h = max(1, round(self.bottom * scale) - round(self.top * scale))
        out_w = max(1, round(self.image.width * scale / _S))

        # 1. Premultiply & downsample vector geometry for fringe-free rounded edges.
        vec_rgba = cv2.resize(
            np.asarray(self.image.convert("RGBa")),
            (out_w, out_h),
            interpolation=cv2.INTER_AREA,
        )
        base_bgr = vec_rgba[:, :, 2::-1].astype(np.uint16)
        base_a = vec_rgba[:, :, 3:4].astype(np.uint16)

        # 2. Render text directly at 1:1 native output pixels (never resized!).
        if self._texts:
            txt_img = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
            txt_pen = ImageDraw.Draw(txt_img)
            band_y_offset = round(self.top * scale) - self.top * scale

            for lx, ly, value, size, color, weight, align in self._texts:
                px_size = max(9, round(size * scale))
                font = _get_native_font(px_size, weight)
                left, _, right, _ = font.getbbox(value)
                ref = value if value in ("\u2013", "--") else "Hg"
                _, top, _, bottom = font.getbbox(ref)
                if value not in ("\u2013", "--"):
                    # Center visually on cap height ("H") rather than descenders.
                    _, cap_top, _, cap_bot = font.getbbox("H")
                    top, bottom = cap_top, cap_bot

                offset = {"left": left, "center": (left + right) / 2, "right": right}
                px = round(lx * scale - offset[align])
                py = round(ly * scale - band_y_offset - (top + bottom) / 2)
                txt_pen.text(
                    (px, py),
                    value,
                    fill=(color[2], color[1], color[0], 255),
                    font=font,
                )

            txt_arr = np.asarray(txt_img)
            txt_bgr = txt_arr[:, :, 2::-1].astype(np.uint16)
            txt_a = txt_arr[:, :, 3:4].astype(np.uint16)
            inv_txt_a = 255 - txt_a

            txt_premul = (txt_bgr * txt_a + 127) // 255
            base_bgr = txt_premul + (base_bgr * inv_txt_a + 127) // 255
            base_a = txt_a + (base_a * inv_txt_a + 127) // 255

        out_color = np.clip(base_bgr, 0, 255).astype(np.uint8)
        inv_alpha = (255 - np.clip(base_a, 0, 255)).astype(np.uint8)
        return (out_color, np.repeat(inv_alpha, 3, axis=2))


def _place(frame: np.ndarray, patch: _Patch, x: int, y: int) -> None:
    """Composite a small cached overlay without retaining any camera pixels."""
    color, inverse = patch
    h, w = color.shape[:2]
    x = max(0, min(frame.shape[1] - w, x))
    y = max(0, min(frame.shape[0] - h, y))
    roi = frame[y : y + h, x : x + w]
    cv2.multiply(roi, inverse, dst=roi, scale=1 / 255)
    cv2.add(roi, color, dst=roi)


@lru_cache(maxsize=16)
def _wrist_badge(label: str, count: int | None, scale: float) -> _Patch:
    width, height = config.WRIST_LABEL_SIZE
    badge = _Panel(width, height, height // 2)
    accent = _hand_color_bgr(label)
    dot_r = 3.5
    badge.box(11 - dot_r, height / 2 - dot_r, dot_r * 2, dot_r * 2, dot_r, accent)
    badge.text(
        20, height / 2, label, config.FONT_CAPTION, config.COLOR_TEXT,
        weight=650, scale_hint=scale,
    )
    if count is not None:
        bw, bh = 24, height - 8
        bx = width - bw - 5
        badge.box(
            bx, (height - bh) / 2, bw, bh, bh / 2,
            _blend_bgr(accent, config.COLOR_PANEL_BG, 0.28),
            outline=accent, outline_width=1.1,
        )
        badge.text(
            bx + bw / 2, height / 2, str(count), config.FONT_CAPTION,
            config.COLOR_TEXT, weight=700, align="center", scale_hint=scale,
        )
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
        cv2.putText(
            frame, text, (x, y), _CV_FONT, config.FONT_SCALE_LABEL,
            _hand_color_bgr(label), config.FONT_THICKNESS_LABEL, cv2.LINE_AA,
        )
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
    """Draw smooth anti-aliased bone lines, clean joints, glowing tips, and wrist pills."""
    height, width = frame.shape[:2]
    scale = _scale(frame)
    line_w = max(2, round(config.SKELETON_LINE_THICKNESS * scale))
    glow_w = max(line_w + 2, round(config.SKELETON_GLOW_THICKNESS * scale))
    joint_r = max(3, round(config.LANDMARK_RADIUS * scale))
    tip_r = max(5, round(config.RAISED_TIP_RADIUS * scale))
    halo_r = max(tip_r + 4, round(config.RAISED_TIP_HALO_RADIUS * scale))

    for hand in hands:
        if len(hand.landmarks) < config.LANDMARK_COUNT:
            continue

        color = _hand_color_bgr(hand.handedness)
        points = [
            (int(round(lm[0] * width)), int(round(lm[1] * height)))
            for lm in hand.landmarks
        ]

        # Dark contrast under-stroke + crisp accent lines
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                frame, points[start_idx], points[end_idx],
                config.COLOR_PANEL_BG, glow_w, cv2.LINE_AA,
            )
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                frame, points[start_idx], points[end_idx],
                color, line_w, cv2.LINE_AA,
            )

        # Crisp joint nodes
        for px, py in points:
            cv2.circle(frame, (px, py), joint_r + 1, config.COLOR_PANEL_BG, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), joint_r, config.COLOR_JOINT, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), joint_r, color, 1, cv2.LINE_AA)

        # Luminous raised fingertip rings
        state = states.get(hand.handedness)
        if state is not None:
            for finger_name in state.raised_names:
                tip_idx = config.FINGERTIP_INDICES.get(finger_name)
                if tip_idx is None or tip_idx >= len(points):
                    continue
                tx, ty = points[tip_idx]
                cv2.circle(frame, (tx, ty), halo_r, config.COLOR_PANEL_BG, 3, cv2.LINE_AA)
                cv2.circle(
                    frame, (tx, ty), halo_r, config.COLOR_RAISED_TIP,
                    max(1, round(1.5 * scale)), cv2.LINE_AA,
                )
                cv2.circle(frame, (tx, ty), tip_r, config.COLOR_RAISED_TIP, -1, cv2.LINE_AA)
                cv2.circle(
                    frame, (tx, ty), max(2, round(2.5 * scale)),
                    config.COLOR_JOINT, -1, cv2.LINE_AA,
                )

        wrist_x, wrist_y = points[config.WRIST_INDEX]
        _draw_wrist_pill(
            frame,
            hand.handedness,
            state.count if state is not None else None,
            wrist_x,
            wrist_y + round(config.WRIST_LABEL_OFFSET_Y * scale),
        )


_PULSE = ((0, 12), (5, 12), (9, 3), (13, 21), (17, 12), (24, 12))


def _icon(
    panel: _Panel,
    path: Sequence[tuple[float, float]],
    x: float,
    y: float,
    size: int,
    color: _Color,
) -> None:
    unit = size / 24
    points = [
        (round((x + u * unit) * _S), round((y + (v - 12) * unit) * _S))
        for u, v in path
    ]
    panel.pen.line(
        points, fill=color[::-1], width=round(config.ICON_STROKE * _S), joint="curve"
    )


def _note_badge(
    panel: _Panel,
    scale: float,
    total: int,
    visible: bool,
    held: bool,
    muted: bool,
    audio: bool,
) -> None:
    """Show the musical note when active or a crisp status pill when idle/muted."""
    width, height = config.NOTE_BADGE_SIZE
    x = config.PANEL_WIDTH - config.PANEL_PADDING - width
    y = config.HEADER_CENTER_Y

    if not audio or muted or not visible:
        if not audio:
            label, dot_color = "No audio", config.COLOR_STATUS_ERROR
        elif muted:
            label, dot_color = "Muted", config.COLOR_STATUS_MUTED
        else:
            label, dot_color = "Ready", config.COLOR_ACCENT_TECH

        panel.box(
            x, y - height / 2, width, height, config.NOTE_BADGE_RADIUS,
            config.COLOR_SURFACE,
            outline=config.COLOR_PANEL_BORDER,
            outline_width=1.0,
        )
        px_size = max(9, round(config.FONT_CAPTION * scale))
        font = _get_native_font(px_size, 650)
        left, _, right, _ = font.getbbox(label)
        text_w = (right - left) / max(scale, 1e-6)
        dot_d = 6.0
        gap = 7.0
        start_x = x + (width - (dot_d + gap + text_w)) / 2
        panel.box(start_x, y - dot_d / 2, dot_d, dot_d, dot_d / 2, dot_color)
        panel.text(
            start_x + dot_d + gap, y, label, config.FONT_CAPTION,
            config.COLOR_TEXT_SECONDARY, weight=650, scale_hint=scale,
        )
        return

    accent = config.COLOR_HOLD_TRIGGERED if held else config.COLOR_HOLD_FILL
    fill = _blend_bgr(accent, config.COLOR_PANEL_BG, 0.24 if held else 0.18)
    panel.box(
        x, y - height / 2, width, height, config.NOTE_BADGE_RADIUS,
        fill, outline=accent, outline_width=1.3,
    )
    bar_w = config.NOTE_WAVE_WIDTH
    for i, bar_h in enumerate(config.NOTE_WAVE_HEIGHTS):
        offset = i - len(config.NOTE_WAVE_HEIGHTS) // 2
        bar_x = x + 23 + offset * config.NOTE_WAVE_STEP
        panel.box(bar_x, y - bar_h / 2, bar_w, bar_h, bar_w / 2, accent)

    note_label = config.NOTE_NAMES.get(total, "\u2013")
    panel.text(
        x + width - 15, y, note_label, config.FONT_NOTE,
        config.COLOR_TEXT, weight=700, align="right", scale_hint=scale,
    )


def _hand_row(
    panel: _Panel,
    scale: float,
    y: int,
    label: str,
    raised: tuple[str, ...] | None,
) -> None:
    """Render one hand row with a clean accent bar, count badge, and finger pills."""
    pad = config.PANEL_PADDING
    detected = raised is not None
    accent = _hand_color_bgr(label) if detected else config.COLOR_TEXT_MUTED

    # Rounded vertical channel indicator bar
    bar_h = config.FINGER_CHIP_HEIGHT - 5
    panel.box(pad, y - bar_h / 2, 3.5, bar_h, 2, accent)

    # Crisp hand name
    panel.text(
        pad + config.HAND_LABEL_OFFSET,
        y,
        label,
        config.FONT_BODY,
        config.COLOR_TEXT if detected else config.COLOR_TEXT_MUTED,
        weight=680,
        scale_hint=scale,
    )

    # Rounded count badge
    cw, ch = config.HAND_COUNT_BOX_SIZE
    cx = pad + config.HAND_COUNT_OFFSET
    count_fill = (
        _blend_bgr(accent, config.COLOR_PANEL_BG, 0.24)
        if detected
        else config.COLOR_SURFACE
    )
    count_border = (
        _blend_bgr(accent, config.COLOR_PANEL_BORDER, 0.75)
        if detected
        else config.COLOR_PANEL_BORDER
    )
    panel.box(cx, y - ch / 2, cw, ch, 6, count_fill, outline=count_border, outline_width=1.0)
    panel.text(
        cx + cw / 2,
        y,
        str(len(raised)) if raised is not None else "\u2013",
        config.FONT_BODY,
        config.COLOR_TEXT if detected else config.COLOR_TEXT_MUTED,
        weight=700,
        align="center",
        scale_hint=scale,
    )

    if raised is None:
        panel.text(
            config.FINGER_CHIPS_X, y, "Not detected",
            config.FONT_CAPTION, config.COLOR_TEXT_MUTED, weight=500, scale_hint=scale,
        )
        return

    # 5 crisp modern finger pills
    gap = config.FINGER_CHIP_GAP
    h = config.FINGER_CHIP_HEIGHT
    n = len(config.FINGER_NAMES)
    w = (config.PANEL_WIDTH - pad - config.FINGER_CHIPS_X - (n - 1) * gap) / n
    for i, name in enumerate(config.FINGER_NAMES):
        x = config.FINGER_CHIPS_X + i * (w + gap)
        active = name in raised
        if active:
            chip_fill = _blend_bgr(accent, config.COLOR_PANEL_BG, 0.30)
            chip_border = accent
            text_color = config.COLOR_TEXT
            weight = 700
        else:
            chip_fill = config.COLOR_SURFACE
            chip_border = config.COLOR_PANEL_BORDER
            text_color = config.COLOR_TEXT_MUTED
            weight = 550

        panel.box(
            x, y - h / 2, w, h, config.FINGER_CHIP_RADIUS,
            chip_fill, outline=chip_border, outline_width=1.2 if active else 1.0,
        )
        panel.text(
            x + w / 2, y, name, config.FONT_CHIP,
            text_color, weight=weight, align="center", scale_hint=scale,
        )


# Split in the blank space between rows so each band caches independently.
_HEADER_END = config.HAND_ROW_Y - config.HAND_ROW_STEP // 2


@lru_cache(maxsize=24)
def _counter_header(
    scale: float,
    count: int,
    total: int,
    held: bool,
    muted: bool,
    audio: bool,
) -> _Patch:
    panel = _Panel(
        config.PANEL_WIDTH, config.PANEL_HEIGHT, config.PANEL_RADIUS,
        band=(0, _HEADER_END),
    )
    pad = config.PANEL_PADDING
    y = config.HEADER_CENTER_Y

    # Hero counter tile
    bay_w, bay_h = config.HEADER_BAY_SIZE
    bay_x = pad
    bay_y = y - bay_h / 2
    if held and count:
        bay_border = config.COLOR_HOLD_TRIGGERED
        bay_fill = _blend_bgr(bay_border, config.COLOR_PANEL_BG, 0.20)
        digit_color = config.COLOR_HOLD_TRIGGERED
    elif count:
        bay_border = _blend_bgr(config.COLOR_ACCENT_TECH, config.COLOR_PANEL_BORDER, 0.60)
        bay_fill = config.COLOR_SURFACE
        digit_color = config.COLOR_TEXT
    else:
        bay_border = config.COLOR_PANEL_BORDER
        bay_fill = config.COLOR_SURFACE
        digit_color = config.COLOR_TEXT_MUTED

    panel.box(bay_x, bay_y, bay_w, bay_h, 11, bay_fill, outline=bay_border, outline_width=1.2)
    panel.text(
        bay_x + bay_w / 2,
        y,
        str(total) if count else "\u2013",
        config.FONT_TOTAL,
        digit_color,
        weight=700,
        align="center",
        scale_hint=scale,
    )

    # Clean modern title + live tracking subtitle
    tx = config.HEADER_TEXT_X
    panel.text(
        tx, y - config.HEADER_LINE_OFFSET, "Fingers Raised",
        config.FONT_HEADING, config.COLOR_TEXT, weight=700, scale_hint=scale,
    )
    subtitle = (
        "Show a hand to start",
        "Tracking 1 hand",
        "Tracking 2 hands",
    )[min(count, 2)]
    status_y = y + config.HEADER_LINE_OFFSET + 1
    r = config.STATUS_DOT_RADIUS
    dot_color = (
        config.COLOR_HOLD_TRIGGERED
        if held and count
        else (config.COLOR_ACCENT_TECH if count else config.COLOR_TEXT_MUTED)
    )
    panel.box(tx, status_y - r, r * 2, r * 2, r, dot_color)
    panel.text(
        tx + r * 2 + 7, status_y, subtitle,
        config.FONT_BODY, config.COLOR_TEXT_SECONDARY, weight=520, scale_hint=scale,
    )

    _note_badge(panel, scale, total, bool(count), held, muted, audio)

    # Smooth rounded hold progress track + subtle hairline divider
    bar_w = config.PANEL_WIDTH - 2 * pad
    bar_h = config.HOLD_BAR_HEIGHT
    panel.box(
        pad, config.HOLD_BAR_Y, bar_w, bar_h, bar_h / 2,
        config.COLOR_HOLD_TRIGGERED if (held and count) else config.COLOR_HOLD_BG,
    )
    panel.line(
        pad, _HEADER_END - 2, config.PANEL_WIDTH - pad, _HEADER_END - 2,
        config.COLOR_PANEL_BORDER, width=1.0,
    )
    return panel.patch(scale)


@lru_cache(maxsize=32)
def _counter_row(
    scale: float, label: str, raised: tuple[str, ...] | None,
) -> _Patch:
    index = config.HAND_LABELS.index(label)
    top = _HEADER_END + index * config.HAND_ROW_STEP
    bottom = top + config.HAND_ROW_STEP if index == 0 else config.PANEL_HEIGHT
    panel = _Panel(
        config.PANEL_WIDTH, config.PANEL_HEIGHT, config.PANEL_RADIUS,
        band=(top, bottom),
    )
    _hand_row(panel, scale, config.HAND_ROW_STEP // 2, label, raised)
    return panel.patch(scale)


def _draw_counter_card_pil(
    frame: np.ndarray,
    states: Mapping[str, FingerState],
    total: int,
    hold: HoldEvent,
    app_state: AppState,
) -> None:
    """Overlay live hold progress without rerendering the cached panel bands."""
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
    cv2.line(
        frame, (x, y), (x + max(0, length - 2 * radius), y),
        config.COLOR_HOLD_FILL, 2 * radius, cv2.LINE_AA,
    )


@lru_cache(maxsize=32)
def _dock(
    scale: float, skeleton: bool, muted: bool, audio: bool, fps: int,
) -> _Patch:
    """Render the floating bottom control dock with crisp 1:1 native typography."""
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
        dock.box(
            x, mid - size / 2, size, size, config.DOCK_KEY_RADIUS,
            config.COLOR_SURFACE, outline=config.COLOR_PANEL_BORDER, outline_width=1.0,
        )
        dock.text(
            x + size / 2, mid, chr(key).upper(), config.FONT_CAPTION,
            config.COLOR_TEXT, weight=700, align="center", scale_hint=scale,
        )
        end = dock.text(
            x + size + config.DOCK_LABEL_GAP, mid, label,
            config.FONT_BODY, config.COLOR_TEXT_SECONDARY, weight=560, scale_hint=scale,
        )
        if status:
            dock.text(
                end + config.DOCK_STATE_GAP, mid, status,
                config.FONT_BODY, color, weight=700, scale_hint=scale,
            )

    dock.line(
        config.DOCK_DIVIDER_X, mid - size / 2 + 2,
        config.DOCK_DIVIDER_X, mid + size / 2 - 2,
        config.COLOR_PANEL_BORDER, width=1.0,
    )
    _icon(
        dock, _PULSE, config.DOCK_DIVIDER_X + config.DOCK_LABEL_GAP + 2, mid,
        config.DOCK_PULSE_SIZE, config.COLOR_STATUS_ON,
    )
    fps_text = f"{fps} FPS" if fps < 1000 else "999+ FPS"
    dock.text(
        config.DOCK_WIDTH - config.DOCK_FPS_PADDING, mid, fps_text,
        config.FONT_BODY, config.COLOR_TEXT, weight=680, align="right", scale_hint=scale,
    )
    return dock.patch(scale)


def _draw_dock_pil(frame: np.ndarray, app_state: AppState) -> None:
    height, width = frame.shape[:2]
    scale = _scale(frame)
    dock = _dock(
        scale, app_state.show_skeleton, app_state.muted,
        app_state.sound_available, round(app_state.fps),
    )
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
