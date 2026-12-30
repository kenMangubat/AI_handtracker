"""Central configuration: every tunable constant lives here.

Foundation layer module (depends on Python standard library ``pathlib`` only).
All thresholds, timings, audio settings, colors, layout dimensions, and key
bindings are defined here so no magic numbers exist in other modules.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths & Model
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODEL_DIR: Path = PROJECT_ROOT / "models"
MODEL_FILENAME: str = "hand_landmarker.task"
MODEL_PATH: Path = MODEL_DIR / MODEL_FILENAME
MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_DOWNLOAD_TIMEOUT: float = 30.0

# ---------------------------------------------------------------------------
# Camera & Window
# ---------------------------------------------------------------------------
CAMERA_INDEX: int = 0
FRAME_WIDTH: int = 1280
FRAME_HEIGHT: int = 720
CAMERA_READ_MAX_RETRIES: int = 10
WINDOW_NAME: str = "AI Finger Counter"
FPS_SMOOTHING_ALPHA: float = 0.15
# Small frame conversions compete with MediaPipe when OpenCV uses all cores.
OPENCV_THREADS: int = 1
BENCHMARK_STAGE_SECONDS = 5.0
BENCHMARK_WAIT_SECONDS = 35.0

# ---------------------------------------------------------------------------
# MediaPipe Hand Landmarker
# ---------------------------------------------------------------------------
NUM_HANDS: int = 2
MIN_HAND_DETECTION_CONFIDENCE: float = 0.6
MIN_HAND_PRESENCE_CONFIDENCE: float = 0.6
MIN_TRACKING_CONFIDENCE: float = 0.5
# This camera/model pair reports the opposite hand on the mirrored frame.
SWAP_HANDEDNESS: bool = True

# ---------------------------------------------------------------------------
# Hand Landmarks & Finger Detection Thresholds (3D world landmarks)
# ---------------------------------------------------------------------------
LANDMARK_COUNT: int = 21
HAND_LABELS: tuple[str, str] = ("Left", "Right")
FINGER_NAMES: tuple[str, ...] = ("Thumb", "Index", "Middle", "Ring", "Pinky")

WRIST_INDEX: int = 0
INDEX_MCP_INDEX: int = 5
MIDDLE_MCP_INDEX: int = 9
PINKY_MCP_INDEX: int = 17

# (CMC/MCP, MCP/PIP, IP/DIP, TIP)
THUMB_INDICES: tuple[int, int, int, int] = (1, 2, 3, 4)
FINGER_INDICES: dict[str, tuple[int, int, int, int]] = {
    "Index": (5, 6, 7, 8),
    "Middle": (9, 10, 11, 12),
    "Ring": (13, 14, 15, 16),
    "Pinky": (17, 18, 19, 20),
}
FINGERTIP_INDICES: dict[str, int] = {
    "Thumb": 4,
    "Index": 8,
    "Middle": 12,
    "Ring": 16,
    "Pinky": 20,
}

# Non-thumb finger thresholds (degrees and distance ratios)
FINGER_STRAIGHT_ANGLE: float = 160.0
FINGER_STRAIGHT_ANGLE_DIP: float = 150.0
# PIP and DIP limits for fingers that showed slight bends in tilted poses.
FINGER_ANGLE_OVERRIDES: dict[str, tuple[float, float]] = {
    "Ring": (150.0, 140.0),
    "Pinky": (150.0, 140.0),
}
FINGER_EXTEND_RATIO: float = 1.1

# Thumb thresholds (degrees and distance ratios)
THUMB_STRAIGHT_ANGLE: float = 150.0
THUMB_STRAIGHT_ANGLE_IP: float = 150.0
THUMB_EXTEND_RATIO: float = 1.2
THUMB_PALM_RATIO: float = 1.0

# Guard against edge-on views using twice the wrist/index/pinky triangle
# area divided by the square of the longer palm dimension.
PROJECTED_PALM_MIN_AREA: float = 0.25
# Require reach from both the base and the next joint, relative to palm size.
PROJECTED_FINGER_MIN_REACH: float = 0.55
PROJECTED_OUTER_MIN_REACH: float = 0.28

# ---------------------------------------------------------------------------
# Smoothing & Hold-to-Trigger
# ---------------------------------------------------------------------------
SMOOTHING_WINDOW: int = 5
# Keep the last displayed count through short gaps, without advancing a hold.
TRACKING_GRACE_SECONDS: float = 0.12
# Reject isolated label flips only for nearby, unambiguous palm matches.
LABEL_MATCH_PALM_FRACTION: float = 0.5
HOLD_SECONDS: float = 0.5

# Guided manual check only (python -m tests.live_accuracy).
CHECK_PREP_SECONDS = 2.0
CHECK_COUNTDOWN_SECONDS = 10
CHECK_ACQUIRE_SECONDS = 0.4
CHECK_HOLD_SECONDS = 0.85
CHECK_IDLE_SECONDS = 120
CHECK_WIDTH = 960
CHECK_HEADER_HEIGHT = 150
CHECK_FOOTER_HEIGHT = 52
CHECK_START = ord(" ")
CHECK_RETRY = ord("r")
CHECK_FORCE = 13  # Enter measures a failed detection too

# ---------------------------------------------------------------------------
# Sound / Musical Tones (C-major scale: C4 -> F5 for counts 0 -> 10)
# ---------------------------------------------------------------------------
NOTE_FREQUENCIES: dict[int, float] = {
    0: 261.63,   # C4
    1: 293.66,   # D4
    2: 329.63,   # E4
    3: 349.23,   # F4
    4: 392.00,   # G4
    5: 440.00,   # A4
    6: 493.88,   # B4
    7: 523.25,   # C5
    8: 587.33,   # D5
    9: 659.25,   # E5
    10: 698.46,  # F5
}
NOTE_NAMES: dict[int, str] = {
    0: "C4",
    1: "D4",
    2: "E4",
    3: "F4",
    4: "G4",
    5: "A4",
    6: "B4",
    7: "C5",
    8: "D5",
    9: "E5",
    10: "F5",
}
SAMPLE_RATE: int = 44100
TONE_DURATION: float = 0.25
TONE_FADE_SECONDS: float = 0.01
TONE_VOLUME: float = 0.35

# ---------------------------------------------------------------------------
# HUD colors (BGR, shared by the camera overlay and the Pillow panels)
# ---------------------------------------------------------------------------
COLOR_LEFT_HAND = (255, 210, 104)
COLOR_RIGHT_HAND = (255, 169, 197)
COLOR_RAISED_TIP = (61, 200, 255)
COLOR_JOINT = (248, 250, 252)
COLOR_TEXT = (255, 249, 246)
COLOR_TEXT_SECONDARY = (223, 212, 205)
COLOR_TEXT_MUTED = (189, 173, 162)
COLOR_PANEL_BG = (27, 20, 15)
COLOR_PANEL_TOP = (42, 32, 24)
COLOR_PANEL_BORDER = (84, 71, 60)
COLOR_SURFACE = (59, 48, 39)
COLOR_HOLD_BG = (73, 60, 50)
COLOR_HOLD_FILL = (255, 218, 140)
COLOR_HOLD_TRIGGERED = (199, 242, 112)
COLOR_STATUS_ON = COLOR_HOLD_TRIGGERED
COLOR_STATUS_MUTED = (119, 199, 255)
COLOR_STATUS_ERROR = (155, 147, 255)

# HUD sizes in logical pixels at 720p. Panels are cached at output resolution.
HUD_REFERENCE_HEIGHT = 720
HUD_MIN_SCALE = 0.82
HUD_MAX_SCALE = 2.0
HUD_SUPERSAMPLE = 3
PANEL_ALPHA = 0.94
PANEL_MARGIN = 18
PANEL_PADDING = 18
PANEL_WIDTH = 434
PANEL_HEIGHT = 172
PANEL_RADIUS = 20
HEADER_CENTER_Y = 40
HEADER_TEXT_X = 88
HEADER_LINE_OFFSET = 12
NOTE_BADGE_SIZE = (78, 34)
NOTE_BADGE_RADIUS = 11
NOTE_WAVE_HEIGHTS = (7, 14, 20, 11, 6)
NOTE_WAVE_STEP = 4
NOTE_WAVE_WIDTH = 2
HOLD_BAR_Y = 78
HOLD_BAR_HEIGHT = 5
HAND_ROW_Y = 108
HAND_ROW_STEP = 36
HAND_LABEL_OFFSET = 27
HAND_COUNT_OFFSET = 78
HAND_ICON_SIZE = 20
FINGER_CHIPS_X = 114
FINGER_CHIP_HEIGHT = 26
FINGER_CHIP_GAP = 5
FINGER_CHIP_RADIUS = 8
DOCK_WIDTH = 460
DOCK_HEIGHT = 48
DOCK_MARGIN_BOTTOM = 16
DOCK_RADIUS = 16
DOCK_KEY_POSITIONS = (14, 150, 276)
DOCK_KEY_SIZE = 24
DOCK_KEY_RADIUS = 7
DOCK_LABEL_GAP = 9
DOCK_STATE_GAP = 6
DOCK_DIVIDER_X = 351
DOCK_FPS_PADDING = 16
DOCK_PULSE_SIZE = 18
ICON_STROKE = 1.65
STATUS_DOT_RADIUS = 3
FONT_TOTAL = 50
FONT_HEADING = 19
FONT_NOTE = 17
FONT_BODY = 14
FONT_CAPTION = 13
FONT_CHIP = 12

SKELETON_LINE_THICKNESS: int = 2
SKELETON_GLOW_THICKNESS: int = 5
LANDMARK_RADIUS: int = 4
RAISED_TIP_RADIUS: int = 7
RAISED_TIP_HALO_RADIUS: int = 12
WRIST_LABEL_OFFSET_Y: int = 26
WRIST_LABEL_SIZE = (88, 30)
WRIST_LABEL_MARGIN = 8

# Fallback OpenCV font scales (used only if Pillow is unavailable)
FONT_SCALE_TOTAL: float = 1.05
FONT_SCALE_BODY: float = 0.54
FONT_SCALE_LABEL: float = 0.58
FONT_SCALE_STATUS: float = 0.50
FONT_THICKNESS_TOTAL: int = 2
FONT_THICKNESS_BODY: int = 1
FONT_THICKNESS_LABEL: int = 2

# ---------------------------------------------------------------------------
# Keyboard Controls
# ---------------------------------------------------------------------------
KEY_TOGGLE_SKELETON: int = ord("s")
KEY_TOGGLE_MUTE: int = ord("m")
KEY_QUIT: tuple[int, ...] = (ord("q"), 27)  # 'q' or Esc
