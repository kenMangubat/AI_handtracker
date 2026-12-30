"""Central configuration: every tunable constant lives here.

Foundation layer module (depends on Python standard library ``pathlib`` only).
All thresholds, timings, audio settings, colors, layout dimensions, and key
bindings are defined here so no magic numbers exist in other modules.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths, Assets & Model
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
APP_ICON_PNG_PATH: Path = ASSETS_DIR / "app_icon.png"
APP_ICON_ICO_PATH: Path = ASSETS_DIR / "app_icon.ico"
APP_USER_MODEL_ID: str = "antigravity.camera.ai_finger_counter"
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
# Crisp modern dark-tech palette: deep carbon-slate glass + cyan / violet / emerald
# ---------------------------------------------------------------------------
COLOR_LEFT_HAND = (238, 211, 34)        # Electric sky cyan (#22D3EE)
COLOR_RIGHT_HAND = (250, 139, 167)      # Modern iris violet (#A78BFA)
COLOR_ACCENT_TECH = (248, 189, 56)      # Clean sky accent (#38BDF8)
COLOR_RAISED_TIP = (36, 191, 251)       # Luminous amber gold (#FBBF24)
COLOR_JOINT = (252, 250, 248)           # Crisp off-white
COLOR_TEXT = (255, 252, 248)            # Pure crisp white (#F8FCFF)
COLOR_TEXT_SECONDARY = (212, 190, 168)  # Clean cool slate (#A8BED4)
COLOR_TEXT_MUTED = (153, 126, 104)      # Calm muted slate (#687E99)
COLOR_PANEL_BG = (23, 15, 11)           # Deep carbon-slate (#0B0F17)
COLOR_PANEL_TOP = (34, 22, 17)          # Subtle top glass (#111622)
COLOR_PANEL_BORDER = (74, 54, 41)       # Machined slate border (#29364A)
COLOR_SURFACE = (45, 30, 22)            # Recessed dark tile (#161E2D)
COLOR_HOLD_BG = (58, 40, 29)            # Progress track (#1D283A)
COLOR_HOLD_FILL = (238, 211, 34)        # Active cyan progress
COLOR_HOLD_TRIGGERED = (153, 211, 52)   # Locked emerald (#34D399)
COLOR_STATUS_ON = COLOR_HOLD_TRIGGERED
COLOR_STATUS_MUTED = (68, 186, 251)     # Warm amber (#FBBA44)
COLOR_STATUS_ERROR = (113, 113, 248)    # Coral red (#F87171)

# HUD sizes in logical pixels at 720p. Panels render vector shapes with 4x AA
# and draw typography natively at 1:1 output pixels so text is never blurred.
HUD_REFERENCE_HEIGHT = 720
HUD_MIN_SCALE = 0.85
HUD_MAX_SCALE = 2.2
HUD_SUPERSAMPLE = 4
PANEL_ALPHA = 0.92
PANEL_MARGIN = 18
PANEL_PADDING = 18
PANEL_WIDTH = 460
PANEL_HEIGHT = 180
PANEL_RADIUS = 14
HEADER_CENTER_Y = 42
HEADER_BAY_SIZE = (62, 52)
HEADER_TEXT_X = 96
HEADER_LINE_OFFSET = 12
NOTE_BADGE_SIZE = (90, 34)
NOTE_BADGE_RADIUS = 10
NOTE_WAVE_HEIGHTS = (7, 14, 19, 12, 7)
NOTE_WAVE_STEP = 4
NOTE_WAVE_WIDTH = 2
HOLD_BAR_Y = 81
HOLD_BAR_HEIGHT = 6
HAND_ROW_Y = 118
HAND_ROW_STEP = 38
HAND_LABEL_OFFSET = 12
HAND_COUNT_OFFSET = 58
HAND_COUNT_BOX_SIZE = (28, 22)
HAND_ICON_SIZE = 20
FINGER_CHIPS_X = 116
FINGER_CHIP_HEIGHT = 25
FINGER_CHIP_GAP = 5
FINGER_CHIP_RADIUS = 7
DOCK_WIDTH = 486
DOCK_HEIGHT = 46
DOCK_MARGIN_BOTTOM = 16
DOCK_RADIUS = 14
DOCK_KEY_POSITIONS = (16, 172, 308)
DOCK_KEY_SIZE = 24
DOCK_KEY_RADIUS = 7
DOCK_LABEL_GAP = 9
DOCK_STATE_GAP = 6
DOCK_DIVIDER_X = 384
DOCK_FPS_PADDING = 16
DOCK_PULSE_SIZE = 17
ICON_STROKE = 1.75
STATUS_DOT_RADIUS = 3
FONT_TOTAL = 38
FONT_HEADING = 18
FONT_NOTE = 15
FONT_BODY = 13
FONT_CAPTION = 12
FONT_CHIP = 12

SKELETON_LINE_THICKNESS: int = 2
SKELETON_GLOW_THICKNESS: int = 5
LANDMARK_RADIUS: int = 4
RAISED_TIP_RADIUS: int = 7
RAISED_TIP_HALO_RADIUS: int = 12
WRIST_LABEL_OFFSET_Y: int = 26
WRIST_LABEL_SIZE = (92, 28)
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
