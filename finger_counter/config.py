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

# ---------------------------------------------------------------------------
# MediaPipe Hand Landmarker
# ---------------------------------------------------------------------------
NUM_HANDS: int = 2
MIN_HAND_DETECTION_CONFIDENCE: float = 0.6
MIN_HAND_PRESENCE_CONFIDENCE: float = 0.6
MIN_TRACKING_CONFIDENCE: float = 0.5

# ---------------------------------------------------------------------------
# Hand Landmarks & Finger Detection Thresholds (3D world landmarks)
# ---------------------------------------------------------------------------
LANDMARK_COUNT: int = 21
HAND_LABELS: tuple[str, str] = ("Left", "Right")
FINGER_NAMES: tuple[str, ...] = ("Thumb", "Index", "Middle", "Ring", "Pinky")

WRIST_INDEX: int = 0
INDEX_MCP_INDEX: int = 5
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
FINGER_EXTEND_RATIO: float = 1.1

# Thumb thresholds (degrees and distance ratios)
THUMB_STRAIGHT_ANGLE: float = 150.0
THUMB_STRAIGHT_ANGLE_IP: float = 150.0
THUMB_EXTEND_RATIO: float = 1.2
THUMB_PALM_RATIO: float = 1.0

# ---------------------------------------------------------------------------
# Smoothing & Hold-to-Trigger
# ---------------------------------------------------------------------------
SMOOTHING_WINDOW: int = 5
HOLD_SECONDS: float = 0.5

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
# HUD Colors (BGR), Typography & Layout
# ---------------------------------------------------------------------------
COLOR_LEFT_HAND: tuple[int, int, int] = (255, 190, 60)       # Cyan-blue
COLOR_RIGHT_HAND: tuple[int, int, int] = (90, 220, 120)      # Mint green
COLOR_RAISED_TIP: tuple[int, int, int] = (0, 225, 255)       # Bright gold
COLOR_JOINT: tuple[int, int, int] = (240, 240, 240)          # Near white
COLOR_TEXT: tuple[int, int, int] = (255, 255, 255)           # White
COLOR_TEXT_MUTED: tuple[int, int, int] = (175, 175, 175)     # Light gray
COLOR_PANEL_BG: tuple[int, int, int] = (24, 24, 24)          # Dark charcoal
COLOR_PANEL_BORDER: tuple[int, int, int] = (75, 75, 75)      # Subtle border
COLOR_HOLD_BG: tuple[int, int, int] = (70, 70, 70)           # Bar track
COLOR_HOLD_FILL: tuple[int, int, int] = (0, 200, 255)        # Amber fill
COLOR_HOLD_TRIGGERED: tuple[int, int, int] = (90, 255, 130)  # Green flash

PANEL_ALPHA: float = 0.68
PANEL_MARGIN: int = 16
PANEL_PADDING: int = 14
PANEL_MIN_WIDTH: int = 430
PANEL_HEIGHT: int = 136
HOLD_BAR_HEIGHT: int = 10
HOLD_FLASH_SECONDS: float = 0.35
STATUS_BAR_HEIGHT: int = 34

SKELETON_LINE_THICKNESS: int = 2
LANDMARK_RADIUS: int = 4
RAISED_TIP_RADIUS: int = 8
WRIST_LABEL_OFFSET_Y: int = 22

FONT_SCALE_TOTAL: float = 1.05
FONT_SCALE_BODY: float = 0.56
FONT_SCALE_LABEL: float = 0.62
FONT_SCALE_STATUS: float = 0.52
FONT_THICKNESS_TOTAL: int = 2
FONT_THICKNESS_BODY: int = 1
FONT_THICKNESS_LABEL: int = 2

# ---------------------------------------------------------------------------
# Keyboard Controls
# ---------------------------------------------------------------------------
KEY_TOGGLE_SKELETON: int = ord("s")
KEY_TOGGLE_MUTE: int = ord("m")
KEY_QUIT: tuple[int, ...] = (ord("q"), 27)  # 'q' or Esc
