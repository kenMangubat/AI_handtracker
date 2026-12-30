"""Central configuration: every tunable constant lives here.

Planned contents (see docs/PROJECT_SPEC.md):
- Camera: CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT, WINDOW_NAME
- Model: MODEL_PATH, MODEL_URL, NUM_HANDS, detection/presence/tracking confidences
- Finger logic thresholds: FINGER_STRAIGHT_ANGLE, FINGER_STRAIGHT_ANGLE_DIP,
  FINGER_EXTEND_RATIO, THUMB_STRAIGHT_ANGLE, THUMB_STRAIGHT_ANGLE_IP,
  THUMB_EXTEND_RATIO, THUMB_PALM_RATIO
- Smoothing: SMOOTHING_WINDOW, HOLD_SECONDS
- Sound: NOTE_FREQUENCIES (11 notes, C4 to F5), TONE_DURATION, TONE_VOLUME, SAMPLE_RATE
- HUD: colors (BGR), font, line thickness, panel opacity
- Keys: KEY_TOGGLE_SKELETON='s', KEY_TOGGLE_MUTE='m', KEY_QUIT=('q', Esc)

Status: not implemented yet. See docs/ROADMAP.md (Phase 2).
"""
