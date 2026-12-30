"""Flicker smoothing and hold-to-trigger timing. PURE module (no cv2 / mediapipe).

Responsibilities (docs/PROJECT_SPEC.md FR-4, FR-5):
- Per-hand majority-vote smoother over the last ``config.SMOOTHING_WINDOW`` frames,
  with history cleared when a hand disappears.
- ``HoldTracker``: fires once when the smoothed total is steady for
  ``config.HOLD_SECONDS``, re-arms only after the total changes,
  exposes progress 0.0-1.0, and ignores count 0 when no hands are visible.

Status: not implemented yet. See docs/ROADMAP.md (Phase 2).
"""
