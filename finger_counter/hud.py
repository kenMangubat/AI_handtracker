"""On-screen drawing (HUD) with OpenCV.

Responsibilities (docs/PROJECT_SPEC.md FR-7):
- Hand skeleton: 21 landmark dots + bone lines (own HAND_CONNECTIONS list),
  raised fingertips highlighted, different color per hand. Toggleable.
- Left/Right label near each wrist.
- Semi-transparent counter panel: TOTAL, Left (n): names, Right (n): names.
- Hold progress bar (fills over HOLD_SECONDS, flashes when a tone plays).
- Bottom status line: skeleton/sound state, key hints, FPS.

Status: not implemented yet. See docs/ROADMAP.md (Phase 2).
"""
