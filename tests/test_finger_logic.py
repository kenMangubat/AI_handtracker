"""Unit tests for finger_counter.finger_logic and finger_counter.smoothing.

Planned cases (docs/PROJECT_SPEC.md §6):
- Synthetic open hand -> 5 raised; fist -> 0 raised.
- Same hands rotated 90 degrees and upside-down -> same results.
- Individual finger curled -> correct finger reported down.
- Smoother removes single-frame flicker; history resets when a hand disappears.
- HoldTracker fires once after HOLD_SECONDS, re-arms on change,
  ignores 0 when no hands are visible.

Status: not implemented yet. See docs/ROADMAP.md (Phase 4).
"""
