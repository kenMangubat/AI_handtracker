"""Shared plain-data types passed between modules. Foundation layer (no dependencies).

Planned dataclasses (see docs/ARCHITECTURE.md §4):
- ``HandResult``: handedness, score, 21 normalized landmarks, 21 world landmarks.
- ``FingerState``: handedness, raised (finger name -> bool), ``count``, ``raised_names``.
- ``HoldEvent``: value, progress (0.0-1.0), triggered (True for one frame).
- ``AppState``: show_skeleton, muted, fps, running.

Only stdlib imports (dataclasses, typing) are allowed here.

Status: not implemented yet. See docs/ROADMAP.md (Phase 2).
"""
