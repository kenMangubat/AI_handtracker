"""Any-angle finger state logic. PURE module (no cv2 / mediapipe imports).

Responsibilities (docs/PROJECT_SPEC.md FR-3 and §4):
- ``angle(a, b, c)`` helper (degrees at point b).
- ``fingers_raised(world_landmarks) -> dict[str, bool]`` for
  Thumb, Index, Middle, Ring, Pinky using joint angles + distances,
  never raw screen y-coordinates.
- ``FingerState`` dataclass with ``count`` and ``raised_names``.

Status: not implemented yet. See docs/ROADMAP.md (Phase 2).
"""
