"""MediaPipe Hand Landmarker wrapper. The ONLY module that imports MediaPipe.

Responsibilities (docs/PROJECT_SPEC.md FR-2):
- Download ``models/hand_landmarker.task`` if it is missing.
- Create a Tasks API ``HandLandmarker`` (RunningMode.VIDEO, num_hands=2).
- Accept an already-mirrored BGR frame + monotonic timestamp (ms).
- Return a list of plain ``HandResult`` dataclasses (handedness, score,
  normalized landmarks, world landmarks). No MediaPipe objects leak out.
- Do NOT swap Left/Right labels: the frame is mirrored before inference,
  which matches MediaPipe's handedness assumption.

Status: not implemented yet. See docs/ROADMAP.md (Phase 2).
"""
