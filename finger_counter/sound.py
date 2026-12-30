"""Non-blocking musical tone player.

Responsibilities (docs/PROJECT_SPEC.md FR-6):
- Pre-generate 11 sine-wave buffers (counts 0-10, C-major scale C4 to F5)
  with numpy, using short fade-in/out to avoid clicks.
- Play without blocking the video loop (sounddevice; winsound thread fallback
  on Windows; otherwise silent).
- Support mute toggle. Never crash if no audio device is available.

Status: not implemented yet. See docs/ROADMAP.md (Phase 2).
"""
