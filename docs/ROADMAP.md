# Roadmap and Progress

Build the project **in this order**. After finishing a step, tick its box and add a short note under **Changelog**.
Specification: [PROJECT_SPEC.md](PROJECT_SPEC.md) · Architecture: [ARCHITECTURE.md](ARCHITECTURE.md) · Agent rules: [../AGENTS.md](../AGENTS.md)

## Phase 0: Planning
- [x] Define requirements with the user
- [x] Create folder structure, README, AGENTS.md, spec and roadmap
- [x] Write architecture document (layers, data contracts, sequence, state machine, threading)

## Phase 1: Environment
- [x] Install Python 3.10–3.12 (64-bit) and create `.venv`
- [x] `pip install -r requirements.txt` succeeds
- [x] Verify webcam opens with OpenCV

## Phase 2: Core Modules
- [x] `config.py`: all constants (camera, model, thresholds, smoothing, hold, notes, colors, keys)
- [x] `datatypes.py`: `HandResult`, `FingerState`, `HoldEvent`, `AppState`
- [x] `camera.py`: open, read mirrored frame, release, error handling
- [x] `hand_tracker.py`: model auto-download, HandLandmarker (VIDEO mode, 2 hands), return `HandResult` list
- [x] `finger_logic.py`: any-angle finger rules, `FingerState`
- [x] `smoothing.py`: majority-vote smoother per hand + `HoldTracker`
- [x] `sound.py`: pre-generated tones, non-blocking play, mute, safe fallback
- [x] `hud.py`: skeleton, hand labels, counter panel, hold bar, status line

## Phase 3: Integration
- [ ] `main.py`: main loop, key handling (`s`, `m`, `q`/`Esc`), window-close detection, FPS, clean shutdown

## Phase 4: Testing and Tuning
- [ ] Unit tests for `finger_logic` (straight, curled, rotated, upside-down synthetic hands)
- [ ] Unit tests for `smoothing` / `HoldTracker`
- [ ] Manual test: every count 0–10 with both hands at several angles
- [ ] Tune thresholds in `config.py` from the real-world tests

## Phase 5: Polish and Publish
- [ ] Update README (screenshot/GIF, final instructions)
- [ ] Add a `LICENSE`
- [ ] Push to GitHub

---

## Changelog
- **2026-12-30**: Project planned. Structure and documentation created.
- **2026-12-30**: Added `docs/ARCHITECTURE.md` and the `datatypes.py` module for shared dataclasses.
- **2026-12-30**: Completed Phase 1 — installed Python 3.12.10 (64-bit), created `.venv`, installed dependencies (`opencv-python`, `mediapipe`, `numpy`, `sounddevice`, `pytest`), and verified laptop webcam capture (`640×480`).
- **2026-12-30**: Completed Phase 2 — implemented all 8 core modules in `finger_counter/` (`config.py`, `datatypes.py`, `camera.py`, `hand_tracker.py`, `finger_logic.py`, `smoothing.py`, `sound.py`, `hud.py`) and verified layer boundaries, pure logic, `sounddevice` backend, and HUD rendering.
