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
- [x] `main.py`: main loop, key handling (`s`, `m`, `q`/`Esc`), window-close detection, FPS, clean shutdown

## Phase 4: Testing and Tuning
- [x] Unit tests for `finger_logic` (straight, curled, rotated, upside-down synthetic hands)
- [x] Unit tests for `smoothing` / `HoldTracker` and a headless test for muted playback
- [x] Phase 4B detection stability — filter alternating votes, bridge brief gaps, stabilize hand labels and pause tone timing during uncertain frames
- [x] Phase 4C manual test: verify Left and Right separately, then every count 0–10 at several angles with palms and backs of hands facing the camera
- [x] Tune thresholds in `config.py` from the real-world tests
- [x] Phase 4D performance optimization — benchmark CPU time and frame latency, optimize geometry and HUD rendering, and verify live throughput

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
- **2026-12-30**: Completed Phase 3 — implemented `main.py` integration loop, upgraded `hud.py` to a modern frosted-glass UI with `Segoe UI` typography (via `Pillow` with OpenCV fallback), visual finger pills, glowing raised fingertips, and floating bottom control dock, downloaded `models/hand_landmarker.task`, and verified end-to-end pipeline (~49 FPS on CPU).
- **2026-12-30**: Phase 4 added tests for palm-facing undercounts, rotated poses and hand labels. Added an image-based check for missed fingers and corrected reversed labels while preserving the mirrored view. Live verification remains open.
- **2026-12-30**: Completed Phase 4A automated testing. Added 23 smoothing and hold-timer cases plus one app-loop test with simulated inputs and audio. All 68 tests passed.
- **2026-12-31**: Completed Phase 4B. Added a 120 ms display grace period, split-vote stabilization and nearby palm matching. All 81 tests and a 40-frame headless run passed with simulated inputs. Live testing and threshold tuning remain open.
- **2026-12-31**: Completed Phase 4C. The first timed check missed the expected hand count on 42 of 46 prompts. Added a hand-presence check before scoring. The repeat verified both sides (44/44 frames) and matched 899/957 requested totals (93.9%) across the four 0–10 passes before tuning. These scores measure held poses after acquisition. They exclude time spent waiting for hands.
- On 510 sampled frames with matching labels, the looser joint limits reduced raw non-thumb errors from 12 to 10, both improvements on the ring or pinky. Applied those limits only to those two fingers. Alternative thumb settings increased errors. The full post-change webcam score remains unmeasured.
- **2026-12-31**: Completed Phase 4D. Replaced per-joint array allocations with scalar math, cached HUD sections independently and limited OpenCV parallelism. Paired 720p benchmarks with changing poses measured post-inference mean time of 2.41 → 1.01 ms and p95 of 10.54 → 1.36 ms over 576 frames per version.
- The muted 720p live run averaged 30.0, 25.0 and 30.1 FPS during zero-, one- and two-hand prompts. The detected hand count matched the prompt on 116/150, 123/124 and 131/150 frames respectively. Earlier empty-view trials varied from 16.9 to 30.0 FPS. All 97 automated tests passed.
