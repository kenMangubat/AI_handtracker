# AGENTS.md: Instructions for AI Coding Assistants

This file tells any AI agent (Antigravity, Copilot, Cursor, Claude, Codex, Gemini, etc.) what this project is, how it is organized and which rules to follow. **Read this file fully before making changes.**

---

## 1. Project in One Paragraph

**AI Finger Counter** is a Python desktop app. It opens the user's **laptop webcam**, detects **up to 2 hands** with **Google MediaPipe Hand Landmarker**, counts the raised fingers (**0–10 total**) at **any hand angle**, and shows a mirrored live view with a **hand skeleton overlay** and a **counter HUD** (total, per-hand counts and raised finger names). When the smoothed total stays steady for **~0.5 s**, it plays a **unique musical tone** for that count (0–10). Keyboard shortcuts toggle the skeleton (`s`), mute sound (`m`) and quit (`q`/`Esc`).

| Document | Read it for |
| -------- | ----------- |
| **[docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md)** | **What** the app must do (source of truth for behavior) |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | **How** it is built: layers, data flow, data contracts, threading, state machines, where changes go |
| **[docs/ROADMAP.md](docs/ROADMAP.md)** | Build order and current progress |

---

## 2. Agreed Design Decisions (do not change without asking the user)

| Topic | Decision |
| ----- | -------- |
| Language | Python 3.10–3.12 |
| Camera | Laptop built-in webcam via OpenCV, index from `config.CAMERA_INDEX` (default `0`) |
| View | **Mirrored** selfie view (`cv2.flip(frame, 1)`) |
| AI model | MediaPipe **Tasks API** `HandLandmarker` (`hand_landmarker.task`), `num_hands=2`, `RunningMode.VIDEO` |
| Count range | 0–10 (both hands) |
| Angle support | Must work for tilted, sideways and upside-down hands, so use **joint angles / distances, never raw screen y-coordinates** |
| Counter HUD | Total + Left count + Right count + names of raised fingers |
| Smoothing | Light smoothing (majority vote over a short frame window) |
| Sound | Different musical tone per count (C-major scale C4→F5), **non-blocking** |
| Sound trigger | Smoothed total held steady for ~0.5 s → play once. Re-arm only after the count changes |
| Controls | `s` skeleton toggle, `m` mute toggle, `q`/`Esc` quit |
| Extras NOT requested | No GUI framework (Tkinter/Qt), no cloud APIs, no LLMs, no GPU requirement, no data collection or training |

---

## 3. Folder Structure and Module Responsibilities

```
camera/
├── main.py                  # Entry point ONLY: wires modules together and runs the main loop
├── finger_counter/
│   ├── __init__.py
│   ├── config.py            # ALL constants and tunables. No magic numbers elsewhere.
│   ├── datatypes.py         # Shared dataclasses (HandResult, FingerState, HoldEvent, AppState). Stdlib only.
│   ├── camera.py            # Open webcam, read + mirror frames, release
│   ├── hand_tracker.py      # MediaPipe HandLandmarker wrapper, model auto-download, returns plain data
│   ├── finger_logic.py      # Pure functions: landmarks → which fingers are raised (NO cv2/mediapipe imports)
│   ├── smoothing.py         # Pure classes: majority-vote smoothing + hold timer (NO cv2/mediapipe imports)
│   ├── sound.py             # Generate sine tones with numpy, play non-blocking (sounddevice; winsound fallback)
│   └── hud.py               # Draw skeleton, counter panel, finger names, hold progress, help text
├── models/                  # hand_landmarker.task lives here (git-ignored, auto-downloaded)
├── tests/                   # pytest unit tests for finger_logic and smoothing
└── docs/
    ├── PROJECT_SPEC.md
    ├── ARCHITECTURE.md
    └── ROADMAP.md
```

### Dependency direction (keep it one-way)

```
main.py → camera, hand_tracker, finger_logic, smoothing, sound, hud, config, datatypes
hud.py → config, datatypes
hand_tracker.py → config, datatypes
finger_logic.py → config, datatypes (pure Python/numpy only)
smoothing.py → config, datatypes    (pure Python only)
sound.py → config
camera.py → config
config.py, datatypes.py → nothing (stdlib only)
```

Modules never call each other directly. `main.py` passes data between them. Diagrams are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

`finger_logic.py` and `smoothing.py` **must stay pure** (no OpenCV, no MediaPipe, no camera) so they can be unit-tested with synthetic landmark data.

---

## 4. Coding Rules

1. **Configuration:** every threshold, color, size, key binding, note frequency and timing lives in `config.py`.
2. **Type hints + docstrings** on all public functions and classes.
3. **Data passing:** use the shared `@dataclass`es in `datatypes.py` (`HandResult`, `FingerState`, `HoldEvent`, `AppState`) instead of passing raw MediaPipe objects between modules. Only `hand_tracker.py` touches MediaPipe types.
4. **Never block the video loop.** Sound must play asynchronously, and model download happens once before the loop starts.
5. **Mirroring and handedness:** flip the frame **before** inference. MediaPipe assumes mirrored (selfie) input when it labels handedness, so after flipping, its `Left`/`Right` labels match the user's real hands. **Do not swap the labels.**
6. **Use the MediaPipe Tasks API** (`mediapipe.tasks.python.vision.HandLandmarker`). Do **not** use the legacy `mp.solutions.hands` API, because recent MediaPipe releases no longer ship it.
7. **Draw the skeleton yourself** with OpenCV using the 21-landmark connection list in `hud.py`. Don't depend on MediaPipe drawing utilities.
8. **Graceful errors:** clear messages if the camera can't open, the model can't download or audio is unavailable. A missing audio device must **not** crash the app (just disable sound).
9. **Clean shutdown:** always release the camera, close the landmarker and destroy windows (`try/finally`).
10. **Style:** PEP 8, f-strings, `pathlib` for paths, no wildcard imports.
11. **Dependencies:** only add packages that are really needed, pin minimum versions in `requirements.txt` and mention new ones in the README.

---

## 5. Key Technical Notes

- **Landmark indices** (MediaPipe hand): `0` wrist; thumb `1 CMC, 2 MCP, 3 IP, 4 TIP`; index `5 MCP, 6 PIP, 7 DIP, 8 TIP`; middle `9–12`; ring `13–16`; pinky `17–20`.
- Prefer **world landmarks** (`hand_world_landmarks`, metric 3D) for angle math. Use normalized image landmarks for drawing.
- **Video mode** needs monotonically increasing timestamps in ms. Use `time.monotonic()`.
- Model URL:
  `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`

See **docs/PROJECT_SPEC.md § Finger Detection Algorithm** for the exact counting logic.

---

## 6. Workflow for Agents

1. Read `docs/PROJECT_SPEC.md`, `docs/ARCHITECTURE.md` and `docs/ROADMAP.md`.
2. Pick the next unchecked item in the roadmap and implement **only that scope**.
3. Run the tests (`pytest`) and, where possible, run the app (`python main.py`).
4. Tick the item in `docs/ROADMAP.md` and add a short note.
5. If a change contradicts §2 (Agreed Design Decisions), **ask the user first**.
6. If you change module responsibilities, data contracts or dependencies, update `docs/ARCHITECTURE.md` in the same change.

## 7. Commands

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
pip install -r requirements.txt
python main.py                    # run the app
pytest                            # run unit tests
```
