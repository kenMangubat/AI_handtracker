# Architecture: AI Finger Counter

> **Purpose of this document:** a map of how the system is put together, so any developer or AI agent can find the right module, understand the data that flows between modules and add changes without breaking the design.
>
> - **What** the app does → [PROJECT_SPEC.md](PROJECT_SPEC.md)
> - **How** it is built (this file) → modules, data flow, contracts, threading, state
> - **Rules** for agents → [../AGENTS.md](../AGENTS.md)
> - **Progress** → [ROADMAP.md](ROADMAP.md)

---

## 1. Big Picture

The app is a **single-process, single-window, real-time pipeline**. Each video frame passes through a fixed chain of stages. Every stage is its own module with one job.

```mermaid
flowchart LR
    CAM["Laptop Webcam"] --> C["camera.py<br/>capture + mirror"]
    C --> T["hand_tracker.py<br/>MediaPipe AI"]
    T --> F["finger_logic.py<br/>raised fingers"]
    F --> S["smoothing.py<br/>majority vote + hold timer"]
    S --> SND["sound.py<br/>musical tone"]
    S --> H["hud.py<br/>skeleton + counter"]
    T --> H
    H --> WIN["OpenCV Window"]
    KEY["Keyboard s / m / q"] --> M["main.py<br/>loop + app state"]
    M -.controls.-> H
    M -.controls.-> SND
```

`main.py` is the **orchestrator**: it owns the loop and the app state (skeleton on/off, muted, FPS) and calls each module in order. Modules **never call each other directly**. They only receive data from `main.py` and return data to it.

---

## 2. Layers

```mermaid
flowchart TD
    subgraph L1["Layer 1: Orchestration"]
        MAIN["main.py"]
    end
    subgraph L2["Layer 2: I/O Adapters (touch hardware or libraries)"]
        CAMERA["camera.py (OpenCV)"]
        TRACKER["hand_tracker.py (MediaPipe)"]
        SOUND["sound.py (sounddevice / winsound)"]
        HUD["hud.py (OpenCV drawing)"]
    end
    subgraph L3["Layer 3: Pure Logic (no I/O, fully unit-tested)"]
        LOGIC["finger_logic.py"]
        SMOOTH["smoothing.py"]
    end
    subgraph L4["Layer 4: Foundation (no dependencies)"]
        CONFIG["config.py"]
        TYPES["datatypes.py"]
    end
    MAIN --> CAMERA & TRACKER & SOUND & HUD & LOGIC & SMOOTH
    CAMERA & TRACKER & SOUND & HUD --> CONFIG
    LOGIC & SMOOTH --> CONFIG
    TRACKER & HUD & LOGIC & SMOOTH --> TYPES
```

**Rules:**
- Arrows only point **downward**. A lower layer never imports a higher one.
- **Layer 3 is pure.** It doesn't import `cv2`, `mediapipe`, `sounddevice` or touch the camera, and only uses the Python stdlib, `numpy`, `config` and `datatypes`. This lets it be tested with fake landmark data.
- **Only `hand_tracker.py` imports `mediapipe`.** It converts MediaPipe results into plain dataclasses right away.
- OpenCV handles camera capture, RGB conversion in the tracker, HUD drawing and window management. `main.py` sets the OpenCV thread count and uses `pollKey` on the native Win32 backend with `waitKey(1)` elsewhere.

---

## 3. Module Reference

| Module | Layer | Owns | Public API (planned) | Imports |
| ------ | ----- | ---- | -------------------- | ------- |
| `main.py` | 1 | Main loop, `AppState`, key handling, FPS, startup and shutdown | `main()` | everything below |
| `camera.py` | 2 | `cv2.VideoCapture` | `Camera(index, width, height)`, `.read() -> np.ndarray \| None` (mirrored BGR), `.release()` | cv2, config |
| `hand_tracker.py` | 2 | MediaPipe `HandLandmarker`, model file | `ensure_model() -> Path`, `HandTracker()`, `.detect(frame_bgr, timestamp_ms) -> list[HandResult]`, `.close()` | mediapipe, cv2*, config, datatypes |
| `finger_logic.py` | 3 | Geometry rules | `angle(a, b, c) -> float`, `fingers_raised(world_lm) -> dict[str, bool]`, `evaluate(hand: HandResult) -> FingerState` | math, config, datatypes |
| `smoothing.py` | 3 | Frame history, display grace, hold timer | `HandSmoother.update(states, *, now=None) -> dict[str, FingerState]`, `HoldTracker.update(total, hands_visible, now, *, tracking_gap=False) -> HoldEvent` | config, datatypes |
| `sound.py` | 2 | Audio buffers + backend | `TonePlayer()`, `.play(count)`, `.available: bool` | numpy, sounddevice / winsound, config |
| `hud.py` | 2 | All drawing | `draw(frame, hands, states, total, hold, app_state) -> None` (draws in place) | cv2, numpy, Pillow (optional), config, datatypes |
| `config.py` | 4 | Constants only | module-level UPPER_CASE constants | pathlib only |
| `datatypes.py` | 4 | Shared dataclasses | see §4 | dataclasses, typing only |

\* only for BGR→RGB conversion before building the `mp.Image`.

---

## 4. Data Contracts

All data passed between modules uses these dataclasses, defined in **`finger_counter/datatypes.py`**. Raw MediaPipe or OpenCV objects never cross module boundaries, except the frame (`np.ndarray`).

```mermaid
classDiagram
    class HandResult {
        +str handedness  "Left or Right"
        +float score
        +list landmarks  "21 x (x, y, z) normalized"
        +list world_landmarks  "21 metric points or empty"
        +float image_aspect_ratio "frame width / height"
    }
    class FingerState {
        +str handedness
        +dict raised  "Thumb..Pinky -> bool"
        +int count
        +list raised_names
    }
    class HoldEvent {
        +int value
        +float progress  "0.0 - 1.0"
        +bool triggered  "True on the single frame the tone fires"
    }
    class AppState {
        +bool show_skeleton
        +bool muted
        +float fps
        +bool running
        +bool sound_available
    }
    HandResult --> FingerState : finger_logic.evaluate()
    FingerState --> HoldEvent : sum of counts to HoldTracker
```

| Type | Produced by | Consumed by |
| ---- | ----------- | ----------- |
| `np.ndarray` frame (BGR, mirrored) | `camera` | `hand_tracker`, `hud`, `main` |
| `list[HandResult]` (0–2 items) | `hand_tracker` | `finger_logic`, `hud` |
| `FingerState` (raw, per hand) | `finger_logic` | `smoothing` |
| `dict[str, FingerState]` (smoothed, keyed `"Left"`/`"Right"`) | `smoothing.HandSmoother` | `hud`, `main` (total) |
| `HoldEvent` | `smoothing.HoldTracker` | `main` (→ `sound`), `hud` |
| `AppState` | `main` | `hud` |

**Conventions:**
- Finger names are always exactly `"Thumb"`, `"Index"`, `"Middle"`, `"Ring"`, `"Pinky"`, in that order. Define them once as `config.FINGER_NAMES`.
- The camera mirrors the frame once. `hand_tracker` applies `SWAP_HANDEDNESS` and resolves duplicates. A unique match within `LABEL_MATCH_PALM_FRACTION` of the current wrist-to-middle-knuckle length can defer a label switch by one detection. Matching uses the palm midpoint and ignores old or ambiguous matches. Smoothing and drawing consume the same corrected labels.
- Each hand has **21** normalized image points and the actual frame aspect ratio. Metric landmarks are either 21 points or an empty list. `finger_logic.evaluate` starts with metric geometry and checks missed fingers against the aspect-corrected image skeleton when the palm is clearly visible (PROJECT_SPEC §4).

---

## 5. Per-Frame Sequence

```mermaid
sequenceDiagram
    participant M as main.py
    participant C as camera
    participant T as hand_tracker
    participant F as finger_logic
    participant S as smoothing
    participant A as sound
    participant H as hud
    M->>C: read()
    C-->>M: mirrored frame
    M->>T: detect(frame, timestamp_ms)
    T-->>M: list of HandResult
    loop each hand
        M->>F: evaluate(hand)
        F-->>M: FingerState (raw)
    end
    M->>S: HandSmoother.update(raw states, now=now)
    S-->>M: smoothed states by hand
    M->>S: HoldTracker.update(total, bool(hands), now, tracking_gap=smoother.tracking_gap)
    S-->>M: HoldEvent
    opt event.triggered and not muted
        M->>A: play(total) (returns immediately)
    end
    M->>H: draw(frame, hands, states, total, event, app_state)
    M->>M: imshow + pump window events + update AppState
```

**Timing budget** (target ≥ 20 FPS, so ≤ 50 ms per frame): camera read ~5–15 ms, MediaPipe ~15–30 ms on CPU, logic + smoothing < 1 ms, drawing ~2–5 ms. Audio plays asynchronously. The displayed FPS is the reciprocal of the exponentially smoothed frame duration. The first frame establishes a timestamp.

The HUD caches the counter header and two hand rows separately. Each uses a slice of the same background, and the renderer rounds shared edges once per scale to avoid seams. Caches contain rendered artwork only.

---

## 6. State and State Machines

### 6.1 Where state lives

| State | Owner | Lifetime |
| ----- | ----- | -------- |
| `show_skeleton`, `muted`, `fps`, `running` | `AppState` in `main.py` | whole run |
| Last N finger states per hand | `HandSmoother` | cleared per hand when that hand disappears |
| Last displayed fingers and sighting time | `HandSmoother` | retained through short gaps only when timestamps are supplied |
| Current held value, start time, last confirmed time, pause and fired flags | `HoldTracker` | reset on loss of all hands beyond grace |
| Previous detections and deferred label changes | `HandTracker` | eligible for matching within `TRACKING_GRACE_SECONDS` |
| Last timestamp sent to MediaPipe | `HandTracker` | whole run (must strictly increase) |
| Pre-generated tone buffers | `TonePlayer` | whole run |

All other modules are **stateless**.

### 6.2 HoldTracker state machine

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Holding : hands visible
    Holding --> Holding : same total and elapsed below HOLD_SECONDS
    Holding --> Holding : total changed, restart timer
    Holding --> Fired : same total for HOLD_SECONDS, emit triggered
    Fired --> Fired : same total, no repeat
    Fired --> Holding : total changed, restart timer
    Holding --> Paused : brief tracking gap
    Fired --> Paused : brief tracking gap
    Paused --> Holding : resume unfinished hold or start new count
    Paused --> Fired : same completed hold, no trigger
    Paused --> Idle : all hands lost beyond grace
    Holding --> Idle : no hands after grace
    Fired --> Idle : no hands after grace
```

- `progress = min(elapsed / HOLD_SECONDS, 1.0)` while Holding, `1.0` in Fired and `0.0` in Idle.
- The smoother uses a short majority window. A rolling one-vote margin must agree with the two newest readings to change a finger. Missing hands lose their vote history immediately. An unconfirmed display state sets `tracking_gap`, freezing the timer until the next confirmed frame. The HUD receives only current landmarks for drawing skeletons.
- `triggered` is `True` for **exactly one frame**: the transition into Fired.
- Idle (no hands) never fires, so walking away doesn't play the "0" tone.

---

## 7. Concurrency Model

| Thread | What runs there |
| ------ | --------------- |
| **Main thread** | Capture, synchronous inference, logic, drawing, `imshow` and keyboard handling. `OPENCV_THREADS` limits OpenCV's internal parallelism independently of MediaPipe. |
| **Audio thread** (owned by the backend) | `sounddevice.play()` streams in PortAudio's own callback thread. The `winsound.Beep` fallback runs in a `daemon=True` thread started by `TonePlayer` |

- No locks are needed. The main thread only *starts* playback and never waits for it.
- Starting a new tone while one is playing **replaces** it, since `sounddevice.play` stops the previous one. That's acceptable.
- Don't add threads for camera capture or inference in v1. Keep it simple unless FPS falls below target.

---

## 8. Lifecycle and Error Handling

```mermaid
flowchart TD
    START(["python main.py"]) --> MODEL{"model file exists?"}
    MODEL -- no --> DL["download to models/"] --> DLOK{"ok?"}
    DLOK -- no --> E1["print clear error, exit 1"]
    DLOK -- yes --> CAMOPEN
    MODEL -- yes --> CAMOPEN{"camera opens?"}
    CAMOPEN -- no --> E2["print camera help, exit 1"]
    CAMOPEN -- yes --> AUDIO{"audio available?"}
    AUDIO -- no --> WARN["warn, sound disabled"] --> LOOP
    AUDIO -- yes --> LOOP["main loop"]
    LOOP --> EXIT{"q / Esc / window closed / camera lost?"}
    EXIT -- no --> LOOP
    EXIT -- yes --> CLEAN["finally: release camera, close tracker, destroyAllWindows"]
    CLEAN --> END(["exit 0"])
```

| Failure | Behavior |
| ------- | -------- |
| Model download fails | Fatal: message with the manual download URL and target path |
| Camera can't open | Fatal: message with tips (close other apps, try another `CAMERA_INDEX`, privacy settings) |
| Camera read fails mid-run | Retry a few frames, then exit the loop gracefully |
| No audio device / backend error | **Non-fatal**: `TonePlayer.available = False`, HUD shows `Sound: N/A` |
| No hands in frame | Playback is suppressed immediately. After the short grace period the counter shows `-` and HoldTracker goes Idle. |
| Two hands with the same label | Fix in `hand_tracker` (keep higher score, relabel the other one) |

Cleanup always runs in a `try/finally` block in `main.py`.

---

## 9. Configuration Flow

`config.py` is the single source of every number and setting. Modules read `config.X` at construction time or call time and **never** hard-code values.

```
config.py
 ├── CAMERA_*        → camera.py
 ├── MODEL_*, *_CONFIDENCE, NUM_HANDS → hand_tracker.py
 ├── FINGER_*, THUMB_*, FINGER_NAMES  → finger_logic.py
 ├── SMOOTHING_WINDOW, HOLD_SECONDS   → smoothing.py
 ├── NOTE_FREQUENCIES, TONE_*, SAMPLE_RATE → sound.py
 ├── COLOR_*, FONT_*, PANEL_*          → hud.py
 └── KEY_*, WINDOW_NAME                → main.py
```

---

## 10. Testing Strategy

Run `python -m tests.benchmark` for scripted two-hand workloads or append `--live` for the guided camera benchmark. Live timings include preview drawing and event handling. Each stage begins after the target number of hands is detected continuously, then includes subsequent misses in the measurements.

| Level | Target | How |
| ----- | ------ | --- |
| Unit | `finger_logic` | Build synthetic 21-point hands (open, fist, single finger), then **rotate them** (90°, 180°, arbitrary 3D) and check that the results don't change |
| Unit | `smoothing` | Feed scripted sequences and inject `now` timestamps (don't sleep) to test hold, fire-once, re-arm and Idle |
| Guided | Webcam accuracy | `python -m tests.live_accuracy` runs the production camera, tracker, finger logic and smoother with prompts for both sides and four views. It prints aggregate results without saving frames or landmarks. |
| Manual | Full app | Run `python main.py` and check every count 0–10, with both hands at several angles and under different lighting |

I/O modules (`camera`, `hand_tracker`, `sound`, `hud`) are checked manually. Their logic is kept thin on purpose.

---

## 11. How to Extend (where changes go)

| You want to… | Change here | Don't touch |
| ------------ | ----------- | ----------- |
| Tune detection accuracy | `config.py` thresholds | algorithm code (unless the thresholds can't fix it) |
| Change the counting algorithm | `finger_logic.py` + its tests | other modules |
| Change notes / volume / duration | `config.py` | `sound.py` |
| Change colors / layout | `hud.py`, `config.py` | logic modules |
| Add a new key shortcut | `config.py` (`KEY_*`) + `main.py` key handler + `hud.py` status line | — |
| Add gesture recognition (future) | new pure module `gestures.py` (Layer 3) fed by `FingerState` | `finger_logic.py` contract |
| Trigger laptop actions (future) | new Layer 2 module `actions.py`, called from `main.py` on `HoldEvent.triggered` | `sound.py` |

If a change would break a rule in §2 (layers) or §4 (contracts), update this document **in the same change** and ask the user if it affects an agreed design decision in AGENTS.md §2.
