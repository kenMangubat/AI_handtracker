# Project Specification: AI Finger Counter

> This document is the source of truth for **what** the app does and **how** it should work.
> System design (modules, data flow, diagrams) is in [ARCHITECTURE.md](ARCHITECTURE.md).
> Coding rules for AI agents are in [../AGENTS.md](../AGENTS.md).

---

## 1. Goal

Use the laptop webcam and AI hand tracking to count raised fingers in real time (**0–10, both hands**). Show the result with a skeleton overlay and an informative counter, and play a musical tone when a count is held steady.

## 2. Target Environment

| Item | Value |
| ---- | ----- |
| Device | Laptop with built-in webcam |
| OS | Windows (primary), macOS/Linux should also work |
| Python | 3.10–3.12, 64-bit |
| Hardware | CPU only, real-time target **≥ 20 FPS** at 640×480 |

## 3. Functional Requirements

### FR-1: Camera
- Open the webcam at `config.CAMERA_INDEX` (default `0`) with a requested resolution of `config.FRAME_WIDTH × config.FRAME_HEIGHT` (default 1280×720, falling back to whatever the camera gives).
- Mirror every frame horizontally (selfie view).
- If the camera can't be opened, print a helpful message and exit cleanly.

### FR-2: Hand Detection
- MediaPipe Tasks `HandLandmarker`, `RunningMode.VIDEO`, `num_hands = 2`.
- Confidence thresholds come from config (defaults: detection 0.6, presence 0.6, tracking 0.5).
- For each hand, output a `HandResult`:
  ```python
  @dataclass
  class HandResult:
      handedness: str                                   # "Left" or "Right" (user's real hand)
      score: float                                      # handedness confidence
      landmarks: list[tuple[float, float, float]]       # 21 normalized image coords (x, y in 0..1, z)
      world_landmarks: list[tuple[float, float, float]] # 21 metric 3D coords, or [] when missing
      image_aspect_ratio: float = 1.0                   # actual frame width / height
  ```
- The camera mirrors the image once. The tracker corrects reversed classifications with `SWAP_HANDEDNESS` (enabled for this setup) before resolving duplicate labels. Hand identity is independent of screen position.
- If the model file `models/hand_landmarker.task` is missing, download it once before the loop starts.

### FR-3: Finger Counting (any angle)
- For each hand, decide whether each of the 5 fingers (Thumb, Index, Middle, Ring, Pinky) is raised.
- Output a `FingerState`:
  ```python
  @dataclass
  class FingerState:
      handedness: str
      raised: dict[str, bool]   # {"Thumb": True, "Index": False, ...}
      @property
      def count(self) -> int: ...
      @property
      def raised_names(self) -> list[str]: ...
  ```
- Total = sum of both hands' counts (0–10).
- If two hands get the same handedness label (rare MediaPipe error), keep the one with the higher score and relabel the other one as the opposite hand.
- For a palm near exactly one recent palm, defer a label change for one detection. Accept a repeated change. If matching would create duplicate labels, keep the distinct classifications from this frame.

### FR-4: Smoothing
- Smooth **each hand's per-finger states** (or each hand's count) with a majority vote over the last `config.SMOOTHING_WINDOW` frames (default 5).
- Once the window is full, a one-vote majority needs agreement from the two latest samples to switch a finger. A stronger majority applies immediately. Exact ties use the latest sample.
- When a detection drops out, discard its votes immediately. The HUD may keep the last count for up to `TRACKING_GRACE_SECONDS` (default 0.12 s from the last sighting). Only current detections get skeletons. A replacement label cancels the missing hand's display grace.

### FR-5: Hold-to-Play Tone
- Track the **smoothed total**. If it stays the same for `config.HOLD_SECONDS` (default 0.5 s), play that count's tone **once**.
- Don't play again until the total changes and is held again.
- Expose hold progress (0.0–1.0) for the HUD.
- Count `0` with **no hands visible** should **not** trigger a tone (avoids beeping when the user walks away). Count `0` from a visible closed fist **does** trigger it.
- Pause progress and suppress triggers while a displayed hand is missing. Resume an unchanged count without crediting the gap. Restart the hold on a changed total or after losing all hands beyond the grace period.

### FR-6: Sound
- 11 notes, C-major scale:

  | Count | Note | Freq (Hz) |
  | ----- | ---- | --------- |
  | 0 | C4 | 261.63 |
  | 1 | D4 | 293.66 |
  | 2 | E4 | 329.63 |
  | 3 | F4 | 349.23 |
  | 4 | G4 | 392.00 |
  | 5 | A4 | 440.00 |
  | 6 | B4 | 493.88 |
  | 7 | C5 | 523.25 |
  | 8 | D5 | 587.33 |
  | 9 | E5 | 659.25 |
  | 10 | F5 | 698.46 |

- Generate sine waves with numpy (duration `config.TONE_DURATION`, default 0.25 s), with a short fade-in/out (~10 ms) to avoid clicks. Volume comes from `config.TONE_VOLUME`.
- Pre-generate all 11 buffers at startup.
- Playback must be **non-blocking**: use `sounddevice.play()`, falling back to `winsound.Beep` in a daemon thread on Windows, or to silent mode.
- Mute toggle with `m`.

### FR-7: HUD / Overlay
- **Skeleton** (toggle with `s`): 21 landmark dots plus bone lines. Raised fingertips are drawn in a highlight color, and Left and Right hands use different colors.
- **Hand label** near each wrist: `Left` / `Right`.
- **Counter panel** (semi-transparent box, top-left):
  ```
  TOTAL: 7
  Left  (2): Thumb, Index
  Right (5): Thumb, Index, Middle, Ring, Pinky
  ```
  If a hand isn't visible, show `Left  (-): not detected`.
- **Hold progress bar** under the total that fills over 0.5 s and flashes or changes color when the tone plays.
- **Status line** (bottom): `[s] Skeleton: ON  [m] Sound: ON  [q] Quit   FPS: 30`
- Window title: `AI Finger Counter`.

### FR-8: Controls

| Key | Action |
| --- | ------ |
| `s` | Toggle skeleton |
| `m` | Toggle mute |
| `q` / `Esc` | Quit |

Closing the window with the X button should also quit.

## 4. Finger Detection Algorithm

Start with **world landmarks** (3D, metric). When a finger fails the 3D test or metric data is missing, check its visible extension using the recovery rules below. Neither check depends on which direction is up on the screen.

**Landmark indices**

| Finger | MCP/CMC | PIP/MCP | DIP/IP | TIP |
| ------ | ------- | ------- | ------ | --- |
| Thumb  | 1 (CMC) | 2 (MCP) | 3 (IP) | 4 |
| Index  | 5 | 6 | 7 | 8 |
| Middle | 9 | 10 | 11 | 12 |
| Ring   | 13 | 14 | 15 | 16 |
| Pinky  | 17 | 18 | 19 | 20 |

Wrist = 0.

**Helper:** `angle(a, b, c)` is the angle in degrees at point `b` between vectors `b→a` and `b→c`. 180° means fully straight.

### Index, Middle, Ring, Pinky
A finger is **raised** when **both** of these are true:
1. **Straight:** Both `angle(MCP, PIP, DIP)` and `angle(PIP, DIP, TIP)` must exceed their limits. Index and middle use `FINGER_STRAIGHT_ANGLE` (160°) and `FINGER_STRAIGHT_ANGLE_DIP` (150°). Ring and pinky use `FINGER_ANGLE_OVERRIDES` (150° and 140°). These limits apply to both 3D and projected tests.
2. **Extended away from palm:** `dist(WRIST, TIP) > dist(WRIST, PIP) * FINGER_EXTEND_RATIO` (default 1.1).

### Thumb
The thumb bends sideways, so it needs separate rules. It is **raised** when **both** of these are true:
1. **Straight:** `angle(CMC, MCP, IP) > THUMB_STRAIGHT_ANGLE` (default 150°) **and** `angle(MCP, IP, TIP) > THUMB_STRAIGHT_ANGLE_IP` (default 150°).
2. **Away from palm:** `dist(THUMB_TIP, INDEX_MCP(5)) > dist(THUMB_IP(3), INDEX_MCP(5)) * THUMB_EXTEND_RATIO` (default 1.2) **and** `dist(THUMB_TIP, PINKY_MCP(17)) > dist(INDEX_MCP(5), PINKY_MCP(17)) * THUMB_PALM_RATIO` (default 1.0).

### Recovery from visible joints
Use `(x * image_aspect_ratio, y, 0)` so both image axes use the same scale. Define palm size as the larger of wrist-to-middle MCP distance and index-to-pinky MCP distance. Skip recovery if the palm has no size or twice the area of the wrist/index MCP/pinky MCP triangle divided by palm size squared is below `PROJECTED_PALM_MIN_AREA`.

For each missed finger, require both base-to-tip and next-joint-to-tip distances to reach the configured fractions of palm size (`PROJECTED_FINGER_MIN_REACH` and `PROJECTED_OUTER_MIN_REACH`). Use CMC and MCP for the thumb, MCP and PIP for other fingers. Then apply the same straightness and extension tests to the projected points. Keep positive 3D results even when the projection is foreshortened.

All thresholds are in `config.py` and should be tuned with real testing. Write these as **pure functions** in `finger_logic.py`, for example:

```python
def fingers_raised(world_landmarks: Sequence[Point3D]) -> dict[str, bool]: ...
```

## 5. Main Loop (pseudo-code)

```
load config
ensure model exists (download if missing)
open camera, create HandLandmarker, create ToneBank, create smoothers + HoldTracker
try:
    while True:
        frame = camera.read_mirrored()
        hands = tracker.detect(frame, timestamp_ms)
        states = [finger_logic.evaluate(h) for h in hands]
        smoothed = smoother.update(states, now=now)
        total = sum(s.count for s in smoothed.values())
        event = hold_tracker.update(total, bool(hands), now, tracking_gap=smoother.tracking_gap)
        if event.triggered and not muted: tones.play(total)
        hud.draw(frame, hands, smoothed, total, event.progress, flags, fps)
        cv2.imshow(...); handle keys
finally:
    release camera, close tracker, destroy windows
```

## 6. Non-Functional Requirements
- **Performance:** ≥ 20 FPS on a typical laptop CPU, with no frame stalls from audio.
- **Robustness:** no crash if the audio device is missing, hands leave the frame or the camera disconnects mid-run (exit gracefully).
- **Testability:** `finger_logic` and `smoothing` are covered by pytest with synthetic landmarks (straight finger, curled finger, rotated hand, upside-down hand).
- **Portability:** no hard-coded absolute paths. Resolve paths relative to the project root with `pathlib`.

## 7. Out of Scope (v1)
- Gesture recognition beyond counting (e.g., 👍, ✌️ meaning)
- Training custom models or collecting datasets
- GUI frameworks, web UI, mobile
- Recording video or screenshots
- More than 2 hands

## 8. Possible Future Ideas
- Gesture names (peace, thumbs-up, rock)
- Control laptop volume or media with counts
- Calibration mode to auto-tune thresholds
- Save session stats
