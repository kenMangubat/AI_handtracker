<p align="center">
  <img src="assets/app_icon.png" alt="AI Finger Counter Icon" width="128" />
</p>

# ✋ AI Finger Counter

A real-time finger counting app that uses your **laptop webcam** and AI hand tracking to count how many fingers you are holding up, **0–10 across both hands**. It draws a live hand skeleton over the video, shows which fingers are raised, and plays a **different musical tone** for each count when you hold it steady.

Everything runs **locally on your CPU**. No GPU, no cloud API, no internet needed after the first run.

> **Status:** 🚧 In development. See [docs/ROADMAP.md](docs/ROADMAP.md) for progress.

---

## ✨ Features

- 🎥 **Live webcam feed** in a mirrored selfie view
- 🦴 **Hand skeleton overlay** showing 21 landmarks per hand, with raised fingertips highlighted
- 🔢 **Finger counter**
  - Total count across both hands (0–10)
  - Separate Left / Right hand counts
  - Names of the raised fingers (e.g. `Right (3): Thumb, Index, Middle`)
- 🔄 **Works at any hand angle**: tilted, sideways or upside-down hands are still counted correctly
- 🧘 **Flicker-free**: light smoothing keeps the number stable without feeling laggy
- 🎵 **Musical tones**: hold a count steady for about 0.5 s and a unique note plays (11 notes for 0–10)
- ⌨️ **Keyboard shortcuts** to toggle the skeleton, mute sound and quit

---

## 🧠 How It Works

1. **OpenCV** grabs frames from the laptop camera and mirrors them.
2. **Google MediaPipe Hand Landmarker** (a small pre-trained AI model) finds up to 2 hands and returns 21 3D landmarks for each one, plus whether it is the Left or Right hand.
3. **Finger logic** uses joint angles and distances relative to the palm to decide whether each finger is extended. Because it does not rely on "up" on the screen, any hand orientation works.
4. **Smoothing** takes a majority vote over the last few frames so the count doesn't flicker.
5. When the total stays the same for about 0.5 s, a **musical tone** for that number plays in the background.
6. **OpenCV** draws the skeleton and counter HUD and shows the window.

```
Webcam → Mirror → MediaPipe (21 landmarks × 2 hands) → Finger logic → Smoothing → HUD + Tones
```

For the full system design with diagrams, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 📁 Project Structure

```
camera/
├── main.py                  # Entry point: runs the app
├── finger_counter/          # Application package
│   ├── __init__.py
│   ├── config.py            # All tunable settings (camera, thresholds, notes, colors, keys)
│   ├── datatypes.py         # Shared data classes passed between modules
│   ├── camera.py            # Webcam capture + mirroring
│   ├── hand_tracker.py      # MediaPipe Hand Landmarker wrapper (+ model auto-download)
│   ├── finger_logic.py      # Any-angle "is this finger raised?" logic
│   ├── smoothing.py         # Flicker smoothing + 0.5 s hold detection
│   ├── sound.py             # Non-blocking musical tone player
│   └── hud.py               # Skeleton + counter drawing
├── assets/                  # 3D app icon (.png and multi-size Windows .ico)
├── models/                  # MediaPipe model file (downloaded automatically, not committed)
├── tests/                   # Unit tests (pytest)
├── docs/
│   ├── PROJECT_SPEC.md      # Full functional + technical specification
│   ├── ARCHITECTURE.md      # System design: layers, data flow, diagrams
│   └── ROADMAP.md           # Build plan and progress checklist
├── AGENTS.md                # Instructions for AI coding assistants
├── requirements.txt
└── .gitignore
```

---

## 🚀 Getting Started

### Requirements

- **Python 3.10 – 3.12** (64-bit). MediaPipe may not support the newest Python version yet.
- A webcam (a built-in laptop camera works)
- Windows, macOS or Linux

### Installation

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Run

```bash
python main.py
```

On the first run, the app downloads the MediaPipe hand model (about 8 MB) into `models/`.

### Guided accuracy check

Close the main app and run `python -m tests.live_accuracy`. After a 10-second countdown, follow the hand prompts. “Nails” means the backs of your hands face the camera. Keep hands marked “hide” out of view.

The check waits for the requested number of hands before measuring each pose. If your hands are in position but detection fails, press **Enter** to score the miss. **Space** pauses or resumes, **R** repeats the previous pose, and **Q** ends the session. The terminal shows count, hand-label and exact finger matches. No video or landmark files are saved.

### Performance checks

- `python -m tests.benchmark` measures geometry, smoothing and drawing with scripted two-hand poses at 640×480 and 1280×720. It runs without the webcam.
- `python -m tests.benchmark --live` opens a muted preview. Follow the prompts to show zero, one and two hands. Each stage measures five seconds after detection and reports FPS, matching frames, CPU time per frame and processing times. Press **Q** or **Esc** to stop.

The p95 column shows the time that 95% of frames finished within. CPU time can exceed elapsed time when several cores work on a frame.

---

## ⌨️ Controls

| Key           | Action                       |
| ------------- | ---------------------------- |
| `s`           | Toggle hand skeleton on/off  |
| `m`           | Mute / unmute tones          |
| `q` or `Esc`  | Quit                         |

---

## 🎵 Count → Tone Map

Each count plays one note of an ascending C-major scale:

| Count | 0  | 1  | 2  | 3  | 4  | 5  | 6  | 7  | 8  | 9  | 10 |
| ----- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Note  | C4 | D4 | E4 | F4 | G4 | A4 | B4 | C5 | D5 | E5 | F5 |

You can change the notes in `finger_counter/config.py`.

---

## 🛠️ Troubleshooting

| Problem | Fix |
| ------- | --- |
| Black window / "Cannot open camera" | Close other apps using the camera (Zoom, Teams, browser). Try `CAMERA_INDEX = 1` in `config.py`. On Windows, check *Settings → Privacy → Camera*. |
| `pip install mediapipe` fails | Use Python 3.10–3.12 (64-bit). |
| Wrong count | Keep the wrist and fingertips in view. The app checks both 3D joints and visible finger extension. Try an open palm and a peace sign, then turn your hand over. |
| Left and Right are reversed | Change `SWAP_HANDEDNESS` in `finger_counter/config.py` and restart. This setup uses `True`. Set it to `False` if your camera and model already give the correct labels. The selfie view stays mirrored. |
| No sound | Press `m` to unmute and check your system volume. |

---

## 🧰 Tech Stack

- [Python](https://www.python.org/)
- [OpenCV](https://opencv.org/) for camera capture and drawing
- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) for AI hand tracking
- [NumPy](https://numpy.org/) for geometry math and tone generation
- [Pillow](https://python-pillow.org/) for crisp HUD typography and glass panels
- [sounddevice](https://python-sounddevice.readthedocs.io/) for non-blocking audio playback

---

## 🤝 Contributing

Pull requests are welcome. Please read [AGENTS.md](AGENTS.md), [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) first so changes stay consistent with the design.

## 📄 License

Add a license of your choice (MIT is a common pick) as a `LICENSE` file before publishing.
