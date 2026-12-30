"""Guided, local webcam check. Run with python -m tests.live_accuracy."""

from collections import Counter
from dataclasses import dataclass, field
import time

import cv2
import numpy as np

from finger_counter import config, finger_logic
from finger_counter.camera import Camera, CameraError
from finger_counter.datatypes import FingerState, HandResult
from finger_counter.hand_tracker import HandTracker
from finger_counter.smoothing import HandSmoother


_POSES = (
    (), ("Index",), ("Index", "Middle"), ("Index", "Middle", "Ring"),
    ("Index", "Middle", "Ring", "Pinky"), config.FINGER_NAMES,
)
_NAMES = ("fist", "index", "index + middle", "index + middle + ring",
          "four (thumb tucked)", "open hand")


@dataclass(frozen=True)
class Trial:
    """A requested gesture, with absent hands distinguished from fists."""

    view: str
    target: dict[str, int]

    def prompt(self) -> str:
        """Describe which fingers to extend on each side."""
        return "    |    ".join(
            f"{side}: {_NAMES[self.target[side]] if side in self.target else 'hide'}"
            for side in config.HAND_LABELS
        )


def trials() -> list[Trial]:
    """Check labels independently, then sweep 0-10 from four viewpoints."""
    steps = [Trial("Palm facing camera", {side: 5}) for side in config.HAND_LABELS]
    for view, first in (
        ("Palms  /  upright", "Right"),
        ("Nails  /  upright", "Left"),
        ("Palms  /  tilt 45 degrees", "Left"),
        ("Nails  /  tilt 45 degrees", "Right"),
    ):
        second = "Left" if first == "Right" else "Right"
        for total in range(11):
            target = {first: min(total, 5)}
            if total > 5:
                target[second] = total - 5
            steps.append(Trial(view, target))
    return steps


@dataclass
class Score:
    """Aggregate counts only. No frames or landmark histories are recorded."""

    frames: int = 0
    count_ok: int = 0
    labels_ok: int = 0
    exact: int = 0
    errors: Counter = field(default_factory=Counter)

    def add(
        self, trial: Trial, hands: list[HandResult], states: dict[str, FingerState]
    ) -> None:
        """Score missed detections as failures even if the display retained a count."""
        self.frames += 1
        labels = {hand.handedness for hand in hands}
        if len(hands) != len(trial.target):
            error = "missing hand" if len(hands) < len(trial.target) else "extra hand"
            self.errors[error] += 1
            return
        total = sum(s.count for s in states.values())
        self.count_ok += total == sum(trial.target.values())
        if labels != trial.target.keys() or states.keys() != trial.target.keys():
            self.errors["wrong side"] += 1
            return
        self.labels_ok += 1
        correct = True
        for label, number in trial.target.items():
            expected = set(_POSES[number])
            observed = set(states[label].raised_names)
            for finger in expected ^ observed:
                correct = False
                kind = "missed" if finger in expected else "extra"
                self.errors[f"{label} {kind} {finger}"] += 1
        self.exact += correct

    def summary(self) -> str:
        """Report total accuracy separately from hand and finger identity."""
        if not self.frames:
            return "No samples"
        return (
            f"n={self.frames}  count={self.count_ok / self.frames:.1%}  "
            f"hands={self.labels_ok / self.frames:.1%}  "
            f"exact={self.exact / self.frames:.1%}"
        )


def _report(steps: list[Trial], scores: list[Score]) -> None:
    for view in dict.fromkeys(step.view for step in steps):
        result = Score()
        for step, score in zip(steps, scores):
            if step.view == view:
                result.frames += score.frames
                result.count_ok += score.count_ok
                result.labels_ok += score.labels_ok
                result.exact += score.exact
                result.errors.update(score.errors)
        if result.frames:
            print(view, result.summary(), result.errors.most_common(), flush=True)


@dataclass
class TrialClock:
    """Require the requested number of hands before starting a fixed sample."""

    start: float
    acquired: float | None = None
    measuring: float | None = None

    def update(self, now: float, ready: bool) -> str:
        """Gate on hand presence only. All misses after acquisition count."""
        if self.measuring is None:
            if now < self.start:
                return f"Starting automatically in {self.start - now:.1f} s"
            if not ready:
                self.acquired = None
            elif self.acquired is None:
                self.acquired = now
            remaining = self.start + config.CHECK_PREP_SECONDS - now
            if remaining > 0:
                return f"Get ready   {remaining:.1f} s"
            if (self.acquired is None
                    or now < self.acquired + config.CHECK_ACQUIRE_SECONDS):
                return "Waiting for hands    /    ENTER to score a missed detection"
            self.measuring = now
        return "HOLD STILL    Measuring..."


def _show(
    frame: np.ndarray, step: Trial, index: int, size: int, cue: str, measuring: bool,
    states: dict[str, FingerState],
) -> int:
    width = config.CHECK_WIDTH
    height = round(frame.shape[0] * width / frame.shape[1])
    top = config.CHECK_HEADER_HEIGHT
    canvas = np.full((height + top + config.CHECK_FOOTER_HEIGHT, width, 3),
                     config.COLOR_PANEL_BG, dtype=np.uint8)
    canvas[top:top + height] = cv2.resize(frame, (width, height))

    def line(y: int, text: str, scale: float, color=config.COLOR_TEXT) -> None:
        cv2.putText(canvas, text, (22, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, 2, cv2.LINE_AA)

    heading = f"{index + 1} / {size}     {step.view}     Target {sum(step.target.values())}"
    line(35, heading, 0.8, config.COLOR_LEFT_HAND)
    line(81, step.prompt(), 0.88)
    color = config.COLOR_STATUS_ON if measuring else config.COLOR_STATUS_MUTED
    line(127, cue, 0.76, color)
    reading = "   ".join(f"{k} {v.count}" for k, v in states.items()) or "No hands"
    footer = f"{reading}      |     SPACE pause     R retry     Q finish"
    line(top + height + 33, footer, 0.66, config.COLOR_TEXT_SECONDARY)
    cv2.imshow(config.WINDOW_NAME, canvas)
    key = cv2.waitKey(1) & 0xFF
    if cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
        return config.KEY_QUIT[0]
    return key


def main() -> int:
    """Run the interactive check with the production tracker and smoothing."""
    steps = trials()
    scores: list[Score] = []
    smoother = HandSmoother()
    score = Score()
    try:
        with HandTracker() as tracker, Camera() as camera:
            cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
            origin = idle_since = time.monotonic()
            clock = TrialClock(origin + config.CHECK_COUNTDOWN_SECONDS)
            failed = 0
            print("Starting countdown. Space pauses or resumes.", flush=True)
            while len(scores) < len(steps):
                frame = camera.read()
                if frame is None:
                    failed += 1
                    if failed >= config.CAMERA_READ_MAX_RETRIES:
                        raise CameraError("Lost camera feed.")
                    continue
                failed = 0
                now = time.monotonic()
                step = steps[len(scores)]
                hands = tracker.detect(frame, int((now - origin) * 1000))
                raw = [finger_logic.evaluate(h) for h in hands]
                states = smoother.update(raw, now=now)
                cue = "SPACE to resume    /    Follow each cue, then hold still"
                if clock:
                    cue = clock.update(now, len(hands) == len(step.target))
                measuring = clock is not None and clock.measuring is not None
                key = _show(
                    frame, step, len(scores), len(steps), cue, measuring, states
                )
                if key in config.KEY_QUIT:
                    break
                if key == config.CHECK_START:
                    clock = TrialClock(now) if clock is None else None
                    idle_since = now
                    score = Score()
                elif key == config.CHECK_RETRY:
                    if scores:
                        scores.pop()
                    clock, score = TrialClock(now), Score()
                elif clock is None:
                    if now - idle_since >= config.CHECK_IDLE_SECONDS:
                        break
                elif clock.measuring is not None:
                    score.add(step, hands, states)
                    if now >= clock.measuring + config.CHECK_HOLD_SECONDS:
                        scores.append(score)
                        print(len(scores), step.view, step.target, score.summary(),
                              score.errors.most_common(), flush=True)
                        clock, score = TrialClock(now), Score()
                elif key == config.CHECK_FORCE:
                    clock.measuring = now
                elif now - clock.start >= config.CHECK_IDLE_SECONDS:
                    break
    except (CameraError, RuntimeError, cv2.error) as exc:
        print(f"Webcam check stopped: {exc}")
        return 1
    finally:
        cv2.destroyAllWindows()
        print(f"Completed {len(scores)}/{len(steps)} poses.")
        _report(steps, scores)
    return 0 if len(scores) == len(steps) else 1


if __name__ == "__main__":
    raise SystemExit(main())
