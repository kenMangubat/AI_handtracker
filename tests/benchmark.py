"""Run a repeatable two-hand workload or an opt-in local webcam benchmark."""

import argparse
from time import perf_counter, process_time

import cv2
import numpy as np

from finger_counter import config, finger_logic, hud
from finger_counter.datatypes import AppState
from finger_counter.smoothing import HandSmoother, HoldTracker


def _report(label: str, stages: list[str], rows: list[list[float]], cpu: float) -> None:
    """Print elapsed and process CPU milliseconds per measured frame."""
    if not rows:
        return
    timings = np.array(rows) * 1000
    total = timings.sum(axis=1)
    print(f"{label}: {len(rows)} frames, CPU {1000 * cpu / len(rows):.2f} ms/frame")
    for name, values in zip(stages + ["total"], [*timings.T, total]):
        print(f"  {name:12} mean {values.mean():6.3f} ms"
              f"   p95 {np.percentile(values, 95):6.3f} ms")


def offline() -> None:
    """Measure post-inference work on the same scripted inputs at two resolutions."""
    from tests.test_finger_logic import FIST, OPEN, PEACE, _hand

    for width, height in ((640, 480), (1280, 720)):
        poses = [
            [_hand(left, width=width, height=height),
             _hand(right, side="Right", width=width, height=height)]
            for left in (OPEN, PEACE, FIST)
            for right in (OPEN, PEACE, FIST)
        ]
        frame = np.zeros((height, width, 3), np.uint8)
        flags = AppState(fps=30)
        for scenario, interval in (("steady", 0), ("changing", 8)):
            smoother, timer = HandSmoother(), HoldTracker()
            rows = []
            for i in range(-30, 360):
                if i == 0:
                    cpu_start = process_time()
                hands = poses[(i // interval) % len(poses)] if interval else poses[1]
                now = (i + 30) / 30
                start = perf_counter()
                raw = [finger_logic.evaluate(hand) for hand in hands]
                evaluated = perf_counter()
                states = smoother.update(raw, now=now)
                total = sum(s.count for s in states.values())
                event = timer.update(total, True, now)
                smoothed = perf_counter()
                hud.draw(frame, hands, states, total, event, flags)
                done = perf_counter()
                if i >= 0:
                    rows.append([evaluated - start, smoothed - evaluated, done - smoothed])
            _report(f"{width}x{height} {scenario}", ["geometry", "smoothing", "HUD"],
                    rows, process_time() - cpu_start)


def live() -> int:
    """Measure live stages after acquisition, including any subsequent misses."""
    from main import _read_key
    from finger_counter.camera import Camera, CameraError
    from finger_counter.hand_tracker import HandTracker

    title = config.WINDOW_NAME
    smoother, timer = HandSmoother(), HoldTracker()
    flags = AppState(muted=True)
    try:
        with HandTracker() as tracker, Camera() as camera:
            cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
            origin = perf_counter()
            print(f"Live {camera.width}x{camera.height}, audio muted", flush=True)
            prompts = ("Hide both hands", "Show ONE hand", "Show TWO hands")
            for target, prompt in enumerate(prompts):
                rows = []
                detected = 0
                waiting = perf_counter()
                ready = started = None
                while True:
                    t0 = perf_counter()
                    frame = camera.read()
                    if frame is None:
                        raise CameraError("Lost webcam feed during benchmark.")
                    now = perf_counter()
                    hands = tracker.detect(frame, int((now - origin) * 1000))
                    tracked = perf_counter()
                    raw = [finger_logic.evaluate(h) for h in hands]
                    states = smoother.update(raw, now=now)
                    total = sum(s.count for s in states.values())
                    event = timer.update(
                        total, bool(hands), now, tracking_gap=smoother.tracking_gap
                    )
                    counted = perf_counter()
                    hud.draw(frame, hands, states, total, event, flags)
                    drawn = perf_counter()

                    if started is None:
                        if len(hands) != target:
                            ready = None
                        elif ready is None:
                            ready = now
                        elif now - ready >= config.CHECK_ACQUIRE_SECONDS:
                            started = now
                        if now - waiting > config.BENCHMARK_WAIT_SECONDS:
                            print(f"Timed out waiting for {target} hands. No score.")
                            return 1

                    status = "Waiting" if started is None else "Measuring"
                    message = f"{prompt}    |    Seeing {len(hands)}    |    {status}"
                    preview = cv2.copyMakeBorder(
                        frame, config.CHECK_FOOTER_HEIGHT, 0, 0, 0,
                        cv2.BORDER_CONSTANT, value=config.COLOR_PANEL_BG,
                    )
                    cv2.putText(preview, message, (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
                                0.72, config.COLOR_STATUS_ON, 2, cv2.LINE_AA)
                    cv2.imshow(title, preview)
                    if _read_key() in config.KEY_QUIT or cv2.getWindowProperty(
                        title, cv2.WND_PROP_VISIBLE
                    ) < 1:
                        return 1
                    done = perf_counter()
                    flags.fps = 1 / (done - t0)
                    if started == now:
                        cpu_start = process_time()
                    elif started is not None:
                        detected += len(hands) == target
                        rows.append([now - t0, tracked - now, counted - tracked,
                                     drawn - counted, done - drawn])
                        if done - started >= config.BENCHMARK_STAGE_SECONDS:
                            break
                elapsed = sum(map(sum, rows))
                label = (f"Target {target}, {len(rows)/elapsed:.1f} FPS, "
                         f"matched {detected}/{len(rows)}")
                _report(label, ["camera", "tracker", "logic", "HUD", "preview"],
                        rows, process_time() - cpu_start)
    except (CameraError, RuntimeError, cv2.error) as exc:
        print(f"Live benchmark stopped: {exc}")
        return 1
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Run a guided webcam check")
    cv2.setNumThreads(config.OPENCV_THREADS)
    if parser.parse_args().live:
        raise SystemExit(live())
    offline()
