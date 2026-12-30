"""AI Finger Counter: application entry point.

Orchestrator (Layer 1): wires ``camera``, ``hand_tracker``, ``finger_logic``,
``smoothing``, ``sound``, and ``hud`` into a real-time webcam loop with
keyboard controls, FPS tracking, and guaranteed resource cleanup.
"""

import ctypes
import sys
import time

import cv2

from finger_counter import config, finger_logic, hud
from finger_counter.camera import Camera, CameraError
from finger_counter.datatypes import AppState
from finger_counter.hand_tracker import HandTracker, ModelDownloadError
from finger_counter.smoothing import HandSmoother, HoldTracker
from finger_counter.sound import TonePlayer


def _enable_dpi_awareness() -> None:
    """Prevent Windows DWM from blurry-upscaling the OpenCV window on HiDPI screens."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            config.APP_USER_MODEL_ID
        )
    except Exception:
        pass
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass


def _apply_window_icon(window_name: str) -> list[int]:
    """Attach ``assets/app_icon.ico`` to the Win32 window title bar and taskbar."""
    if sys.platform != "win32" or not config.APP_ICON_ICO_PATH.is_file():
        return []
    handles: list[int] = []
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(None, window_name)
        if not hwnd:
            return []

        image_icon = 1
        lr_loadfromfile = 0x0010
        wm_seticon = 0x0080
        icon_small = 0
        icon_big = 1
        ico_str = str(config.APP_ICON_ICO_PATH)

        sm_cxsmicon = user32.GetSystemMetrics(49) or 16
        sm_cysmicon = user32.GetSystemMetrics(50) or 16
        sm_cxicon = user32.GetSystemMetrics(11) or 32
        sm_cyicon = user32.GetSystemMetrics(12) or 32

        hicon_sm = user32.LoadImageW(
            None, ico_str, image_icon, sm_cxsmicon, sm_cysmicon, lr_loadfromfile
        )
        hicon_lg = user32.LoadImageW(
            None, ico_str, image_icon, sm_cxicon, sm_cyicon, lr_loadfromfile
        )
        if hicon_sm:
            user32.SendMessageW(hwnd, wm_seticon, icon_small, hicon_sm)
            handles.append(int(hicon_sm))
        if hicon_lg:
            user32.SendMessageW(hwnd, wm_seticon, icon_big, hicon_lg)
            handles.append(int(hicon_lg))
    except Exception:
        pass
    return handles


def _destroy_icon_handles(handles: list[int]) -> None:
    """Release Win32 HICON handles loaded at startup."""
    if sys.platform != "win32" or not handles:
        return
    try:
        for hicon in handles:
            ctypes.windll.user32.DestroyIcon(hicon)
    except Exception:
        pass


def _read_key() -> int:
    """Pump Win32 events without sleeping between webcam frames."""
    if getattr(cv2, "currentUIFramework", lambda: "")() == "WIN32":
        return cv2.pollKey() & 0xFF
    return cv2.waitKey(1) & 0xFF


def _handle_key(key: int, app_state: AppState, tones: TonePlayer) -> None:
    """Apply keyboard shortcuts to ``app_state`` (case-insensitive)."""
    if key == 255 or key < 0:
        return

    lower_key = ord(chr(key).lower()) if 0 <= key <= 127 else key
    if lower_key in config.KEY_QUIT:
        app_state.running = False
    elif lower_key == config.KEY_TOGGLE_SKELETON:
        app_state.show_skeleton = not app_state.show_skeleton
    elif lower_key == config.KEY_TOGGLE_MUTE:
        app_state.muted = not app_state.muted
        if app_state.muted:
            tones.stop()


def main() -> int:
    """Run the AI Finger Counter desktop application.

    Returns:
        Process exit code (``0`` on clean exit, ``1`` on fatal startup error).
    """
    _enable_dpi_awareness()
    cv2.setNumThreads(config.OPENCV_THREADS)
    tracker: HandTracker | None = None
    camera: Camera | None = None
    tones: TonePlayer | None = None

    try:
        if not config.MODEL_PATH.is_file():
            print("Downloading MediaPipe Hand Landmarker model (first run)...")
        tracker = HandTracker()
    except ModelDownloadError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: failed to initialize MediaPipe HandTracker: {exc}", file=sys.stderr)
        return 1

    try:
        camera = Camera()
    except CameraError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        tracker.close()
        return 1

    tones = TonePlayer()
    if not tones.available:
        print("Warning: no audio output device detected; continuing with sound disabled.")

    smoother = HandSmoother()
    hold_tracker = HoldTracker()
    app_state = AppState(sound_available=tones.available)
    icon_handles: list[int] = []

    try:
        cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
        if camera.width > 0 and camera.height > 0:
            cv2.resizeWindow(config.WINDOW_NAME, camera.width, camera.height)
        icon_handles = _apply_window_icon(config.WINDOW_NAME)

        start_time = time.monotonic()
        prev_time = None
        frame_seconds = 0.0
        failed_reads = 0

        while app_state.running:
            frame = camera.read()
            if frame is None:
                failed_reads += 1
                if failed_reads >= config.CAMERA_READ_MAX_RETRIES:
                    print("Camera feed disconnected. Exiting cleanly.", file=sys.stderr)
                    break
                continue
            failed_reads = 0

            now = time.monotonic()
            # Average frame durations so fast frames don't mask occasional stalls.
            if prev_time is not None and now > prev_time:
                dt = now - prev_time
                alpha = config.FPS_SMOOTHING_ALPHA if frame_seconds else 1.0
                frame_seconds += alpha * (dt - frame_seconds)
                app_state.fps = 1.0 / frame_seconds
            prev_time = now

            timestamp_ms = int((now - start_time) * 1000.0)
            hands = tracker.detect(frame, timestamp_ms)
            raw_states = [finger_logic.evaluate(hand) for hand in hands]
            smoothed_states = smoother.update(raw_states, now=now)
            total = sum(state.count for state in smoothed_states.values())

            hold_event = hold_tracker.update(
                total=total,
                hands_visible=bool(hands),
                now=now,
                tracking_gap=smoother.tracking_gap,
            )
            if hold_event.triggered and not app_state.muted:
                tones.play(total)

            display_frame = frame
            display_hands = hands
            try:
                rect = cv2.getWindowImageRect(config.WINDOW_NAME)
            except Exception:
                rect = None
            if (
                isinstance(rect, tuple)
                and len(rect) == 4
                and all(isinstance(v, int) for v in rect)
            ):
                _, _, win_w, win_h = rect
                if win_w > 64 and win_h > 64 and (
                    win_w != frame.shape[1] or win_h != frame.shape[0]
                ):
                    display_frame, display_hands = hud.fit_viewport(
                        frame, hands, win_w, win_h
                    )

            hud.draw(
                frame=display_frame,
                hands=display_hands,
                states=smoothed_states,
                total=total,
                hold=hold_event,
                app_state=app_state,
            )
            cv2.imshow(config.WINDOW_NAME, display_frame)

            key = _read_key()
            _handle_key(key, app_state, tones)

            # Detect window close via the OS title-bar X button
            try:
                if cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    app_state.running = False
            except cv2.error:
                app_state.running = False

    except KeyboardInterrupt:
        pass
    finally:
        if tones is not None:
            tones.stop()
        if camera is not None:
            camera.release()
        if tracker is not None:
            tracker.close()
        cv2.destroyAllWindows()
        _destroy_icon_handles(icon_handles)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
