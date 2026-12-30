"""Webcam capture adapter.

I/O layer module (Layer 2): wraps ``cv2.VideoCapture``, requests the configured
resolution, returns horizontally mirrored (selfie view) BGR frames, and handles
clean device release.
"""

import sys
from types import TracebackType

import cv2
import numpy as np

from finger_counter import config


class CameraError(RuntimeError):
    """Raised when the laptop webcam cannot be opened."""


class Camera:
    """OpenCV webcam reader that yields mirrored BGR frames."""

    def __init__(
        self,
        index: int = config.CAMERA_INDEX,
        width: int = config.FRAME_WIDTH,
        height: int = config.FRAME_HEIGHT,
    ) -> None:
        """Open the webcam and configure its capture dimensions.

        Args:
            index: OpenCV camera device index (default ``0``).
            width: Requested frame width in pixels.
            height: Requested frame height in pixels.

        Raises:
            CameraError: If the camera cannot be opened.
        """
        self._index = index
        self._cap = self._open_capture(index)
        if not self._cap.isOpened():
            self._cap.release()
            raise CameraError(
                f"Cannot open camera at index {index}.\n"
                "Troubleshooting tips:\n"
                "  1. Close other apps using the webcam (Zoom, Teams, browser).\n"
                "  2. Check OS camera privacy permissions (Windows: Settings -> Privacy -> Camera).\n"
                "  3. Try another CAMERA_INDEX (e.g. 1) in finger_counter/config.py."
            )

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))

    @staticmethod
    def _open_capture(index: int) -> cv2.VideoCapture:
        """Open ``VideoCapture``, falling back to DirectShow on Windows if needed."""
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            return cap
        cap.release()

        if sys.platform == "win32":
            return cv2.VideoCapture(index, cv2.CAP_DSHOW)
        return cv2.VideoCapture(index)

    @property
    def is_opened(self) -> bool:
        """Return ``True`` if the underlying capture device is open."""
        return bool(self._cap is not None and self._cap.isOpened())

    @property
    def width(self) -> int:
        """Return the actual negotiated frame width in pixels."""
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        """Return the actual negotiated frame height in pixels."""
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read(self) -> np.ndarray | None:
        """Read one frame from the webcam and mirror it horizontally.

        Returns:
            Mirrored BGR frame as a ``numpy.ndarray``, or ``None`` if reading
            failed.
        """
        if not self.is_opened:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        return cv2.flip(frame, 1)

    def release(self) -> None:
        """Release the webcam device safely."""
        if self._cap is not None:
            self._cap.release()

    def __enter__(self) -> "Camera":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.release()
