"""Non-blocking musical tone player.

I/O layer module (Layer 2): pre-generates sine-wave buffers for counts 0-10
(C-major scale C4 -> F5) with smooth fade-in/out envelopes, and plays them
asynchronously via ``sounddevice`` (falling back to ``winsound.Beep`` on a
daemon thread on Windows, or silent mode if no audio backend is available).
"""

import sys
import threading
from types import ModuleType

import numpy as np

from finger_counter import config


def generate_tone(
    frequency: float,
    duration: float = config.TONE_DURATION,
    sample_rate: int = config.SAMPLE_RATE,
    volume: float = config.TONE_VOLUME,
    fade_seconds: float = config.TONE_FADE_SECONDS,
) -> np.ndarray:
    """Generate a mono float32 sine wave with linear fade-in and fade-out ramps.

    Args:
        frequency: Tone frequency in Hz.
        duration: Duration in seconds.
        sample_rate: Output sample rate in Hz.
        volume: Peak amplitude in ``[0.0, 1.0]``.
        fade_seconds: Length of fade-in and fade-out ramps to avoid clicks.

    Returns:
        1D ``numpy.ndarray`` of dtype ``float32``.
    """
    num_samples = max(1, int(round(sample_rate * duration)))
    t = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
    wave = np.sin(2.0 * np.pi * frequency * t) * float(volume)

    fade_samples = min(int(round(sample_rate * fade_seconds)), num_samples // 2)
    if fade_samples > 0:
        ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float64)
        wave[:fade_samples] *= ramp
        wave[-fade_samples:] *= ramp[::-1]

    return wave.astype(np.float32)


class TonePlayer:
    """Pre-generated, non-blocking tone player for finger counts 0-10."""

    def __init__(self) -> None:
        """Pre-generate tone buffers and detect an available audio backend."""
        self._buffers: dict[int, np.ndarray] = {
            count: generate_tone(freq)
            for count, freq in config.NOTE_FREQUENCIES.items()
        }
        self._sd: ModuleType | None = None
        self._winsound: ModuleType | None = None
        self._backend: str = "none"
        self.available: bool = False

        self._init_backend()

    def _init_backend(self) -> None:
        """Select ``sounddevice`` if an output device exists, else ``winsound``."""
        try:
            import sounddevice as sd  # type: ignore[import-untyped]

            sd.query_devices(kind="output")
            self._sd = sd
            self._backend = "sounddevice"
            self.available = True
            return
        except Exception:
            self._sd = None

        if sys.platform == "win32":
            try:
                import winsound

                self._winsound = winsound
                self._backend = "winsound"
                self.available = True
                return
            except Exception:
                self._winsound = None

        self._backend = "none"
        self.available = False

    def play(self, count: int) -> None:
        """Play the musical tone assigned to ``count`` without blocking.

        Silently ignores out-of-range counts or unavailable audio hardware so
        the video loop is never interrupted or crashed.
        """
        if not self.available or count not in self._buffers:
            return

        if self._backend == "sounddevice" and self._sd is not None:
            try:
                self._sd.play(
                    self._buffers[count],
                    samplerate=config.SAMPLE_RATE,
                    blocking=False,
                )
                return
            except Exception:
                # Audio device may have disconnected; fall back cleanly.
                self._sd = None
                self._backend = "none"
                self.available = False
                return

        if self._backend == "winsound" and self._winsound is not None:
            freq_hz = max(37, min(32767, int(round(config.NOTE_FREQUENCIES[count]))))
            duration_ms = max(1, int(round(config.TONE_DURATION * 1000.0)))
            winsound_mod = self._winsound

            def _beep() -> None:
                try:
                    winsound_mod.Beep(freq_hz, duration_ms)
                except Exception:
                    pass

            threading.Thread(target=_beep, daemon=True).start()

    def stop(self) -> None:
        """Stop any currently playing ``sounddevice`` audio."""
        if self._backend == "sounddevice" and self._sd is not None:
            try:
                self._sd.stop()
            except Exception:
                pass
