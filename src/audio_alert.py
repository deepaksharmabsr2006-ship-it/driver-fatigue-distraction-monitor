"""
Non-blocking cabin audio alert generator & player using pygame.mixer.
Falls back cleanly to winsound (Windows) or terminal bell if audio device is unavailable.
"""

from __future__ import annotations

import math
import struct
import threading
import time
import wave
from pathlib import Path


def ensure_alert_wav(wav_path: Path, freq_hz: float = 880.0, duration_s: float = 0.45) -> Path:
    """Synthesize a crisp dual-pulse safety alarm WAV file if not already present."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    if wav_path.exists() and wav_path.stat().st_size > 1000:
        return wav_path

    sample_rate = 22050
    n_samples = int(sample_rate * duration_s)
    with wave.open(str(wav_path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            t = i / sample_rate
            # Two-tone urgent beep pulse
            freq = freq_hz if (t < duration_s * 0.45 or t > duration_s * 0.55) else 0.0
            if t > duration_s * 0.55:
                freq = freq_hz * 1.25
            env = 1.0
            if freq > 0.0:
                val = int(28000 * env * math.sin(2.0 * math.pi * freq * t))
            else:
                val = 0
            frames += struct.pack("<h", val)
        wf.writeframes(bytes(frames))
    return wav_path


class CabinAudioAlert:
    """Thread-safe, cooldown-gated cabin audio alert system."""

    def __init__(self, assets_dir: str | Path, cooldown_sec: float = 2.0) -> None:
        self.assets_dir = Path(assets_dir)
        self.cooldown_sec = cooldown_sec
        self._last_alert_ts = 0.0
        self._lock = threading.Lock()
        self._pygame_ready = False

        self.drowsy_wav = ensure_alert_wav(
            self.assets_dir / "alert_drowsy.wav", freq_hz=880.0, duration_s=0.50
        )
        self.distracted_wav = ensure_alert_wav(
            self.assets_dir / "alert_distracted.wav", freq_hz=660.0, duration_s=0.40
        )

        try:
            import pygame

            pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            self._sound_drowsy = pygame.mixer.Sound(str(self.drowsy_wav))
            self._sound_distracted = pygame.mixer.Sound(str(self.distracted_wav))
            self._pygame_ready = True
        except Exception:
            self._pygame_ready = False

    def trigger(self, state: str) -> bool:
        """Play an alert sound if cooldown has elapsed. Returns True if triggered."""
        now = time.monotonic()
        with self._lock:
            if now - self._last_alert_ts < self.cooldown_sec:
                return False
            self._last_alert_ts = now

        if self._pygame_ready:
            try:
                if state.lower() == "drowsy":
                    self._sound_drowsy.play()
                else:
                    self._sound_distracted.play()
                return True
            except Exception:
                pass

        # Fallback: non-blocking Windows Beep or stdout bell
        def _fallback_beep() -> None:
            try:
                import winsound

                freq = 880 if state.lower() == "drowsy" else 660
                winsound.Beep(freq, 350)
            except Exception:
                print("\a", end="", flush=True)

        threading.Thread(target=_fallback_beep, daemon=True).start()
        return True

    def close(self) -> None:
        if self._pygame_ready:
            try:
                import pygame

                pygame.mixer.quit()
            except Exception:
                pass
