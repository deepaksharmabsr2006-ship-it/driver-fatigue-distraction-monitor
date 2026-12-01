"""
Non-blocking audio & visual alert system using pygame.mixer with Windows winsound fallback.
Generates crisp dual-tone WAV alarm assets automatically when absent.
"""

from __future__ import annotations

import math
import struct
import threading
import time
import wave
from pathlib import Path


def ensure_alert_wav(
    wav_path: Path,
    freq_hz: float = 880.0,
    duration_s: float = 0.50,
    urgent: bool = False,
) -> Path:
    """Synthesize a clean multi-pulse safety alarm WAV file if not already present."""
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
            if urgent:
                # Rapid triple-beep siren for Microsleep
                phase = (t / duration_s) * 3.0
                active = (phase % 1.0) < 0.72
                freq = freq_hz * (1.25 if int(phase) % 2 == 1 else 1.0) if active else 0.0
            else:
                freq = freq_hz if (t < duration_s * 0.45 or t > duration_s * 0.55) else 0.0
                if t > duration_s * 0.55:
                    freq = freq_hz * 1.2
            val = int(26000 * math.sin(2.0 * math.pi * freq * t)) if freq > 0.0 else 0
            frames += struct.pack("<h", val)
        wf.writeframes(bytes(frames))
    return wav_path


class AlertSystem:
    """Thread-safe, cooldown-gated audio alert engine for driver safety."""

    def __init__(
        self,
        assets_dir: str | Path,
        enabled: bool = True,
        cooldown_sec: float = 2.5,
    ) -> None:
        self.assets_dir = Path(assets_dir)
        self.enabled = enabled
        self.cooldown_sec = cooldown_sec
        self._last_alert_ts = 0.0
        self._lock = threading.Lock()
        self._pygame_ready = False

        self.microsleep_wav = ensure_alert_wav(
            self.assets_dir / "alert_microsleep.wav", freq_hz=1040.0, duration_s=0.65, urgent=True
        )
        self.drowsy_wav = ensure_alert_wav(
            self.assets_dir / "alert_drowsy.wav", freq_hz=880.0, duration_s=0.50, urgent=False
        )
        self.distracted_wav = ensure_alert_wav(
            self.assets_dir / "alert_distracted.wav", freq_hz=660.0, duration_s=0.40, urgent=False
        )

        self._init_audio()

    def _init_audio(self) -> None:
        try:
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            self._sound_microsleep = pygame.mixer.Sound(str(self.microsleep_wav))
            self._sound_drowsy = pygame.mixer.Sound(str(self.drowsy_wav))
            self._sound_distracted = pygame.mixer.Sound(str(self.distracted_wav))
            self._pygame_ready = True
        except Exception:
            self._pygame_ready = False

    def configure(self, enabled: bool, cooldown_sec: float) -> None:
        self.enabled = enabled
        self.cooldown_sec = max(0.5, float(cooldown_sec))

    def trigger(self, status: str, force: bool = False) -> bool:
        """
        Play an alert sound appropriate for the warning state if enabled & cooldown elapsed.
        Returns True if triggered.
        """
        if not self.enabled and not force:
            return False

        norm = status.lower()
        if norm in ("alert", "no face", "normal"):
            return False

        now = time.monotonic()
        effective_cooldown = 1.2 if norm == "microsleep" else self.cooldown_sec
        with self._lock:
            if not force and (now - self._last_alert_ts < effective_cooldown):
                return False
            self._last_alert_ts = now

        if self._pygame_ready:
            try:
                if norm == "microsleep":
                    self._sound_microsleep.play()
                elif norm in ("drowsy", "drowsiness", "yawning"):
                    self._sound_drowsy.play()
                else:
                    self._sound_distracted.play()
                return True
            except Exception:
                pass

        # Fallback: non-blocking Windows Beep
        def _fallback_beep() -> None:
            try:
                import winsound

                freq = 1040 if norm == "microsleep" else (880 if "drows" in norm else 660)
                dur = 450 if norm == "microsleep" else 300
                winsound.Beep(freq, dur)
            except Exception:
                print("\a", end="", flush=True)

        threading.Thread(target=_fallback_beep, daemon=True).start()
        return True

    def test_alarm(self) -> bool:
        """Trigger a manual test alarm regardless of current monitoring state."""
        return self.trigger("drowsy", force=True)

    def close(self) -> None:
        if self._pygame_ready:
            try:
                import pygame

                if pygame.mixer.get_init():
                    pygame.mixer.quit()
            except Exception:
                pass
            self._pygame_ready = False
