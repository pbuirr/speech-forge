"""Waveform augmentation for training: background noise, room echo, phone audio.

Applied to the waveform before features, in training only. Each effect is
chosen independently per draw with its own probability:

- noise:  a random background recording mixed in at a random SNR
- reverb: convolution with a random room impulse response
- phone:  8 kHz narrowband (300-3400 Hz) with 8-bit mu-law coding

Noise and impulse responses come from lists of audio files, for example the
OpenSLR 28 set fetched by ``scripts/speech/download_rirs_noises.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from linguaforge.speech.audio import normalize_amplitude, preprocess, resample

SAMPLE_RATE = 16_000


def read_file_list(path: str | Path) -> list[str]:
    """Audio paths from a list file, one per line, relative to the list's folder."""
    base = Path(path).resolve().parent
    files = [
        str((base / line.strip()).resolve())
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not files:
        raise ValueError(f"No audio files listed in {path}")
    return files


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Add ``noise`` to ``speech`` so the speech-to-noise power ratio is ``snr_db``."""
    if len(noise) < len(speech):
        noise = np.tile(noise, int(np.ceil(len(speech) / max(len(noise), 1))))
    noise = noise[: len(speech)]
    speech_power = float(np.mean(speech**2))
    noise_power = float(np.mean(noise**2))
    if speech_power < 1e-12 or noise_power < 1e-12:
        return speech
    scale = np.sqrt(speech_power / (noise_power * 10 ** (snr_db / 10)))
    return (speech + scale * noise).astype(np.float32)


def apply_reverb(speech: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """Convolve with a room impulse response, aligned on its direct-path peak."""
    peak = int(np.argmax(np.abs(rir)))
    rir = rir[peak:]
    energy = float(np.sqrt(np.sum(rir**2)))
    if energy < 1e-9:
        return speech
    rir = rir / energy
    size = len(speech) + len(rir) - 1
    n = 1 << (size - 1).bit_length()
    wet = np.fft.irfft(np.fft.rfft(speech, n) * np.fft.rfft(rir, n), n)[: len(speech)]
    return wet.astype(np.float32)


def phone_band(speech: np.ndarray, mu: int = 255) -> np.ndarray:
    """Narrowband telephone audio: 8 kHz, 300-3400 Hz, 8-bit mu-law, back at 16 kHz."""
    narrow = resample(speech.astype(np.float32), SAMPLE_RATE, 8_000)
    spectrum = np.fft.rfft(narrow)
    freqs = np.fft.rfftfreq(len(narrow), 1 / 8_000)
    spectrum[(freqs < 300) | (freqs > 3_400)] = 0
    narrow = np.fft.irfft(spectrum, len(narrow))
    peak = float(np.abs(narrow).max())
    if peak < 1e-9:
        return speech
    narrow = narrow / peak
    coded = np.sign(narrow) * np.log1p(mu * np.abs(narrow)) / np.log1p(mu)
    coded = np.round((coded + 1) / 2 * mu) / mu * 2 - 1  # 8-bit quantisation
    decoded = np.sign(coded) * ((1 + mu) ** np.abs(coded) - 1) / mu
    out = resample((decoded * peak).astype(np.float32), 8_000, SAMPLE_RATE)
    return (
        out[: len(speech)] if len(out) >= len(speech) else np.pad(out, (0, len(speech) - len(out)))
    )


@dataclass
class WaveAugment:
    """Random noise, reverb and phone effects; pass an ``np.random.Generator`` per call."""

    noise_files: list[str] = field(default_factory=list)
    rir_files: list[str] = field(default_factory=list)
    noise_prob: float = 0.0
    reverb_prob: float = 0.0
    phone_prob: float = 0.0
    snr_db: tuple[float, float] = (5.0, 20.0)
    cache_size: int = 256

    def __post_init__(self) -> None:
        for name in ("noise_prob", "reverb_prob", "phone_prob"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be within 0..1")
        if self.noise_prob and not self.noise_files:
            raise ValueError("Noise augmentation needs noise files")
        if self.reverb_prob and not self.rir_files:
            raise ValueError("Reverb augmentation needs impulse responses")
        low, high = self.snr_db
        if not -5 <= low <= high <= 40:
            raise ValueError("SNR range must lie within -5..40 dB")
        self._cache: dict[str, np.ndarray] = {}

    @property
    def active(self) -> bool:
        return bool(self.noise_prob or self.reverb_prob or self.phone_prob)

    def settings(self) -> dict:
        return {
            "noise_prob": self.noise_prob,
            "reverb_prob": self.reverb_prob,
            "phone_prob": self.phone_prob,
            "snr_db": list(self.snr_db),
            "noise_files": len(self.noise_files),
            "rir_files": len(self.rir_files),
        }

    def _load(self, path: str) -> np.ndarray:
        audio = self._cache.get(path)
        if audio is None:
            audio, _ = preprocess(path, target_sr=SAMPLE_RATE)
            audio = np.asarray(audio, dtype=np.float32)
            if len(self._cache) >= self.cache_size:
                self._cache.pop(next(iter(self._cache)))
            self._cache[path] = audio
        return audio

    def __call__(self, speech: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = np.asarray(speech, dtype=np.float32)
        if self.reverb_prob and rng.random() < self.reverb_prob:
            out = apply_reverb(out, self._load(self.rir_files[rng.integers(len(self.rir_files))]))
        if self.noise_prob and rng.random() < self.noise_prob:
            noise = self._load(self.noise_files[rng.integers(len(self.noise_files))])
            if len(noise) > len(out):
                start = int(rng.integers(len(noise) - len(out) + 1))
                noise = noise[start : start + len(out)]
            out = mix_at_snr(out, noise, float(rng.uniform(*self.snr_db)))
        if self.phone_prob and rng.random() < self.phone_prob:
            out = phone_band(out)
        return normalize_amplitude(out) if out is not speech else out
