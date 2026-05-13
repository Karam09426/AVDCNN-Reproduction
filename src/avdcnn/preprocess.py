from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import signal


@dataclass(frozen=True)
class PreprocessConfig:
    sample_rate: int = 16000
    stft_window_ms: int = 32
    overlap_ratio: float = 0.375
    context_frames: int = 2
    n_fft: int = 512
    mouth_height: int = 16
    mouth_width: int = 24
    video_fps: int = 50
    eps: float = 1.0e-8

    @property
    def window_length(self) -> int:
        return int(self.sample_rate * self.stft_window_ms / 1000)

    @property
    def hop_length(self) -> int:
        return int(self.window_length * (1.0 - self.overlap_ratio))


def log_power_spectrum(waveform: np.ndarray, config: PreprocessConfig) -> tuple[np.ndarray, np.ndarray]:
    normalized, phase, _, _, _ = log_power_spectrum_with_stats(waveform, config)
    return normalized, phase


def log_power_spectrum_with_stats(
    waveform: np.ndarray,
    config: PreprocessConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _, _, stft = signal.stft(
        waveform,
        fs=config.sample_rate,
        window="hann",
        nperseg=config.window_length,
        noverlap=config.window_length - config.hop_length,
        nfft=config.n_fft,
        boundary="zeros",
        padded=True,
    )
    power = np.abs(stft).T ** 2
    log_power = np.log(power + config.eps)
    phase = np.angle(stft).T
    normalized, mean, std = utterance_normalize_with_stats(log_power, config.eps)
    return normalized, phase, mean, std, log_power


def build_context(features: np.ndarray, radius: int) -> np.ndarray:
    padded = np.pad(features, [(radius, radius), *[(0, 0) for _ in range(features.ndim - 1)]], mode="edge")
    return np.stack([padded[offset : offset + len(features)] for offset in range(radius * 2 + 1)], axis=-1)


def utterance_normalize(features: np.ndarray, eps: float = 1.0e-8) -> np.ndarray:
    normalized, _, _ = utterance_normalize_with_stats(features, eps)
    return normalized


def utterance_normalize_with_stats(features: np.ndarray, eps: float = 1.0e-8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    return (features - mean) / (std + eps), mean, std


def resize_and_normalize_mouth(crop_bgr: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    resized = cv2.resize(crop_bgr, (config.mouth_width, config.mouth_height), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
    return utterance_normalize(rgb, config.eps)


def reconstruct_waveform(log_power: np.ndarray, noisy_phase: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    magnitude = np.sqrt(np.exp(log_power))
    complex_stft = magnitude * np.exp(1j * noisy_phase)
    _, waveform = signal.istft(
        complex_stft.T,
        fs=config.sample_rate,
        window="hann",
        nperseg=config.window_length,
        noverlap=config.window_length - config.hop_length,
        nfft=config.n_fft,
        input_onesided=True,
        boundary=True,
    )
    return waveform.astype("float32")
