from __future__ import annotations

import numpy as np
from scipy import signal


def detect_peaks(
    x: np.ndarray,
    sample_rate: int,
    minimum_distance_sec: float = 0.35,
    prominence: float | None = None,
    smoothing_window_sec: float = 0.20,
) -> np.ndarray:
    frame_length = min(2048, max(256, int(sample_rate * 0.08)))
    hop_length = max(1, frame_length // 4)
    if x.size < frame_length:
        return np.array([], dtype=float)
    frames = []
    for start in range(0, x.size - frame_length + 1, hop_length):
        frame = x[start:start + frame_length]
        frames.append(float(np.sqrt(np.mean(frame * frame))))
    envelope = np.asarray(frames, dtype=float)
    if envelope.size == 0 or float(np.max(envelope)) <= 0:
        return np.array([], dtype=float)
    smooth_samples = max(1, int(round(smoothing_window_sec / (hop_length / sample_rate))))
    kernel = np.ones(smooth_samples) / smooth_samples
    envelope = np.convolve(envelope, kernel, mode="same")
    distance = max(1, int(round(minimum_distance_sec / (hop_length / sample_rate))))
    if prominence is None:
        prominence = max(float(np.std(envelope)) * 0.5, float(np.max(envelope)) * 0.05)
    peaks, _ = signal.find_peaks(envelope, distance=distance, prominence=prominence)
    return peaks * hop_length / sample_rate
