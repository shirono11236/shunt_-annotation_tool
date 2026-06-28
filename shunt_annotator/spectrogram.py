from __future__ import annotations

from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .config import GenerationConfig


def crop_segment(signal: np.ndarray, sample_rate: int, start_sec: float, window_sec: float, padding_mode: str = "zero") -> np.ndarray:
    start = max(0, int(round(start_sec * sample_rate)))
    length = int(round(window_sec * sample_rate))
    end = start + length
    segment = np.asarray(signal[start:min(end, signal.size)], dtype=np.float32)
    if segment.size < length:
        if padding_mode == "skip":
            raise ValueError("Crop window exceeds audio length and padding_mode='skip'.")
        segment = np.pad(segment, (0, length - segment.size), mode="constant")
    return segment


def compute_db_spectrogram(segment: np.ndarray, sample_rate: int, config: GenerationConfig) -> np.ndarray:
    config = config.normalized()
    if config.spectrogram_type == "mel":
        spec = librosa.feature.melspectrogram(
            y=segment,
            sr=sample_rate,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            n_mels=config.n_mels,
            fmin=config.f_min,
            fmax=min(config.f_max, sample_rate / 2),
            power=2.0,
        )
        db = librosa.power_to_db(spec, ref=1.0)
    else:
        stft = librosa.stft(
            segment,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            window=config.window,
            center=True,
        )
        db = librosa.amplitude_to_db(np.abs(stft), ref=1.0)
        freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=config.n_fft)
        max_idx = np.searchsorted(freqs, min(config.f_max, sample_rate / 2), side="right")
        db = db[:max_idx, :]
    return np.asarray(db, dtype=np.float32)


def normalize_db_to_uint8(db: np.ndarray, config: GenerationConfig) -> np.ndarray:
    clipped = np.clip(db, config.vmin, config.vmax)
    scaled = (clipped - config.vmin) / max(config.vmax - config.vmin, 1e-6)
    return np.asarray(np.round(scaled * 255), dtype=np.uint8)


def orient_for_image(array: np.ndarray, config: GenerationConfig) -> np.ndarray:
    if config.flip_frequency_axis:
        return np.flipud(array)
    return array


def display_spectrogram_uint8(signal: np.ndarray, sample_rate: int, config: GenerationConfig) -> np.ndarray:
    config = config.normalized()
    db = compute_db_spectrogram(np.asarray(signal, dtype=np.float32), sample_rate, config)
    return normalize_db_to_uint8(db, config)


def peak_spectrogram_uint8(signal: np.ndarray, sample_rate: int, peak_time_sec: float, config: GenerationConfig) -> np.ndarray:
    config = config.normalized()
    segment = crop_segment(signal, sample_rate, peak_time_sec, config.window_sec, config.padding_mode)
    db = compute_db_spectrogram(segment, sample_rate, config)
    return orient_for_image(normalize_db_to_uint8(db, config), config)


def display_spectrogram_rgb(signal: np.ndarray, sample_rate: int, config: GenerationConfig, *, apply_orientation: bool = True) -> np.ndarray:
    config = config.normalized()
    db = compute_db_spectrogram(np.asarray(signal, dtype=np.float32), sample_rate, config)
    normalized = normalize_db_to_uint8(db, config)
    if apply_orientation:
        normalized = orient_for_image(normalized, config)
    rgba = plt.get_cmap(config.colormap)(normalized / 255.0)
    return np.asarray(rgba[:, :, :3] * 255, dtype=np.uint8)


def resize_image(array: np.ndarray, image_size: int) -> Image.Image:
    image = Image.fromarray(array)
    return image.resize((image_size, image_size), Image.Resampling.BILINEAR)


def render_gray_image(db: np.ndarray, config: GenerationConfig) -> Image.Image:
    normalized = orient_for_image(normalize_db_to_uint8(db, config), config)
    return resize_image(normalized, config.image_size)


def render_color_image(db: np.ndarray, config: GenerationConfig) -> Image.Image:
    normalized = orient_for_image(normalize_db_to_uint8(db, config), config)
    rgba = plt.get_cmap(config.colormap)(normalized / 255.0)
    rgb = np.asarray(rgba[:, :, :3] * 255, dtype=np.uint8)
    return resize_image(rgb, config.image_size)


def generate_for_peak(signal: np.ndarray, sample_rate: int, peak_time_sec: float, config: GenerationConfig) -> tuple[np.ndarray, Image.Image, Image.Image]:
    segment = crop_segment(signal, sample_rate, peak_time_sec, config.window_sec, config.padding_mode)
    db = compute_db_spectrogram(segment, sample_rate, config)
    return db, render_gray_image(db, config), render_color_image(db, config)


def save_image_outputs(
    signal: np.ndarray,
    sample_rate: int,
    peak_time_sec: float,
    config: GenerationConfig,
    gray_path: Path | None = None,
    color_path: Path | None = None,
    npy_path: Path | None = None,
) -> None:
    db, gray, color = generate_for_peak(signal, sample_rate, peak_time_sec, config)
    if gray_path is not None:
        gray_path.parent.mkdir(parents=True, exist_ok=True)
        gray.save(gray_path)
    if color_path is not None:
        color_path.parent.mkdir(parents=True, exist_ok=True)
        color.save(color_path)
    if npy_path is not None:
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy_path, db)
