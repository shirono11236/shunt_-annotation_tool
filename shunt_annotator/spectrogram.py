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


def crop_db_by_time(db: np.ndarray, sample_rate: int, start_sec: float, config: GenerationConfig) -> np.ndarray:
    config = config.normalized()
    hop_length = max(1, config.hop_length)
    start_frame = int(round(max(0.0, start_sec) * sample_rate / hop_length))
    frame_count = max(1, int(round(config.window_sec * sample_rate / hop_length)))
    end_frame = start_frame + frame_count
    left_pad = max(0, -start_frame)
    right_pad = max(0, end_frame - db.shape[1])
    start_frame = max(0, start_frame)
    end_frame = min(db.shape[1], end_frame)
    cropped = db[:, start_frame:end_frame]
    if cropped.size == 0:
        if config.padding_mode == "skip":
            raise ValueError("Crop window is outside the spectrogram and padding_mode='skip'.")
        cropped = np.full((db.shape[0], frame_count), config.vmin, dtype=np.float32)
    elif left_pad or right_pad:
        if config.padding_mode == "skip":
            raise ValueError("Crop window exceeds spectrogram bounds and padding_mode='skip'.")
        cropped = np.pad(cropped, ((0, 0), (left_pad, right_pad)), mode="constant", constant_values=config.vmin)
    return np.asarray(cropped[:, :frame_count], dtype=np.float32)


def normalize_db_to_uint8(db: np.ndarray, config: GenerationConfig) -> np.ndarray:
    clipped = np.clip(db, config.vmin, config.vmax)
    scaled = (clipped - config.vmin) / max(config.vmax - config.vmin, 1e-6)
    return np.asarray(np.round(scaled * 255), dtype=np.uint8)


def auto_level_uint8(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    low = float(np.min(values))
    high = float(np.max(values))
    if high <= low:
        return np.zeros_like(values, dtype=np.uint8)
    scaled = (values - low) / (high - low) * 255.0
    return np.asarray(np.round(scaled), dtype=np.uint8)


def colorize_uint8(array: np.ndarray, config: GenerationConfig, *, auto_level: bool = False) -> np.ndarray:
    normalized = auto_level_uint8(array) if auto_level else np.asarray(array, dtype=np.uint8)
    rgba = plt.get_cmap(config.colormap)(normalized / 255.0)
    return np.asarray(rgba[:, :, :3] * 255, dtype=np.uint8)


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
    full_db = compute_db_spectrogram(np.asarray(signal, dtype=np.float32), sample_rate, config)
    db = crop_db_by_time(full_db, sample_rate, peak_time_sec, config)
    return orient_for_image(normalize_db_to_uint8(db, config), config)


def display_spectrogram_rgb(signal: np.ndarray, sample_rate: int, config: GenerationConfig, *, apply_orientation: bool = True) -> np.ndarray:
    config = config.normalized()
    db = compute_db_spectrogram(np.asarray(signal, dtype=np.float32), sample_rate, config)
    normalized = normalize_db_to_uint8(db, config)
    if apply_orientation:
        normalized = orient_for_image(normalized, config)
    return colorize_uint8(normalized, config, auto_level=True)


def resize_image(array: np.ndarray, image_size: int) -> Image.Image:
    image = Image.fromarray(array)
    return image.resize((image_size, image_size), Image.Resampling.BILINEAR)


def render_gray_image(db: np.ndarray, config: GenerationConfig) -> Image.Image:
    normalized = orient_for_image(normalize_db_to_uint8(db, config), config)
    return resize_image(normalized, config.image_size)


def render_color_image(db: np.ndarray, config: GenerationConfig) -> Image.Image:
    normalized = orient_for_image(normalize_db_to_uint8(db, config), config)
    rgb = colorize_uint8(normalized, config, auto_level=True)
    return resize_image(rgb, config.image_size)


def generate_for_peak(signal: np.ndarray, sample_rate: int, peak_time_sec: float, config: GenerationConfig) -> tuple[np.ndarray, Image.Image, Image.Image]:
    full_db = compute_db_spectrogram(np.asarray(signal, dtype=np.float32), sample_rate, config)
    db = crop_db_by_time(full_db, sample_rate, peak_time_sec, config)
    return db, render_gray_image(db, config), render_color_image(db, config)


def generate_from_full_db(full_db: np.ndarray, sample_rate: int, peak_time_sec: float, config: GenerationConfig) -> tuple[np.ndarray, Image.Image, Image.Image]:
    db = crop_db_by_time(full_db, sample_rate, peak_time_sec, config)
    return db, render_gray_image(db, config), render_color_image(db, config)


def save_spectrogram_crop_outputs(
    full_db: np.ndarray,
    sample_rate: int,
    peak_time_sec: float,
    config: GenerationConfig,
    gray_path: Path | None = None,
    color_path: Path | None = None,
    npy_path: Path | None = None,
) -> None:
    db, gray, color = generate_from_full_db(full_db, sample_rate, peak_time_sec, config)
    if gray_path is not None:
        gray_path.parent.mkdir(parents=True, exist_ok=True)
        gray.save(gray_path)
    if color_path is not None:
        color_path.parent.mkdir(parents=True, exist_ok=True)
        color.save(color_path)
    if npy_path is not None:
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy_path, db)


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
