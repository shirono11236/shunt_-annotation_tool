#!/usr/bin/env python
"""Audit wav files before building shunt-sound spectrogram annotation data."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal
from tqdm import tqdm


FMAX_CANDIDATES = [1000, 2000, 4000, 8000]
N_FFT_CANDIDATES = [512, 1024, 2048]
N_MELS_CANDIDATES = [64, 128, 256]
EPS = 1e-12


@dataclass
class AudioRecord:
    path: Path
    name: str
    samplerate: int
    channels: int
    samples: int
    duration_sec: float
    subtype: str
    data: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit wav files and generate CSV/plot/report outputs."
    )
    parser.add_argument("--wav_dir", type=Path, required=True, help="Directory containing wav files.")
    parser.add_argument("--out_dir", type=Path, required=True, help="Output directory.")
    parser.add_argument("--max_files", type=int, default=None, help="Limit number of wav files.")
    parser.add_argument(
        "--channel_index",
        type=int,
        default=None,
        help="Use one channel by zero-based index. If omitted, channels are averaged.",
    )
    parser.add_argument(
        "--db_sample_per_file",
        type=int,
        default=20000,
        help="Maximum sampled STFT dB values per file and n_fft.",
    )
    parser.add_argument(
        "--sample_plot_count",
        type=int,
        default=5,
        help="Maximum representative files used for sample plots.",
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=42,
        help="Random seed for dB-value sampling.",
    )
    return parser.parse_args()


def find_wav_files(wav_dir: Path, max_files: int | None) -> list[Path]:
    wav_files = sorted(wav_dir.rglob("*.wav"))
    if max_files is not None:
        wav_files = wav_files[:max_files]
    return wav_files


def ensure_dirs(out_dir: Path) -> dict[str, Path]:
    dirs = {
        "root": out_dir,
        "plots": out_dir / "plots",
        "sample_spectrograms": out_dir / "plots" / "sample_spectrograms",
        "sample_mel_spectrograms": out_dir / "plots" / "sample_mel_spectrograms",
        "sample_peak_detection": out_dir / "plots" / "sample_peak_detection",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def sanitize_name(name: str, max_len: int = 80) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^\w\-一-龥ぁ-んァ-ンー]+", "_", stem, flags=re.UNICODE)
    return stem[:max_len].strip("_") or "audio"


def read_audio(path: Path, channel_index: int | None) -> AudioRecord:
    info = sf.info(str(path))
    data, samplerate = sf.read(str(path), dtype="float32", always_2d=True)
    if channel_index is not None:
        if channel_index < 0 or channel_index >= data.shape[1]:
            raise ValueError(f"channel_index={channel_index} is outside 0..{data.shape[1] - 1}")
        mono = data[:, channel_index]
    else:
        mono = data.mean(axis=1)
    return AudioRecord(
        path=path,
        name=path.name,
        samplerate=int(samplerate),
        channels=int(data.shape[1]),
        samples=int(data.shape[0]),
        duration_sec=float(data.shape[0] / samplerate) if samplerate else math.nan,
        subtype=str(info.subtype),
        data=np.asarray(mono, dtype=np.float32),
    )


def percentile_dict(values: pd.Series | np.ndarray, percentiles: list[float]) -> dict[str, float | None]:
    array = pd.Series(values).dropna().to_numpy(dtype=float)
    if array.size == 0:
        return {f"p{int(p)}": None for p in percentiles}
    return {f"p{int(p)}": float(np.percentile(array, p)) for p in percentiles}


def describe_series(values: pd.Series | np.ndarray) -> dict[str, float | None]:
    array = pd.Series(values).dropna().to_numpy(dtype=float)
    if array.size == 0:
        return {
            "min": None,
            "q1": None,
            "mean": None,
            "median": None,
            "q3": None,
            "max": None,
        }
    return {
        "min": float(np.min(array)),
        "q1": float(np.percentile(array, 25)),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "q3": float(np.percentile(array, 75)),
        "max": float(np.max(array)),
    }


def amplitude_stats(record: AudioRecord) -> dict[str, Any]:
    x = record.data
    abs_x = np.abs(x)
    rms = float(np.sqrt(np.mean(np.square(x)))) if x.size else math.nan
    return {
        "file_name": record.name,
        "file_path": str(record.path),
        "max_amplitude": float(np.max(x)) if x.size else math.nan,
        "min_amplitude": float(np.min(x)) if x.size else math.nan,
        "peak_abs_amplitude": float(np.max(abs_x)) if x.size else math.nan,
        "rms": rms,
        "rms_dbfs": float(20 * np.log10(max(rms, EPS))),
        "zero_crossing_rate": float(np.mean(np.diff(np.signbit(x)) != 0)) if x.size > 1 else math.nan,
        "clipping_rate": float(np.mean(abs_x >= 0.999)) if x.size else math.nan,
        "silence_rate": float(np.mean(abs_x < 1e-4)) if x.size else math.nan,
    }


def frequency_stats(record: AudioRecord) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = record.data
    sr = record.samplerate
    if x.size < 8 or sr <= 0:
        row = {"file_name": record.name, "file_path": str(record.path)}
        row.update({key: math.nan for key in ["f90_hz", "f95_hz", "f99_hz", "peak_power_freq_hz"]})
        for band in FMAX_CANDIDATES:
            row[f"energy_ratio_le_{band}_hz"] = math.nan
        return row, np.array([]), np.array([]), np.array([]), np.array([])

    nperseg = min(4096, x.size)
    if nperseg < 256:
        nperseg = x.size
    freqs, power = signal.welch(x, fs=sr, window="hann", nperseg=nperseg, noverlap=nperseg // 2)
    power = np.nan_to_num(power, nan=0.0, posinf=0.0, neginf=0.0)
    total = float(np.sum(power))
    cumulative = np.cumsum(power) / total if total > 0 else np.zeros_like(power)

    def f_at(ratio: float) -> float:
        if cumulative.size == 0 or total <= 0:
            return math.nan
        idx = int(np.searchsorted(cumulative, ratio, side="left"))
        idx = min(idx, len(freqs) - 1)
        return float(freqs[idx])

    row = {
        "file_name": record.name,
        "file_path": str(record.path),
        "f90_hz": f_at(0.90),
        "f95_hz": f_at(0.95),
        "f99_hz": f_at(0.99),
        "peak_power_freq_hz": float(freqs[int(np.argmax(power))]) if power.size else math.nan,
    }
    for band in FMAX_CANDIDATES:
        ratio = float(np.sum(power[freqs <= min(band, sr / 2)]) / total) if total > 0 else math.nan
        row[f"energy_ratio_le_{band}_hz"] = ratio
    return row, freqs, power, freqs, cumulative


def db_samples(record: AudioRecord, rng: np.random.Generator, sample_per_file: int) -> tuple[list[dict[str, Any]], np.ndarray]:
    rows: list[dict[str, Any]] = []
    sampled_arrays: list[np.ndarray] = []
    x = record.data
    if x.size == 0:
        return rows, np.array([])
    for n_fft in N_FFT_CANDIDATES:
        if x.size < max(8, n_fft // 2):
            continue
        hop_length = n_fft // 4
        stft = librosa.stft(x, n_fft=n_fft, hop_length=hop_length, window="hann", center=True)
        db_values = librosa.amplitude_to_db(np.abs(stft), ref=1.0).ravel()
        db_values = db_values[np.isfinite(db_values)]
        if db_values.size > sample_per_file:
            db_values = rng.choice(db_values, size=sample_per_file, replace=False)
        sampled_arrays.append(db_values)
        stats = {
            "file_name": record.name,
            "file_path": str(record.path),
            "n_fft": n_fft,
            "hop_length": hop_length,
            "count_sampled": int(db_values.size),
        }
        if db_values.size:
            stats.update(
                {
                    "min_db": float(np.min(db_values)),
                    "p1_db": float(np.percentile(db_values, 1)),
                    "p5_db": float(np.percentile(db_values, 5)),
                    "p50_db": float(np.percentile(db_values, 50)),
                    "p95_db": float(np.percentile(db_values, 95)),
                    "p99_db": float(np.percentile(db_values, 99)),
                    "max_db": float(np.max(db_values)),
                }
            )
        rows.append(stats)
    if sampled_arrays:
        return rows, np.concatenate(sampled_arrays)
    return rows, np.array([])


def beat_interval_stats(record: AudioRecord) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    x = record.data
    sr = record.samplerate
    frame_length = min(2048, max(256, int(sr * 0.08))) if sr > 0 else 512
    hop_length = max(1, frame_length // 4)
    if x.size < frame_length or sr <= 0:
        return empty_beat_row(record), np.array([]), np.array([]), np.array([])

    rms = librosa.feature.rms(y=x, frame_length=frame_length, hop_length=hop_length, center=True)[0]
    times = librosa.frames_to_time(np.arange(rms.size), sr=sr, hop_length=hop_length)
    smooth_samples = max(1, int(round(0.20 / (hop_length / sr))))
    kernel = np.ones(smooth_samples) / smooth_samples
    envelope = np.convolve(rms, kernel, mode="same")
    if not np.any(np.isfinite(envelope)) or float(np.max(envelope)) <= 0:
        return empty_beat_row(record), times, envelope, np.array([], dtype=int)

    min_distance = max(1, int(round(0.35 / (hop_length / sr))))
    prominence = max(float(np.std(envelope)) * 0.5, float(np.max(envelope)) * 0.05)
    peaks, _ = signal.find_peaks(envelope, distance=min_distance, prominence=prominence)
    peak_times = times[peaks] if peaks.size else np.array([])
    intervals = np.diff(peak_times) if peak_times.size >= 2 else np.array([])
    row = {
        "file_name": record.name,
        "file_path": str(record.path),
        "peak_count": int(peak_times.size),
        "peak_times_sec": ";".join(f"{v:.3f}" for v in peak_times),
        "interval_mean_sec": float(np.mean(intervals)) if intervals.size else math.nan,
        "interval_median_sec": float(np.median(intervals)) if intervals.size else math.nan,
        "interval_min_sec": float(np.min(intervals)) if intervals.size else math.nan,
        "interval_max_sec": float(np.max(intervals)) if intervals.size else math.nan,
    }
    return row, times, envelope, peaks


def empty_beat_row(record: AudioRecord) -> dict[str, Any]:
    return {
        "file_name": record.name,
        "file_path": str(record.path),
        "peak_count": 0,
        "peak_times_sec": "",
        "interval_mean_sec": math.nan,
        "interval_median_sec": math.nan,
        "interval_min_sec": math.nan,
        "interval_max_sec": math.nan,
    }


def save_hist(series: pd.Series, path: Path, title: str, xlabel: str, bins: int = 40) -> None:
    values = series.dropna()
    if values.empty:
        return
    plt.figure(figsize=(7, 5))
    plt.hist(values, bins=bins, color="#3c78a8", edgecolor="white")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_bar(counts: pd.Series, path: Path, title: str, xlabel: str, ylabel: str = "count") -> None:
    if counts.empty:
        return
    plt.figure(figsize=(7, 5))
    counts.plot(kind="bar", color="#5b8c5a")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_basic_plots(file_df: pd.DataFrame, amp_df: pd.DataFrame, plot_dir: Path) -> None:
    save_hist(file_df["duration_sec"], plot_dir / "duration_hist.png", "Duration distribution", "seconds")
    save_bar(file_df["sample_rate"].value_counts().sort_index(), plot_dir / "sample_rate_counts.png", "Sample rates", "Hz")
    save_hist(amp_df["rms_dbfs"], plot_dir / "rms_dbfs_hist.png", "RMS dBFS distribution", "dBFS")
    save_hist(amp_df["peak_abs_amplitude"], plot_dir / "peak_amplitude_hist.png", "Peak amplitude distribution", "amplitude")
    save_hist(amp_df["clipping_rate"], plot_dir / "clipping_rate_hist.png", "Clipping rate distribution", "rate")
    save_hist(amp_df["silence_rate"], plot_dir / "silence_rate_hist.png", "Near-silence rate distribution", "rate")


def save_frequency_plots(
    freq_df: pd.DataFrame,
    spectra: list[tuple[np.ndarray, np.ndarray]],
    cumulative_curves: list[tuple[np.ndarray, np.ndarray]],
    plot_dir: Path,
) -> None:
    if spectra:
        common_freqs = np.linspace(0, min(np.max(freqs) for freqs, _ in spectra if freqs.size), 1024)
        interp_power = []
        for freqs, power in spectra:
            if freqs.size and power.size:
                interp_power.append(np.interp(common_freqs, freqs, power))
        if interp_power:
            mean_power = np.mean(np.vstack(interp_power), axis=0)
            plt.figure(figsize=(8, 5))
            plt.semilogy(common_freqs, mean_power + EPS)
            plt.title("Mean power spectrum")
            plt.xlabel("Frequency (Hz)")
            plt.ylabel("Power")
            plt.tight_layout()
            plt.savefig(plot_dir / "mean_power_spectrum.png", dpi=150)
            plt.close()

    if cumulative_curves:
        common_freqs = np.linspace(0, min(np.max(freqs) for freqs, _ in cumulative_curves if freqs.size), 1024)
        interp_cum = []
        for freqs, cumulative in cumulative_curves:
            if freqs.size and cumulative.size:
                interp_cum.append(np.interp(common_freqs, freqs, cumulative))
        if interp_cum:
            mean_cum = np.mean(np.vstack(interp_cum), axis=0)
            plt.figure(figsize=(8, 5))
            plt.plot(common_freqs, mean_cum)
            for level in [0.90, 0.95, 0.99]:
                plt.axhline(level, color="gray", linestyle="--", linewidth=0.8)
            plt.title("Mean cumulative energy curve")
            plt.xlabel("Frequency (Hz)")
            plt.ylabel("Cumulative energy ratio")
            plt.ylim(0, 1.02)
            plt.tight_layout()
            plt.savefig(plot_dir / "cumulative_energy_curve.png", dpi=150)
            plt.close()

    save_hist(freq_df["f90_hz"], plot_dir / "f90_hist.png", "f90 distribution", "Hz")
    save_hist(freq_df["f95_hz"], plot_dir / "f95_hist.png", "f95 distribution", "Hz")
    save_hist(freq_df["f99_hz"], plot_dir / "f99_hist.png", "f99 distribution", "Hz")
    band_cols = [f"energy_ratio_le_{band}_hz" for band in FMAX_CANDIDATES]
    if all(col in freq_df for col in band_cols):
        means = freq_df[band_cols].mean().rename(lambda x: x.replace("energy_ratio_le_", "").replace("_hz", " Hz"))
        save_bar(means, plot_dir / "energy_ratio_by_band.png", "Mean energy ratio by band", "band", "ratio")


def save_db_plot(values: np.ndarray, plot_dir: Path) -> None:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    plt.figure(figsize=(7, 5))
    plt.hist(values, bins=60, color="#8866a8", edgecolor="white")
    plt.title("Sampled STFT dB value distribution")
    plt.xlabel("dB")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(plot_dir / "db_value_hist.png", dpi=150)
    plt.close()


def select_representative_files(file_df: pd.DataFrame, amp_df: pd.DataFrame, freq_df: pd.DataFrame, limit: int) -> list[str]:
    merged = file_df.merge(amp_df[["file_path", "rms"]], on="file_path", how="left").merge(
        freq_df[["file_path", "f95_hz"]], on="file_path", how="left"
    )
    selected: list[str] = []

    def add(path: str | None) -> None:
        if path and path not in selected:
            selected.append(path)

    valid_duration = merged.dropna(subset=["duration_sec"])
    if not valid_duration.empty:
        median_duration = valid_duration["duration_sec"].median()
        add(str(valid_duration.iloc[(valid_duration["duration_sec"] - median_duration).abs().argmin()]["file_path"]))
    for column, ascending in [("rms", False), ("rms", True), ("f95_hz", False), ("f95_hz", True)]:
        valid = merged.dropna(subset=[column]).sort_values(column, ascending=ascending)
        if not valid.empty:
            add(str(valid.iloc[0]["file_path"]))
    return selected[:limit]


def save_spectrogram_image(record: AudioRecord, n_fft: int, fmax: int, out_path: Path) -> None:
    hop_length = n_fft // 4
    s = librosa.stft(record.data, n_fft=n_fft, hop_length=hop_length, window="hann", center=True)
    db = librosa.amplitude_to_db(np.abs(s), ref=1.0)
    freqs = librosa.fft_frequencies(sr=record.samplerate, n_fft=n_fft)
    max_idx = np.searchsorted(freqs, min(fmax, record.samplerate / 2), side="right")
    db = db[:max_idx, :]
    plt.figure(figsize=(5.12, 5.12))
    librosa.display.specshow(db, sr=record.samplerate, hop_length=hop_length, x_axis="time", y_axis="hz", fmax=fmax)
    plt.ylim(0, min(fmax, record.samplerate / 2))
    plt.colorbar(format="%+2.0f dB")
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close()


def save_mel_image(record: AudioRecord, n_mels: int, fmax: int, out_path: Path) -> None:
    effective_fmax = min(fmax, record.samplerate / 2)
    mel = librosa.feature.melspectrogram(
        y=record.data,
        sr=record.samplerate,
        n_fft=1024,
        hop_length=256,
        n_mels=n_mels,
        fmin=0,
        fmax=effective_fmax,
        power=2.0,
    )
    db = librosa.power_to_db(mel, ref=1.0)
    plt.figure(figsize=(5.12, 5.12))
    librosa.display.specshow(db, sr=record.samplerate, hop_length=256, x_axis="time", y_axis="mel", fmin=0, fmax=effective_fmax)
    plt.colorbar(format="%+2.0f dB")
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close()


def save_sample_images(paths: list[str], channel_index: int | None, dirs: dict[str, Path]) -> None:
    for path_text in tqdm(paths, desc="sample images"):
        path = Path(path_text)
        try:
            record = read_audio(path, channel_index)
        except Exception as exc:
            print(f"skip sample image for {path}: {exc}")
            continue
        safe = sanitize_name(record.name)
        for n_fft in N_FFT_CANDIDATES:
            for fmax in FMAX_CANDIDATES:
                out_path = dirs["sample_spectrograms"] / f"{safe}_nfft{n_fft}_fmax{fmax}.png"
                save_spectrogram_image(record, n_fft, fmax, out_path)
        for n_mels in N_MELS_CANDIDATES:
            for fmax in FMAX_CANDIDATES:
                out_path = dirs["sample_mel_spectrograms"] / f"{safe}_nmels{n_mels}_fmax{fmax}.png"
                save_mel_image(record, n_mels, fmax, out_path)


def save_peak_detection_plots(
    sample_paths: list[str],
    beat_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    dirs: dict[str, Path],
) -> None:
    for path_text in sample_paths:
        if path_text not in beat_cache:
            continue
        times, envelope, peaks = beat_cache[path_text]
        if times.size == 0 or envelope.size == 0:
            continue
        safe = sanitize_name(Path(path_text).name)
        plt.figure(figsize=(9, 4))
        plt.plot(times, envelope, label="RMS envelope")
        if peaks.size:
            plt.scatter(times[peaks], envelope[peaks], color="#cc3333", s=24, label="detected peaks")
        plt.title("Peak detection reference plot")
        plt.xlabel("Time (sec)")
        plt.ylabel("RMS envelope")
        plt.legend()
        plt.tight_layout()
        plt.savefig(dirs["sample_peak_detection"] / f"{safe}_peaks.png", dpi=150)
        plt.close()


def choose_recommendations(
    file_df: pd.DataFrame,
    freq_df: pd.DataFrame,
    db_df: pd.DataFrame,
    beat_df: pd.DataFrame,
) -> dict[str, Any]:
    sr_counts = file_df["sample_rate"].dropna().astype(int).value_counts()
    recommended_sr = int(sr_counts.index[0]) if not sr_counts.empty else None
    sr_reason = "single sample rate" if len(sr_counts) == 1 else "most common sample rate; resampling may be needed"

    f95_p90 = float(np.nanpercentile(freq_df["f95_hz"], 90)) if freq_df["f95_hz"].notna().any() else None
    fmax_candidates = [band for band in FMAX_CANDIDATES if f95_p90 is not None and band >= f95_p90]
    if not fmax_candidates:
        fmax_candidates = FMAX_CANDIDATES[-2:]

    db_values = db_df[["p1_db", "p5_db", "p99_db"]].to_numpy().ravel() if not db_df.empty else np.array([])
    db_values = db_values[np.isfinite(db_values)]
    p1 = float(np.percentile(db_values, 1)) if db_values.size else None
    p5 = float(np.percentile(db_values, 5)) if db_values.size else None
    p99 = float(np.percentile(db_values, 99)) if db_values.size else 0.0
    vmin_vmax = [{"vmin": -80, "vmax": 0}, {"vmin": -70, "vmax": 0}, {"vmin": -60, "vmax": 0}]
    if p1 is not None:
        vmin_vmax.append({"vmin": round(p1, 2), "vmax": round(p99, 2)})
    if p5 is not None:
        vmin_vmax.append({"vmin": round(p5, 2), "vmax": round(p99, 2)})

    intervals = beat_df["interval_median_sec"].dropna().to_numpy(dtype=float) if "interval_median_sec" in beat_df else np.array([])
    beat_est = {
        "median": float(np.median(intervals)) if intervals.size else None,
        "p10": float(np.percentile(intervals, 10)) if intervals.size else None,
        "p90": float(np.percentile(intervals, 90)) if intervals.size else None,
    }
    if intervals.size:
        window_candidates = sorted({round(float(np.percentile(intervals, p)) * m, 2) for p in [50, 90] for m in [1.5, 2.0]})
    else:
        window_candidates = [1.0, 2.0, 3.0]

    return {
        "sample_rate_policy": {
            "recommended_sample_rate": recommended_sr,
            "reason": sr_reason,
        },
        "spectrogram": {
            "recommended_n_fft_candidates": N_FFT_CANDIDATES,
            "recommended_hop_length_candidates": [n // 4 for n in N_FFT_CANDIDATES],
            "recommended_f_max_candidates": fmax_candidates,
            "recommended_vmin_vmax_candidates": vmin_vmax,
        },
        "mel_spectrogram": {
            "recommended_n_mels_candidates": N_MELS_CANDIDATES,
            "recommended_f_max_candidates": fmax_candidates,
        },
        "annotation": {
            "estimated_beat_interval_sec": beat_est,
            "window_sec_candidates": window_candidates,
        },
        "notes": [
            "Beat intervals are rough reference values from automatic RMS-envelope peak detection.",
            "For BCS-first two-channel data, run with --channel_index 0 to analyze channel 1 only.",
            "Final f_max and vmin/vmax should be confirmed visually with sample spectrograms.",
        ],
    }


def write_report(
    out_dir: Path,
    file_df: pd.DataFrame,
    amp_df: pd.DataFrame,
    freq_df: pd.DataFrame,
    db_df: pd.DataFrame,
    beat_df: pd.DataFrame,
    errors_df: pd.DataFrame,
    recommendations: dict[str, Any],
) -> None:
    duration = describe_series(file_df["duration_sec"])
    rms = describe_series(amp_df["rms_dbfs"])
    peak = describe_series(amp_df["peak_abs_amplitude"])
    f95 = describe_series(freq_df["f95_hz"])
    beat = describe_series(beat_df["interval_median_sec"]) if "interval_median_sec" in beat_df else describe_series([])
    sr_counts = file_df["sample_rate"].value_counts().sort_index().to_dict()
    channel_counts = file_df["channels"].value_counts().sort_index().to_dict()
    clipping_files = int((amp_df["clipping_rate"] > 0).sum()) if "clipping_rate" in amp_df else 0
    high_silence_files = int((amp_df["silence_rate"] > 0.5).sum()) if "silence_rate" in amp_df else 0

    report = f"""# Audio Data Audit Report

## Summary

- Total wav files found: {len(file_df) + len(errors_df)}
- Successfully read files: {len(file_df)}
- Read errors: {len(errors_df)}
- Sample rate counts: {sr_counts}
- Channel counts: {channel_counts}

## Duration

- min: {duration['min']}
- q1: {duration['q1']}
- mean: {duration['mean']}
- median: {duration['median']}
- q3: {duration['q3']}
- max: {duration['max']}

## Amplitude and RMS

- RMS dBFS summary: {rms}
- Peak absolute amplitude summary: {peak}
- Files with clipping_rate > 0: {clipping_files}
- Files with silence_rate > 0.5: {high_silence_files}

## Frequency Content

- f95 summary Hz: {f95}
- Recommended f_max candidates: {recommendations['spectrogram']['recommended_f_max_candidates']}

## STFT / dB Image Candidates

- n_fft candidates: {recommendations['spectrogram']['recommended_n_fft_candidates']}
- hop_length candidates: {recommendations['spectrogram']['recommended_hop_length_candidates']}
- vmin/vmax candidates: {recommendations['spectrogram']['recommended_vmin_vmax_candidates']}

## Mel Spectrogram Candidates

- n_mels candidates: {recommendations['mel_spectrogram']['recommended_n_mels_candidates']}
- f_max candidates: {recommendations['mel_spectrogram']['recommended_f_max_candidates']}

## Beat Interval Reference

Automatic peak detection is only a rough reference value and may include false detections.

- Median beat interval summary sec: {beat}
- Estimated beat interval sec: {recommendations['annotation']['estimated_beat_interval_sec']}
- Window_sec candidates: {recommendations['annotation']['window_sec_candidates']}

## Suggested Initial Values for Annotation Tool

- sample_rate: {recommendations['sample_rate_policy']['recommended_sample_rate']}
- n_fft: 1024 as a balanced first view, compare with 512 and 2048
- hop_length: n_fft // 4
- f_max: choose from {recommendations['spectrogram']['recommended_f_max_candidates']} after visual review
- dB range: compare fixed [-80, 0], [-70, 0], [-60, 0] and percentile-based candidates
- mel: compare n_mels {recommendations['mel_spectrogram']['recommended_n_mels_candidates']}

## Generated Files

- file_summary.csv
- amplitude_summary.csv
- frequency_summary.csv
- db_distribution_summary.csv
- beat_interval_summary.csv
- error_log.csv
- recommendations.json
- plots/*.png
"""
    (out_dir / "audit_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    dirs = ensure_dirs(args.out_dir)
    rng = np.random.default_rng(args.random_seed)
    wav_files = find_wav_files(args.wav_dir, args.max_files)

    file_rows: list[dict[str, Any]] = []
    amp_rows: list[dict[str, Any]] = []
    freq_rows: list[dict[str, Any]] = []
    db_rows: list[dict[str, Any]] = []
    db_plot_values: list[np.ndarray] = []
    beat_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    spectra: list[tuple[np.ndarray, np.ndarray]] = []
    cumulative_curves: list[tuple[np.ndarray, np.ndarray]] = []
    beat_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for path in tqdm(wav_files, desc="audio audit"):
        try:
            record = read_audio(path, args.channel_index)
            file_rows.append(
                {
                    "file_name": record.name,
                    "file_path": str(record.path),
                    "sample_rate": record.samplerate,
                    "channels": record.channels,
                    "samples": record.samples,
                    "duration_sec": record.duration_sec,
                    "dtype_or_subtype": record.subtype,
                    "read_error": "",
                }
            )
            amp_rows.append(amplitude_stats(record))
            freq_row, freqs, power, cum_freqs, cumulative = frequency_stats(record)
            freq_rows.append(freq_row)
            if freqs.size and power.size:
                spectra.append((freqs, power))
            if cum_freqs.size and cumulative.size:
                cumulative_curves.append((cum_freqs, cumulative))
            record_db_rows, record_db_values = db_samples(record, rng, args.db_sample_per_file)
            db_rows.extend(record_db_rows)
            if record_db_values.size:
                db_plot_values.append(record_db_values)
            beat_row, beat_times, beat_envelope, beat_peaks = beat_interval_stats(record)
            beat_rows.append(beat_row)
            beat_cache[str(path)] = (beat_times, beat_envelope, beat_peaks)
        except Exception as exc:
            error_rows.append({"file_name": path.name, "file_path": str(path), "error": repr(exc)})

    file_df = pd.DataFrame(file_rows)
    amp_df = pd.DataFrame(amp_rows)
    freq_df = pd.DataFrame(freq_rows)
    db_df = pd.DataFrame(db_rows)
    beat_df = pd.DataFrame(beat_rows)
    errors_df = pd.DataFrame(error_rows)

    file_df.to_csv(args.out_dir / "file_summary.csv", index=False, encoding="utf-8-sig")
    amp_df.to_csv(args.out_dir / "amplitude_summary.csv", index=False, encoding="utf-8-sig")
    freq_df.to_csv(args.out_dir / "frequency_summary.csv", index=False, encoding="utf-8-sig")
    db_df.to_csv(args.out_dir / "db_distribution_summary.csv", index=False, encoding="utf-8-sig")
    beat_df.to_csv(args.out_dir / "beat_interval_summary.csv", index=False, encoding="utf-8-sig")
    errors_df.to_csv(args.out_dir / "error_log.csv", index=False, encoding="utf-8-sig")

    if not file_df.empty and not amp_df.empty:
        save_basic_plots(file_df, amp_df, dirs["plots"])
    if not freq_df.empty:
        save_frequency_plots(freq_df, spectra, cumulative_curves, dirs["plots"])
    if not db_df.empty:
        save_db_plot(np.concatenate(db_plot_values) if db_plot_values else np.array([]), dirs["plots"])
    if "interval_median_sec" in beat_df:
        save_hist(beat_df["interval_median_sec"], dirs["plots"] / "beat_interval_hist.png", "Beat interval median distribution", "seconds")

    sample_paths = select_representative_files(file_df, amp_df, freq_df, args.sample_plot_count)
    save_sample_images(sample_paths, args.channel_index, dirs)
    save_peak_detection_plots(sample_paths, beat_cache, dirs)

    recommendations = choose_recommendations(file_df, freq_df, db_df, beat_df)
    (args.out_dir / "recommendations.json").write_text(
        json.dumps(recommendations, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(args.out_dir, file_df, amp_df, freq_df, db_df, beat_df, errors_df, recommendations)

    print(f"Audit complete: {args.out_dir}")


if __name__ == "__main__":
    main()
