#!/usr/bin/env python
"""Create comparison grids for choosing spectrogram annotation settings."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


DEFAULT_CHANNELS = [0, 1]
DEFAULT_TYPES = ["stft", "mel"]
DEFAULT_N_FFT = [1024, 2048]
DEFAULT_FMAX = [2000, 4000]
DEFAULT_WINDOW_SEC = [1.0, 1.2, 1.6]
DEFAULT_DB_RANGES = [(-70.0, 0.0), (-70.0, 15.0), (-60.0, 0.0), (-60.0, 15.0)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save waveform and spectrogram comparison grids for one wav file."
    )
    parser.add_argument("--wav_path", type=Path, required=True, help="Target wav file.")
    parser.add_argument("--out_dir", type=Path, required=True, help="Output directory.")
    parser.add_argument(
        "--peak_time_sec",
        type=float,
        required=True,
        help="Left edge of the crop window in seconds.",
    )
    parser.add_argument("--channel_index", type=int, nargs="+", default=DEFAULT_CHANNELS)
    parser.add_argument("--spectrogram_type", nargs="+", default=DEFAULT_TYPES, choices=DEFAULT_TYPES)
    parser.add_argument("--n_fft", type=int, nargs="+", default=DEFAULT_N_FFT)
    parser.add_argument("--f_max", type=int, nargs="+", default=DEFAULT_FMAX)
    parser.add_argument("--window_sec", type=float, nargs="+", default=DEFAULT_WINDOW_SEC)
    parser.add_argument(
        "--db_ranges",
        default="-70,0;-70,15;-60,0;-60,15",
        help='Semicolon-separated dB ranges, e.g. "-70,0;-70,15;-60,0;-60,15".',
    )
    parser.add_argument("--image_size", type=int, default=512, help="Approximate panel size in pixels.")
    parser.add_argument("--n_mels", type=int, default=128, help="Mel bins for mel spectrograms.")
    return parser.parse_args()


def parse_db_ranges(text: str) -> list[tuple[float, float]]:
    ranges: list[tuple[float, float]] = []
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        left, right = item.split(",", maxsplit=1)
        ranges.append((float(left), float(right)))
    if not ranges:
        raise ValueError("At least one db range is required.")
    return ranges


def sanitize_name(name: str, max_len: int = 90) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^\w\-一-龥ぁ-んァ-ンー]+", "_", stem, flags=re.UNICODE)
    return stem[:max_len].strip("_") or "audio"


def ascii_label(name: str, max_len: int = 90) -> str:
    label = name.encode("ascii", errors="ignore").decode("ascii")
    label = re.sub(r"\s+", " ", label).strip()
    return label[:max_len] or "audio"


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data, int(sr)


def crop_window(data: np.ndarray, sr: int, channel_index: int, start_sec: float, window_sec: float) -> tuple[np.ndarray, float, float]:
    if channel_index < 0 or channel_index >= data.shape[1]:
        raise ValueError(f"channel_index={channel_index} is outside 0..{data.shape[1] - 1}")
    start_sample = max(0, int(round(start_sec * sr)))
    target_samples = int(round(window_sec * sr))
    end_sample = start_sample + target_samples
    segment = data[start_sample:min(end_sample, data.shape[0]), channel_index]
    if segment.size < target_samples:
        segment = np.pad(segment, (0, target_samples - segment.size), mode="constant")
    actual_start = start_sample / sr
    actual_end = min(end_sample, data.shape[0]) / sr
    return np.asarray(segment, dtype=np.float32), actual_start, actual_end


def stft_db(segment: np.ndarray, sr: int, n_fft: int, hop_length: int) -> tuple[np.ndarray, np.ndarray]:
    spec = librosa.stft(segment, n_fft=n_fft, hop_length=hop_length, window="hann", center=True)
    db = librosa.amplitude_to_db(np.abs(spec), ref=1.0)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    return db, freqs


def mel_db(segment: np.ndarray, sr: int, n_fft: int, hop_length: int, n_mels: int, f_max: int) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=segment,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=0,
        fmax=min(f_max, sr / 2),
        power=2.0,
    )
    return librosa.power_to_db(mel, ref=1.0)


def save_waveform(
    segment: np.ndarray,
    sr: int,
    out_path: Path,
    title: str,
    start_sec: float,
) -> None:
    times = np.arange(segment.size) / sr + start_sec
    plt.figure(figsize=(10, 3))
    plt.plot(times, segment, linewidth=0.8)
    plt.axvline(start_sec, color="tab:red", linestyle="--", linewidth=1.0, label="peak_time_sec / window left edge")
    plt.title(title)
    plt.xlabel("Time (sec)")
    plt.ylabel("Amplitude")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_grid(
    segment: np.ndarray,
    sr: int,
    spectrogram_type: str,
    n_fft: int,
    hop_length: int,
    f_max_values: list[int],
    db_ranges: list[tuple[float, float]],
    out_path: Path,
    title: str,
    image_size: int,
    n_mels: int,
) -> None:
    rows = len(db_ranges)
    cols = len(f_max_values)
    panel_inches = image_size / 100
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(panel_inches * cols, panel_inches * rows),
        squeeze=False,
        constrained_layout=True,
    )
    for row_idx, (vmin, vmax) in enumerate(db_ranges):
        for col_idx, f_max in enumerate(f_max_values):
            ax = axes[row_idx][col_idx]
            effective_fmax = min(f_max, sr / 2)
            if spectrogram_type == "stft":
                db, freqs = stft_db(segment, sr, n_fft, hop_length)
                max_idx = np.searchsorted(freqs, effective_fmax, side="right")
                plot_data = db[:max_idx, :]
                librosa.display.specshow(
                    plot_data,
                    sr=sr,
                    hop_length=hop_length,
                    x_axis="time",
                    y_axis="hz",
                    fmax=effective_fmax,
                    vmin=vmin,
                    vmax=vmax,
                    cmap="magma",
                    ax=ax,
                )
                ax.set_ylim(0, effective_fmax)
            else:
                plot_data = mel_db(segment, sr, n_fft, hop_length, n_mels, f_max)
                librosa.display.specshow(
                    plot_data,
                    sr=sr,
                    hop_length=hop_length,
                    x_axis="time",
                    y_axis="mel",
                    fmin=0,
                    fmax=effective_fmax,
                    vmin=vmin,
                    vmax=vmax,
                    cmap="magma",
                    ax=ax,
                )
            ax.set_title(f"f_max={f_max}Hz, vmin={vmin:g}, vmax={vmax:g}", fontsize=10)
            if row_idx != rows - 1:
                ax.set_xlabel("")
            if col_idx != 0:
                ax.set_ylabel("")
    fig.suptitle(title, fontsize=14)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def build_manifest(args: argparse.Namespace, wav_path: Path, sr: int, channels: int, outputs: list[str]) -> dict[str, Any]:
    return {
        "wav_path": str(wav_path),
        "sample_rate": sr,
        "channels": channels,
        "peak_time_sec": args.peak_time_sec,
        "channel_index": args.channel_index,
        "spectrogram_type": args.spectrogram_type,
        "n_fft": args.n_fft,
        "hop_length_policy": "n_fft // 4",
        "f_max": args.f_max,
        "window_sec": args.window_sec,
        "db_ranges": [list(item) for item in parse_db_ranges(args.db_ranges)],
        "image_size": args.image_size,
        "n_mels": args.n_mels,
        "outputs": outputs,
    }


def main() -> None:
    args = parse_args()
    db_ranges = parse_db_ranges(args.db_ranges)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data, sr = read_wav(args.wav_path)
    safe_name = sanitize_name(args.wav_path.name)
    title_name = ascii_label(args.wav_path.name)
    output_paths: list[str] = []

    for channel_index in args.channel_index:
        for window_sec in args.window_sec:
            segment, actual_start, actual_end = crop_window(
                data,
                sr,
                channel_index=channel_index,
                start_sec=args.peak_time_sec,
                window_sec=window_sec,
            )
            prefix = f"{safe_name}_ch{channel_index}_start{args.peak_time_sec:g}s_win{window_sec:g}s"
            waveform_path = args.out_dir / f"{prefix}_waveform.png"
            save_waveform(
                segment,
                sr,
                waveform_path,
                title=f"{title_name} | ch={channel_index} | {actual_start:.3f}-{actual_end:.3f}s",
                start_sec=actual_start,
            )
            output_paths.append(str(waveform_path))

            for spectrogram_type in args.spectrogram_type:
                for n_fft in args.n_fft:
                    hop_length = n_fft // 4
                    grid_path = args.out_dir / f"{prefix}_{spectrogram_type}_nfft{n_fft}_grid.png"
                    save_grid(
                        segment,
                        sr,
                        spectrogram_type=spectrogram_type,
                        n_fft=n_fft,
                        hop_length=hop_length,
                        f_max_values=args.f_max,
                        db_ranges=db_ranges,
                        out_path=grid_path,
                        title=(
                            f"{title_name} | ch={channel_index} | "
                            f"win={window_sec:g}s | {spectrogram_type} | n_fft={n_fft}, hop={hop_length}"
                        ),
                        image_size=args.image_size,
                        n_mels=args.n_mels,
                    )
                    output_paths.append(str(grid_path))

    manifest = build_manifest(args, args.wav_path, sr, data.shape[1], output_paths)
    manifest_path = args.out_dir / f"{safe_name}_comparison_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(output_paths)} files and manifest: {manifest_path}")


if __name__ == "__main__":
    main()
