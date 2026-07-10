from __future__ import annotations

import csv
from pathlib import Path

from tqdm import tqdm

from .annotation_model import AnnotationStore
from .audio_loader import load_wav
from .config import GenerationConfig, save_config
from .spectrogram import compute_db_spectrogram, save_spectrogram_crop_outputs
from .utils import ensure_output_dirs, sanitize_stem


def export_file_annotations(store: AnnotationStore, wav_path: Path | str, config: GenerationConfig, out_dir: Path | str) -> list[dict[str, str]]:
    dirs = ensure_output_dirs(out_dir)
    wav_path = Path(wav_path)
    item = store.get(wav_path)
    if not item.beats:
        return []
    audio = load_wav(wav_path)
    signal = audio.channel(config.channel_index)
    full_db = compute_db_spectrogram(signal, audio.sample_rate, config)
    log_rows: list[dict[str, str]] = []
    safe = sanitize_stem(wav_path.name)
    for beat_index, beat in enumerate(sorted(item.beats, key=lambda beat: beat.peak_time_sec), start=1):
        if not beat.valid:
            continue
        name = f"{safe}_beat{beat_index:03d}"
        gray_path = dirs["images_gray"] / f"{name}.png" if config.save_gray_png else None
        color_path = dirs["images_color_preview"] / f"{name}.png" if config.save_color_preview else None
        npy_path = dirs["arrays_npy"] / f"{name}.npy" if config.save_npy else None
        try:
            save_spectrogram_crop_outputs(full_db, audio.sample_rate, beat.peak_time_sec, config, gray_path, color_path, npy_path)
            status = "ok"
            message = ""
        except Exception as exc:
            status = "error"
            message = repr(exc)
        log_rows.append(
            {
                "wav_file": wav_path.name,
                "wav_path": str(wav_path),
                "beat_index": str(beat_index),
                "peak_time_sec": str(beat.peak_time_sec),
                "gray_path": str(gray_path or ""),
                "color_path": str(color_path or ""),
                "npy_path": str(npy_path or ""),
                "status": status,
                "message": message,
            }
        )
    return log_rows


def export_all_annotations(store: AnnotationStore, config: GenerationConfig, out_dir: Path | str) -> list[dict[str, str]]:
    dirs = ensure_output_dirs(out_dir)
    all_rows: list[dict[str, str]] = []
    for wav_path in tqdm(list(store.files.keys()), desc="export annotations"):
        all_rows.extend(export_file_annotations(store, wav_path, config, out_dir))
    save_config(config, dirs["configs"] / "generation_config.json")
    write_export_log(all_rows, dirs["logs"] / "export_log.csv")
    return all_rows


def write_annotations(store: AnnotationStore, config: GenerationConfig, out_dir: Path | str) -> None:
    dirs = ensure_output_dirs(out_dir)
    store.save_csv(dirs["annotations"] / "annotations.csv", config.window_sec)
    store.save_json(dirs["annotations"] / "annotations.json")
    save_config(config, dirs["configs"] / "generation_config.json")


def write_export_log(rows: list[dict[str, str]], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["wav_file", "wav_path", "beat_index", "peak_time_sec", "gray_path", "color_path", "npy_path", "status", "message"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
