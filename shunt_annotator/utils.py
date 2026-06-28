from __future__ import annotations

import re
from pathlib import Path


def sanitize_stem(name: str, max_len: int = 120) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^\w\-一-龥ぁ-んァ-ンー]+", "_", stem, flags=re.UNICODE)
    return stem[:max_len].strip("_") or "audio"


def ensure_output_dirs(out_dir: Path | str) -> dict[str, Path]:
    root = Path(out_dir)
    dirs = {
        "root": root,
        "annotations": root / "annotations",
        "configs": root / "configs",
        "images_gray": root / "images_gray",
        "images_color_preview": root / "images_color_preview",
        "arrays_npy": root / "arrays_npy",
        "logs": root / "logs",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def relpath_or_abs(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)
