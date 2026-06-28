from __future__ import annotations

import argparse
from pathlib import Path

from .annotation_model import AnnotationStore
from .config import load_config
from .exporter import export_all_annotations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate spectrogram images from saved annotations.")
    parser.add_argument("--annotations", type=Path, required=True, help="annotations.csv or annotations.json")
    parser.add_argument("--config", type=Path, required=True, help="generation_config.json")
    parser.add_argument("--out_dir", type=Path, required=True, help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.annotations.suffix.lower() == ".json":
        store = AnnotationStore.load_json(args.annotations)
    else:
        store = AnnotationStore.load_csv(args.annotations)
    config = load_config(args.config)
    rows = export_all_annotations(store, config, args.out_dir)
    print(f"exported {sum(row['status'] == 'ok' for row in rows)} images, errors={sum(row['status'] != 'ok' for row in rows)}")


if __name__ == "__main__":
    main()
