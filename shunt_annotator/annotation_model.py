from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class BeatAnnotation:
    peak_time_sec: float
    valid: bool = True
    memo: str = ""


@dataclass
class FileAnnotation:
    wav_file: str
    wav_path: str
    beats: list[BeatAnnotation] = field(default_factory=list)


class AnnotationStore:
    def __init__(self) -> None:
        self.files: dict[str, FileAnnotation] = {}

    def get(self, wav_path: Path | str) -> FileAnnotation:
        key = str(wav_path)
        if key not in self.files:
            path = Path(wav_path)
            self.files[key] = FileAnnotation(wav_file=path.name, wav_path=key)
        return self.files[key]

    def add_peak(self, wav_path: Path | str, peak_time_sec: float) -> int:
        item = self.get(wav_path)
        item.beats.append(BeatAnnotation(peak_time_sec=round(float(peak_time_sec), 6)))
        item.beats.sort(key=lambda beat: beat.peak_time_sec)
        return item.beats.index(next(beat for beat in item.beats if beat.peak_time_sec == round(float(peak_time_sec), 6)))

    def delete_peak(self, wav_path: Path | str, index: int) -> None:
        item = self.get(wav_path)
        if 0 <= index < len(item.beats):
            del item.beats[index]

    def to_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for item in self.files.values():
            for beat_index, beat in enumerate(sorted(item.beats, key=lambda beat: beat.peak_time_sec), start=1):
                rows.append(
                    {
                        "wav_file": item.wav_file,
                        "wav_path": item.wav_path,
                        "beat_index": beat_index,
                        "peak_time_sec": beat.peak_time_sec,
                        "start_time_sec": beat.peak_time_sec,
                        "end_time_sec": "",
                        "valid": int(beat.valid),
                        "memo": beat.memo,
                    }
                )
        return rows

    def save_csv(self, path: Path | str, window_sec: float) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.to_rows()
        for row in rows:
            row["end_time_sec"] = round(float(row["start_time_sec"]) + window_sec, 6)
        fieldnames = ["wav_file", "wav_path", "beat_index", "peak_time_sec", "start_time_sec", "end_time_sec", "valid", "memo"]
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def save_json(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"files": [asdict(item) for item in self.files.values()]}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load_csv(cls, path: Path | str) -> "AnnotationStore":
        store = cls()
        path = Path(path)
        if not path.exists():
            return store
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                item = store.get(row["wav_path"])
                item.wav_file = row.get("wav_file") or Path(row["wav_path"]).name
                item.beats.append(
                    BeatAnnotation(
                        peak_time_sec=float(row["peak_time_sec"]),
                        valid=str(row.get("valid", "1")).lower() not in {"0", "false", "no"},
                        memo=row.get("memo", ""),
                    )
                )
        return store

    @classmethod
    def load_json(cls, path: Path | str) -> "AnnotationStore":
        store = cls()
        path = Path(path)
        if not path.exists():
            return store
        data = json.loads(path.read_text(encoding="utf-8"))
        for file_data in data.get("files", []):
            item = FileAnnotation(
                wav_file=file_data["wav_file"],
                wav_path=file_data["wav_path"],
                beats=[BeatAnnotation(**beat) for beat in file_data.get("beats", [])],
            )
            store.files[item.wav_path] = item
        return store
