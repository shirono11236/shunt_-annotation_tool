from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


@dataclass
class AudioData:
    path: Path
    samples: np.ndarray
    sample_rate: int

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1])

    @property
    def duration_sec(self) -> float:
        return float(self.samples.shape[0] / self.sample_rate)

    def channel(self, channel_index: int) -> np.ndarray:
        if channel_index < 0 or channel_index >= self.channels:
            raise ValueError(f"channel_index={channel_index} is outside 0..{self.channels - 1}")
        return np.asarray(self.samples[:, channel_index], dtype=np.float32)


def find_wavs(wav_dir: Path | str) -> list[Path]:
    return sorted(Path(wav_dir).rglob("*.wav"))


def load_wav(path: Path | str) -> AudioData:
    path = Path(path)
    data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    return AudioData(path=path, samples=data, sample_rate=int(sample_rate))
