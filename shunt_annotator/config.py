from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class GenerationConfig:
    channel_index: int = 0
    spectrogram_type: str = "stft"
    sample_rate: int = 44100
    n_fft: int = 1024
    hop_length: int = 256
    window: str = "hann"
    f_min: int = 0
    f_max: int = 6000
    vmin: float = -70
    vmax: float = 15
    window_sec: float = 0.8
    image_size: int = 512
    save_gray_png: bool = True
    save_color_preview: bool = True
    save_npy: bool = False
    padding_mode: str = "zero"
    n_mels: int = 64
    colormap: str = "turbo"
    flip_frequency_axis: bool = True

    def normalized(self) -> "GenerationConfig":
        self.hop_length = self.n_fft // 4
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.normalized())


def load_config(path: Path | str | None = None) -> GenerationConfig:
    if path is None:
        path = Path("configs/default_config.json")
    path = Path(path)
    if not path.exists():
        return GenerationConfig()
    data = json.loads(path.read_text(encoding="utf-8"))
    allowed = GenerationConfig.__dataclass_fields__.keys()
    return GenerationConfig(**{key: value for key, value in data.items() if key in allowed}).normalized()


def save_config(config: GenerationConfig, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
