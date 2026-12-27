import json
import pathlib
from dataclasses import asdict, dataclass
from typing import Any

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "Classroom of the Elite novels 1st year.txt"
DEFAULT_WEIGHTS_PATH = REPO_ROOT / "model_weights" / "transformer_model_weights.pth"


def get_default_device() -> str:
    """Select the fastest available accelerator across CUDA, Apple Silicon MPS, and CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class ModelConfig:
    """Hyperparameters and runtime settings for GPTLanguageModel training and inference."""

    batch_size: int = 64
    block_size: int = 256
    max_iters: int = 5000
    eval_interval: int = 500
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    warmup_iters: int = 100
    lr_schedule: str = "cosine"  # cosine | constant
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_iters: int = 200
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.2
    activation: str = "relu"
    seed: int = 1337
    device: str = ""
    data_path: str = str(DEFAULT_DATA_PATH)
    weights_path: str = str(DEFAULT_WEIGHTS_PATH)

    def __post_init__(self) -> None:
        if not self.device:
            self.device = get_default_device()
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")
        if self.block_size < 1 or self.n_layer < 1:
            raise ValueError("block_size and n_layer must be positive integers")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ModelConfig":
        known = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in payload.items() if k in known}
        return cls(**filtered)

    def save_json(self, path: str | pathlib.Path) -> pathlib.Path:
        target = pathlib.Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | pathlib.Path) -> "ModelConfig":
        return cls.from_dict(json.loads(pathlib.Path(path).read_text(encoding="utf-8")))

