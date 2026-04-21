from dataclasses import dataclass, field
from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parents[2]

_env = os.getenv


@dataclass
class Settings:
    app_name: str = field(default_factory=lambda: _env("APP_NAME", "DDI Risk Explorer"))
    env: str = field(default_factory=lambda: _env("ENV", "dev"))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))
    model_path: Path = field(
        default_factory=lambda: Path(_env("MODEL_PATH", str(ROOT_DIR / "artifacts" / "checkpoints" / "model.pt")))
    )
    metrics_dir: Path = field(default_factory=lambda: ROOT_DIR / "artifacts" / "metrics")
    figures_dir: Path = field(default_factory=lambda: ROOT_DIR / "artifacts" / "figures")
    sample_predictions_dir: Path = field(
        default_factory=lambda: ROOT_DIR / "artifacts" / "sample_predictions"
    )
    data_dir: Path = field(default_factory=lambda: ROOT_DIR / "data")
    raw_data_dir: Path = field(default_factory=lambda: ROOT_DIR / "data" / "raw")
    processed_data_dir: Path = field(default_factory=lambda: ROOT_DIR / "data" / "processed")


@dataclass
class ModelConfig:
    node_features: int = 62  # see features/graphs.py NODE_FEATURE_DIM
    hidden_dim: int = 256
    embedding_dim: int = 128
    num_layers: int = 3
    gat_heads: int = 4
    num_classes: int = 86
    dropout: float = 0.3


@dataclass
class TrainingConfig:
    epochs: int = 50
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 10
    grad_clip: float = 1.0
    num_workers: int = 0
    seed: int = 42


settings = Settings()
model_config = ModelConfig()
training_config = TrainingConfig()
