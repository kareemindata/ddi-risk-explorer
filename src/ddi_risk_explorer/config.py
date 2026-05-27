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


def _default_node_features() -> int:
    from .features.graphs import NODE_FEATURE_DIM
    return NODE_FEATURE_DIM


def _default_edge_features() -> int:
    from .features.graphs import EDGE_FEATURE_DIM
    return EDGE_FEATURE_DIM


@dataclass
class ModelConfig:
    node_features: int = field(default_factory=_default_node_features)
    edge_features: int = field(default_factory=_default_edge_features)
    hidden_dim: int = 256
    embedding_dim: int = 128
    num_layers: int = 4
    num_classes: int = 86
    dropout: float = 0.2
    head: str = "co_attention"  # "co_attention" | "concat"
    readout: str = "multi"      # "multi" | "set2set" | "mean"
    use_edge_features: bool = True  # if False, edge_attr is zeroed (ablation)
    co_attention_pool: str = "mean"  # "mean" (v1.0, SSI-DDI canonical) | "multi" (controlled vs concat)


@dataclass
class TrainingConfig:
    epochs: int = 200
    batch_size: int = 256
    lr: float = 5e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    patience: int = 25
    grad_clip: float = 1.0
    num_workers: int = 0
    seed: int = 42
    label_smoothing: float = 0.05
    class_weighted: bool = False  # opt in for macro-F1 runs


settings = Settings()
model_config = ModelConfig()
training_config = TrainingConfig()
