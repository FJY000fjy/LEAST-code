"""Configuration for the fixed reference experiment."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar
import json
import os

FOLDS = {
    "LUNG": 2,
    "HCC": 2,
    "SKCM": 2,
    "COAD": 2,
    "READ": 2,
    "PAAD": 3,
    "LYMPH_IDC": 4,
    "IDC": 4,
    "PRAD": 2,
    "CCRCC": 6,
}


@dataclass(frozen=True)
class DataConfig:
    expression_root: str
    feature_root: str
    feature_encoder: str = "uni_v1_official"
    genes_file: str = "var_50genes.json"
    feature_normalization: ClassVar[str] = "train_zscore"


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int = 1024
    hidden_dim: int = 256
    dropout: float = 0.3
    graph_neighbors: int = 24
    graph_radius: float = 3.0
    train_neighbor_count: int = 6
    coarse_neighbors: int = 128
    coarse_radius: float = 8.0
    attention_dim: int = 64
    kind: ClassVar[str] = "sage"
    gene_dim: ClassVar[int] = 512
    eval_neighbor_count: ClassVar[int] = 0
    neighbor_sampler: ClassVar[str] = "uniform"
    neighbor_pooling: ClassVar[str] = "attention"

    def __post_init__(self):
        if (
            min(
                self.input_dim,
                self.hidden_dim,
                self.graph_neighbors,
                self.coarse_neighbors,
                self.attention_dim,
            )
            < 1
        ):
            raise ValueError("Model dimensions and neighborhood sizes must be positive")
        if not 0 <= self.train_neighbor_count <= self.graph_neighbors or not 0 <= self.dropout < 1:
            raise ValueError("Invalid neighbor sampling or dropout")
        if min(self.graph_radius, self.coarse_radius) <= 0:
            raise ValueError("Spatial radii must be positive")


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 1
    epochs: int = 100
    batch_size: int = 1024
    eval_batch_size: int = 2048
    learning_rate: float = 0.001
    weight_decay: float = 1.0
    clip_norm: float = 1.0
    precision: str = "bf16"
    device: str = "cuda:0"
    cpu_threads: int = 2
    input_dropout: float = 0.7
    pcc_weight: float = 8.0
    input_dropout_scope: ClassVar[str] = "independent"

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an integer between 0 and 4294967295")
        if not 1 <= self.epochs <= 100:
            raise ValueError("Reference protocol: between 1 and 100 epochs")
        if min(self.batch_size, self.eval_batch_size, self.cpu_threads) < 1:
            raise ValueError("Batch sizes and CPU thread count must be positive")
        if self.precision not in ("bf16", "fp32") or not 0 <= self.input_dropout < 1:
            raise ValueError("Invalid precision or input dropout")
        if (
            self.learning_rate <= 0
            or self.weight_decay < 0
            or self.clip_norm <= 0
            or self.pcc_weight < 0
        ):
            raise ValueError("Invalid training hyperparameters")


@dataclass(frozen=True)
class Config:
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def load(cls, path):
        text = os.path.expandvars(Path(path).read_text())
        if "${" in text:
            raise ValueError(
                "Set ST_DATA_ROOT and ST_FEATURE_ROOT, or edit the paths in the configuration"
            )
        obj = json.loads(text)
        return cls(
            DataConfig(**obj["data"]),
            ModelConfig(**obj.get("model", {})),
            TrainConfig(**obj.get("train", {})),
        )

    @classmethod
    def from_checkpoint(cls, obj):
        # Accept the historical checkpoint schema without exposing unused branches.
        from dataclasses import fields

        parts = []
        for name, kind in [("data", DataConfig), ("model", ModelConfig), ("train", TrainConfig)]:
            allowed = {f.name for f in fields(kind)}
            parts.append(kind(**{k: v for k, v in obj[name].items() if k in allowed}))
        return cls(*parts)

    def to_dict(self):
        return asdict(self)
