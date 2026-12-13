from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List
import yaml


@dataclass
class ProjectConfig:
    name: str = "bidstream-ctr-predictor"
    seed: int = 42
    artifacts_dir: str = "artifacts"


@dataclass
class DataConfig:
    num_samples: int = 50000
    train_split: float = 0.70
    val_split: float = 0.15
    batch_size: int = 512
    num_workers: int = 0
    base_ctr: float = 0.045
    feature_fields: Dict[str, int] = field(
        default_factory=lambda: {
            "advertiser_id": 256,
            "campaign_id": 512,
            "creative_id": 1024,
            "ad_slot_id": 128,
            "publisher_id": 256,
            "device_os": 16,
            "device_type": 8,
            "country_code": 64,
            "hour_of_day": 24,
            "day_of_week": 7,
        }
    )


@dataclass
class ModelConfig:
    embedding_dim: int = 32
    use_deep_branch: bool = True
    hidden_dims: List[int] = field(default_factory=lambda: [128, 64])
    dropout: float = 0.15


@dataclass
class TrainingConfig:
    epochs: int = 8
    learning_rate: float = 0.001
    weight_decay: float = 1e-5
    grad_clip_norm: float = 5.0
    device: str = "cpu"


@dataclass
class OnnxExportConfig:
    opset_version: int = 17
    onnx_filename: str = "ctr_fm.onnx"
    quantized_filename: str = "ctr_fm_int8.onnx"
    max_abs_diff_tolerance: float = 0.005


@dataclass
class TritonConfig:
    model_name: str = "ctr_fm_onnx"
    model_version: int = 1
    repository_dir: str = "model_repository"
    server_url: str = "http://localhost:8000"
    max_batch_size: int = 1024
    preferred_batch_sizes: List[int] = field(default_factory=lambda: [16, 64, 256, 512, 1024])
    max_queue_delay_microseconds: int = 1000


@dataclass
class EvaluationConfig:
    num_calibration_bins: int = 15
    target_p99_latency_ms: float = 20.0


@dataclass
class LoadTestConfig:
    target_url: str = "http://localhost:8000"
    model_name: str = "ctr_fm_onnx"
    batch_size: int = 32
    num_fields: int = 10
    num_categories_per_field: int = 128


@dataclass
class PipelineConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    onnx_export: OnnxExportConfig = field(default_factory=OnnxExportConfig)
    triton: TritonConfig = field(default_factory=TritonConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    load_test: LoadTestConfig = field(default_factory=LoadTestConfig)


def load_config(config_path: str = "config/pipeline_config.yaml") -> PipelineConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    return PipelineConfig(
        project=ProjectConfig(**raw.get("project", {})),
        data=DataConfig(**raw.get("data", {})),
        model=ModelConfig(**raw.get("model", {})),
        training=TrainingConfig(**raw.get("training", {})),
        onnx_export=OnnxExportConfig(**raw.get("onnx_export", {})),
        triton=TritonConfig(**raw.get("triton", {})),
        evaluation=EvaluationConfig(**raw.get("evaluation", {})),
        load_test=LoadTestConfig(**raw.get("load_test", {})),
    )