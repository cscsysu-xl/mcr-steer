"""
Global configuration for MCR-Steer experiments.
"""

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class ModelConfig:
    model_name: str = "REPLACE_WITH_MODEL_NAME_OR_PATH"
    device: str = "cuda"
    dtype: str = "float16"  # "float16", "bfloat16", "float32"
    max_length: int = 4096


@dataclass
class DataConfig:
    dataset_name: str = "squad"  # "squad", "cuad", "counterfact", "nq_swap"
    split: str = "validation"
    max_samples: int = 500
    seed: int = 42
    # For constructing prompts
    prompt_template: str = "default"
    max_context_length: int = 2048


@dataclass
class Phase1Config:
    """Pathological Trajectory Tracking."""
    # Logit Lens
    layers_to_probe: Optional[List[int]] = None  # None = all layers
    top_k_track: int = 20
    # SVD analysis
    svd_components: int = 50
    svd_layers_start: int = -8  # relative to total layers, e.g. last 8
    # Suppression zone detection
    peak_detection_window: int = 3
    collapse_threshold: float = 0.3  # relative drop in probability


@dataclass
class Phase2Config:
    """Competitive Dynamics Analysis."""
    # Activation Patching
    source_layer_range: tuple = (0.4, 0.7)  # relative layer range for "peak zone"
    target_layer_range: tuple = (0.85, 1.0)  # relative layer range for "suppression zone"
    patch_components: List[str] = field(
        default_factory=lambda: ["residual", "mlp", "attn"]
    )
    # Villain Neuron identification
    top_villain_neurons: int = 50
    neuron_attribution_method: str = "gradient"  # "gradient", "activation_diff"
    # Competition analysis
    competition_metric: str = "cosine"  # "cosine", "l2"


@dataclass
class Phase3Config:
    """Mechanism-Driven Intervention (MCR-Steer)."""
    # Latent Path Monitoring
    curvature_window: int = 3  # layers to compute curvature over
    curvature_threshold: float = 0.0  # 0.0 = auto-calibrate from data
    curvature_percentile: float = 95.0  # for auto-calibration
    # Fact-Vector Injection
    injection_strength: float = 1.5  # alpha scaling factor
    injection_layers: Optional[List[int]] = None  # None = auto from Phase 1
    fact_vector_method: str = "svd"  # "svd", "mean_diff", "peak_residual"
    # Ablation
    use_villain_suppression: bool = True
    villain_suppression_strength: float = 0.5


@dataclass
class EvalConfig:
    metrics: List[str] = field(
        default_factory=lambda: ["em", "f1", "rouge_l", "bertscore"]
    )
    judge_model: Optional[str] = None  # for LLM-as-judge


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    phase1: Phase1Config = field(default_factory=Phase1Config)
    phase2: Phase2Config = field(default_factory=Phase2Config)
    phase3: Phase3Config = field(default_factory=Phase3Config)
    eval: EvalConfig = field(default_factory=EvalConfig)
    # Output
    output_dir: str = "./outputs"
    experiment_name: str = "mcr_steer"
    seed: int = 42
    verbose: bool = True
