"""Training configuration schema, strict BF16/-Base guards, and YAML persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from cyberllm.hardware.scaling import BASE_MODELS, UpscalePreset
from cyberllm.preprocess.schema import (
    PipelineConfig,
    _dump_simple_yaml,
    _minimal_yaml_load,
)


@dataclass(slots=True)
class TrainConfig:
    """Configuration for Qwen3.5 BF16 LoRA fine-tuning, evaluation, and GGUF export."""

    model_name: str = "Qwen/Qwen3.5-2B-Base"
    precision: str = "bf16"
    load_in_4bit: bool = False
    max_seq_length: int = 4096
    lora_r: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: str = "language-linear"
    use_gradient_checkpointing: str = "unsloth"
    packing: bool = False
    train_on_responses_only: bool = True
    num_train_epochs: float = 2.0
    max_steps: int = -1
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1.5e-4
    warmup_steps: int = 100
    lr_scheduler_type: str = "cosine"
    weight_decay: float = 0.01
    optim: str = "adamw_torch_fused"
    logging_steps: int = 1
    eval_steps: int = 100
    save_steps: int = 250
    save_total_limit: int = 3
    seed: int = 3407
    dataset_dir: str = "data/cyberllm_qwen35_2b"
    output_dir: str = "outputs/cyberllm_qwen35_2b_bf16"
    gguf_dir: str = "exports/cyberllm_qwen35_2b_gguf"
    gguf_quants: list[str] = field(default_factory=lambda: ["q4_k_m", "q8_0"])
    save_merged_bf16: bool = False
    metrics_log_path: str = "logs/iterations.jsonl"
    auto_scale_from_gpu: bool = True
    hf_dataset_repo: str = ""
    hf_model_repo: str = ""
    hf_private: bool = True

    @property
    def is_base_model(self) -> bool:
        return "-base" in self.model_name.lower()

    @property
    def base_model_warning(self) -> str | None:
        if not self.is_base_model:
            return (
                f"Model '{self.model_name}' does not look like a '-Base' checkpoint. "
                "Project policy forbids -Instruct bases."
            )
        return None

    def validate(self) -> None:
        """Enforce BF16-only, zero-4bit quantization, and safe training parameters."""
        if self.load_in_4bit:
            raise ValueError(
                "4-bit QLoRA (load_in_4bit=True) is forbidden for this project. "
                "Keep load_in_4bit=False and train in full BF16 precision."
            )
        if self.precision.strip().lower() != "bf16":
            raise ValueError(
                f"Unsupported precision '{self.precision}'. Only 'bf16' is permitted."
            )
        if not self.is_base_model:
            raise ValueError(
                f"Model '{self.model_name}' must be a '-Base' checkpoint (never '-Instruct')."
            )
        if self.packing and self.train_on_responses_only:
            raise ValueError(
                "packing=True cannot be combined with train_on_responses_only=True "
                "(and risks Gated DeltaNet state leakage across packed samples). "
                "Disable packing or set train_on_responses_only=False."
            )
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}.")
        if self.logging_steps < 1:
            raise ValueError(f"logging_steps must be >= 1, got {self.logging_steps}.")
        if self.max_seq_length < 256:
            raise ValueError(f"max_seq_length must be >= 256, got {self.max_seq_length}.")
        if self.lora_r <= 0 or self.lora_alpha <= 0:
            raise ValueError("lora_r and lora_alpha must be positive integers.")
        if self.per_device_train_batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("Batch size and gradient accumulation steps must be >= 1.")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        """Load TrainConfig from YAML using PyYAML or stdlib fallback."""
        text = Path(path).read_text(encoding="utf-8")
        try:
            import yaml  # type: ignore

            raw = yaml.safe_load(text) or {}
        except ImportError:
            raw = _minimal_yaml_load(text)

        d = cls()
        quants_raw = raw.get("gguf_quants", d.gguf_quants)
        if isinstance(quants_raw, str):
            quants = [q.strip() for q in quants_raw.split(",") if q.strip()]
        elif isinstance(quants_raw, list):
            quants = [str(q).strip() for q in quants_raw if str(q).strip()]
        else:
            quants = list(d.gguf_quants)

        cfg = cls(
            model_name=str(raw.get("model_name", d.model_name)),
            precision=str(raw.get("precision", d.precision)),
            load_in_4bit=bool(raw.get("load_in_4bit", d.load_in_4bit)),
            max_seq_length=int(raw.get("max_seq_length", d.max_seq_length)),
            lora_r=int(raw.get("lora_r", d.lora_r)),
            lora_alpha=int(raw.get("lora_alpha", d.lora_alpha)),
            lora_dropout=float(raw.get("lora_dropout", d.lora_dropout)),
            target_modules=str(raw.get("target_modules", d.target_modules)),
            use_gradient_checkpointing=str(
                raw.get("use_gradient_checkpointing", d.use_gradient_checkpointing)
            ),
            packing=bool(raw.get("packing", d.packing)),
            train_on_responses_only=bool(
                raw.get("train_on_responses_only", d.train_on_responses_only)
            ),
            num_train_epochs=float(raw.get("num_train_epochs", d.num_train_epochs)),
            max_steps=int(raw.get("max_steps", d.max_steps)),
            per_device_train_batch_size=int(
                raw.get("per_device_train_batch_size", d.per_device_train_batch_size)
            ),
            gradient_accumulation_steps=int(
                raw.get("gradient_accumulation_steps", d.gradient_accumulation_steps)
            ),
            learning_rate=float(raw.get("learning_rate", d.learning_rate)),
            warmup_steps=int(raw.get("warmup_steps", d.warmup_steps)),
            lr_scheduler_type=str(raw.get("lr_scheduler_type", d.lr_scheduler_type)),
            weight_decay=float(raw.get("weight_decay", d.weight_decay)),
            optim=str(raw.get("optim", d.optim)),
            logging_steps=int(raw.get("logging_steps", d.logging_steps)),
            eval_steps=int(raw.get("eval_steps", d.eval_steps)),
            save_steps=int(raw.get("save_steps", d.save_steps)),
            save_total_limit=int(raw.get("save_total_limit", d.save_total_limit)),
            seed=int(raw.get("seed", d.seed)),
            dataset_dir=str(raw.get("dataset_dir", d.dataset_dir)),
            output_dir=str(raw.get("output_dir", d.output_dir)),
            gguf_dir=str(raw.get("gguf_dir", d.gguf_dir)),
            gguf_quants=quants,
            save_merged_bf16=bool(raw.get("save_merged_bf16", d.save_merged_bf16)),
            metrics_log_path=str(raw.get("metrics_log_path", d.metrics_log_path)),
            auto_scale_from_gpu=bool(raw.get("auto_scale_from_gpu", d.auto_scale_from_gpu)),
            hf_dataset_repo=str(raw.get("hf_dataset_repo", d.hf_dataset_repo) or ""),
            hf_model_repo=str(raw.get("hf_model_repo", d.hf_model_repo) or ""),
            hf_private=bool(raw.get("hf_private", d.hf_private)),
        )
        cfg.validate()
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: str | Path) -> Path:
        """Validate and persist TrainConfig to YAML."""
        self.validate()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        try:
            import yaml  # type: ignore

            rendered = yaml.safe_dump(payload, sort_keys=False)
        except ImportError:
            rendered = _dump_simple_yaml(payload)
        out_path.write_text(rendered, encoding="utf-8")
        return out_path


def _model_slug(model_name: str) -> str:
    spec = BASE_MODELS.get(model_name)
    if spec is not None:
        return spec["short"].split("-", 1)[0].lower()
    low = model_name.lower()
    for tag in ("27b", "9b", "4b", "2b", "0.8b"):
        if tag in low:
            return tag.replace(".", "_")
    return "custom"


def _aligned_subdir(current_path: str, leaf: str) -> str:
    p = Path(current_path)
    parent = p.parent
    if str(parent) == ".":
        return leaf
    return (parent / leaf).as_posix()


def apply_preset(
    preset: UpscalePreset,
    train_cfg: TrainConfig,
    dataset_cfg: PipelineConfig,
) -> tuple[TrainConfig, PipelineConfig]:
    """Apply an UpscalePreset cleanly across both TrainConfig and PipelineConfig."""
    slug = _model_slug(preset.model_name)

    aligned_data_dir = _aligned_subdir(dataset_cfg.output_dir, f"cyberllm_qwen35_{slug}")
    aligned_out_dir = _aligned_subdir(train_cfg.output_dir, f"cyberllm_qwen35_{slug}_bf16")
    aligned_gguf_dir = _aligned_subdir(train_cfg.gguf_dir, f"cyberllm_qwen35_{slug}_gguf")

    dataset_cfg.model_name = preset.model_name
    dataset_cfg.max_seq_length = preset.max_seq_length
    dataset_cfg.target_per_domain = preset.target_per_domain
    dataset_cfg.output_dir = aligned_data_dir

    train_cfg.model_name = preset.model_name
    train_cfg.max_seq_length = preset.max_seq_length
    train_cfg.lora_r = preset.lora_r
    train_cfg.lora_alpha = preset.lora_alpha
    train_cfg.per_device_train_batch_size = preset.per_device_train_batch_size
    train_cfg.gradient_accumulation_steps = preset.gradient_accumulation_steps
    train_cfg.learning_rate = preset.learning_rate
    train_cfg.warmup_steps = preset.warmup_steps
    train_cfg.packing = False
    train_cfg.train_on_responses_only = True
    train_cfg.dataset_dir = aligned_data_dir
    train_cfg.output_dir = aligned_out_dir
    train_cfg.gguf_dir = aligned_gguf_dir

    train_cfg.validate()
    return train_cfg, dataset_cfg
