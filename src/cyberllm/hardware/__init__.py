"""NVIDIA GPU inspection and BF16 hardware auto-scaling utilities."""

from cyberllm.hardware.gpu import (
    GpuSnapshot,
    SystemSnapshot,
    parse_nvidia_smi_csv,
    query_nvidia_gpus,
    query_system_snapshot,
)
from cyberllm.hardware.scaling import (
    BASE_MODELS,
    UpscalePreset,
    build_upscale_presets,
    classify_gpu_tier,
    estimate_bf16_lora_vram_gb,
    recommend_for_gpu,
    recommend_for_model,
)

__all__ = [
    "BASE_MODELS",
    "GpuSnapshot",
    "SystemSnapshot",
    "UpscalePreset",
    "build_upscale_presets",
    "classify_gpu_tier",
    "estimate_bf16_lora_vram_gb",
    "parse_nvidia_smi_csv",
    "query_nvidia_gpus",
    "query_system_snapshot",
    "recommend_for_gpu",
    "recommend_for_model",
]
