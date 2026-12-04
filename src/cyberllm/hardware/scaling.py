"""BF16 LoRA VRAM estimation and hardware-aware auto-upscaling presets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cyberllm.hardware.gpu import GpuSnapshot

# Strictly -Base Qwen3.5 checkpoints (never -Instruct, never 4-bit QLoRA).
BASE_MODELS: dict[str, dict[str, Any]] = {
    "Qwen/Qwen3.5-2B-Base": {
        "short": "2B-Base",
        "params_b": 2.3,
        "base_bf16_vram_gb": 5.0,
    },
    "Qwen/Qwen3.5-4B-Base": {
        "short": "4B-Base",
        "params_b": 4.0,
        "base_bf16_vram_gb": 10.0,
    },
    "Qwen/Qwen3.5-9B-Base": {
        "short": "9B-Base",
        "params_b": 9.0,
        "base_bf16_vram_gb": 22.0,
    },
    "Qwen/Qwen3.5-27B-Base": {
        "short": "27B-Base",
        "params_b": 27.0,
        "base_bf16_vram_gb": 56.0,
    },
}


@dataclass(slots=True)
class UpscalePreset:
    """Hardware-tuned BF16 LoRA + dataset size preset."""

    preset_id: str
    label: str
    tier: str
    model_name: str
    target_per_domain: int
    max_seq_length: int
    lora_r: int
    lora_alpha: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    warmup_steps: int
    packing: bool
    estimated_vram_gb: float
    fit_status: str
    rationale: str


def estimate_bf16_lora_vram_gb(
    model_name: str,
    batch_size: int,
    max_seq_length: int,
    lora_r: int,
) -> float:
    """Estimate Unsloth BF16 LoRA peak VRAM (GB) for Qwen3.5 base checkpoints."""
    spec = BASE_MODELS.get(model_name)
    if spec is None:
        low = model_name.lower()
        if "27b" in low:
            spec = BASE_MODELS["Qwen/Qwen3.5-27B-Base"]
        elif "9b" in low:
            spec = BASE_MODELS["Qwen/Qwen3.5-9B-Base"]
        elif "4b" in low:
            spec = BASE_MODELS["Qwen/Qwen3.5-4B-Base"]
        else:
            spec = BASE_MODELS["Qwen/Qwen3.5-2B-Base"]

    base_vram = float(spec["base_bf16_vram_gb"])
    params_b = float(spec["params_b"])
    tokens_ratio = max(0.25, (batch_size * max_seq_length) / (2.0 * 2048.0))
    if tokens_ratio >= 1.0:
        act_delta = 0.25 * params_b * (tokens_ratio - 1.0)
    else:
        act_delta = -0.10 * params_b * (1.0 - tokens_ratio)

    rank_delta = 0.03 * params_b * (max(0, lora_r - 16) / 16.0)
    # Account for Qwen3.5 ~248k-vocab logits buffer (chunked BF16 CE reduces peak ~0.35x).
    logits_gb = ((batch_size * max_seq_length * 248320 * 2) / (1024.0**3)) * 0.35
    est = max(2.5, base_vram + act_delta + rank_delta + logits_gb)
    return round(est, 1)


def classify_gpu_tier(gpu: GpuSnapshot | None) -> str:
    """Map GPU VRAM capacity into an auto-scaling tier."""
    if gpu is None or not gpu.available or gpu.vram_total_mb <= 0:
        return "cpu_preview"
    vram_gb = gpu.vram_total_gb
    if vram_gb < 20.0:
        return "tier_12g"
    if vram_gb <= 36.0:
        return "tier_24g"
    if vram_gb <= 64.0:
        return "tier_48g"
    if vram_gb <= 120.0:
        return "tier_80g_96g"
    return "tier_140g_plus"


def _compute_fit_status(estimated_vram_gb: float, gpu: GpuSnapshot | None) -> str:
    if gpu is None or not gpu.available or gpu.vram_total_mb <= 0:
        return "CPU"
    total = gpu.vram_total_gb
    if estimated_vram_gb <= total * 0.82:
        return "FITS"
    if estimated_vram_gb <= total * 0.95:
        return "TIGHT"
    return "OOM"


def _make_preset(
    *,
    preset_id: str,
    label: str,
    tier: str,
    model_name: str,
    target_per_domain: int,
    max_seq_length: int,
    lora_r: int,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    learning_rate: float,
    warmup_steps: int,
    packing: bool,
    gpu: GpuSnapshot | None,
    rationale: str,
) -> UpscalePreset:
    est = estimate_bf16_lora_vram_gb(
        model_name=model_name,
        batch_size=per_device_train_batch_size,
        max_seq_length=max_seq_length,
        lora_r=lora_r,
    )
    return UpscalePreset(
        preset_id=preset_id,
        label=label,
        tier=tier,
        model_name=model_name,
        target_per_domain=target_per_domain,
        max_seq_length=max_seq_length,
        lora_r=lora_r,
        lora_alpha=lora_r,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        packing=packing,
        estimated_vram_gb=est,
        fit_status=_compute_fit_status(est, gpu),
        rationale=rationale,
    )


def build_upscale_presets(gpu: GpuSnapshot | None) -> list[UpscalePreset]:
    """Return 4 BF16 -Base presets tuned to the detected GPU tier."""
    tier = classify_gpu_tier(gpu)

    if tier in ("cpu_preview", "tier_12g"):
        return [
            _make_preset(
                preset_id="2b_compact",
                label="2B-Base Compact (Default)",
                tier=tier,
                model_name="Qwen/Qwen3.5-2B-Base",
                target_per_domain=25000,
                max_seq_length=2048,
                lora_r=32,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=8,
                learning_rate=1.5e-4,
                warmup_steps=100,
                packing=False,
                gpu=gpu,
                rationale="50k balanced rows (25k+25k) tuned for <=16 GB BF16 cards.",
            ),
            _make_preset(
                preset_id="4b_tight",
                label="4B-Base Tight",
                tier=tier,
                model_name="Qwen/Qwen3.5-4B-Base",
                target_per_domain=30000,
                max_seq_length=2048,
                lora_r=16,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=16,
                learning_rate=1.2e-4,
                warmup_steps=100,
                packing=False,
                gpu=gpu,
                rationale="Requires >=12 GB VRAM at bs=1, ctx=2048.",
            ),
            _make_preset(
                preset_id="9b_upgrade",
                label="9B-Base (Needs 24GB+)",
                tier=tier,
                model_name="Qwen/Qwen3.5-9B-Base",
                target_per_domain=40000,
                max_seq_length=2048,
                lora_r=32,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=16,
                learning_rate=1.0e-4,
                warmup_steps=120,
                packing=False,
                gpu=gpu,
                rationale="Needs RTX 4090 (tight) or A100/PRO 6000 for BF16 LoRA.",
            ),
            _make_preset(
                preset_id="27b_upgrade",
                label="27B-Base (Needs 80GB+)",
                tier=tier,
                model_name="Qwen/Qwen3.5-27B-Base",
                target_per_domain=50000,
                max_seq_length=4096,
                lora_r=64,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=16,
                learning_rate=8.0e-5,
                warmup_steps=150,
                packing=False,
                gpu=gpu,
                rationale="Requires A100-80GB, H100, or RTX PRO 6000 (96 GB).",
            ),
        ]

    if tier == "tier_24g":
        return [
            _make_preset(
                preset_id="2b_sweetspot",
                label="2B-Base Sweet Spot (Recommended)",
                tier=tier,
                model_name="Qwen/Qwen3.5-2B-Base",
                target_per_domain=30000,
                max_seq_length=4096,
                lora_r=32,
                per_device_train_batch_size=4,
                gradient_accumulation_steps=4,
                learning_rate=1.5e-4,
                warmup_steps=100,
                packing=False,
                gpu=gpu,
                rationale="60k rows (30k+30k), 4k context, high throughput on 24 GB RTX 4090.",
            ),
            _make_preset(
                preset_id="4b_upscale",
                label="4B-Base Quality Upscale",
                tier=tier,
                model_name="Qwen/Qwen3.5-4B-Base",
                target_per_domain=40000,
                max_seq_length=4096,
                lora_r=32,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=8,
                learning_rate=1.2e-4,
                warmup_steps=120,
                packing=False,
                gpu=gpu,
                rationale="80k rows (40k+40k); comfortably fits 24 GB BF16 with ~11 GB headroom.",
            ),
            _make_preset(
                preset_id="9b_tight_4090",
                label="9B-Base Max 24GB",
                tier=tier,
                model_name="Qwen/Qwen3.5-9B-Base",
                target_per_domain=40000,
                max_seq_length=2048,
                lora_r=16,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=16,
                learning_rate=1.0e-4,
                warmup_steps=120,
                packing=False,
                gpu=gpu,
                rationale="Near 24 GB ceiling; keeps ctx=2048 & bs=1 to avoid OOM.",
            ),
            _make_preset(
                preset_id="27b_cloud_80g",
                label="27B-Base (Needs 80GB+)",
                tier=tier,
                model_name="Qwen/Qwen3.5-27B-Base",
                target_per_domain=50000,
                max_seq_length=4096,
                lora_r=64,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=16,
                learning_rate=8.0e-5,
                warmup_steps=150,
                packing=False,
                gpu=gpu,
                rationale="Exceeds 24 GB; rent A100-80GB or RTX PRO 6000 (96 GB).",
            ),
        ]

    if tier == "tier_48g":
        return [
            _make_preset(
                preset_id="2b_blazing",
                label="2B-Base Fast Sweep",
                tier=tier,
                model_name="Qwen/Qwen3.5-2B-Base",
                target_per_domain=30000,
                max_seq_length=4096,
                lora_r=32,
                per_device_train_batch_size=8,
                gradient_accumulation_steps=2,
                learning_rate=1.5e-4,
                warmup_steps=100,
                packing=False,
                gpu=gpu,
                rationale="Rapid baseline validation with large micro-batch.",
            ),
            _make_preset(
                preset_id="4b_highbatch",
                label="4B-Base High-Batch",
                tier=tier,
                model_name="Qwen/Qwen3.5-4B-Base",
                target_per_domain=40000,
                max_seq_length=4096,
                lora_r=64,
                per_device_train_batch_size=4,
                gradient_accumulation_steps=4,
                learning_rate=1.2e-4,
                warmup_steps=120,
                packing=False,
                gpu=gpu,
                rationale="80k rows, rank 64, fast convergence on 40–48 GB GPUs.",
            ),
            _make_preset(
                preset_id="9b_48g_rec",
                label="9B-Base Flagship (Recommended)",
                tier=tier,
                model_name="Qwen/Qwen3.5-9B-Base",
                target_per_domain=40000,
                max_seq_length=4096,
                lora_r=64,
                per_device_train_batch_size=4,
                gradient_accumulation_steps=4,
                learning_rate=1.0e-4,
                warmup_steps=120,
                packing=False,
                gpu=gpu,
                rationale="Full 4k context + rank 64 on A100-40GB / L40S / RTX A6000.",
            ),
            _make_preset(
                preset_id="27b_needs_80g",
                label="27B-Base (Needs 80GB+)",
                tier=tier,
                model_name="Qwen/Qwen3.5-27B-Base",
                target_per_domain=50000,
                max_seq_length=4096,
                lora_r=64,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=16,
                learning_rate=8.0e-5,
                warmup_steps=150,
                packing=False,
                gpu=gpu,
                rationale="Exceeds 48 GB in BF16; step up to A100-80GB or PRO 6000.",
            ),
        ]

    if tier == "tier_80g_96g":
        return [
            _make_preset(
                preset_id="2b_instant",
                label="2B-Base Max-Speed",
                tier=tier,
                model_name="Qwen/Qwen3.5-2B-Base",
                target_per_domain=30000,
                max_seq_length=4096,
                lora_r=32,
                per_device_train_batch_size=8,
                gradient_accumulation_steps=2,
                learning_rate=1.5e-4,
                warmup_steps=100,
                packing=False,
                gpu=gpu,
                rationale="Fast ablation run on 80–96 GB VRAM.",
            ),
            _make_preset(
                preset_id="4b_max",
                label="4B-Base 100k",
                tier=tier,
                model_name="Qwen/Qwen3.5-4B-Base",
                target_per_domain=50000,
                max_seq_length=4096,
                lora_r=64,
                per_device_train_batch_size=8,
                gradient_accumulation_steps=2,
                learning_rate=1.2e-4,
                warmup_steps=120,
                packing=False,
                gpu=gpu,
                rationale="Full 100k dataset (50k+50k) with big micro-batch.",
            ),
            _make_preset(
                preset_id="9b_80g_rec",
                label="9B-Base 100k Fast (Recommended)",
                tier=tier,
                model_name="Qwen/Qwen3.5-9B-Base",
                target_per_domain=50000,
                max_seq_length=4096,
                lora_r=64,
                per_device_train_batch_size=8,
                gradient_accumulation_steps=4,
                learning_rate=1.0e-4,
                warmup_steps=150,
                packing=False,
                gpu=gpu,
                rationale="100k rows (50k+50k), bs=8, rank 64; ideal speed/quality balance.",
            ),
            _make_preset(
                preset_id="27b_80g_heavy",
                label="27B-Base Heavyweight (BF16)",
                tier=tier,
                model_name="Qwen/Qwen3.5-27B-Base",
                target_per_domain=50000,
                max_seq_length=4096,
                lora_r=64,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=16,
                learning_rate=8.0e-5,
                warmup_steps=150,
                packing=False,
                gpu=gpu,
                rationale="Fits A100-80GB (~65 GB) and RTX PRO 6000 96 GB with headroom.",
            ),
        ]

    # tier_140g_plus (H200 141 GB / B200 180 GB)
    return [
        _make_preset(
            preset_id="2b_ultrafast",
            label="2B-Base Ultra-Fast",
            tier=tier,
            model_name="Qwen/Qwen3.5-2B-Base",
            target_per_domain=30000,
            max_seq_length=4096,
            lora_r=32,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=2,
            learning_rate=1.5e-4,
            warmup_steps=100,
            packing=False,
            gpu=gpu,
            rationale="Instant 2B ablation.",
        ),
        _make_preset(
            preset_id="4b_ultrafast",
            label="4B-Base 100k",
            tier=tier,
            model_name="Qwen/Qwen3.5-4B-Base",
            target_per_domain=50000,
            max_seq_length=8192,
            lora_r=64,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=2,
            learning_rate=1.2e-4,
            warmup_steps=120,
            packing=False,
            gpu=gpu,
            rationale="8k packed context at high batch size.",
        ),
        _make_preset(
            preset_id="9b_140g",
            label="9B-Base 8K Context",
            tier=tier,
            model_name="Qwen/Qwen3.5-9B-Base",
            target_per_domain=50000,
            max_seq_length=8192,
            lora_r=64,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=4,
            learning_rate=1.0e-4,
            warmup_steps=150,
            packing=False,
            gpu=gpu,
            rationale="100k rows with 8k sequence packing.",
        ),
        _make_preset(
            preset_id="27b_140g_rec",
            label="27B-Base 8K Flagship (Recommended)",
            tier=tier,
            model_name="Qwen/Qwen3.5-27B-Base",
            target_per_domain=50000,
            max_seq_length=8192,
            lora_r=64,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=8,
            learning_rate=8.0e-5,
            warmup_steps=150,
            packing=False,
            gpu=gpu,
            rationale="Full 100k rows + 8k context BF16 LoRA on 141GB+ H200/B200.",
        ),
    ]


def recommend_for_gpu(gpu: GpuSnapshot | None) -> UpscalePreset:
    """Return the recommended default preset for the detected GPU."""
    presets = build_upscale_presets(gpu)
    tier = classify_gpu_tier(gpu)
    preferred_model = {
        "cpu_preview": "Qwen/Qwen3.5-2B-Base",
        "tier_12g": "Qwen/Qwen3.5-2B-Base",
        "tier_24g": "Qwen/Qwen3.5-2B-Base",
        "tier_48g": "Qwen/Qwen3.5-9B-Base",
        "tier_80g_96g": "Qwen/Qwen3.5-9B-Base",
        "tier_140g_plus": "Qwen/Qwen3.5-27B-Base",
    }[tier]
    for preset in presets:
        if preset.model_name == preferred_model:
            return preset
    return presets[0]


def recommend_for_model(gpu: GpuSnapshot | None, model_name: str) -> UpscalePreset:
    """Find the GPU-tuned preset matching a chosen -Base checkpoint."""
    presets = build_upscale_presets(gpu)
    for preset in presets:
        if preset.model_name == model_name:
            return preset
    return presets[0]
