"""GGUF (Q4_K_M / Q8_0) and optional merged BF16 exporter for local inference."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

from cyberllm.hardware.scaling import BASE_MODELS
from cyberllm.paths import resolve_workspace_path
from cyberllm.train.config import TrainConfig
from cyberllm.train.trainer import align_qwen_eos, check_disk_headroom


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _required_export_disk_gb(model_name: str) -> float:
    spec = BASE_MODELS.get(model_name)
    params_b = float(spec["params_b"]) if spec else 2.5
    # BF16 merged weights (~2 * params_b GB) + quantized GGUF + build overhead
    return max(12.0, round(params_b * 3.0 + 8.0, 1))


def export_gguf(
    config: TrainConfig,
    adapter_dir: str | None = None,
) -> dict[str, Any]:
    """Export trained BF16 LoRA adapter into GGUF quantizations with minimal ChatML template."""
    config.validate()
    try:
        from unsloth import FastLanguageModel  # type: ignore
        import torch  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Export dependencies (unsloth, torch) are not installed in this environment."
        ) from exc

    if not shutil.which("cmake") or not (shutil.which("g++") or shutil.which("clang++")):
        raise RuntimeError(
            "GGUF export requires `cmake` and a C++ compiler (`g++` or `clang++`) to build llama.cpp. "
            "On Debian/Ubuntu RunPod containers run: `apt-get update && apt-get install -y cmake build-essential`."
        )

    out_dir = resolve_workspace_path(config.output_dir)
    gguf_root = resolve_workspace_path(config.gguf_dir)
    source_dir = (
        str(resolve_workspace_path(adapter_dir))
        if adapter_dir
        else str(out_dir / "adapter")
    )
    if not Path(source_dir).exists():
        raise FileNotFoundError(
            f"Trained LoRA adapter not found at {source_dir}. Run training before exporting."
        )

    min_gb = _required_export_disk_gb(config.model_name)
    free_gb = check_disk_headroom(gguf_root, min_free_gb=min_gb)
    print(f"GGUF export disk headroom OK ({free_gb} GB free, required >= {min_gb} GB).", flush=True)

    gguf_root.mkdir(parents=True, exist_ok=True)

    print(f"Loading BF16 adapter from {source_dir}...", flush=True)
    model, raw_tokenizer = FastLanguageModel.from_pretrained(
        model_name=source_dir,
        max_seq_length=config.max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )
    im_end_id, _, tok = align_qwen_eos(model, raw_tokenizer)

    exported_files: list[dict[str, Any]] = []
    for quant in config.gguf_quants:
        q_clean = quant.strip().lower()
        target_dir = gguf_root / q_clean
        target_dir.mkdir(parents=True, exist_ok=True)
        print(f"Exporting GGUF quantization '{q_clean}' -> {target_dir}...", flush=True)
        model.save_pretrained_gguf(
            str(target_dir),
            tok,
            quantization_method=q_clean,
        )
        for gguf_path in sorted(target_dir.rglob("*.gguf")):
            size_mb = round(gguf_path.stat().st_size / (1024.0 * 1024.0), 1)
            exported_files.append(
                {
                    "quant": q_clean,
                    "path": str(gguf_path),
                    "size_mb": size_mb,
                    "sha256": _sha256_file(gguf_path),
                }
            )
            print(f"  wrote {gguf_path.name} ({size_mb} MB)", flush=True)

    merged_dir: str | None = None
    if config.save_merged_bf16:
        m_dir = gguf_root / "merged_bf16"
        print(f"Saving merged BF16 safetensors -> {m_dir}...", flush=True)
        model.save_pretrained_merged(str(m_dir), tok, save_method="merged_16bit")
        merged_dir = str(m_dir)

    report = {
        "model_name": config.model_name,
        "source_adapter_dir": source_dir,
        "eos_token_id": im_end_id,
        "chat_template_applied": "minimal_chatml",
        "gguf_quants": config.gguf_quants,
        "exported_files": exported_files,
        "merged_bf16_dir": merged_dir,
        "local_run_hint": (
            f"llama-cli -m {exported_files[0]['path']} --jinja -ngl 99 -p '<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n'"
            if exported_files
            else ""
        ),
    }
    report_path = gguf_root / "export_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Export summary saved -> {report_path}", flush=True)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export CyberLLM BF16 checkpoint to GGUF.")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    parser.add_argument("--adapter-dir", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config)
    cfg = TrainConfig.from_yaml(cfg_path) if cfg_path.exists() else TrainConfig()
    export_gguf(cfg, adapter_dir=args.adapter_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
