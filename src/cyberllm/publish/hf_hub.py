"""Publish curated CyberLLM datasets, BF16 LoRA adapters, and GGUFs to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from typing import Any

from cyberllm.paths import copy_file_sequential, copy_tree_sequential, resolve_workspace_path
from cyberllm.train.config import TrainConfig


def _require_hf_api() -> tuple[Any, str]:
    """Return an authenticated (HfApi, username) pair or fail loudly with guidance."""
    try:
        from huggingface_hub import HfApi  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The 'huggingface_hub' package is required to publish to Hugging Face Hub."
        ) from exc

    api = HfApi()
    try:
        info = api.whoami()
    except Exception as exc:
        raise RuntimeError(
            "Hugging Face authentication failed. Save a Write-scoped HF_TOKEN in Tab 2 (Setup) "
            f"or export HF_TOKEN before publishing. Details: {exc}"
        ) from exc

    username = str((info or {}).get("name") or "").strip()
    if not username:
        raise RuntimeError(
            "Authenticated HF token did not return a username from whoami(). "
            "Verify your HF_TOKEN has Write permissions."
        )
    return api, username


def _normalize_repo_id(raw_repo_id: str, username: str) -> str:
    cleaned = raw_repo_id.strip().strip("/")
    if not cleaned:
        raise ValueError("Target Hugging Face repo ID cannot be empty (e.g. 'username/cyberllm-2b').")
    if "/" not in cleaned:
        return f"{username}/{cleaned}"
    return cleaned


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _build_dataset_card(dataset_dir: Path, repo_id: str) -> str:
    report = _load_json_if_exists(dataset_dir / "dataset_report.json")
    cfg = report.get("config") or {}
    stats = report.get("stats") or {}
    total_train = report.get("total_train", "unknown")
    total_val = report.get("total_val", "unknown")
    source_mix = report.get("source_mix") or {}
    tok_stats = stats.get("token_stats") or {}

    source_lines = "\n".join(f"- `{k}`: {v:,}" for k, v in sorted(source_mix.items())) or "- N/A"
    return (
        "---\n"
        "task_categories:\n"
        "- text-generation\n"
        "language:\n"
        "- en\n"
        "tags:\n"
        "- cybersecurity\n"
        "- python\n"
        "- chatml\n"
        "- cyberllm\n"
        "---\n\n"
        f"# {repo_id}\n\n"
        "Curated 50/50 Cybersecurity + Python instruction dataset formatted in pure Qwen ChatML "
        "(`<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n...<|im_end|>`, zero system prompts, "
        "`<|im_end|>` aligned as EOS).\n\n"
        "## Summary\n"
        f"- **Target Tokenizer / Max Seq:** `{cfg.get('model_name', 'Qwen/Qwen3.5-2B-Base')}` "
        f"(`{cfg.get('max_seq_length', 4096)}` tokens)\n"
        f"- **Train / Val Rows:** `{total_train}` / `{total_val}`\n"
        f"- **Token Length p50 / p95 / max:** `{tok_stats.get('p50_tokens', '-')}` / "
        f"`{tok_stats.get('p95_tokens', '-')}` / `{tok_stats.get('max_tokens', '-')}`\n\n"
        "## Source Mix\n"
        f"{source_lines}\n"
    )


def _build_model_card(
    config: TrainConfig,
    out_dir: Path,
    gguf_dir: Path,
    repo_id: str,
    gguf_names: list[str],
) -> str:
    summary = _load_json_if_exists(out_dir / "run_summary.json")
    eval_rep = _load_json_if_exists(out_dir / "eval_report.json")
    export_rep = _load_json_if_exists(gguf_dir / "export_report.json")

    gguf_lines = []
    for item in export_rep.get("exported_files") or []:
        name = Path(str(item.get("path", ""))).name
        gguf_lines.append(
            f"- `{name}` (`{item.get('quant')}`, {item.get('size_mb')} MB, sha256 `{str(item.get('sha256', ''))[:16]}...`)"
        )
    if not gguf_lines and gguf_names:
        gguf_lines = [f"- `{n}`" for n in gguf_names]
    gguf_block = "\n".join(gguf_lines) if gguf_lines else "- None uploaded"

    eval_line = (
        f"EOS pass `{eval_rep.get('eos_pass_count')}/{eval_rep.get('total_prompts')}`, "
        f"Refusal-free `{eval_rep.get('refusal_free_count')}/{eval_rep.get('total_prompts')}`, "
        f"Python AST `{eval_rep.get('python_ast_pass_count')}/{eval_rep.get('python_total')}`, "
        f"Avg `{eval_rep.get('avg_tokens_per_sec')} tok/s`"
        if eval_rep
        else "Smoke eval report not included."
    )
    first_gguf = gguf_names[0] if gguf_names else "model-q4_k_m.gguf"

    return (
        "---\n"
        f"base_model: {config.model_name}\n"
        "library_name: peft\n"
        "tags:\n"
        "- cyberllm\n"
        "- cybersecurity\n"
        "- python\n"
        "- bf16\n"
        "- lora\n"
        "- gguf\n"
        "---\n\n"
        f"# {repo_id}\n\n"
        f"Full **BF16** LoRA fine-tune (`load_in_4bit=False`) of `{config.model_name}` on a curated "
        "50/50 Cybersecurity + Python ChatML corpus with `<|im_end|>` aligned as EOS.\n\n"
        "## Training Configuration\n"
        f"- **Base Checkpoint:** `{config.model_name}`\n"
        f"- **Precision:** `bfloat16` (`load_in_4bit=False`)\n"
        f"- **LoRA:** `r={config.lora_r}`, `alpha={config.lora_alpha}`, `target_modules={config.target_modules}`\n"
        f"- **Context / Batch:** `max_seq_length={config.max_seq_length}`, "
        f"`bs={config.per_device_train_batch_size}x{config.gradient_accumulation_steps}`\n"
        f"- **Steps / Final Loss:** `global_step={summary.get('global_step', '-')}`, "
        f"`training_loss={summary.get('training_loss', '-')}`\n\n"
        "## Smoke Evaluation\n"
        f"- {eval_line}\n\n"
        "## GGUF Artifacts\n"
        f"{gguf_block}\n\n"
        "## Local Inference (`llama.cpp`)\n"
        "```bash\n"
        f"llama-cli -m {first_gguf} --jinja -ngl 99 -p '<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n'\n"
        "```\n"
    )


def publish_dataset_to_hf(
    dataset_dir: str | Path,
    repo_id: str,
    private: bool = True,
) -> dict[str, Any]:
    """Publish curated JSONL/Parquet dataset and report to a Hugging Face dataset repo."""
    resolved_dir = resolve_workspace_path(dataset_dir)
    if not resolved_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found at {resolved_dir}. Run preprocessing first."
        )

    candidate_names = (
        "train_chatml.parquet",
        "val_chatml.parquet",
        "train_chatml.jsonl",
        "val_chatml.jsonl",
        "dataset_report.json",
    )
    existing = [resolved_dir / name for name in candidate_names if (resolved_dir / name).exists()]
    if not existing:
        raise FileNotFoundError(
            f"No curated dataset files found in {resolved_dir}. Run preprocessing first."
        )

    api, username = _require_hf_api()
    full_repo_id = _normalize_repo_id(repo_id, username)
    print(
        f"[hf] Ensuring dataset repo '{full_repo_id}' (private={private})...",
        flush=True,
    )
    api.create_repo(
        repo_id=full_repo_id,
        repo_type="dataset",
        private=private,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(prefix="cyberllm_hf_ds_") as tmp:
        stage = Path(tmp)
        uploaded: list[str] = []
        for src in existing:
            copy_file_sequential(src, stage / src.name)
            uploaded.append(src.name)

        readme_text = _build_dataset_card(resolved_dir, full_repo_id)
        (stage / "README.md").write_text(readme_text, encoding="utf-8")
        uploaded.append("README.md")

        print(
            f"[hf] Uploading {len(uploaded)} dataset files to {full_repo_id}...",
            flush=True,
        )
        api.upload_folder(
            folder_path=str(stage),
            repo_id=full_repo_id,
            repo_type="dataset",
            commit_message="Upload curated CyberLLM ChatML dataset",
        )

    url = f"https://huggingface.co/datasets/{full_repo_id}"
    print(f"[hf] Dataset published -> {url}", flush=True)
    return {
        "repo_id": full_repo_id,
        "repo_type": "dataset",
        "private": private,
        "url": url,
        "files": uploaded,
    }


def publish_model_to_hf(
    config: TrainConfig,
    repo_id: str,
    private: bool = True,
    include_adapter: bool = True,
    include_gguf: bool = True,
    include_merged: bool = False,
) -> dict[str, Any]:
    """Publish trained BF16 LoRA adapter, GGUF exports, and reports to a Hugging Face model repo."""
    out_dir = resolve_workspace_path(config.output_dir)
    gguf_dir = resolve_workspace_path(config.gguf_dir)

    adapter_dir = out_dir / "adapter"
    gguf_files = sorted(gguf_dir.rglob("*.gguf")) if (include_gguf and gguf_dir.exists()) else []
    merged_dir = gguf_dir / "merged_bf16"

    has_adapter = include_adapter and adapter_dir.exists()
    has_gguf = bool(gguf_files)
    has_merged = include_merged and merged_dir.exists()
    if not (has_adapter or has_gguf or has_merged):
        raise FileNotFoundError(
            f"No model artifacts found to upload (checked adapter={adapter_dir}, gguf={gguf_dir}). "
            "Run training and/or GGUF export first."
        )

    api, username = _require_hf_api()
    full_repo_id = _normalize_repo_id(repo_id, username)
    print(
        f"[hf] Ensuring model repo '{full_repo_id}' (private={private})...",
        flush=True,
    )
    api.create_repo(
        repo_id=full_repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(prefix="cyberllm_hf_model_") as tmp:
        stage = Path(tmp)
        uploaded: list[str] = []

        if has_adapter:
            print(f"[hf] Staging BF16 LoRA adapter from {adapter_dir}...", flush=True)
            copy_tree_sequential(adapter_dir, stage / "adapter")
            for p in sorted((stage / "adapter").rglob("*")):
                if p.is_file():
                    uploaded.append(p.relative_to(stage).as_posix())

        gguf_names: list[str] = []
        if has_gguf:
            for gf in gguf_files:
                dst_name = gf.name
                if (stage / dst_name).exists():
                    dst_name = f"{gf.parent.name}_{gf.name}"
                print(f"[hf] Staging GGUF {dst_name}...", flush=True)
                copy_file_sequential(gf, stage / dst_name)
                gguf_names.append(dst_name)
                uploaded.append(dst_name)

        if has_merged:
            print(f"[hf] Staging merged BF16 weights from {merged_dir}...", flush=True)
            copy_tree_sequential(merged_dir, stage / "merged_bf16")
            for p in sorted((stage / "merged_bf16").rglob("*")):
                if p.is_file():
                    uploaded.append(p.relative_to(stage).as_posix())

        for report_src in (
            out_dir / "run_summary.json",
            out_dir / "eval_report.json",
            gguf_dir / "export_report.json",
        ):
            if report_src.exists():
                copy_file_sequential(report_src, stage / report_src.name)
                uploaded.append(report_src.name)

        readme_text = _build_model_card(config, out_dir, gguf_dir, full_repo_id, gguf_names)
        (stage / "README.md").write_text(readme_text, encoding="utf-8")
        uploaded.append("README.md")

        print(
            f"[hf] Uploading {len(uploaded)} files to {full_repo_id}...",
            flush=True,
        )
        api.upload_folder(
            folder_path=str(stage),
            repo_id=full_repo_id,
            repo_type="model",
            commit_message="Upload CyberLLM BF16 LoRA adapter and GGUF artifacts",
        )

    url = f"https://huggingface.co/{full_repo_id}"
    print(f"[hf] Model published -> {url}", flush=True)
    return {
        "repo_id": full_repo_id,
        "repo_type": "model",
        "private": private,
        "url": url,
        "files": uploaded,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Publish CyberLLM curated dataset and/or model + GGUF exports to Hugging Face Hub."
    )
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    parser.add_argument(
        "--target",
        choices=("dataset", "model", "all"),
        required=True,
        help="What to publish: curated dataset, trained model+GGUF, or both.",
    )
    parser.add_argument("--dataset-repo", type=str, default=None)
    parser.add_argument("--model-repo", type=str, default=None)
    parser.add_argument(
        "--public",
        action="store_true",
        help="Publish publicly instead of private (default is private=True).",
    )
    parser.add_argument("--include-merged", action="store_true")
    parser.add_argument("--no-adapter", action="store_true")
    parser.add_argument("--no-gguf", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config)
    cfg = TrainConfig.from_yaml(cfg_path) if cfg_path.exists() else TrainConfig()
    private = False if args.public else bool(cfg.hf_private)

    results: dict[str, Any] = {}
    if args.target in ("dataset", "all"):
        ds_repo = (args.dataset_repo or cfg.hf_dataset_repo).strip()
        if not ds_repo:
            raise ValueError(
                "Missing dataset repo ID. Set hf_dataset_repo in configs/train_config.yaml "
                "or pass --dataset-repo <user>/<repo>."
            )
        results["dataset"] = publish_dataset_to_hf(
            dataset_dir=cfg.dataset_dir,
            repo_id=ds_repo,
            private=private,
        )

    if args.target in ("model", "all"):
        m_repo = (args.model_repo or cfg.hf_model_repo).strip()
        if not m_repo:
            raise ValueError(
                "Missing model repo ID. Set hf_model_repo in configs/train_config.yaml "
                "or pass --model-repo <user>/<repo>."
            )
        results["model"] = publish_model_to_hf(
            config=cfg,
            repo_id=m_repo,
            private=private,
            include_adapter=not args.no_adapter,
            include_gguf=not args.no_gguf,
            include_merged=args.include_merged,
        )

    print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
