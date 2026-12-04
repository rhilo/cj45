"""BF16 LoRA fine-tuning runner with Unsloth, safe EOS alignment, and live iteration logging."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any

from cyberllm.hardware.gpu import GpuSnapshot, query_nvidia_gpus
from cyberllm.paths import (
    copy_file_sequential,
    copy_tree_sequential,
    dir_supports_chmod,
    local_posix_cache_root,
    resolve_live_log_path,
    resolve_workspace_path,
)
from cyberllm.train.config import TrainConfig
from cyberllm.train.metrics import IterationRecord, MetricsLogWriter

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
ENDOFTEXT = "<|endoftext|>"

MINIMAL_CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

_QWEN_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

_VISION_OR_NON_LORA_PARTS = ("visual", "vision", "merger", "patch_embed")
_SKIP_LEAF_NAMES = frozenset({"lm_head", "embed_tokens"})


def unwrap_text_tokenizer(tok_or_proc: Any) -> Any:
    """Return the underlying text tokenizer when a multimodal Processor is passed."""
    inner = getattr(tok_or_proc, "tokenizer", None)
    return inner if inner is not None else tok_or_proc


def align_qwen_eos(model: Any, tok_or_proc: Any) -> tuple[int, int | None, Any]:
    """Align <|im_end|> EOS, keep distinct pad_token, and set minimal ChatML template."""
    tok = unwrap_text_tokenizer(tok_or_proc)
    im_start_ids = tok.encode(IM_START, add_special_tokens=False)
    im_end_ids = tok.encode(IM_END, add_special_tokens=False)
    if len(im_start_ids) != 1 or len(im_end_ids) != 1:
        raise ValueError(
            f"Expected atomic ChatML special tokens, got {IM_START}={im_start_ids}, "
            f"{IM_END}={im_end_ids}"
        )

    im_end_id = int(im_end_ids[0])
    eot_ids = tok.encode(ENDOFTEXT, add_special_tokens=False)
    eot_id = int(eot_ids[0]) if len(eot_ids) == 1 else None

    tok.eos_token = IM_END
    if eot_id is not None and eot_id != im_end_id:
        tok.pad_token = ENDOFTEXT
    elif tok.pad_token is None or tok.pad_token == IM_END:
        if hasattr(tok, "unk_token") and tok.unk_token:
            tok.pad_token = tok.unk_token

    if hasattr(tok, "chat_template"):
        tok.chat_template = MINIMAL_CHATML_TEMPLATE
    if tok_or_proc is not tok and hasattr(tok_or_proc, "chat_template"):
        tok_or_proc.chat_template = MINIMAL_CHATML_TEMPLATE

    if getattr(model, "config", None) is not None:
        model.config.eos_token_id = im_end_id
        if getattr(tok, "pad_token_id", None) is not None:
            model.config.pad_token_id = int(tok.pad_token_id)

    if getattr(model, "generation_config", None) is not None:
        model.generation_config.eos_token_id = (
            [im_end_id, eot_id] if (eot_id is not None and eot_id != im_end_id) else im_end_id
        )

    return im_end_id, eot_id, tok


def _is_linear_like(module: Any) -> bool:
    cls_name = type(module).__name__.lower()
    if "linear" in cls_name:
        return True
    return hasattr(module, "in_features") and hasattr(module, "out_features")


def resolve_language_lora_targets(model: Any, setting: str) -> Any:
    """Discover language-only linear module leaf names (excluding vision & embeddings)."""
    lang_leaves: set[str] = set()
    vision_leaves: set[str] = set()

    if hasattr(model, "named_modules"):
        for full_name, mod in model.named_modules():
            if not full_name or not _is_linear_like(mod):
                continue
            leaf = full_name.rsplit(".", 1)[-1]
            low = full_name.lower()
            if any(part in low for part in _VISION_OR_NON_LORA_PARTS):
                vision_leaves.add(leaf)
            elif leaf not in _SKIP_LEAF_NAMES:
                lang_leaves.add(leaf)

    if lang_leaves:
        print(
            f"Discovered language linear modules ({len(lang_leaves)}): {sorted(lang_leaves)}"
            + (f" | excluded vision leaves: {sorted(vision_leaves)}" if vision_leaves else ""),
            flush=True,
        )

    if setting == "qwen_explicit":
        return list(_QWEN_TARGET_MODULES)
    if setting == "language-linear":
        if lang_leaves:
            if lang_leaves & vision_leaves:
                # Shared leaf names exist in vision tower: use negative-lookahead regex so PEFT skips vision.
                escaped = "|".join(re.escape(n) for n in sorted(lang_leaves))
                vis_pat = "|".join(_VISION_OR_NON_LORA_PARTS)
                return rf"^(?!.*(?:{vis_pat})).*\.(?:{escaped})$"
            return sorted(lang_leaves)
        return "all-linear"
    return setting


def check_disk_headroom(target_path: Path, min_free_gb: float) -> float:
    """Fail early if free workspace disk space is below min_free_gb."""
    probe = target_path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / (1024.0**3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Insufficient free disk at {probe}: {free_gb:.1f} GB free, "
            f"need at least {min_free_gb:.1f} GB."
        )
    return round(free_gb, 1)


def _estimate_avg_tokens(dataset_jsonl: Path, sample_limit: int = 256) -> float:
    if not dataset_jsonl.exists():
        return 600.0
    counts: list[int] = []
    with dataset_jsonl.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if idx >= sample_limit:
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            tok = rec.get("token_count")
            if isinstance(tok, (int, float)) and tok > 0:
                counts.append(int(tok))
            elif isinstance(rec.get("text"), str):
                counts.append(max(64, len(rec["text"]) // 4))
    return (sum(counts) / len(counts)) if counts else 600.0


def _build_telemetry_callback(
    writers: list[MetricsLogWriter],
    run_id: str,
    tokens_per_step_est: float,
) -> Any:
    import torch  # type: ignore
    from transformers import TrainerCallback  # type: ignore

    class _IterationTelemetryCallback(TrainerCallback):
        def __init__(self) -> None:
            self._train_start = time.time()
            self._last_step_time = self._train_start
            self._start_step: int | None = None
            self._last_logged_step: int | None = None
            self._last_smi_ts = 0.0
            self._cached_gpu: GpuSnapshot | None = None

        def _read_gpu_stats(self, force_smi: bool) -> tuple[int | None, int | None, float | None, float | None]:
            now = time.time()
            if force_smi or self._cached_gpu is None or (now - self._last_smi_ts) >= 5.0:
                gpus = query_nvidia_gpus(timeout_s=0.8)
                self._cached_gpu = gpus[0] if gpus else self._cached_gpu
                self._last_smi_ts = now

            vram_used_mb: int | None = None
            vram_total_mb: int | None = None
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                vram_total_mb = int(total_b // (1024 * 1024))
                vram_used_mb = int((total_b - free_b) // (1024 * 1024))
            except Exception:
                if self._cached_gpu is not None:
                    vram_used_mb = self._cached_gpu.vram_used_mb
                    vram_total_mb = self._cached_gpu.vram_total_mb

            util = self._cached_gpu.gpu_util_pct if self._cached_gpu else None
            temp = self._cached_gpu.temp_c if self._cached_gpu else None
            return vram_used_mb, vram_total_mb, util, temp

        def on_log(self, args: Any, state: Any, control: Any, logs: dict | None = None, **kwargs: Any) -> None:
            if not logs:
                return
            now = time.time()
            step = int(getattr(state, "global_step", 0))
            max_steps = int(getattr(state, "max_steps", 0))
            epoch = float(getattr(state, "epoch", 0.0) or 0.0)

            if self._start_step is None and step > 0:
                # Anchor baseline on first callback so resuming from checkpoint-2000 computes delta=1 (not 2001)
                self._start_step = max(0, step - 1)
                self._last_logged_step = self._start_step
                self._train_start = self._last_step_time

            prev_step = self._last_logged_step if self._last_logged_step is not None else 0
            step_delta = max(1, step - prev_step)
            dt = max(1e-3, now - self._last_step_time)
            step_time_s = round(dt / step_delta, 3) if step > prev_step else None
            tok_s = (
                round((tokens_per_step_est * step_delta) / dt, 1)
                if step > prev_step
                else None
            )

            eta_s: float | None = None
            done_since_start = step - (self._start_step or 0)
            if max_steps > step > 0 and done_since_start > 0:
                elapsed = now - self._train_start
                rate = done_since_start / max(1e-3, elapsed)
                if rate > 0:
                    eta_s = round((max_steps - step) / rate, 1)

            loss_val = logs.get("loss")
            eval_loss_val = logs.get("eval_loss")
            lr_val = logs.get("learning_rate")
            grad_val = logs.get("grad_norm")
            stage = "eval" if (eval_loss_val is not None and loss_val is None) else "train"

            vram_used_mb, vram_total_mb, gpu_util, gpu_temp = self._read_gpu_stats(
                force_smi=(step <= 1 or stage == "eval")
            )

            record = IterationRecord(
                timestamp=now,
                run_id=run_id,
                stage=stage,
                step=step,
                max_steps=max_steps,
                epoch=round(epoch, 4),
                loss=round(float(loss_val), 5) if loss_val is not None else None,
                eval_loss=round(float(eval_loss_val), 5) if eval_loss_val is not None else None,
                learning_rate=float(lr_val) if lr_val is not None else None,
                grad_norm=round(float(grad_val), 4) if grad_val is not None else None,
                tokens_per_sec=tok_s,
                step_time_s=step_time_s,
                gpu_vram_used_mb=vram_used_mb,
                gpu_vram_total_mb=vram_total_mb,
                gpu_util_pct=gpu_util,
                gpu_temp_c=gpu_temp,
                eta_seconds=eta_s,
            )

            for writer in writers:
                writer.append(record)

            if self._last_logged_step is None or step > self._last_logged_step:
                self._last_logged_step = step
                self._last_step_time = now

            # Print concise milestone lines to stdout (full logging_steps=1 telemetry is in iterations.jsonl)
            is_milestone = (
                stage == "eval"
                or step <= 1
                or (self._start_step is not None and step == self._start_step + 1)
                or (step % 50 == 0)
            )
            if is_milestone:
                parts = [f"[iter {step}/{max_steps} ep={epoch:.2f}]"]
                if record.loss is not None:
                    parts.append(f"loss={record.loss:.4f}")
                if record.eval_loss is not None:
                    parts.append(f"eval_loss={record.eval_loss:.4f}")
                if record.learning_rate is not None:
                    parts.append(f"lr={record.learning_rate:.2e}")
                if record.grad_norm is not None:
                    parts.append(f"gnorm={record.grad_norm:.3f}")
                if record.tokens_per_sec is not None:
                    parts.append(f"{record.tokens_per_sec:.0f} tok/s")
                if vram_used_mb and vram_total_mb:
                    parts.append(
                        f"vram={vram_used_mb / 1024:.1f}/{vram_total_mb / 1024:.0f}GB"
                        + (f" util={gpu_util:.0f}%" if gpu_util is not None else "")
                    )
                print(" | ".join(parts), flush=True)

    return _IterationTelemetryCallback()


def _keep_only_text_column(ds: Any) -> Any:
    cols = list(getattr(ds, "column_names", []) or [])
    if "text" not in cols:
        raise RuntimeError(f"Dataset is missing required 'text' column. Found columns={cols}")
    drop_cols = [c for c in cols if c != "text"]
    return ds.remove_columns(drop_cols) if drop_cols else ds


def find_latest_checkpoint(out_dir: Path) -> Path | None:
    """Locate the most recent Trainer checkpoint-* directory across local NVMe and out_dir."""
    roots = [local_posix_cache_root() / "checkpoints", out_dir / "checkpoints"]
    candidates: list[tuple[float, Path]] = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("checkpoint-*"):
            if p.is_dir() and (p / "trainer_state.json").exists():
                try:
                    candidates.append((p.stat().st_mtime, p))
                except OSError:
                    continue
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def train_bf16_lora(
    config: TrainConfig,
    resume_from_checkpoint: str | None = None,
) -> dict[str, Any]:
    """Train a Qwen3.5 -Base model with full BF16 Unsloth LoRA."""
    config.validate()

    # IMPORTANT: unsloth must be imported BEFORE torch / transformers / trl / datasets.
    try:
        from unsloth import FastLanguageModel  # type: ignore
        import torch  # type: ignore
        from datasets import load_dataset  # type: ignore
        from trl import SFTConfig, SFTTrainer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies (unsloth, torch, trl, datasets) are not installed in this environment. "
            "Run Setup inside tui.py or `bash scripts/setup_runpod.sh`."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for BF16 training.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "Current GPU does not report native bfloat16 support (requires Ampere/Ada/Hopper/Blackwell)."
        )

    dataset_dir = resolve_workspace_path(config.dataset_dir)
    out_dir = resolve_workspace_path(config.output_dir)
    live_metrics_path = resolve_live_log_path(config.metrics_log_path)

    train_file = dataset_dir / "train_chatml.jsonl"
    val_file = dataset_dir / "val_chatml.jsonl"
    if not train_file.exists():
        raise FileNotFoundError(
            f"Training dataset not found at {train_file}. Run preprocessing first."
        )

    posix_out = dir_supports_chmod(out_dir)
    posix_ds = dir_supports_chmod(dataset_dir)
    free_gb = check_disk_headroom(out_dir, min_free_gb=10.0)
    print(f"Workspace disk headroom OK ({free_gb} GB free).", flush=True)
    if not posix_out:
        local_root = local_posix_cache_root()
        local_root.mkdir(parents=True, exist_ok=True)
        local_free = check_disk_headroom(local_root, min_free_gb=6.0)
        print(
            f"Non-POSIX /workspace detected; staging checkpoints/logs on local NVMe ({local_free} GB free).",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    live_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if not resume_from_checkpoint:
        live_metrics_path.write_text("", encoding="utf-8")
    archive_metrics_path = out_dir / f"iterations_{run_id}.jsonl"
    active_archive_path = (
        archive_metrics_path
        if posix_out
        else (local_posix_cache_root() / "logs" / f"iterations_{run_id}.jsonl")
    )
    checkpoint_dir = (
        (out_dir / "checkpoints")
        if posix_out
        else (local_posix_cache_root() / "checkpoints" / run_id)
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {config.model_name} in full BF16 (load_in_4bit=False)...", flush=True)
    model, raw_tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.model_name,
        max_seq_length=config.max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )
    im_end_id, eot_id, tok = align_qwen_eos(model, raw_tokenizer)
    print(
        f"Aligned EOS -> <|im_end|> (id={im_end_id}), pad -> {tok.pad_token} (id={tok.pad_token_id}), eot={eot_id}",
        flush=True,
    )

    target_mods = resolve_language_lora_targets(model, config.target_modules)
    peft_params = inspect.signature(FastLanguageModel.get_peft_model).parameters
    peft_kwargs: dict[str, Any] = {
        "r": config.lora_r,
        "target_modules": target_mods,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": config.lora_dropout,
        "bias": "none",
        "use_gradient_checkpointing": config.use_gradient_checkpointing,
        "random_state": config.seed,
    }
    if "finetune_vision_layers" in peft_params:
        peft_kwargs["finetune_vision_layers"] = False
    if "finetune_language_layers" in peft_params:
        peft_kwargs["finetune_language_layers"] = True

    model = FastLanguageModel.get_peft_model(model, **peft_kwargs)

    # Keep strictly the pre-formatted 'text' column so TRL never applies the base chat template to 'messages'.
    # On S3/FUSE mounts, copy the JSONL locally first so PyArrow reads sequentially at NVMe speed.
    if not posix_ds:
        with tempfile.TemporaryDirectory(prefix="cyberllm_train_ds_") as ds_tmp:
            local_train = Path(ds_tmp) / "train_chatml.jsonl"
            copy_file_sequential(train_file, local_train)
            train_ds = _keep_only_text_column(
                load_dataset("json", data_files=str(local_train), split="train")
            )
            if val_file.exists():
                local_val = Path(ds_tmp) / "val_chatml.jsonl"
                copy_file_sequential(val_file, local_val)
                eval_ds = _keep_only_text_column(
                    load_dataset("json", data_files=str(local_val), split="train")
                )
            else:
                eval_ds = None
    else:
        train_ds = _keep_only_text_column(
            load_dataset("json", data_files=str(train_file), split="train")
        )
        eval_ds = (
            _keep_only_text_column(load_dataset("json", data_files=str(val_file), split="train"))
            if val_file.exists()
            else None
        )

    sft_params = inspect.signature(SFTConfig.__init__).parameters
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(checkpoint_dir),
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "per_device_eval_batch_size": config.per_device_train_batch_size,
        "eval_accumulation_steps": 4,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "warmup_steps": config.warmup_steps,
        "lr_scheduler_type": config.lr_scheduler_type,
        "weight_decay": config.weight_decay,
        "optim": config.optim,
        "logging_steps": config.logging_steps,
        "save_steps": config.save_steps,
        "save_total_limit": config.save_total_limit if posix_out else 1,
        "bf16": True,
        "fp16": False,
        "seed": config.seed,
        "dataset_text_field": "text",
        "packing": config.packing,
        "disable_tqdm": True,
        "report_to": "none",
    }

    if config.max_steps > 0:
        sft_kwargs["max_steps"] = config.max_steps
    else:
        sft_kwargs["num_train_epochs"] = config.num_train_epochs

    if "max_length" in sft_params:
        sft_kwargs["max_length"] = config.max_seq_length
    elif "max_seq_length" in sft_params:
        sft_kwargs["max_seq_length"] = config.max_seq_length

    if eval_ds is not None:
        if "eval_strategy" in sft_params:
            sft_kwargs["eval_strategy"] = "steps"
        elif "evaluation_strategy" in sft_params:
            sft_kwargs["evaluation_strategy"] = "steps"
        sft_kwargs["eval_steps"] = config.eval_steps

    filtered_sft_kwargs = {k: v for k, v in sft_kwargs.items() if k in sft_params}
    sft_config = SFTConfig(**filtered_sft_kwargs)

    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "args": sft_config,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tok
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tok

    if config.train_on_responses_only and not config.packing and "data_collator" in trainer_params:
        from transformers import DataCollatorForSeq2Seq  # type: ignore

        trainer_kwargs["data_collator"] = DataCollatorForSeq2Seq(tokenizer=tok)

    avg_tok = _estimate_avg_tokens(train_file)
    tokens_per_step = (
        (config.max_seq_length if config.packing else avg_tok)
        * config.per_device_train_batch_size
        * config.gradient_accumulation_steps
    )

    live_writer = MetricsLogWriter(live_metrics_path, run_id=run_id)
    archive_writer = MetricsLogWriter(active_archive_path, run_id=run_id)
    try:
        callback = _build_telemetry_callback(
            writers=[live_writer, archive_writer],
            run_id=run_id,
            tokens_per_step_est=tokens_per_step,
        )
        trainer_kwargs["callbacks"] = [callback]
        trainer = SFTTrainer(**trainer_kwargs)
        # Drop HF's raw {'loss': ...} dict stdout printer; live telemetry lives in iterations.jsonl
        try:
            from transformers.trainer_callback import PrinterCallback  # type: ignore

            if hasattr(trainer, "remove_callback"):
                trainer.remove_callback(PrinterCallback)
        except Exception:
            pass

        if config.train_on_responses_only and not config.packing:
            from unsloth.chat_templates import train_on_responses_only  # type: ignore

            trainer = train_on_responses_only(
                trainer,
                instruction_part="<|im_start|>user\n",
                response_part="<|im_start|>assistant\n",
            )
            sample0 = trainer.train_dataset[0]
            labels = sample0.get("labels") if isinstance(sample0, dict) else None
            if labels is None and getattr(trainer, "data_collator", None) is not None:
                try:
                    collated = trainer.data_collator([sample0])
                    raw_lbl = collated.get("labels") if isinstance(collated, dict) else None
                    if raw_lbl is not None and len(raw_lbl) > 0:
                        first_row = raw_lbl[0]
                        labels = first_row.tolist() if hasattr(first_row, "tolist") else list(first_row)
                except Exception:
                    labels = None

            if labels is not None:
                unmasked = sum(1 for lbl in labels if lbl != -100)
                if unmasked == 0:
                    raise RuntimeError(
                        "train_on_responses_only masked ALL tokens (-100) in sample 0. "
                        "Verify ChatML delimiters match '<|im_start|>user\\n' and '<|im_start|>assistant\\n'."
                    )
                print(
                    f"Enabled train_on_responses_only: sample 0 has {unmasked}/{len(labels)} supervised assistant tokens.",
                    flush=True,
                )

        print(
            f"Starting BF16 LoRA training: rows={len(train_ds)}, bs={config.per_device_train_batch_size}x{config.gradient_accumulation_steps}, "
            f"r={config.lora_r}, lr={config.learning_rate}, packing={config.packing}, resp_only={config.train_on_responses_only}",
            flush=True,
        )
        t0 = time.time()
        if resume_from_checkpoint:
            print(f"Resuming BF16 LoRA training from checkpoint: {resume_from_checkpoint}", flush=True)
            train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        else:
            train_result = trainer.train()
        elapsed_s = round(time.time() - t0, 2)
    finally:
        live_writer.close()
        archive_writer.close()

    if posix_out:
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir))
        tok.save_pretrained(str(adapter_dir))
    else:
        with tempfile.TemporaryDirectory(prefix="cyberllm_adapter_stage_") as stage_tmp:
            stage_adapter = Path(stage_tmp) / "adapter"
            stage_adapter.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(stage_adapter))
            tok.save_pretrained(str(stage_adapter))
            print(f"Syncing BF16 LoRA adapter sequentially -> {adapter_dir}...", flush=True)
            copy_tree_sequential(stage_adapter, adapter_dir)
        if active_archive_path.exists():
            copy_file_sequential(active_archive_path, archive_metrics_path)
        shutil.rmtree(checkpoint_dir, ignore_errors=True)

    summary = {
        "run_id": run_id,
        "model_name": config.model_name,
        "precision": "bf16",
        "load_in_4bit": False,
        "eos_token_id": im_end_id,
        "train_rows": len(train_ds),
        "val_rows": len(eval_ds) if eval_ds is not None else 0,
        "global_step": int(getattr(train_result, "global_step", 0)),
        "training_loss": float(getattr(train_result, "training_loss", 0.0)),
        "elapsed_seconds": elapsed_s,
        "adapter_dir": str(adapter_dir),
        "metrics_log": str(archive_metrics_path),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Training complete in {elapsed_s}s. Saved adapter -> {adapter_dir}", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Qwen3.5 -Base in full BF16 LoRA via Unsloth.")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--metrics-log", type=str, default=None)
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    parser.add_argument(
        "--resume-latest",
        action="store_true",
        help="Automatically resume from the most recent checkpoint-* directory.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config)
    cfg = TrainConfig.from_yaml(cfg_path) if cfg_path.exists() else TrainConfig()

    if args.dataset_dir is not None:
        cfg.dataset_dir = args.dataset_dir
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.metrics_log is not None:
        cfg.metrics_log_path = args.metrics_log

    resume_ckpt = args.resume_from_checkpoint
    if args.resume_latest and not resume_ckpt:
        found = find_latest_checkpoint(resolve_workspace_path(cfg.output_dir))
        if found is None:
            raise FileNotFoundError("No previous checkpoint-* directory found to resume from.")
        resume_ckpt = str(found)

    train_bf16_lora(cfg, resume_from_checkpoint=resume_ckpt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
