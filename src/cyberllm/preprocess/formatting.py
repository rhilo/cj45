"""Qwen ChatML formatting, atomic EOS token auditing, and JSONL/Parquet export."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
from typing import Any

from cyberllm.paths import copy_tree_sequential, dir_supports_chmod
from cyberllm.preprocess.schema import Sample

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def format_qwen_chatml(sample: Sample) -> str:
    """Format a Sample into pure Qwen ChatML without a system prompt, ending in <|im_end|>."""
    blocks: list[str] = []
    for user_text, assistant_text in sample.all_turns():
        blocks.append(
            f"{IM_START}user\n{user_text}{IM_END}\n"
            f"{IM_START}assistant\n{assistant_text}{IM_END}"
        )
    return "\n".join(blocks)


def format_messages(sample: Sample) -> list[dict[str, str]]:
    """Format a Sample as OpenAI/Unsloth Studio chat messages without system prompts."""
    messages: list[dict[str, str]] = []
    for user_text, assistant_text in sample.all_turns():
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "assistant", "content": assistant_text})
    return messages


def _percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 1)


def audit_and_filter_with_tokenizer(
    samples: list[Sample],
    model_name: str,
    max_seq_length: int,
    batch_size: int = 1024,
) -> tuple[list[Sample], dict[str, Any]]:
    """Verify atomic ChatML/EOS tokens and drop sequences exceeding max_seq_length."""
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The 'transformers' package is required for exact tokenizer length auditing. "
            "Install dependencies or pass --skip-tokenizer for offline dry-runs."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    im_start_ids = tokenizer.encode(IM_START, add_special_tokens=False)
    im_end_ids = tokenizer.encode(IM_END, add_special_tokens=False)
    if len(im_start_ids) != 1 or len(im_end_ids) != 1:
        raise ValueError(
            f"Expected atomic ChatML special tokens for {model_name}, got "
            f"{IM_START}={im_start_ids}, {IM_END}={im_end_ids}"
        )

    kept: list[Sample] = []
    lengths: list[int] = []
    dropped_overflow = 0

    texts = [format_qwen_chatml(s) for s in samples]
    for start in range(0, len(texts), batch_size):
        chunk_texts = texts[start : start + batch_size]
        chunk_samples = samples[start : start + batch_size]
        encoded = tokenizer(
            chunk_texts,
            add_special_tokens=False,
            truncation=False,
            padding=False,
        )
        for sample, input_ids in zip(chunk_samples, encoded["input_ids"]):
            tok_len = len(input_ids)
            sample.token_count = tok_len
            if tok_len > max_seq_length:
                dropped_overflow += 1
                continue
            kept.append(sample)
            lengths.append(tok_len)

    sorted_lens = sorted(lengths)
    stats = {
        "model_name": model_name,
        "max_seq_length": max_seq_length,
        "im_start_token_id": im_start_ids[0],
        "im_end_token_id": im_end_ids[0],
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "dropped_overflow": dropped_overflow,
        "kept_count": len(kept),
        "total_tokens": sum(sorted_lens),
        "min_tokens": sorted_lens[0] if sorted_lens else 0,
        "p50_tokens": _percentile(sorted_lens, 0.50),
        "p90_tokens": _percentile(sorted_lens, 0.90),
        "p95_tokens": _percentile(sorted_lens, 0.95),
        "p99_tokens": _percentile(sorted_lens, 0.99),
        "max_tokens": sorted_lens[-1] if sorted_lens else 0,
    }
    return kept, stats


def preview_chatml_sample(sample: Sample, tokenizer: Any = None) -> str:
    """Render boundary inspection string confirming ChatML markers and <|im_end|> EOS."""
    formatted = format_qwen_chatml(sample)
    ends_clean = formatted.endswith(IM_END)
    head = formatted[:160].replace("\n", "\\n")
    tail = formatted[-160:].replace("\n", "\\n")
    lines = [
        f"[{sample.domain} | {sample.source} | {sample.topic} | score={sample.quality_score}]",
        f"ends_with_im_end={ends_clean} | chars={len(formatted)} | tokens={sample.token_count}",
        f"head: {head}",
        f"tail: {tail}",
    ]
    if tokenizer is not None:
        ids = tokenizer.encode(formatted, add_special_tokens=False)
        im_end_ids = tokenizer.encode(IM_END, add_special_tokens=False)
        lines.append(
            f"first_ids={ids[:5]} | last_ids={ids[-5:]} | expected_im_end_id={im_end_ids}"
        )
    return "\n".join(lines)


def _sample_to_record(sample: Sample) -> dict[str, Any]:
    return {
        "text": format_qwen_chatml(sample),
        "messages": format_messages(sample),
        "domain": sample.domain,
        "source": sample.source,
        "topic": sample.topic,
        "quality_score": sample.quality_score,
        "token_count": sample.token_count,
    }


def _write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _try_write_parquet(records: list[dict[str, Any]], path: Path) -> bool:
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        return False

    table = pa.Table.from_pylist(records)
    pq.write_table(table, path, compression="zstd")
    return True


def export_dataset(
    train_samples: list[Sample],
    val_samples: list[Sample],
    output_dir: Path,
    report: dict[str, Any],
) -> dict[str, str]:
    """Export ChatML JSONL, Parquet (when pyarrow is installed), and dataset_report.json.

    When output_dir resides on a non-POSIX S3/FUSE mount, writes to a local POSIX staging
    directory first and copies sequentially so Parquet footer seeks never fail.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_staging = not dir_supports_chmod(out_dir)

    train_records = [_sample_to_record(s) for s in train_samples]
    val_records = [_sample_to_record(s) for s in val_samples]

    def _write_into(target_dir: Path) -> dict[str, str]:
        local_artifacts: dict[str, str] = {}
        train_jsonl = target_dir / "train_chatml.jsonl"
        val_jsonl = target_dir / "val_chatml.jsonl"
        _write_jsonl(train_records, train_jsonl)
        _write_jsonl(val_records, val_jsonl)
        local_artifacts["train_jsonl"] = str(out_dir / "train_chatml.jsonl")
        local_artifacts["val_jsonl"] = str(out_dir / "val_chatml.jsonl")

        train_pq = target_dir / "train_chatml.parquet"
        val_pq = target_dir / "val_chatml.parquet"
        if _try_write_parquet(train_records, train_pq):
            local_artifacts["train_parquet"] = str(out_dir / "train_chatml.parquet")
        if _try_write_parquet(val_records, val_pq):
            local_artifacts["val_parquet"] = str(out_dir / "val_chatml.parquet")

        report_path = target_dir / "dataset_report.json"
        local_artifacts["report_json"] = str(out_dir / "dataset_report.json")
        report_with_files = dict(report)
        report_with_files["artifacts"] = local_artifacts
        report_path.write_text(json.dumps(report_with_files, indent=2), encoding="utf-8")
        return local_artifacts

    if use_staging:
        with tempfile.TemporaryDirectory(prefix="cyberllm_ds_stage_") as stage_tmp:
            stage_dir = Path(stage_tmp)
            artifacts = _write_into(stage_dir)
            copy_tree_sequential(stage_dir, out_dir)
        return artifacts

    return _write_into(out_dir)
