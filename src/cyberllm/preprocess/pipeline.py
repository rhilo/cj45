"""End-to-end preprocessing pipeline orchestration and CLI entrypoint."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time
from typing import Any

from cyberllm.paths import resolve_workspace_path
from cyberllm.preprocess.cleaning import clean_sample
from cyberllm.preprocess.dedup import deduplicate_samples
from cyberllm.preprocess.formatting import (
    audit_and_filter_with_tokenizer,
    export_dataset,
)
from cyberllm.preprocess.loaders import load_raw_datasets
from cyberllm.preprocess.schema import FilterStats, PipelineConfig, Sample
from cyberllm.preprocess.scoring import score_and_classify
from cyberllm.preprocess.selection import balance_and_split, stratified_select_domain


def _clean_domain(
    samples: list[Sample], config: PipelineConfig
) -> tuple[list[Sample], dict[str, int]]:
    cleaned: list[Sample] = []
    drops: Counter[str] = Counter()
    for sample in samples:
        out, reason = clean_sample(sample, config)
        if out is not None:
            cleaned.append(out)
        else:
            drops[reason or "unknown"] += 1
    return cleaned, dict(drops)


def _score_percentiles(samples: list[Sample]) -> dict[str, float]:
    if not samples:
        return {"min": 0.0, "p50": 0.0, "p90": 0.0, "max": 0.0}
    scores = sorted(s.quality_score for s in samples)
    n = len(scores)
    return {
        "min": round(scores[0], 2),
        "p50": round(scores[n // 2], 2),
        "p90": round(scores[min(n - 1, int(0.90 * n))], 2),
        "max": round(scores[-1], 2),
    }


def run_pipeline(
    config: PipelineConfig,
    skip_tokenizer: bool = False,
    max_rows_per_source: int | None = None,
    samples_override: tuple[list[Sample], list[Sample]] | None = None,
) -> dict[str, Any]:
    """Run load -> clean -> score -> dedup -> stratified select -> tokenize -> split -> export."""
    stats = FilterStats()
    t_all = time.time()

    if samples_override is not None:
        raw_cyber, raw_python = samples_override
        stats.raw_counts = {
            "cybersec_raw": len(raw_cyber),
            "python_raw": len(raw_python),
        }
    else:
        print("[1/7] Loading raw Cybersec + Python datasets...", flush=True)
        raw_cyber, raw_python, raw_counts = load_raw_datasets(
            config, max_rows_per_source=max_rows_per_source
        )
        stats.raw_counts = raw_counts

    t0 = time.time()
    print(
        f"[2/7] Cleaning & AST-validating ({len(raw_cyber):,} cybersec, {len(raw_python):,} python)...",
        flush=True,
    )
    cyber_clean, cyber_drops = _clean_domain(raw_cyber, config)
    python_clean, python_drops = _clean_domain(raw_python, config)
    stats.drop_reasons = {"cybersec": cyber_drops, "python": python_drops}
    stats.cleaned_counts = {
        "cybersec": len(cyber_clean),
        "python": len(python_clean),
    }
    print(
        f"      Kept {len(cyber_clean):,} cybersec, {len(python_clean):,} python ({time.time() - t0:.1f}s).",
        flush=True,
    )
    if not cyber_clean or not python_clean:
        raise RuntimeError(
            "Cleaning produced 0 surviving samples in at least one domain. "
            f"raw_counts={stats.raw_counts}, cleaned={stats.cleaned_counts}, "
            f"drop_reasons={stats.drop_reasons}"
        )

    t0 = time.time()
    print("[3/7] Scoring & topic-classifying surviving samples...", flush=True)
    score_and_classify(cyber_clean)
    score_and_classify(python_clean)
    print(f"      Scoring complete ({time.time() - t0:.1f}s).", flush=True)

    t0 = time.time()
    print("[4/7] Exact + SimHash LSH deduplication...", flush=True)
    cyber_dedup, cyber_dedup_stats = deduplicate_samples(
        cyber_clean, max_hamming=config.simhash_max_hamming
    )
    python_dedup, python_dedup_stats = deduplicate_samples(
        python_clean, max_hamming=config.simhash_max_hamming
    )
    stats.dedup_stats = {"cybersec": cyber_dedup_stats, "python": python_dedup_stats}
    print(
        f"      Unique: {len(cyber_dedup):,} cybersec, {len(python_dedup):,} python ({time.time() - t0:.1f}s).",
        flush=True,
    )

    pre_token_target = (
        int(round(config.target_per_domain * config.oversample_factor_for_tokenizer))
        if not skip_tokenizer
        else config.target_per_domain
    )

    print(f"[5/7] Stratified selection (target={pre_token_target:,}/domain)...", flush=True)
    cyber_selected = stratified_select_domain(
        cyber_dedup,
        target_count=pre_token_target,
        max_topic_share=config.max_topic_share,
        diversity_band_ratio=config.diversity_band_ratio,
        seed=config.seed,
    )
    python_selected = stratified_select_domain(
        python_dedup,
        target_count=pre_token_target,
        max_topic_share=config.max_topic_share,
        diversity_band_ratio=config.diversity_band_ratio,
        seed=config.seed,
        source_quotas={
            "magicoder_python": config.magicoder_python_share,
            "tested_python_alpaca": max(0.0, 1.0 - config.magicoder_python_share),
        },
    )

    if not skip_tokenizer:
        t0 = time.time()
        print(
            f"[6/7] Auditing token lengths with {config.model_name} (max_seq={config.max_seq_length})...",
            flush=True,
        )
        combined, tok_stats = audit_and_filter_with_tokenizer(
            cyber_selected + python_selected,
            model_name=config.model_name,
            max_seq_length=config.max_seq_length,
        )
        print(
            f"      Tokenizer audit complete: kept={tok_stats.get('kept_count', 0):,}, "
            f"dropped_overflow={tok_stats.get('dropped_overflow', 0):,} ({time.time() - t0:.1f}s).",
            flush=True,
        )
        stats.tokenizer_overflow_dropped = int(tok_stats.get("dropped_overflow", 0))
        stats.token_stats = tok_stats

        cyber_surviving = [s for s in combined if s.domain == "cybersec"]
        python_surviving = [s for s in combined if s.domain == "python"]

        final_target = min(
            config.target_per_domain, len(cyber_surviving), len(python_surviving)
        )
        cyber_selected = stratified_select_domain(
            cyber_surviving,
            target_count=final_target,
            max_topic_share=config.max_topic_share,
            diversity_band_ratio=config.diversity_band_ratio,
            seed=config.seed,
        )
        python_selected = stratified_select_domain(
            python_surviving,
            target_count=final_target,
            max_topic_share=config.max_topic_share,
            diversity_band_ratio=config.diversity_band_ratio,
            seed=config.seed,
            source_quotas={
                "magicoder_python": config.magicoder_python_share,
                "tested_python_alpaca": max(0.0, 1.0 - config.magicoder_python_share),
            },
        )
    else:
        stats.token_stats = {"skipped": True, "max_seq_length": config.max_seq_length}

    python_source_quotas = {
        "magicoder_python": config.magicoder_python_share,
        "tested_python_alpaca": max(0.0, 1.0 - config.magicoder_python_share),
    }
    train_samples, val_samples = balance_and_split(
        cyber_selected,
        python_selected,
        target_per_domain=config.target_per_domain,
        val_ratio=config.val_ratio,
        seed=config.seed,
        max_topic_share=config.max_topic_share,
        diversity_band_ratio=config.diversity_band_ratio,
        python_source_quotas=python_source_quotas,
    )
    if not train_samples:
        raise RuntimeError(
            "Final balanced training split is empty after tokenizer/selection filtering. "
            f"stats={stats.to_dict()}"
        )

    all_final = train_samples + val_samples
    cyber_final = [s for s in all_final if s.domain == "cybersec"]
    python_final = [s for s in all_final if s.domain == "python"]

    stats.final_train_counts = dict(Counter(s.domain for s in train_samples))
    stats.final_val_counts = dict(Counter(s.domain for s in val_samples))
    stats.topic_counts = {
        "cybersec": dict(Counter(s.topic for s in cyber_final)),
        "python": dict(Counter(s.topic for s in python_final)),
    }
    stats.score_percentiles = {
        "cybersec": _score_percentiles(cyber_final),
        "python": _score_percentiles(python_final),
    }

    report = {
        "config": config.to_dict(),
        "stats": stats.to_dict(),
        "source_mix": dict(Counter(s.source for s in all_final)),
        "total_train": len(train_samples),
        "total_val": len(val_samples),
    }

    resolved_out_dir = resolve_workspace_path(config.output_dir)
    print(
        f"[7/7] Exporting {len(train_samples):,} train + {len(val_samples):,} val rows -> {resolved_out_dir}...",
        flush=True,
    )
    artifacts = export_dataset(
        train_samples=train_samples,
        val_samples=val_samples,
        output_dir=resolved_out_dir,
        report=report,
    )
    print(f"      Export finished in {time.time() - t_all:.1f}s total.", flush=True)
    report["artifacts"] = artifacts
    return report


def _print_summary(report: dict[str, Any]) -> None:
    stats = report["stats"]
    print("\n=== CyberLLM Preprocessing Summary ===")
    print(f"Model / Max Seq : {report['config']['model_name']} ({report['config']['max_seq_length']} tok)")
    print(f"Train / Val     : {report['total_train']} / {report['total_val']} rows")
    print(f"Train Domains   : {stats['final_train_counts']}")
    print(f"Val Domains     : {stats['final_val_counts']}")
    print(f"Source Mix      : {report['source_mix']}")
    print(f"Dedup Cybersec  : {stats['dedup_stats'].get('cybersec')}")
    print(f"Dedup Python    : {stats['dedup_stats'].get('python')}")
    print(f"Token Stats     : {stats['token_stats']}")
    print(f"Score %iles     : {stats['score_percentiles']}")
    print(f"Artifacts       : {report['artifacts']}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build curated 50/50 Cybersec + Python Qwen ChatML dataset."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dataset_config.yaml",
        help="Path to dataset YAML config.",
    )
    parser.add_argument(
        "--target-per-domain",
        type=int,
        default=None,
        help="Override target samples per domain (total = 2x).",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=None,
        help="Override max token sequence length cutoff.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory for JSONL/Parquet exports.",
    )
    parser.add_argument(
        "--skip-tokenizer",
        action="store_true",
        help="Skip Hugging Face tokenizer audit (useful for offline dry-runs).",
    )
    parser.add_argument(
        "--max-rows-per-source",
        type=int,
        default=None,
        help="Cap rows loaded per source dataset for rapid smoke tests.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config)
    config = PipelineConfig.from_yaml(config_path) if config_path.exists() else PipelineConfig()

    if args.target_per_domain is not None:
        config.target_per_domain = args.target_per_domain
    if args.max_seq_length is not None:
        config.max_seq_length = args.max_seq_length
    if args.output_dir is not None:
        config.output_dir = args.output_dir

    report = run_pipeline(
        config=config,
        skip_tokenizer=args.skip_tokenizer,
        max_rows_per_source=args.max_rows_per_source,
    )
    _print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
