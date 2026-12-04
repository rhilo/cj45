"""Stratified topic selection, diversity-band sampling, and exact 50/50 train/val splitting."""

from __future__ import annotations

import math
import random
from collections import defaultdict

from cyberllm.preprocess.schema import Sample

_RARE_PRIORITY_TOPICS = frozenset(
    {"binary_re_malware", "sec_coding_tooling", "systems_network_sec"}
)


def _compute_bucket_quotas(
    buckets: dict[str, list[Sample]],
    target_count: int,
    max_topic_share: float,
) -> dict[str, int]:
    """Allocate balanced per-topic quotas with floor boosts for rare technical buckets."""
    if not buckets or target_count <= 0:
        return {}

    cap = max(1, int(math.floor(target_count * max_topic_share)))
    # Ensure total cap across buckets can satisfy target_count when topic count is small.
    if len(buckets) * cap < target_count:
        cap = math.ceil(target_count / len(buckets))

    quotas: dict[str, int] = {}
    rare_floor = max(1, target_count // (max(4, len(buckets) * 2)))

    for topic, items in buckets.items():
        if topic in _RARE_PRIORITY_TOPICS:
            quotas[topic] = min(len(items), cap, rare_floor)
        else:
            quotas[topic] = 0

    assigned = sum(quotas.values())
    remaining = target_count - assigned

    # Distribute remaining quota proportionally across topic availability up to cap
    while remaining > 0:
        progressed = False
        eligible = [
            t
            for t, items in sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True)
            if quotas[t] < min(len(items), cap)
        ]
        if not eligible:
            break
        share = max(1, remaining // len(eligible))
        for topic in eligible:
            if remaining <= 0:
                break
            headroom = min(len(buckets[topic]), cap) - quotas[topic]
            take = min(headroom, share, remaining)
            if take > 0:
                quotas[topic] += take
                remaining -= take
                progressed = True
        if not progressed:
            break

    return quotas


def _select_from_bucket(
    bucket: list[Sample],
    quota: int,
    diversity_band_ratio: float,
    rng: random.Random,
) -> list[Sample]:
    """Select top-scored core plus a seeded sample from the 70th-90th percentile band."""
    if quota <= 0 or not bucket:
        return []
    ranked = sorted(bucket, key=lambda s: s.quality_score, reverse=True)
    if quota >= len(ranked):
        return ranked

    div_n = int(round(quota * diversity_band_ratio))
    if quota < 5 or div_n <= 0:
        return ranked[:quota]

    top_n = quota - div_n
    chosen = list(ranked[:top_n])

    # 70th-90th percentile window in descending order corresponds to indices [0.10*N, 0.30*N)
    n = len(ranked)
    win_start = max(top_n, int(0.10 * n))
    win_end = max(win_start + 1, min(n, int(0.30 * n)))
    band_indices = list(range(win_start, win_end))

    if len(band_indices) >= div_n:
        picked_indices = sorted(rng.sample(band_indices, div_n))
        chosen.extend(ranked[i] for i in picked_indices)
    else:
        picked_set = set(band_indices)
        chosen.extend(ranked[i] for i in sorted(picked_set))
        need = quota - len(chosen)
        for idx in range(top_n, n):
            if idx not in picked_set:
                chosen.append(ranked[idx])
                need -= 1
                if need == 0:
                    break

    return chosen


def _stratified_select_pool(
    samples: list[Sample],
    target_count: int,
    max_topic_share: float,
    diversity_band_ratio: float,
    rng: random.Random,
) -> list[Sample]:
    if target_count <= 0 or not samples:
        return []
    if len(samples) <= target_count:
        return sorted(samples, key=lambda s: s.quality_score, reverse=True)

    buckets: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        buckets[sample.topic or "general"].append(sample)

    quotas = _compute_bucket_quotas(buckets, target_count, max_topic_share)
    selected: list[Sample] = []
    selected_ids: set[int] = set()

    for topic, quota in quotas.items():
        picks = _select_from_bucket(buckets[topic], quota, diversity_band_ratio, rng)
        for item in picks:
            selected.append(item)
            selected_ids.add(id(item))

    if len(selected) < target_count:
        remainder = sorted(
            (s for s in samples if id(s) not in selected_ids),
            key=lambda s: s.quality_score,
            reverse=True,
        )
        need = target_count - len(selected)
        selected.extend(remainder[:need])

    return selected[:target_count]


def stratified_select_domain(
    samples: list[Sample],
    target_count: int,
    max_topic_share: float = 0.25,
    diversity_band_ratio: float = 0.15,
    seed: int = 3407,
    source_quotas: dict[str, float] | None = None,
) -> list[Sample]:
    """Select target_count samples for one domain with optional source mixing and topic stratification."""
    if target_count <= 0 or not samples:
        return []
    if len(samples) <= target_count:
        return sorted(samples, key=lambda s: s.quality_score, reverse=True)

    rng = random.Random(seed)
    if not source_quotas:
        return _stratified_select_pool(
            samples, target_count, max_topic_share, diversity_band_ratio, rng
        )

    by_source: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        by_source[sample.source].append(sample)

    # Allocate targets respecting desired shares while auto-rebalancing any shortfall
    source_targets: dict[str, int] = {}
    remaining = target_count
    ordered_sources = list(source_quotas.keys())
    for src in ordered_sources:
        avail = len(by_source.get(src, ()))
        want = int(round(target_count * source_quotas[src]))
        take = min(avail, want, remaining)
        source_targets[src] = take
        remaining -= take

    if remaining > 0:
        for src in ordered_sources + [s for s in by_source if s not in source_targets]:
            if remaining <= 0:
                break
            avail = len(by_source.get(src, ()))
            already = source_targets.get(src, 0)
            extra = min(avail - already, remaining)
            if extra > 0:
                source_targets[src] = already + extra
                remaining -= extra

    combined: list[Sample] = []
    for src, count in source_targets.items():
        if count > 0 and src in by_source:
            combined.extend(
                _stratified_select_pool(
                    by_source[src], count, max_topic_share, diversity_band_ratio, rng
                )
            )
    return combined[:target_count]


def balance_and_split(
    cyber_samples: list[Sample],
    python_samples: list[Sample],
    target_per_domain: int,
    val_ratio: float = 0.02,
    seed: int = 3407,
    max_topic_share: float = 0.25,
    diversity_band_ratio: float = 0.15,
    python_source_quotas: dict[str, float] | None = None,
) -> tuple[list[Sample], list[Sample]]:
    """Enforce exact 50/50 domain balance via stratified down-selection and train/val split."""
    n = min(target_per_domain, len(cyber_samples), len(python_samples))
    if n <= 0:
        return [], []

    cyber_slice = (
        stratified_select_domain(
            cyber_samples,
            target_count=n,
            max_topic_share=max_topic_share,
            diversity_band_ratio=diversity_band_ratio,
            seed=seed,
        )
        if len(cyber_samples) > n
        else list(cyber_samples)
    )
    python_slice = (
        stratified_select_domain(
            python_samples,
            target_count=n,
            max_topic_share=max_topic_share,
            diversity_band_ratio=diversity_band_ratio,
            seed=seed,
            source_quotas=python_source_quotas,
        )
        if len(python_samples) > n
        else list(python_samples)
    )

    rng = random.Random(seed)
    train: list[Sample] = []
    val: list[Sample] = []

    for domain_slice in (cyber_slice, python_slice):
        target_val = int(round(n * val_ratio)) if val_ratio > 0 else 0
        if target_val == 0:
            train.extend(domain_slice)
            continue

        by_topic: dict[str, list[Sample]] = defaultdict(list)
        for sample in domain_slice:
            by_topic[sample.topic or "general"].append(sample)

        val_indices_by_topic: dict[str, set[int]] = {}
        assigned_val = 0

        # Allocate validation samples proportionally per topic stratum
        for topic, group in sorted(by_topic.items()):
            shuffled_idx = list(range(len(group)))
            rng.shuffle(shuffled_idx)
            k = int(round(len(group) * val_ratio))
            if k == 0 and len(group) >= 20 and assigned_val < target_val:
                k = 1
            k = min(k, max(0, len(group) - 1), target_val - assigned_val)
            val_indices_by_topic[topic] = set(shuffled_idx[:k])
            assigned_val += k

        # Top up or trim exact target_val across topic groups
        if assigned_val < target_val:
            for topic, group in sorted(
                by_topic.items(), key=lambda kv: len(kv[1]), reverse=True
            ):
                if assigned_val >= target_val:
                    break
                chosen = val_indices_by_topic[topic]
                for idx in range(len(group)):
                    if idx not in chosen and len(group) - len(chosen) > 1:
                        chosen.add(idx)
                        assigned_val += 1
                        if assigned_val >= target_val:
                            break

        for topic, group in by_topic.items():
            chosen = val_indices_by_topic[topic]
            for idx, sample in enumerate(group):
                if idx in chosen:
                    val.append(sample)
                else:
                    train.append(sample)

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val
