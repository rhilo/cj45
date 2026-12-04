"""Deterministic exact and SimHash LSH near-deduplication preserving highest-scored samples."""

from __future__ import annotations

from collections import Counter
import hashlib
import re

from cyberllm.preprocess.schema import Sample

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_for_hash(text: str) -> str:
    """Lowercase and collapse non-alphanumeric sequences to single spaces."""
    return _NON_ALNUM_RE.sub(" ", text.lower()).strip()


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _blake2b_64(feature: str) -> int:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def compute_simhash64(text: str) -> int:
    """Compute a deterministic 64-bit SimHash over normalized word 3-grams."""
    norm = normalize_for_hash(text)
    if not norm:
        return 0

    words = norm.split()
    if len(words) >= 3:
        features = [" ".join(words[i : i + 3]) for i in range(len(words) - 2)]
    elif len(words) == 2:
        features = [f"{words[0]} {words[1]}", words[0], words[1]]
    else:
        word = words[0]
        features = [word[i : i + 4] for i in range(max(1, len(word) - 3))]

    weights = [0] * 64
    for feat, freq in Counter(features).items():
        h = _blake2b_64(feat)
        for bit in range(64):
            if (h >> bit) & 1:
                weights[bit] += freq
            else:
                weights[bit] -= freq

    fingerprint = 0
    for bit, weight in enumerate(weights):
        if weight > 0:
            fingerprint |= 1 << bit
    return fingerprint


def hamming_distance(a: int, b: int) -> int:
    """Return Hamming distance between two 64-bit integer fingerprints."""
    return (a ^ b).bit_count()


def _lsh_bands(fp: int) -> tuple[tuple[int, int], ...]:
    return (
        (0, fp & 0xFFFF),
        (1, (fp >> 16) & 0xFFFF),
        (2, (fp >> 32) & 0xFFFF),
        (3, (fp >> 48) & 0xFFFF),
    )


def _is_lsh_duplicate(
    fp: int,
    accepted_fps: list[int],
    buckets: dict[tuple[int, int], list[int]],
    max_hamming: int,
) -> bool:
    candidates: set[int] = set()
    for band in _lsh_bands(fp):
        for idx in buckets.get(band, ()):
            candidates.add(idx)

    for idx in candidates:
        if hamming_distance(fp, accepted_fps[idx]) <= max_hamming:
            return True
    return False


def _register_lsh(
    fp: int,
    accepted_fps: list[int],
    buckets: dict[tuple[int, int], list[int]],
) -> None:
    idx = len(accepted_fps)
    accepted_fps.append(fp)
    for band in _lsh_bands(fp):
        buckets.setdefault(band, []).append(idx)


def deduplicate_samples(
    samples: list[Sample], max_hamming: int = 3
) -> tuple[list[Sample], dict[str, int]]:
    """Deduplicate samples sorted by quality_score descending so elite exemplars survive."""
    ranked = sorted(samples, key=lambda s: s.quality_score, reverse=True)

    seen_prompts: set[str] = set()
    seen_assistants: set[str] = set()

    combined_fps: list[int] = []
    combined_buckets: dict[tuple[int, int], list[int]] = {}
    prompt_fps: list[int] = []
    prompt_buckets: dict[tuple[int, int], list[int]] = {}

    kept: list[Sample] = []
    stats = {
        "input_count": len(ranked),
        "exact_prompt_dropped": 0,
        "exact_assistant_dropped": 0,
        "near_dup_dropped": 0,
        "kept_count": 0,
    }

    for sample in ranked:
        all_user = " ".join(u for u, _ in sample.all_turns())
        all_assistant = " ".join(a for _, a in sample.all_turns())

        norm_prompt = normalize_for_hash(all_user)
        norm_assistant = normalize_for_hash(all_assistant)

        prompt_hash = _sha256_hex(norm_prompt)
        if prompt_hash in seen_prompts:
            stats["exact_prompt_dropped"] += 1
            continue

        assistant_hash = _sha256_hex(norm_assistant)
        if assistant_hash in seen_assistants:
            stats["exact_assistant_dropped"] += 1
            continue

        combined_text = f"{norm_prompt} {norm_assistant[:1500]}"
        combined_fp = compute_simhash64(combined_text)
        if _is_lsh_duplicate(combined_fp, combined_fps, combined_buckets, max_hamming):
            stats["near_dup_dropped"] += 1
            continue

        prompt_words = norm_prompt.split()
        prompt_fp: int | None = None
        if len(prompt_words) >= 12:
            prompt_fp = compute_simhash64(norm_prompt)
            if _is_lsh_duplicate(prompt_fp, prompt_fps, prompt_buckets, max_hamming):
                stats["near_dup_dropped"] += 1
                continue

        seen_prompts.add(prompt_hash)
        seen_assistants.add(assistant_hash)
        _register_lsh(combined_fp, combined_fps, combined_buckets)
        if prompt_fp is not None:
            _register_lsh(prompt_fp, prompt_fps, prompt_buckets)
        kept.append(sample)

    stats["kept_count"] = len(kept)
    return kept, stats
