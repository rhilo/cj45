"""Dataset loaders and schema normalizers for Cybersec and Python sources."""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any, Iterator

from cyberllm.preprocess.schema import PipelineConfig, Sample

_USER_ROLES = {"user", "human", "prompter"}
_ASSISTANT_ROLES = {"assistant", "gpt", "model", "bot", "response"}
_SYSTEM_ROLES = {"system", "developer"}

_SINGLE_TURN_KEY_PAIRS: tuple[tuple[str, str], ...] = (
    ("instruction", "output"),
    ("prompt", "response"),
    ("question", "answer"),
    ("user", "assistant"),
    ("query", "response"),
    ("input", "output"),
    ("problem", "solution"),
)

_CHATML_BLOCK_RE = re.compile(
    r"<\|im_start\|>\s*(system|user|assistant)\s*\n(.*?)(?:<\|im_end\|>|$)",
    re.DOTALL | re.IGNORECASE,
)
_ALPACA_TEXT_RE = re.compile(
    r"###\s*Instruction:\s*(.*?)\s*(?:###\s*Input:\s*(.*?)\s*)?###\s*Response:\s*(.*)",
    re.DOTALL | re.IGNORECASE,
)


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _extract_hint_metadata(row: dict[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for key in ("category", "domain", "subdomain", "topic", "source", "id"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            meta[key] = val.strip()
    return meta


def _extract_turn_pairs(items: Any) -> list[tuple[str, str]]:
    """Extract alternating (user, assistant) pairs while stripping system turns."""
    if not isinstance(items, list):
        return []

    pairs: list[tuple[str, str]] = []
    pending_user: list[str] = []

    for msg in items:
        if not isinstance(msg, dict):
            continue
        role_raw = msg.get("role") if msg.get("role") is not None else msg.get("from")
        content_raw = msg.get("content") if msg.get("content") is not None else msg.get("value")
        role = _clean_text(role_raw).lower()
        content = _clean_text(content_raw)
        if not content or role in _SYSTEM_ROLES:
            continue
        if role in _USER_ROLES:
            pending_user.append(content)
        elif role in _ASSISTANT_ROLES:
            if pending_user:
                pairs.append(("\n\n".join(pending_user), content))
                pending_user.clear()

    return pairs


def _extract_from_formatted_text(text: str) -> list[tuple[str, str]]:
    """Parse pre-formatted ChatML or Alpaca strings stored in a 'text' column."""
    if "<|im_start|>" in text:
        items = [
            {"role": m.group(1).lower(), "content": m.group(2).strip()}
            for m in _CHATML_BLOCK_RE.finditer(text)
        ]
        pairs = _extract_turn_pairs(items)
        if pairs:
            return pairs
    m_alpaca = _ALPACA_TEXT_RE.search(text)
    if m_alpaca:
        inst = _clean_text(m_alpaca.group(1))
        inp = _clean_text(m_alpaca.group(2))
        resp = _clean_text(m_alpaca.group(3))
        if inst and resp:
            user = f"{inst}\n\n{inp}" if inp else inst
            return [(user, resp)]
    return []


def normalize_cybersec_record(row: dict[str, Any]) -> Sample | None:
    """Normalize any supported Vyber07/cyber-security record layout into a Sample."""
    if not isinstance(row, dict):
        return None

    turns: list[tuple[str, str]] = []
    for key in ("messages", "conversations"):
        if key in row and row[key]:
            turns = _extract_turn_pairs(row[key])
            if turns:
                break

    if not turns:
        for u_key, a_key in _SINGLE_TURN_KEY_PAIRS:
            u_text = _clean_text(row.get(u_key))
            a_text = _clean_text(row.get(a_key))
            if u_text and a_text:
                if u_key == "instruction":
                    extra_in = _clean_text(row.get("input"))
                    if extra_in:
                        u_text = f"{u_text}\n\n{extra_in}"
                turns = [(u_text, a_text)]
                break

    if not turns:
        raw_text = _clean_text(row.get("text"))
        if raw_text:
            turns = _extract_from_formatted_text(raw_text)

    if not turns:
        return None

    return Sample(
        user=turns[0][0],
        assistant=turns[0][1],
        domain="cybersec",
        source="vyber_cybersec",
        turns=turns,
        metadata=_extract_hint_metadata(row),
    )


def normalize_magicoder_record(
    row: dict[str, Any], target_lang: str = "python"
) -> Sample | None:
    """Normalize Magicoder-OSS-Instruct-75K rows filtered strictly to target_lang."""
    if not isinstance(row, dict):
        return None
    lang = _clean_text(row.get("lang")).lower()
    if lang != target_lang.lower():
        return None

    user = _clean_text(row.get("problem"))
    assistant = _clean_text(row.get("solution"))
    if not user or not assistant:
        return None

    return Sample(
        user=user,
        assistant=assistant,
        domain="python",
        source="magicoder_python",
        turns=[(user, assistant)],
        metadata={"lang": lang},
    )


def normalize_python_alpaca_record(row: dict[str, Any]) -> Sample | None:
    """Normalize Vezora/Tested-143k-Python-Alpaca rows into Samples."""
    if not isinstance(row, dict):
        return None

    instruction = _clean_text(row.get("instruction"))
    extra_in = _clean_text(row.get("input"))
    assistant = _clean_text(row.get("output"))
    if not instruction or not assistant:
        return None

    user = f"{instruction}\n\n{extra_in}" if extra_in else instruction
    return Sample(
        user=user,
        assistant=assistant,
        domain="python",
        source="tested_python_alpaca",
        turns=[(user, assistant)],
    )


def _load_hf_split(dataset_id: str, split: str) -> Any:
    """Lazy-load a Hugging Face dataset split with clear auth/split error guidance."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required to download Hugging Face datasets. "
            "Install project dependencies or run scripts/setup_runpod.sh."
        ) from exc

    try:
        return load_dataset(dataset_id, split=split)
    except Exception as exc:
        msg = str(exc)
        if any(tok in msg.lower() for tok in ("gated", "401", "403", "token", "authenticated")):
            raise RuntimeError(
                f"Failed to load gated/protected dataset '{dataset_id}' (split='{split}'). "
                "Ensure you accepted the dataset terms on Hugging Face and set HF_TOKEN "
                "or ran `huggingface-cli login`."
            ) from exc
        raise RuntimeError(
            f"Failed to load dataset '{dataset_id}' with split='{split}': {msg}"
        ) from exc


def normalize_source_rows(
    rows: Any,
    normalizer: Any,
    dataset_id: str,
    split: str,
    max_rows_per_source: int | None = None,
) -> tuple[list[Sample], int, int]:
    """Normalize rows from one source and fail loudly if non-empty input yields 0 Samples."""
    samples: list[Sample] = []
    raw_count = 0
    first_row_keys: list[str] | None = None

    for idx, row in enumerate(rows):
        if max_rows_per_source is not None and idx >= max_rows_per_source:
            break
        raw_count += 1
        if first_row_keys is None and isinstance(row, dict):
            first_row_keys = sorted(str(k) for k in row.keys())
        sample = normalizer(row)
        if sample is not None:
            samples.append(sample)

    if raw_count > 0 and not samples:
        raise RuntimeError(
            f"Dataset '{dataset_id}' (split='{split}') yielded 0 normalized samples out of "
            f"{raw_count} rows. First row keys={first_row_keys}. Schema may have changed."
        )
    return samples, raw_count, len(samples)


def _iter_hf_jsonl_files(dataset_id: str, data_files: list[str]) -> Iterator[dict[str, Any]]:
    """Download explicit JSON/JSONL files via huggingface_hub and stream rows without PyArrow schema clashes."""
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The 'huggingface_hub' package is required to download dataset files."
        ) from exc

    for fname in data_files:
        t0 = time.time()
        print(f"[load] Downloading {dataset_id}/{fname}...", flush=True)
        try:
            local_path = Path(
                hf_hub_download(repo_id=dataset_id, filename=fname, repo_type="dataset")
            )
        except Exception as exc:
            msg = str(exc)
            if any(tok in msg.lower() for tok in ("gated", "401", "403", "token", "authenticated")):
                raise RuntimeError(
                    f"Failed to download gated file '{fname}' from '{dataset_id}'. "
                    "Accept the dataset terms on Hugging Face and save HF_TOKEN in Tab 2 (Setup)."
                ) from exc
            raise RuntimeError(
                f"Failed to download '{fname}' from '{dataset_id}': {msg}"
            ) from exc

        size_mb = local_path.stat().st_size / (1024.0 * 1024.0)
        print(
            f"[load] Ready {fname} ({size_mb:.1f} MB in {time.time() - t0:.1f}s), parsing rows...",
            flush=True,
        )
        file_rows = 0
        if local_path.suffix.lower() == ".jsonl":
            with local_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        obj = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        file_rows += 1
                        yield obj
        else:
            try:
                payload = json.loads(local_path.read_text(encoding="utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            if isinstance(payload, list):
                for obj in payload:
                    if isinstance(obj, dict):
                        file_rows += 1
                        yield obj
            elif isinstance(payload, dict):
                file_rows += 1
                yield payload
        print(f"[load] Parsed {file_rows:,} raw rows from {fname}.", flush=True)


def load_raw_datasets(
    config: PipelineConfig,
    max_rows_per_source: int | None = None,
) -> tuple[list[Sample], list[Sample], dict[str, int]]:
    """Load and normalize Cybersec and Python datasets from Hugging Face."""
    if config.cybersec_data_files:
        cyber_rows: Any = _iter_hf_jsonl_files(
            config.cybersec_dataset_id, config.cybersec_data_files
        )
        cyber_split_label = ",".join(config.cybersec_data_files)
    else:
        print(f"[load] Loading {config.cybersec_dataset_id} ({config.cybersec_split})...", flush=True)
        cyber_rows = _load_hf_split(config.cybersec_dataset_id, config.cybersec_split)
        cyber_split_label = config.cybersec_split

    cyber_samples, cyber_raw, cyber_norm = normalize_source_rows(
        cyber_rows,
        normalize_cybersec_record,
        dataset_id=config.cybersec_dataset_id,
        split=cyber_split_label,
        max_rows_per_source=max_rows_per_source,
    )
    print(f"[load] Cybersec normalized: {cyber_norm:,} / {cyber_raw:,} rows.", flush=True)

    print(f"[load] Loading {config.magicoder_dataset_id} ({config.magicoder_split})...", flush=True)
    magi_ds = _load_hf_split(config.magicoder_dataset_id, config.magicoder_split)
    magi_samples, magi_raw, magi_norm = normalize_source_rows(
        magi_ds,
        lambda row: normalize_magicoder_record(row, target_lang=config.magicoder_lang),
        dataset_id=config.magicoder_dataset_id,
        split=config.magicoder_split,
        max_rows_per_source=max_rows_per_source,
    )
    print(f"[load] Magicoder Python normalized: {magi_norm:,} / {magi_raw:,} rows.", flush=True)

    print(f"[load] Loading {config.python_alpaca_dataset_id} ({config.python_alpaca_split})...", flush=True)
    alpaca_ds = _load_hf_split(config.python_alpaca_dataset_id, config.python_alpaca_split)
    alpaca_samples, alpaca_raw, alpaca_norm = normalize_source_rows(
        alpaca_ds,
        normalize_python_alpaca_record,
        dataset_id=config.python_alpaca_dataset_id,
        split=config.python_alpaca_split,
        max_rows_per_source=max_rows_per_source,
    )
    print(f"[load] Python-Alpaca normalized: {alpaca_norm:,} / {alpaca_raw:,} rows.", flush=True)

    raw_counts: dict[str, int] = {
        "cybersec_raw": cyber_raw,
        "cybersec_normalized": cyber_norm,
        "magicoder_raw": magi_raw,
        "magicoder_python_normalized": magi_norm,
        "python_alpaca_raw": alpaca_raw,
        "python_alpaca_normalized": alpaca_norm,
    }
    return cyber_samples, magi_samples + alpaca_samples, raw_counts
