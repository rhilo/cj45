"""Core schemas and configuration objects for dataset preprocessing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class Turn:
    """Single conversational turn."""

    role: str
    content: str


@dataclass(slots=True)
class Sample:
    """Normalized training example across domains and sources."""

    user: str
    assistant: str
    domain: str
    source: str
    turns: list[tuple[str, str]] | None = None
    topic: str = "general"
    quality_score: float = 0.0
    token_count: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def all_turns(self) -> list[tuple[str, str]]:
        """Return ordered (user, assistant) pairs for this sample."""
        if self.turns:
            return self.turns
        return [(self.user, self.assistant)]


def _parse_scalar(raw: str) -> Any:
    """Parse a scalar or inline-list YAML value without external dependencies."""
    val = raw.strip()
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in inner.split(",")]
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in {"null", "none", "~"}:
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _minimal_yaml_load(text: str) -> dict[str, Any]:
    """Minimal stdlib YAML mapping parser for simple/nested configuration files."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        # Strip inline comments only outside quotes
        if "#" in stripped and not (stripped.startswith('"') or stripped.startswith("'")):
            in_quote = False
            quote_char = ""
            cut = None
            for idx, ch in enumerate(stripped):
                if ch in ('"', "'") and (idx == 0 or stripped[idx - 1] != "\\"):
                    if not in_quote:
                        in_quote = True
                        quote_char = ch
                    elif quote_char == ch:
                        in_quote = False
                elif ch == "#" and not in_quote and (idx == 0 or stripped[idx - 1].isspace()):
                    cut = idx
                    break
            if cut is not None:
                stripped = stripped[:cut].strip()
        if ":" not in stripped:
            continue
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if not rest:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(rest)

    return root


@dataclass(slots=True)
class PipelineConfig:
    """Configuration for preprocessing, scoring, deduplication, and export."""

    model_name: str = "Qwen/Qwen3.5-2B-Base"
    max_seq_length: int = 4096
    target_per_domain: int = 30000
    magicoder_python_share: float = 0.68
    val_ratio: float = 0.02
    seed: int = 3407
    simhash_max_hamming: int = 3
    diversity_band_ratio: float = 0.15
    max_topic_share: float = 0.25
    oversample_factor_for_tokenizer: float = 1.20
    min_user_chars: int = 15
    max_user_chars: int = 6000
    min_assistant_chars: int = 60
    max_assistant_chars: int = 14000
    output_dir: str = "data/cyberllm_qwen35_2b"

    cybersec_dataset_id: str = "Vyber07/cyber-security"
    cybersec_split: str = "test"
    cybersec_data_files: list[str] = field(
        default_factory=lambda: [
            "220426-CyberSec-Dataset_escaped.jsonl",
            "vulnerability-intelligence/Cybersecurity-ShareGPT.jsonl",
            "code_train_no_reasoning.jsonl",
        ]
    )
    magicoder_dataset_id: str = "ise-uiuc/Magicoder-OSS-Instruct-75K"
    magicoder_split: str = "train"
    magicoder_lang: str = "python"
    python_alpaca_dataset_id: str = "Vezora/Tested-143k-Python-Alpaca"
    python_alpaca_split: str = "train"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        """Load PipelineConfig from a YAML file, falling back to stdlib if PyYAML is absent."""
        text = Path(path).read_text(encoding="utf-8")
        try:
            import yaml  # type: ignore

            raw = yaml.safe_load(text) or {}
        except ImportError:
            raw = _minimal_yaml_load(text)

        datasets_cfg = raw.get("datasets", {}) or {}
        cyber_cfg = datasets_cfg.get("cybersec", {}) or {}
        magi_cfg = datasets_cfg.get("magicoder", {}) or {}
        alpaca_cfg = datasets_cfg.get("python_alpaca", {}) or {}

        defaults = cls()
        return cls(
            model_name=str(raw.get("model_name", defaults.model_name)),
            max_seq_length=int(raw.get("max_seq_length", defaults.max_seq_length)),
            target_per_domain=int(raw.get("target_per_domain", defaults.target_per_domain)),
            magicoder_python_share=float(raw.get("magicoder_python_share", defaults.magicoder_python_share)),
            val_ratio=float(raw.get("val_ratio", defaults.val_ratio)),
            seed=int(raw.get("seed", defaults.seed)),
            simhash_max_hamming=int(raw.get("simhash_max_hamming", defaults.simhash_max_hamming)),
            diversity_band_ratio=float(raw.get("diversity_band_ratio", defaults.diversity_band_ratio)),
            max_topic_share=float(raw.get("max_topic_share", defaults.max_topic_share)),
            oversample_factor_for_tokenizer=float(
                raw.get("oversample_factor_for_tokenizer", defaults.oversample_factor_for_tokenizer)
            ),
            min_user_chars=int(raw.get("min_user_chars", defaults.min_user_chars)),
            max_user_chars=int(raw.get("max_user_chars", defaults.max_user_chars)),
            min_assistant_chars=int(raw.get("min_assistant_chars", defaults.min_assistant_chars)),
            max_assistant_chars=int(raw.get("max_assistant_chars", defaults.max_assistant_chars)),
            output_dir=str(raw.get("output_dir", defaults.output_dir)),
            cybersec_dataset_id=str(cyber_cfg.get("id", defaults.cybersec_dataset_id)),
            cybersec_split=str(cyber_cfg.get("split", defaults.cybersec_split)),
            cybersec_data_files=[
                str(f) for f in cyber_cfg.get("data_files", defaults.cybersec_data_files)
            ],
            magicoder_dataset_id=str(magi_cfg.get("id", defaults.magicoder_dataset_id)),
            magicoder_split=str(magi_cfg.get("split", defaults.magicoder_split)),
            magicoder_lang=str(magi_cfg.get("lang", defaults.magicoder_lang)),
            python_alpaca_dataset_id=str(alpaca_cfg.get("id", defaults.python_alpaca_dataset_id)),
            python_alpaca_split=str(alpaca_cfg.get("split", defaults.python_alpaca_split)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dict."""
        return asdict(self)

    def to_yaml_dict(self) -> dict[str, Any]:
        """Serialize configuration matching configs/dataset_config.yaml structure."""
        return {
            "model_name": self.model_name,
            "max_seq_length": int(self.max_seq_length),
            "target_per_domain": int(self.target_per_domain),
            "magicoder_python_share": float(self.magicoder_python_share),
            "val_ratio": float(self.val_ratio),
            "seed": int(self.seed),
            "simhash_max_hamming": int(self.simhash_max_hamming),
            "diversity_band_ratio": float(self.diversity_band_ratio),
            "max_topic_share": float(self.max_topic_share),
            "oversample_factor_for_tokenizer": float(self.oversample_factor_for_tokenizer),
            "min_user_chars": int(self.min_user_chars),
            "max_user_chars": int(self.max_user_chars),
            "min_assistant_chars": int(self.min_assistant_chars),
            "max_assistant_chars": int(self.max_assistant_chars),
            "output_dir": self.output_dir,
            "datasets": {
                "cybersec": {
                    "id": self.cybersec_dataset_id,
                    "split": self.cybersec_split,
                    "data_files": list(self.cybersec_data_files),
                },
                "magicoder": {
                    "id": self.magicoder_dataset_id,
                    "split": self.magicoder_split,
                    "lang": self.magicoder_lang,
                },
                "python_alpaca": {
                    "id": self.python_alpaca_dataset_id,
                    "split": self.python_alpaca_split,
                },
            },
        }

    def to_yaml(self, path: str | Path) -> Path:
        """Persist configuration to YAML with PyYAML or deterministic stdlib fallback."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_yaml_dict()
        try:
            import yaml  # type: ignore

            rendered = yaml.safe_dump(payload, sort_keys=False)
        except ImportError:
            rendered = _dump_simple_yaml(payload)
        out_path.write_text(rendered, encoding="utf-8")
        return out_path


def _format_yaml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if val is None:
        return "null"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, list):
        inner = ", ".join(_format_yaml_value(v) for v in val)
        return f"[{inner}]"
    escaped = str(val).replace('"', '\\"')
    return f'"{escaped}"'


def _dump_simple_yaml(data: dict[str, Any], indent: int = 0) -> str:
    lines: list[str] = []
    prefix = " " * indent
    for key, value in data.items():
        if isinstance(value, dict):
            lines.append(f"{prefix}{key}:")
            lines.append(_dump_simple_yaml(value, indent=indent + 2).rstrip("\n"))
        else:
            lines.append(f"{prefix}{key}: {_format_yaml_value(value)}")
    return "\n".join(lines) + "\n"


@dataclass
class FilterStats:
    """Structured telemetry across every stage of the preprocessing pipeline."""

    raw_counts: dict[str, int] = field(default_factory=dict)
    cleaned_counts: dict[str, int] = field(default_factory=dict)
    drop_reasons: dict[str, dict[str, int]] = field(default_factory=dict)
    dedup_stats: dict[str, dict[str, int]] = field(default_factory=dict)
    tokenizer_overflow_dropped: int = 0
    final_train_counts: dict[str, int] = field(default_factory=dict)
    final_val_counts: dict[str, int] = field(default_factory=dict)
    topic_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    score_percentiles: dict[str, dict[str, float]] = field(default_factory=dict)
    token_stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize telemetry to a JSON-compatible dictionary."""
        return asdict(self)
