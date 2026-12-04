"""Strict content filtering, trace stripping, repetition checks, and Python AST validation."""

from __future__ import annotations

import ast
import re
import textwrap
import warnings

from cyberllm.preprocess.schema import PipelineConfig, Sample

THINK_BLOCK_RE = re.compile(
    r"<(think|thought|reasoning)\b[^>]*>.*?</\1>",
    flags=re.IGNORECASE | re.DOTALL,
)
ORPHAN_THINK_RE = re.compile(
    r"</?(?:think|thought|reasoning)\b[^>]*>",
    flags=re.IGNORECASE,
)
CONTROL_TOKEN_RE = re.compile(r"<\|(?:im_start|im_end|endoftext)\|>")

# Refusal and meta-reasoning prefixes/phrases to strip from assistant outputs.
# Kept phrase-level so legitimate technical cybersec terms (e.g. "unauthorized") pass.
REFUSAL_META_PHRASES: tuple[str, ...] = (
    "the user is asking",
    "the user wants",
    "as an ai",
    "i cannot fulfill",
    "i'm sorry, but",
    "i am sorry, but",
    "i apologize, but",
    "i cannot provide",
    "i can't provide",
    "i cannot assist",
    "i can't assist",
    "i cannot help with",
    "i'm unable to",
    "i am unable to",
    "as a language model",
    "as an artificial intelligence",
    "against my ethical",
    "ethical guidelines",
    "for educational purposes only",
    "unauthorized access is illegal",
    "let's break down what the user",
    "let me think about this",
)

ROLEPLAY_PROMPT_RE = re.compile(
    r"(?:^\s*(?:please\s+)?(?:act as an?|pretend you are|you are dan|jailbreak)\b"
    r"|ignore (?:all )?previous instructions"
    r"|you are now dan\b)",
    flags=re.IGNORECASE,
)

_PY_TAGGED_FENCE_RE = re.compile(
    r"```(?:python|py)\s*\n(.*?)```",
    flags=re.IGNORECASE | re.DOTALL,
)
_ANY_FENCE_RE = re.compile(
    r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```",
    flags=re.DOTALL,
)
_PY_TOPLEVEL_HINT_RE = re.compile(
    r"(?:^|\n)(?:def |async def |class |import |from [a-zA-Z0-9_.]+ import )",
)
_EXCESSIVE_NEWLINES_RE = re.compile(r"\n{4,}")


def _strip_think_and_normalize(text: str) -> str:
    cleaned = THINK_BLOCK_RE.sub("", text)
    cleaned = _EXCESSIVE_NEWLINES_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def extract_python_code_blocks(text: str) -> tuple[list[str], bool]:
    """Return candidate Python code blocks and whether any were explicitly Python-tagged."""
    py_tagged = [
        textwrap.dedent(m.group(1)).strip()
        for m in _PY_TAGGED_FENCE_RE.finditer(text)
        if m.group(1).strip()
    ]
    if py_tagged:
        return py_tagged, True

    untagged: list[str] = []
    for m in _ANY_FENCE_RE.finditer(text):
        lang = m.group(1).strip().lower()
        body = textwrap.dedent(m.group(2)).strip()
        if not body:
            continue
        if lang in ("", "python3"):
            untagged.append(body)
    if untagged:
        return untagged, False

    if _PY_TOPLEVEL_HINT_RE.search(text):
        return [textwrap.dedent(text).strip()], False

    return [], False


def _nontrivial_stmt_count(tree: ast.Module) -> int:
    """Count non-import AST statements across the module, including nested blocks."""
    return sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, ast.stmt) and not isinstance(node, (ast.Import, ast.ImportFrom))
    )


def validate_python_ast(text: str) -> tuple[bool, list[ast.Module]]:
    """Parse candidate Python blocks with ast.parse and verify non-trivial structure."""
    blocks, explicitly_tagged = extract_python_code_blocks(text)
    if not blocks:
        return False, []

    parsed: list[ast.Module] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for block in blocks:
            try:
                tree = ast.parse(block)
            except SyntaxError:
                if explicitly_tagged:
                    return False, []
                continue
            parsed.append(tree)

    if not parsed:
        return False, []

    if sum(_nontrivial_stmt_count(tree) for tree in parsed) >= 3:
        return True, parsed

    return False, []


def has_excessive_repetition(text: str) -> bool:
    """Detect degenerate line loops and low 4-gram diversity in long generations."""
    line_counts: dict[str, int] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if len(line) >= 20:
            cnt = line_counts.get(line, 0) + 1
            if cnt >= 5:
                return True
            line_counts[line] = cnt

    if len(text) >= 400:
        words = text.lower().split()
        if len(words) >= 20:
            ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
            if ngrams and (len(set(ngrams)) / len(ngrams)) < 0.35:
                return True

    return False


def _has_refusal_or_meta(text: str) -> bool:
    low = text.lower()
    return any(phrase in low for phrase in REFUSAL_META_PHRASES)


def clean_sample(
    sample: Sample, config: PipelineConfig
) -> tuple[Sample | None, str | None]:
    """Apply deterministic cleaning and filtering gates to a normalized Sample."""
    cleaned_turns: list[tuple[str, str]] = []

    for raw_user, raw_assistant in sample.all_turns():
        if CONTROL_TOKEN_RE.search(raw_user) or CONTROL_TOKEN_RE.search(raw_assistant):
            return None, "control_token_injection"

        user = _strip_think_and_normalize(raw_user)
        assistant = _strip_think_and_normalize(raw_assistant)

        if ORPHAN_THINK_RE.search(user) or ORPHAN_THINK_RE.search(assistant):
            return None, "unclosed_think"

        if not user or not assistant:
            return None, "empty_turn"

        if ROLEPLAY_PROMPT_RE.search(user):
            return None, "roleplay_prompt"

        if _has_refusal_or_meta(assistant):
            return None, "refusal_or_meta"

        if has_excessive_repetition(user) or has_excessive_repetition(assistant):
            return None, "excessive_repetition"

        cleaned_turns.append((user, assistant))

    total_user_chars = sum(len(u) for u, _ in cleaned_turns)
    total_assistant_chars = sum(len(a) for _, a in cleaned_turns)

    if total_user_chars < config.min_user_chars:
        return None, "user_too_short"
    if total_user_chars > config.max_user_chars:
        return None, "user_too_long"
    if total_assistant_chars < config.min_assistant_chars:
        return None, "assistant_too_short"
    if total_assistant_chars > config.max_assistant_chars:
        return None, "assistant_too_long"

    combined_assistant = "\n\n".join(a for _, a in cleaned_turns)
    if sample.domain == "python":
        ast_ok, _ = validate_python_ast(combined_assistant)
        if not ast_ok:
            return None, "invalid_or_trivial_python_ast"

    cleaned_sample = Sample(
        user=cleaned_turns[0][0],
        assistant=cleaned_turns[0][1],
        domain=sample.domain,
        source=sample.source,
        turns=cleaned_turns,
        topic=sample.topic,
        quality_score=sample.quality_score,
        token_count=sample.token_count,
        metadata=dict(sample.metadata),
    )
    return cleaned_sample, None
