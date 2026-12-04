"""End-to-end pod contract tests verifying train, eval, export, tokenizer, Jinja2, and killpg locally."""

from __future__ import annotations

import builtins
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from cyberllm.hardware.gpu import parse_nvidia_smi_csv  # noqa: E402
from cyberllm.preprocess.formatting import (  # noqa: E402
    IM_END,
    IM_START,
    audit_and_filter_with_tokenizer,
    format_messages,
    format_qwen_chatml,
)
from cyberllm.preprocess.schema import Sample  # noqa: E402
from cyberllm.train.config import TrainConfig  # noqa: E402
from cyberllm.train.evaluate import evaluate_checkpoint  # noqa: E402
from cyberllm.train.export import export_gguf  # noqa: E402
from cyberllm.train.metrics import MetricsLogReader  # noqa: E402
from cyberllm.train.trainer import (  # noqa: E402
    MINIMAL_CHATML_TEMPLATE,
    train_bf16_lora,
)
from cyberllm.tui.jobs import JobManager, is_pid_alive  # noqa: E402


class _FakeTensor:
    def __init__(self, rows: list[list[int]]) -> None:
        self._rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def to(self, device: str) -> "_FakeTensor":
        return self

    def __getitem__(self, idx: int) -> "_FakeRow":
        return _FakeRow(self._rows[idx])


class _FakeRow:
    def __init__(self, vals: list[int]) -> None:
        self._vals = vals

    def __getitem__(self, sl: slice) -> "_FakeRow":
        return _FakeRow(self._vals[sl])

    def tolist(self) -> list[int]:
        return list(self._vals)


class _FakeEncoding(dict):
    def to(self, device: str) -> "_FakeEncoding":
        return self


class _FakeLinear:
    def __init__(self) -> None:
        self.in_features = 64
        self.out_features = 64


class _FakeTokenizer:
    def __init__(self, atomic: bool = True) -> None:
        self.atomic = atomic
        self.eos_token = "<|endoftext|>"
        self.pad_token = None
        self.pad_token_id = 248044
        self.eos_token_id = 248044
        self.chat_template = "stale_base_template_with_<think>"
        self.saved_dirs: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == IM_START:
            return [248045] if self.atomic else [10, 11]
        if text == IM_END:
            return [248046] if self.atomic else [12, 13]
        if text == "<|endoftext|>":
            return [248044]
        return [100 + (i % 50) for i in range(max(1, len(text.split())))]

    def __call__(
        self,
        texts: str | list[str],
        return_tensors: str | None = None,
        add_special_tokens: bool = False,
        truncation: bool = False,
        padding: bool = False,
    ) -> Any:
        if isinstance(texts, str):
            ids = self.encode(texts, add_special_tokens=add_special_tokens)
            return _FakeEncoding({"input_ids": _FakeTensor([ids])})
        return {"input_ids": [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]}

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        # Return realistic valid Python or Cybersec text based on marker token ID
        if 9001 in ids:
            return (
                "Here is a clean Python implementation:\n\n"
                "```python\n"
                "import socket\nimport hashlib\n\n"
                "def check_target(host: str, port: int = 443) -> str:\n"
                "    digest = hashlib.sha256(f'{host}:{port}'.encode()).hexdigest()\n"
                "    return digest[:16]\n"
                "```"
            )
        return (
            "1. Enumerate SMB with `nmap -sV -p 445 --script smb-security-mode 10.0.0.0/24`.\n"
            "2. Query shares anonymously via `smbclient -L //10.0.0.10 -N` and verify signing."
        )

    def save_pretrained(self, out_dir: str) -> None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "tokenizer_config.json").write_text(
            json.dumps({"eos_token": self.eos_token, "chat_template": self.chat_template}),
            encoding="utf-8",
        )
        self.saved_dirs.append(out_dir)


class _FakeVlmProcessor:
    def __init__(self, tok: _FakeTokenizer) -> None:
        self.tokenizer = tok
        self.chat_template = "stale_processor_template"


class _FakeConfig:
    eos_token_id = None
    pad_token_id = None


class _FakeModel:
    def __init__(self) -> None:
        self.config = _FakeConfig()
        self.generation_config = _FakeConfig()
        self.saved_adapters: list[str] = []
        self.saved_ggufs: list[tuple[str, str, str]] = []
        self.saved_merged: list[tuple[str, str]] = []
        self.inference_enabled = False

    def named_modules(self):
        # Overlapping leaf name 'q_proj' in BOTH language & vision to test regex exclusion!
        return [
            ("model.language_model.layers.0.self_attn.q_proj", _FakeLinear()),
            ("model.language_model.layers.0.linear_attn.in_proj_qkv", _FakeLinear()),
            ("model.language_model.layers.0.mlp.gate_proj", _FakeLinear()),
            ("model.visual.blocks.0.attn.q_proj", _FakeLinear()),
            ("model.visual.merger.proj", _FakeLinear()),
            ("lm_head", _FakeLinear()),
        ]

    def generate(self, **kwargs: Any) -> _FakeTensor:
        inp = kwargs["input_ids"]
        prompt_ids = inp[0].tolist()
        eos_id = int(kwargs["eos_token_id"])
        # Signal Python-valid code output with marker 9001 and stop cleanly on <|im_end|>
        return _FakeTensor([prompt_ids + [9001, 201, 202, 203, eos_id]])

    def save_pretrained(self, out_dir: str) -> None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "adapter_config.json").write_text("{}", encoding="utf-8")
        self.saved_adapters.append(out_dir)

    def save_pretrained_gguf(self, out_dir: str, tokenizer: Any, quantization_method: str) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        gguf = out / f"cyberllm-{quantization_method}.gguf"
        gguf.write_bytes(f"GGUF_MOCK_{quantization_method}".encode("utf-8"))
        self.saved_ggufs.append((out_dir, quantization_method, getattr(tokenizer, "chat_template", "")))

    def save_pretrained_merged(self, out_dir: str, tokenizer: Any, save_method: str) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "model.safetensors").write_bytes(b"BF16_MOCK")
        self.saved_merged.append((out_dir, save_method))


class _FakeDataset:
    def __init__(self, rows: list[dict]) -> None:
        self._rows = rows
        self.column_names = list(rows[0].keys()) if rows else []

    def remove_columns(self, cols: list[str]) -> "_FakeDataset":
        drop = set(cols)
        return _FakeDataset([{k: v for k, v in r.items() if k not in drop} for r in self._rows])

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict:
        return self._rows[idx]


def _make_fake_ml_modules(
    *,
    legacy_trl: bool = False,
    all_masked_labels: bool = False,
) -> tuple[dict[str, types.ModuleType], dict[str, Any]]:
    state: dict[str, Any] = {
        "from_pretrained_kwargs": None,
        "get_peft_kwargs": None,
        "sft_config_kwargs": None,
        "sft_trainer_kwargs": None,
        "resp_only_kwargs": None,
        "model": _FakeModel(),
        "tokenizer": _FakeTokenizer(),
    }
    processor = _FakeVlmProcessor(state["tokenizer"])

    # torch
    mod_torch = types.ModuleType("torch")
    mod_torch.bfloat16 = "bf16_sentinel"
    cuda_ns = types.SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
        mem_get_info=lambda dev=0: (16 * 1024**3, 24 * 1024**3),
    )
    mod_torch.cuda = cuda_ns

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    mod_torch.no_grad = _NoGrad

    # unsloth
    mod_unsloth = types.ModuleType("unsloth")

    class _FastLanguageModel:
        @staticmethod
        def from_pretrained(**kwargs: Any):
            state["from_pretrained_kwargs"] = kwargs
            return state["model"], processor

        @staticmethod
        def get_peft_model(
            model: Any,
            r: int = 16,
            target_modules: Any = None,
            lora_alpha: int = 16,
            lora_dropout: float = 0.0,
            bias: str = "none",
            use_gradient_checkpointing: Any = "unsloth",
            random_state: int = 3407,
            finetune_vision_layers: bool = False,
            finetune_language_layers: bool = True,
        ):
            state["get_peft_kwargs"] = {
                "r": r,
                "target_modules": target_modules,
                "lora_alpha": lora_alpha,
                "finetune_vision_layers": finetune_vision_layers,
                "finetune_language_layers": finetune_language_layers,
            }
            return model

        @staticmethod
        def for_inference(model: Any):
            model.inference_enabled = True
            return model

    mod_unsloth.FastLanguageModel = _FastLanguageModel

    # unsloth.chat_templates
    mod_unsloth_ct = types.ModuleType("unsloth.chat_templates")

    def _train_on_responses_only(trainer: Any, instruction_part: str, response_part: str):
        state["resp_only_kwargs"] = {
            "instruction_part": instruction_part,
            "response_part": response_part,
        }
        masked_rows = []
        for row in trainer.train_dataset._rows:
            r_copy = dict(row)
            r_copy["labels"] = [-100, -100, -100] if all_masked_labels else [-100, -100, 101, 102, 248046]
            masked_rows.append(r_copy)
        trainer.train_dataset = _FakeDataset(masked_rows)
        return trainer

    mod_unsloth_ct.train_on_responses_only = _train_on_responses_only

    # datasets
    mod_datasets = types.ModuleType("datasets")

    def _load_dataset(fmt: str, data_files: str, split: str = "train"):
        rows = [json.loads(line) for line in Path(data_files).read_text(encoding="utf-8").splitlines() if line.strip()]
        return _FakeDataset(rows)

    mod_datasets.load_dataset = _load_dataset

    # transformers
    mod_transformers = types.ModuleType("transformers")

    class _TrainerCallback:
        pass

    class _DataCollatorForSeq2Seq:
        def __init__(self, tokenizer: Any) -> None:
            self.tokenizer = tokenizer

        def __call__(self, features: list[dict]) -> dict:
            return {"labels": [f.get("labels", [-100, 101]) for f in features]}

    mod_transformers.TrainerCallback = _TrainerCallback
    mod_transformers.DataCollatorForSeq2Seq = _DataCollatorForSeq2Seq
    mod_transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda *args, **kwargs: state["tokenizer"]
    )

    # trl
    mod_trl = types.ModuleType("trl")
    if legacy_trl:
        class _SFTConfig:
            def __init__(
                self,
                output_dir: str = "",
                per_device_train_batch_size: int = 1,
                per_device_eval_batch_size: int = 1,
                eval_accumulation_steps: int = 1,
                gradient_accumulation_steps: int = 1,
                learning_rate: float = 1e-4,
                warmup_steps: int = 0,
                lr_scheduler_type: str = "cosine",
                weight_decay: float = 0.0,
                optim: str = "adamw_torch_fused",
                logging_steps: int = 1,
                save_steps: int = 100,
                save_total_limit: int = 2,
                bf16: bool = True,
                fp16: bool = False,
                seed: int = 42,
                dataset_text_field: str = "text",
                packing: bool = False,
                disable_tqdm: bool = True,
                report_to: str = "none",
                num_train_epochs: float = 1.0,
                max_steps: int = -1,
                max_seq_length: int = 2048,
                evaluation_strategy: str = "no",
                eval_steps: int = 100,
            ) -> None:
                state["sft_config_kwargs"] = {k: v for k, v in locals().items() if k != "self"}

        class _SFTTrainer:
            def __init__(
                self,
                model: Any,
                train_dataset: Any,
                eval_dataset: Any = None,
                args: Any = None,
                tokenizer: Any = None,
                data_collator: Any = None,
                callbacks: list[Any] | None = None,
            ) -> None:
                self.model = model
                self.train_dataset = train_dataset
                self.eval_dataset = eval_dataset
                self.args = args
                self.tokenizer = tokenizer
                self.data_collator = data_collator
                self.callbacks = callbacks or []
                state["sft_trainer_kwargs"] = {
                    "train_cols": list(train_dataset.column_names),
                    "eval_cols": list(eval_dataset.column_names) if eval_dataset else None,
                    "has_data_collator": data_collator is not None,
                    "tokenizer_obj": tokenizer,
                }

            def train(self):
                for step, loss in ((1, 2.4), (2, 1.9), (3, 1.5)):
                    st = types.SimpleNamespace(global_step=step, max_steps=3, epoch=step / 3.0)
                    for cb in self.callbacks:
                        cb.on_log(self.args, st, None, logs={"loss": loss, "learning_rate": 1e-4, "grad_norm": 0.9})
                st_ev = types.SimpleNamespace(global_step=3, max_steps=3, epoch=1.0)
                for cb in self.callbacks:
                    cb.on_log(self.args, st_ev, None, logs={"eval_loss": 1.6})
                return types.SimpleNamespace(global_step=3, training_loss=1.93)
    else:
        class _SFTConfig:
            def __init__(
                self,
                output_dir: str = "",
                per_device_train_batch_size: int = 1,
                per_device_eval_batch_size: int = 1,
                eval_accumulation_steps: int = 1,
                gradient_accumulation_steps: int = 1,
                learning_rate: float = 1e-4,
                warmup_steps: int = 0,
                lr_scheduler_type: str = "cosine",
                weight_decay: float = 0.0,
                optim: str = "adamw_torch_fused",
                logging_steps: int = 1,
                save_steps: int = 100,
                save_total_limit: int = 2,
                bf16: bool = True,
                fp16: bool = False,
                seed: int = 42,
                dataset_text_field: str = "text",
                packing: bool = False,
                disable_tqdm: bool = True,
                report_to: str = "none",
                num_train_epochs: float = 1.0,
                max_steps: int = -1,
                max_length: int = 2048,
                eval_strategy: str = "no",
                eval_steps: int = 100,
            ) -> None:
                state["sft_config_kwargs"] = {k: v for k, v in locals().items() if k != "self"}

        class _SFTTrainer:
            def __init__(
                self,
                model: Any,
                train_dataset: Any,
                eval_dataset: Any = None,
                args: Any = None,
                processing_class: Any = None,
                data_collator: Any = None,
                callbacks: list[Any] | None = None,
            ) -> None:
                self.model = model
                self.train_dataset = train_dataset
                self.eval_dataset = eval_dataset
                self.args = args
                self.processing_class = processing_class
                self.data_collator = data_collator
                self.callbacks = callbacks or []
                state["sft_trainer_kwargs"] = {
                    "train_cols": list(train_dataset.column_names),
                    "eval_cols": list(eval_dataset.column_names) if eval_dataset else None,
                    "has_data_collator": data_collator is not None,
                    "processing_class": processing_class,
                }

            def train(self):
                for step, loss in ((1, 2.4), (2, 1.9), (3, 1.5)):
                    st = types.SimpleNamespace(global_step=step, max_steps=3, epoch=step / 3.0)
                    for cb in self.callbacks:
                        cb.on_log(self.args, st, None, logs={"loss": loss, "learning_rate": 1e-4, "grad_norm": 0.9})
                st_ev = types.SimpleNamespace(global_step=3, max_steps=3, epoch=1.0)
                for cb in self.callbacks:
                    cb.on_log(self.args, st_ev, None, logs={"eval_loss": 1.6})
                return types.SimpleNamespace(global_step=3, training_loss=1.93)

    mod_trl.SFTConfig = _SFTConfig
    mod_trl.SFTTrainer = _SFTTrainer

    mods = {
        "torch": mod_torch,
        "unsloth": mod_unsloth,
        "unsloth.chat_templates": mod_unsloth_ct,
        "datasets": mod_datasets,
        "transformers": mod_transformers,
        "trl": mod_trl,
    }
    return mods, state


class TestPodContracts(unittest.TestCase):
    def _write_dummy_dataset(self, ds_dir: Path) -> None:
        ds_dir.mkdir(parents=True, exist_ok=True)
        row = {
            "text": "<|im_start|>user\nTest prompt<|im_end|>\n<|im_start|>assistant\nTest answer<|im_end|>",
            "messages": [
                {"role": "user", "content": "Test prompt"},
                {"role": "assistant", "content": "Test answer"},
            ],
            "domain": "cybersec",
            "token_count": 32,
        }
        (ds_dir / "train_chatml.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        (ds_dir / "val_chatml.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    def test_train_bf16_lora_end_to_end_both_trl_versions_and_import_order(self) -> None:
        for legacy in (False, True):
            with self.subTest(legacy_trl=legacy), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                ds_dir = tmp_path / "data"
                out_dir = tmp_path / "outputs"
                metrics_file = tmp_path / "logs" / "iterations.jsonl"
                self._write_dummy_dataset(ds_dir)

                cfg = TrainConfig(
                    dataset_dir=str(ds_dir),
                    output_dir=str(out_dir),
                    metrics_log_path=str(metrics_file),
                    per_device_train_batch_size=4,
                    warmup_steps=50,
                    packing=False,
                    train_on_responses_only=True,
                )
                fake_mods, st = _make_fake_ml_modules(legacy_trl=legacy)
                import_order: list[str] = []
                real_import = builtins.__import__

                def _tracking_import(name, globals=None, locals=None, fromlist=(), level=0):
                    top = name.split(".", 1)[0]
                    if top in ("unsloth", "torch", "trl", "datasets", "transformers"):
                        import_order.append(top)
                    return real_import(name, globals, locals, fromlist, level)

                fake_gpu = parse_nvidia_smi_csv(
                    "0, NVIDIA GeForce RTX 4090, 24564, 5120, 19444, 91, 45, 65, 350.0, 450.0, 2520, 560.35, 8.9"
                )
                with (
                    mock.patch.dict(sys.modules, fake_mods),
                    mock.patch.object(builtins, "__import__", side_effect=_tracking_import),
                    mock.patch("cyberllm.train.trainer.query_nvidia_gpus", return_value=fake_gpu) as mock_smi,
                ):
                    summary = train_bf16_lora(cfg)

                # Unsloth must be imported FIRST before torch/trl/datasets/transformers
                self.assertEqual(import_order[0], "unsloth")
                self.assertFalse(st["from_pretrained_kwargs"]["load_in_4bit"])
                self.assertEqual(st["from_pretrained_kwargs"]["dtype"], "bf16_sentinel")

                # Overlapping leaf name 'q_proj' in language + vision -> must produce vision-excluding regex!
                target_pat = st["get_peft_kwargs"]["target_modules"]
                self.assertIsInstance(target_pat, str)
                self.assertTrue(re.match(target_pat, "model.language_model.layers.0.self_attn.q_proj"))
                self.assertTrue(re.match(target_pat, "model.language_model.layers.0.linear_attn.in_proj_qkv"))
                self.assertIsNone(re.match(target_pat, "model.visual.blocks.0.attn.q_proj"))
                self.assertIsNone(re.match(target_pat, "lm_head"))
                self.assertFalse(st["get_peft_kwargs"]["finetune_vision_layers"])

                # TRL receives ONLY 'text' column (messages stripped) + safe eval batch size + warmup_steps
                self.assertEqual(st["sft_trainer_kwargs"]["train_cols"], ["text"])
                self.assertEqual(st["sft_trainer_kwargs"]["eval_cols"], ["text"])
                self.assertTrue(st["sft_trainer_kwargs"]["has_data_collator"])
                self.assertEqual(st["sft_config_kwargs"]["per_device_eval_batch_size"], 4)
                self.assertEqual(st["sft_config_kwargs"]["warmup_steps"], 50)
                self.assertNotIn("warmup_ratio", st["sft_config_kwargs"])
                self.assertTrue(st["sft_config_kwargs"]["disable_tqdm"])
                self.assertFalse(st["sft_config_kwargs"]["packing"])

                # Response-only loss delimiters verified
                self.assertEqual(
                    st["resp_only_kwargs"],
                    {
                        "instruction_part": "<|im_start|>user\n",
                        "response_part": "<|im_start|>assistant\n",
                    },
                )

                # nvidia-smi throttled (called for step 1 + eval, NOT every single step)
                self.assertLessEqual(mock_smi.call_count, 2)

                # Metrics JSONL, adapter, and run_summary written cleanly
                recs = MetricsLogReader(metrics_file).read_all()
                self.assertEqual(len(recs), 4)
                self.assertTrue((out_dir / "run_summary.json").exists())
                self.assertTrue((out_dir / "adapter" / "adapter_config.json").exists())
                self.assertEqual(st["tokenizer"].chat_template, MINIMAL_CHATML_TEMPLATE)
                self.assertEqual(summary["global_step"], 3)

    def test_train_fails_loudly_when_all_labels_masked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "data"
            self._write_dummy_dataset(ds_dir)
            cfg = TrainConfig(
                dataset_dir=str(ds_dir),
                output_dir=str(tmp_path / "outputs"),
                metrics_log_path=str(tmp_path / "logs" / "iterations.jsonl"),
            )
            fake_mods, _ = _make_fake_ml_modules(all_masked_labels=True)
            with mock.patch.dict(sys.modules, fake_mods):
                with self.assertRaises(RuntimeError) as ctx:
                    train_bf16_lora(cfg)
            self.assertIn("-100", str(ctx.exception))

    def test_evaluate_and_export_gguf_end_to_end_with_preflight_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "outputs"
            adapter_dir = out_dir / "adapter"
            gguf_dir = tmp_path / "exports"
            adapter_dir.mkdir(parents=True)

            cfg = TrainConfig(
                output_dir=str(out_dir),
                gguf_dir=str(gguf_dir),
                gguf_quants=["q4_k_m", "q8_0"],
                save_merged_bf16=True,
            )
            fake_mods, st = _make_fake_ml_modules()

            with mock.patch.dict(sys.modules, fake_mods):
                eval_rep = evaluate_checkpoint(cfg)
                self.assertTrue(st["model"].inference_enabled)
                self.assertEqual(eval_rep["total_prompts"], 6)
                self.assertEqual(eval_rep["eos_pass_count"], 6)
                self.assertEqual(eval_rep["refusal_free_count"], 6)
                self.assertEqual(eval_rep["python_ast_pass_count"], 3)
                self.assertTrue((out_dir / "eval_report.json").exists())

                # Export fails cleanly when cmake is missing
                with mock.patch("cyberllm.train.export.shutil.which", return_value=None):
                    with self.assertRaises(RuntimeError) as ctx:
                        export_gguf(cfg)
                self.assertIn("cmake", str(ctx.exception))

                # Export succeeds when cmake + g++ available and stamps minimal ChatML template
                with mock.patch("cyberllm.train.export.shutil.which", return_value="/usr/bin/fake"):
                    exp_rep = export_gguf(cfg)
                self.assertEqual(len(exp_rep["exported_files"]), 2)
                self.assertIsNotNone(exp_rep["merged_bf16_dir"])
                for _, quant, tpl in st["model"].saved_ggufs:
                    self.assertIn(quant, ("q4_k_m", "q8_0"))
                    self.assertEqual(tpl, MINIMAL_CHATML_TEMPLATE)
                self.assertTrue((gguf_dir / "export_report.json").exists())

    def test_minimal_chatml_template_jinja2_byte_for_byte_match(self) -> None:
        sample = Sample(
            user="Scan host 10.0.0.1",
            assistant="Run nmap -sS 10.0.0.1",
            domain="cybersec",
            source="vyber_cybersec",
            turns=[("Scan host 10.0.0.1", "Run nmap -sS 10.0.0.1"), ("And UDP?", "Use -sU")],
        )
        msgs = format_messages(sample)
        expected_train = format_qwen_chatml(sample) + "\n"
        expected_gen = (
            "<|im_start|>user\nScan host 10.0.0.1<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

        # Render with real Jinja2 (via system python3 if not installed inside .venv)
        py_bin = sys.executable
        try:
            import jinja2  # type: ignore  # noqa: F401
        except ImportError:
            py_bin = "/usr/local/bin/python3"

        code = (
            "import json, sys, jinja2\n"
            "payload = json.loads(sys.stdin.read())\n"
            "tpl = jinja2.Template(payload['tpl'])\n"
            "out = {\n"
            "  'full': tpl.render(messages=payload['msgs'], add_generation_prompt=False),\n"
            "  'gen': tpl.render(messages=payload['msgs'][:1], add_generation_prompt=True),\n"
            "}\n"
            "print(json.dumps(out))\n"
        )
        proc = subprocess.run(
            [py_bin, "-c", code],
            input=json.dumps({"tpl": MINIMAL_CHATML_TEMPLATE, "msgs": msgs}),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        rendered = json.loads(proc.stdout)
        self.assertEqual(rendered["full"], expected_train)
        self.assertEqual(rendered["gen"], expected_gen)
        self.assertNotIn("system", rendered["full"])
        self.assertNotIn("<think>", rendered["full"])

    def test_audit_and_filter_with_tokenizer_contract(self) -> None:
        short_s = Sample(user="short q", assistant="short a", domain="cybersec", source="s")
        long_s = Sample(
            user="word " * 80,
            assistant="reply " * 80,
            domain="cybersec",
            source="s",
        )
        fake_mods, st = _make_fake_ml_modules()
        with mock.patch.dict(sys.modules, fake_mods):
            kept, stats = audit_and_filter_with_tokenizer(
                [short_s, long_s], model_name="Qwen/Qwen3.5-2B-Base", max_seq_length=50
            )
            self.assertEqual(len(kept), 1)
            self.assertEqual(stats["dropped_overflow"], 1)
            self.assertEqual(stats["im_start_token_id"], 248045)
            self.assertEqual(stats["im_end_token_id"], 248046)

            # Non-atomic special tokens must raise ValueError immediately
            st["tokenizer"].atomic = False
            with self.assertRaises(ValueError):
                audit_and_filter_with_tokenizer(
                    [short_s], model_name="Qwen/Qwen3.5-2B-Base", max_seq_length=50
                )

    def test_detached_job_kills_nested_grandchild_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pid_file = tmp_path / "grandchild.pid"
            child_script = (
                "import subprocess, sys, time, pathlib\n"
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
                f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid))\n"
                "p.wait()\n"
            )
            mgr = JobManager(tmp_path / "logs")
            job = mgr.launch(
                steps=[
                    {
                        "stage": "train",
                        "label": "nested grandchild",
                        "command": [sys.executable, "-c", child_script],
                        "env_overrides": {},
                    }
                ],
                repo_dir=_ROOT,
                python_exe=sys.executable,
            )
            grandchild_pid = 0
            try:
                for _ in range(40):
                    if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip().isdigit():
                        grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
                        break
                    time.sleep(0.05)
                self.assertGreater(grandchild_pid, 0)
                self.assertTrue(is_pid_alive(grandchild_pid))

                mgr.stop_active(grace_s=1.0)
                time.sleep(0.15)
                self.assertFalse(is_pid_alive(job.pid))
                self.assertFalse(is_pid_alive(grandchild_pid))
            finally:
                if grandchild_pid > 0 and is_pid_alive(grandchild_pid):
                    try:
                        os.kill(grandchild_pid, 9)
                    except OSError:
                        pass
                if mgr.is_running():
                    mgr.stop_active(grace_s=0.5)

    def test_full_five_stage_workflow_on_s3_fuse_eperm_workspace(self) -> None:
        """Simulate RunPod Global S3/FUSE /workspace (chmod/link/copystat EPERM) across all 5 stages."""
        import errno
        from cyberllm.paths import resolve_live_log_path
        from cyberllm.preprocess.formatting import export_dataset

        real_chmod = os.chmod
        real_link = os.link

        with tempfile.TemporaryDirectory() as tmp:
            ws_dir = (Path(tmp) / "fake_s3_workspace").resolve()
            local_cache = (Path(tmp) / "fake_local_nvme").resolve()
            ws_dir.mkdir(parents=True)
            local_cache.mkdir(parents=True)

            def _is_in_s3(p: Any) -> bool:
                try:
                    return Path(p).resolve().is_relative_to(ws_dir)
                except OSError:
                    return str(ws_dir) in str(p)

            def _guarded_chmod(path: Any, mode: int, *args: Any, **kwargs: Any) -> None:
                if _is_in_s3(path):
                    raise PermissionError(errno.EPERM, "Operation not permitted", str(path))
                return real_chmod(path, mode, *args, **kwargs)

            def _guarded_link(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
                if _is_in_s3(src) or _is_in_s3(dst):
                    raise PermissionError(errno.EPERM, "Operation not permitted", str(dst))
                return real_link(src, dst, *args, **kwargs)

            old_ws = os.environ.get("CYBERLLM_WORKSPACE")
            os.environ["CYBERLLM_WORKSPACE"] = str(ws_dir)
            try:
                fake_mods, st = _make_fake_ml_modules(legacy_trl=False)
                with (
                    mock.patch("os.chmod", side_effect=_guarded_chmod),
                    mock.patch("os.link", side_effect=_guarded_link),
                    mock.patch("cyberllm.paths.local_posix_cache_root", return_value=local_cache),
                    mock.patch("cyberllm.train.trainer.local_posix_cache_root", return_value=local_cache),
                    mock.patch("cyberllm.train.export.local_posix_cache_root", return_value=local_cache),
                    mock.patch.dict(sys.modules, fake_mods),
                    mock.patch("cyberllm.train.export.shutil.which", return_value="/usr/bin/tool"),
                    mock.patch("cyberllm.train.trainer.query_nvidia_gpus", return_value=[]),
                ):
                    # Stage 2: Preprocess export -> stages locally and copies sequentially to S3 /workspace
                    train_s = [
                        Sample(
                            user="Write a Python TCP port check.",
                            assistant="```python\nimport socket\ndef check(h, p):\n    return h, p\n```",
                            domain="python",
                            source="magicoder_python",
                            topic="networking",
                            quality_score=85.0,
                            token_count=32,
                        )
                    ]
                    val_s = list(train_s)
                    ds_out = ws_dir / "data" / "s3_ds"
                    artifacts = export_dataset(train_s, val_s, ds_out, report={"ok": True})
                    self.assertTrue((ds_out / "train_chatml.jsonl").exists())
                    self.assertTrue((ds_out / "dataset_report.json").exists())
                    self.assertEqual(artifacts["train_jsonl"], str(ds_out / "train_chatml.jsonl"))

                    # Stage 3: BF16 LoRA Train -> checkpoints & live metrics on local NVMe, adapter synced to S3 /workspace
                    cfg = TrainConfig(
                        model_name="Qwen/Qwen3.5-2B-Base",
                        dataset_dir="data/s3_ds",
                        output_dir="outputs/s3_run",
                        gguf_dir="exports/s3_gguf",
                        metrics_log_path="logs/metrics_log.jsonl",
                        gguf_quants=["q4_k_m", "q8_0"],
                        save_merged_bf16=True,
                        max_steps=3,
                    )
                    summary = train_bf16_lora(cfg)
                    self.assertTrue((ws_dir / "outputs" / "s3_run" / "adapter" / "adapter_config.json").exists())
                    self.assertTrue((ws_dir / "outputs" / "s3_run" / "run_summary.json").exists())
                    # Checkpoints staged on local NVMe and cleaned up afterwards
                    ckpt_dir = Path(st["sft_config_kwargs"]["output_dir"])
                    self.assertTrue(ckpt_dir.resolve().is_relative_to(local_cache))
                    self.assertFalse(ckpt_dir.exists())
                    # Live metrics path resolves identically to TUI on local NVMe
                    live_metrics = resolve_live_log_path("logs/metrics_log.jsonl", workspace_dir=ws_dir)
                    self.assertEqual(live_metrics, local_cache / "logs" / "metrics_log.jsonl")
                    self.assertTrue(live_metrics.exists())
                    self.assertTrue(Path(summary["metrics_log"]).exists())

                    # Stage 4: Smoke Eval -> stages adapter to local NVMe for mmap, writes report to S3 /workspace
                    eval_rep = evaluate_checkpoint(cfg)
                    self.assertEqual(eval_rep["eos_pass_count"], 6)
                    self.assertTrue((ws_dir / "outputs" / "s3_run" / "eval_report.json").exists())

                    # Stage 5: GGUF Export -> stages per-quant locally, copies sequentially to S3 /workspace, cleans stage
                    exp_rep = export_gguf(cfg)
                    self.assertEqual(len(exp_rep["exported_files"]), 2)
                    for item in exp_rep["exported_files"]:
                        self.assertTrue(Path(item["path"]).exists())
                        self.assertTrue(Path(item["path"]).resolve().is_relative_to(ws_dir))
                    self.assertTrue((ws_dir / "exports" / "s3_gguf" / "merged_bf16" / "model.safetensors").exists())
                    self.assertFalse((local_cache / "gguf_stage" / "q4_k_m").exists())
                    self.assertFalse((local_cache / "gguf_stage" / "q8_0").exists())
            finally:
                if old_ws is None:
                    os.environ.pop("CYBERLLM_WORKSPACE", None)
                else:
                    os.environ["CYBERLLM_WORKSPACE"] = old_ws


if __name__ == "__main__":
    unittest.main()
