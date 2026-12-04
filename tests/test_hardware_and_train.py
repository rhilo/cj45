"""Offline unit tests for NVIDIA snitch, BF16 auto-scaling, TrainConfig, and iteration metrics."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from cyberllm.hardware.gpu import parse_nvidia_smi_csv  # noqa: E402
from cyberllm.hardware.scaling import (  # noqa: E402
    build_upscale_presets,
    classify_gpu_tier,
    estimate_bf16_lora_vram_gb,
    recommend_for_gpu,
    recommend_for_model,
)
from cyberllm.paths import resolve_workspace_path, to_workspace_relative  # noqa: E402
from cyberllm.preprocess.schema import PipelineConfig  # noqa: E402
from cyberllm.train.config import TrainConfig, apply_preset  # noqa: E402
from cyberllm.train.metrics import IterationRecord, MetricsLogReader, MetricsLogWriter  # noqa: E402
from cyberllm.train.trainer import (  # noqa: E402
    MINIMAL_CHATML_TEMPLATE,
    align_qwen_eos,
    resolve_language_lora_targets,
    unwrap_text_tokenizer,
)


class TestHardwareAndScaling(unittest.TestCase):
    def test_parse_nvidia_smi_csv_various_gpus(self) -> None:
        csv_text = "\n".join(
            [
                "0, NVIDIA GeForce RTX 4090, 24564, 5120, 19444, 87, 45, 68, 342.5, 450.0, 2520, 560.35.03, 8.9",
                "1, NVIDIA A100-SXM4-80GB, 81920, 12000, 69920, 95, 60, 55, [N/A], 400.0, 1410, 550.90.07, 8.0",
                "2, NVIDIA RTX PRO 6000 Blackwell, 98304, 1024, 97280, 12, 2, 41, 88.2, 600.0, 2100, 570.124, 12.0",
                "3, NVIDIA H200, 143771, 0, 143771, 0, 0, 32, 70.0, 700.0, 1980, 565.57, 9.0",
            ]
        )
        gpus = parse_nvidia_smi_csv(csv_text)
        self.assertEqual(len(gpus), 4)
        self.assertEqual(gpus[0].name, "NVIDIA GeForce RTX 4090")
        self.assertTrue(gpus[0].bf16_supported)
        self.assertEqual(gpus[1].power_w, 0.0)  # handles [N/A]
        self.assertEqual(classify_gpu_tier(gpus[0]), "tier_24g")
        self.assertEqual(classify_gpu_tier(gpus[1]), "tier_80g_96g")
        self.assertEqual(classify_gpu_tier(gpus[2]), "tier_80g_96g")
        self.assertEqual(classify_gpu_tier(gpus[3]), "tier_140g_plus")
        self.assertEqual(parse_nvidia_smi_csv(""), [])

    def test_upscale_presets_strictly_base_and_fit_tags(self) -> None:
        rtx4090 = parse_nvidia_smi_csv(
            "0, NVIDIA GeForce RTX 4090, 24564, 500, 24064, 10, 5, 40, 45.0, 450.0, 210, 560.35, 8.9"
        )[0]
        presets_24g = build_upscale_presets(rtx4090)
        self.assertEqual(len(presets_24g), 4)
        for p in presets_24g:
            self.assertIn("-base", p.model_name.lower())
        by_model = {p.model_name: p for p in presets_24g}
        self.assertEqual(by_model["Qwen/Qwen3.5-2B-Base"].fit_status, "FITS")
        self.assertEqual(by_model["Qwen/Qwen3.5-4B-Base"].fit_status, "FITS")
        self.assertEqual(by_model["Qwen/Qwen3.5-9B-Base"].fit_status, "TIGHT")
        self.assertEqual(by_model["Qwen/Qwen3.5-27B-Base"].fit_status, "OOM")
        self.assertEqual(recommend_for_gpu(rtx4090).model_name, "Qwen/Qwen3.5-2B-Base")

        pro6000 = parse_nvidia_smi_csv(
            "0, NVIDIA RTX PRO 6000 Blackwell, 98304, 1000, 97304, 5, 1, 35, 65.0, 600.0, 300, 570.124, 12.0"
        )[0]
        presets_96g = build_upscale_presets(pro6000)
        by_model_96g = {p.model_name: p for p in presets_96g}
        self.assertEqual(by_model_96g["Qwen/Qwen3.5-9B-Base"].fit_status, "FITS")
        self.assertEqual(by_model_96g["Qwen/Qwen3.5-27B-Base"].fit_status, "FITS")
        self.assertEqual(recommend_for_gpu(pro6000).model_name, "Qwen/Qwen3.5-9B-Base")
        self.assertEqual(recommend_for_model(pro6000, "Qwen/Qwen3.5-27B-Base").target_per_domain, 50000)
        self.assertGreater(
            estimate_bf16_lora_vram_gb("Qwen/Qwen3.5-27B-Base", 4, 8192, 64),
            estimate_bf16_lora_vram_gb("Qwen/Qwen3.5-2B-Base", 4, 4096, 32),
        )


class TestTrainConfigAndMetrics(unittest.TestCase):
    def test_repo_configs_load_and_roundtrip(self) -> None:
        ds_cfg = PipelineConfig.from_yaml(_ROOT / "configs" / "dataset_config.yaml")
        tr_cfg = TrainConfig.from_yaml(_ROOT / "configs" / "train_config.yaml")
        self.assertEqual(tr_cfg.model_name, "Qwen/Qwen3.5-2B-Base")
        self.assertFalse(tr_cfg.load_in_4bit)
        self.assertEqual(tr_cfg.precision, "bf16")
        self.assertEqual(tr_cfg.warmup_steps, 100)
        self.assertEqual(tr_cfg.gguf_quants, ["q4_k_m", "q8_0"])

        with tempfile.TemporaryDirectory() as tmp:
            ds_out = Path(tmp) / "ds.yaml"
            tr_out = Path(tmp) / "tr.yaml"
            ds_cfg.target_per_domain = 50000
            ds_cfg.to_yaml(ds_out)
            tr_cfg.lora_r = 64
            tr_cfg.to_yaml(tr_out)

            ds_reload = PipelineConfig.from_yaml(ds_out)
            tr_reload = TrainConfig.from_yaml(tr_out)
            self.assertEqual(ds_reload.target_per_domain, 50000)
            self.assertEqual(ds_reload.cybersec_split, "test")
            self.assertEqual(tr_reload.lora_r, 64)
            self.assertEqual(tr_reload.gguf_quants, ["q4_k_m", "q8_0"])

    def test_train_config_rejects_qlora_instruct_and_packing_conflict(self) -> None:
        tr_default = TrainConfig.from_yaml(_ROOT / "configs" / "train_config.yaml")
        self.assertFalse(tr_default.packing)
        self.assertTrue(tr_default.train_on_responses_only)
        self.assertEqual(tr_default.target_modules, "language-linear")
        self.assertFalse(Path(tr_default.dataset_dir).is_absolute())

        with self.assertRaises(ValueError):
            TrainConfig(load_in_4bit=True).validate()
        with self.assertRaises(ValueError):
            TrainConfig(precision="fp16").validate()
        with self.assertRaises(ValueError):
            TrainConfig(model_name="Qwen/Qwen3.5-2B-Instruct").validate()
        with self.assertRaises(ValueError):
            TrainConfig(packing=True, train_on_responses_only=True).validate()

    def test_workspace_relative_paths_and_tokenizer_lora_guards(self) -> None:
        ws = Path("/tmp/fake_workspace")
        self.assertEqual(resolve_workspace_path("data/ds", ws), ws / "data/ds")
        self.assertEqual(to_workspace_relative(ws / "exports/gguf", ws), "exports/gguf")

        class _FakeTok:
            eos_token = None
            pad_token = None
            pad_token_id = 248044
            chat_template = "broken_think_template"

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return {"<|im_start|>": [248045], "<|im_end|>": [248046], "<|endoftext|>": [248044]}[text]

        class _FakeProc:
            tokenizer = _FakeTok()
            chat_template = "broken"

        class _FakeCfg:
            eos_token_id = None
            pad_token_id = None

        class _FakeLin:
            def __init__(self) -> None:
                self.in_features = 64
                self.out_features = 64

        class _FakeModel:
            config = _FakeCfg()
            generation_config = _FakeCfg()

            def named_modules(self):
                return [
                    ("model.language_model.layers.0.linear_attn.in_proj_qkv", _FakeLin()),
                    ("model.language_model.layers.0.mlp.gate_proj", _FakeLin()),
                    ("model.visual.blocks.0.attn.qkv", _FakeLin()),
                    ("lm_head", _FakeLin()),
                ]

        proc = _FakeProc()
        unwrapped = unwrap_text_tokenizer(proc)
        self.assertIs(unwrapped, proc.tokenizer)

        im_end_id, eot_id, tok = align_qwen_eos(_FakeModel(), proc)
        self.assertEqual(im_end_id, 248046)
        self.assertEqual(eot_id, 248044)
        self.assertEqual(tok.eos_token, "<|im_end|>")
        self.assertEqual(tok.pad_token, "<|endoftext|>")
        self.assertEqual(tok.chat_template, MINIMAL_CHATML_TEMPLATE)
        self.assertEqual(proc.chat_template, MINIMAL_CHATML_TEMPLATE)
        self.assertNotIn("<think>", MINIMAL_CHATML_TEMPLATE)

        targets = resolve_language_lora_targets(_FakeModel(), "language-linear")
        self.assertEqual(targets, ["gate_proj", "in_proj_qkv"])
        self.assertNotIn("qkv", targets)
        self.assertNotIn("lm_head", targets)

    def test_apply_preset_syncs_paths_and_params(self) -> None:
        gpu = parse_nvidia_smi_csv(
            "0, NVIDIA RTX PRO 6000 Blackwell, 98304, 1000, 97304, 5, 1, 35, 65.0, 600.0, 300, 570.124, 12.0"
        )[0]
        preset = recommend_for_gpu(gpu)
        tr = TrainConfig()
        ds = PipelineConfig()
        tr2, ds2 = apply_preset(preset, tr, ds)
        self.assertEqual(tr2.model_name, "Qwen/Qwen3.5-9B-Base")
        self.assertEqual(ds2.model_name, "Qwen/Qwen3.5-9B-Base")
        self.assertEqual(ds2.target_per_domain, 50000)
        self.assertEqual(tr2.dataset_dir, ds2.output_dir)
        self.assertIn("9b", tr2.output_dir)

    def test_metrics_writer_and_incremental_reader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "iterations.jsonl"
            reader = MetricsLogReader(log_path)
            self.assertEqual(reader.poll_new(), [])

            with MetricsLogWriter(log_path, run_id="run_1") as writer:
                writer.append(
                    IterationRecord(
                        timestamp=time.time(),
                        run_id="run_1",
                        stage="train",
                        step=1,
                        max_steps=10,
                        epoch=0.1,
                        loss=2.15,
                        learning_rate=1.5e-4,
                        grad_norm=1.2,
                        tokens_per_sec=4200.0,
                        gpu_vram_used_mb=5200,
                        gpu_vram_total_mb=24564,
                        gpu_util_pct=96.0,
                    )
                )
                first_batch = reader.poll_new()
                self.assertEqual(len(first_batch), 1)
                self.assertAlmostEqual(first_batch[0].loss or 0.0, 2.15, places=3)

                writer.append(
                    IterationRecord(
                        timestamp=time.time(),
                        run_id="run_1",
                        stage="eval",
                        step=2,
                        max_steps=10,
                        epoch=0.2,
                        eval_loss=1.84,
                    )
                )
                second_batch = reader.poll_new()
                self.assertEqual(len(second_batch), 1)
                self.assertAlmostEqual(second_batch[0].eval_loss or 0.0, 1.84, places=3)

            # Truncation reset check
            log_path.write_text("", encoding="utf-8")
            self.assertEqual(reader.poll_new(), [])


if __name__ == "__main__":
    unittest.main()
