"""Contract tests for publishing curated datasets, BF16 LoRA adapters, and GGUFs to HF Hub."""

from __future__ import annotations

import errno
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from cyberllm.publish.hf_hub import (  # noqa: E402
    main as publish_main,
    publish_dataset_to_hf,
    publish_model_to_hf,
)
from cyberllm.train.config import TrainConfig  # noqa: E402


def _make_fake_hf_module(whoami_user: str = "rhilo", fail_whoami: bool = False):
    calls: dict[str, list] = {"create_repo": [], "upload_folder": []}
    uploaded_snapshots: list[dict[str, str]] = []

    class _FakeHfApi:
        def whoami(self) -> dict[str, str]:
            if fail_whoami:
                raise RuntimeError("401 Unauthorized")
            return {"name": whoami_user}

        def create_repo(self, **kwargs) -> str:
            calls["create_repo"].append(kwargs)
            return kwargs["repo_id"]

        def upload_folder(self, **kwargs) -> str:
            calls["upload_folder"].append(kwargs)
            folder = Path(kwargs["folder_path"])
            snap: dict[str, str] = {}
            for p in sorted(folder.rglob("*")):
                if p.is_file():
                    rel = p.relative_to(folder).as_posix()
                    snap[rel] = p.read_text(encoding="utf-8", errors="replace")
            uploaded_snapshots.append(snap)
            return f"https://huggingface.co/{kwargs['repo_id']}"

    mod = types.ModuleType("huggingface_hub")
    mod.HfApi = _FakeHfApi  # type: ignore[attr-defined]
    return {"huggingface_hub": mod}, calls, uploaded_snapshots


class TestPublishHfHub(unittest.TestCase):
    def test_publish_dataset_private_default_card_and_s3_eperm_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp).resolve()
            ds_dir = ws / "data" / "cyberllm_qwen35_2b"
            ds_dir.mkdir(parents=True)
            (ds_dir / "train_chatml.jsonl").write_text('{"text":"a"}\n', encoding="utf-8")
            (ds_dir / "val_chatml.jsonl").write_text('{"text":"b"}\n', encoding="utf-8")
            (ds_dir / "train_chatml.parquet").write_bytes(b"PAR1")
            (ds_dir / "stray_temp.tmp").write_text("do not upload", encoding="utf-8")
            (ds_dir / "dataset_report.json").write_text(
                json.dumps(
                    {
                        "config": {"model_name": "Qwen/Qwen3.5-2B-Base", "max_seq_length": 4096},
                        "total_train": 58800,
                        "total_val": 1200,
                        "source_mix": {"vyber_cybersec": 30000, "magicoder_python": 20400},
                        "stats": {"token_stats": {"p50_tokens": 512, "p95_tokens": 1800, "max_tokens": 4090}},
                    }
                ),
                encoding="utf-8",
            )

            real_chmod = os.chmod

            def _s3_chmod(path, mode, *a, **kw):
                if Path(path).resolve().is_relative_to(ws):
                    raise PermissionError(errno.EPERM, "Operation not permitted")
                return real_chmod(path, mode, *a, **kw)

            old_ws = os.environ.get("CYBERLLM_WORKSPACE")
            os.environ["CYBERLLM_WORKSPACE"] = str(ws)
            try:
                fake_mod, calls, snaps = _make_fake_hf_module(whoami_user="rhilo")
                with (
                    mock.patch.dict(sys.modules, fake_mod),
                    mock.patch("os.chmod", side_effect=_s3_chmod),
                ):
                    res = publish_dataset_to_hf("data/cyberllm_qwen35_2b", "cyberllm-dataset")

                self.assertEqual(res["repo_id"], "rhilo/cyberllm-dataset")
                self.assertTrue(res["private"])
                self.assertEqual(calls["create_repo"][0]["repo_type"], "dataset")
                self.assertTrue(calls["create_repo"][0]["private"])
                self.assertIn("train_chatml.jsonl", snaps[0])
                self.assertIn("train_chatml.parquet", snaps[0])
                self.assertNotIn("stray_temp.tmp", snaps[0])
                self.assertIn("58800", snaps[0]["README.md"])
                self.assertIn("vyber_cybersec", snaps[0]["README.md"])
            finally:
                if old_ws is None:
                    os.environ.pop("CYBERLLM_WORKSPACE", None)
                else:
                    os.environ["CYBERLLM_WORKSPACE"] = old_ws

    def test_publish_model_adapter_gguf_and_optional_merged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp).resolve()
            out_dir = ws / "outputs" / "run1"
            adp_dir = out_dir / "adapter"
            gguf_dir = ws / "exports" / "run1_gguf"
            (adp_dir).mkdir(parents=True)
            (gguf_dir / "q4_k_m").mkdir(parents=True)
            (gguf_dir / "q8_0").mkdir(parents=True)
            (gguf_dir / "merged_bf16").mkdir(parents=True)

            (adp_dir / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
            (adp_dir / "adapter_model.safetensors").write_bytes(b"LORA")
            (gguf_dir / "q4_k_m" / "cyberllm-q4_k_m.gguf").write_bytes(b"GGUF4")
            (gguf_dir / "q8_0" / "cyberllm-q8_0.gguf").write_bytes(b"GGUF8")
            (gguf_dir / "merged_bf16" / "model.safetensors").write_bytes(b"MERGED")
            (out_dir / "run_summary.json").write_text(
                json.dumps({"global_step": 1000, "training_loss": 0.92}), encoding="utf-8"
            )
            (out_dir / "eval_report.json").write_text(
                json.dumps(
                    {
                        "total_prompts": 6,
                        "eos_pass_count": 6,
                        "refusal_free_count": 6,
                        "python_ast_pass_count": 3,
                        "python_total": 3,
                        "avg_tokens_per_sec": 78.5,
                    }
                ),
                encoding="utf-8",
            )
            (gguf_dir / "export_report.json").write_text(
                json.dumps(
                    {
                        "exported_files": [
                            {"quant": "q4_k_m", "path": "cyberllm-q4_k_m.gguf", "size_mb": 1500.0, "sha256": "deadbeef1234567890"}
                        ]
                    }
                ),
                encoding="utf-8",
            )

            cfg = TrainConfig(
                model_name="Qwen/Qwen3.5-2B-Base",
                dataset_dir="data/ds",
                output_dir="outputs/run1",
                gguf_dir="exports/run1_gguf",
            )

            old_ws = os.environ.get("CYBERLLM_WORKSPACE")
            os.environ["CYBERLLM_WORKSPACE"] = str(ws)
            try:
                fake_mod, calls, snaps = _make_fake_hf_module(whoami_user="rhilo")
                with mock.patch.dict(sys.modules, fake_mod):
                    res = publish_model_to_hf(cfg, "rhilo/cyberllm-2b", private=True, include_merged=False)
                self.assertEqual(res["repo_id"], "rhilo/cyberllm-2b")
                self.assertIn("adapter/adapter_config.json", snaps[0])
                self.assertIn("cyberllm-q4_k_m.gguf", snaps[0])
                self.assertIn("cyberllm-q8_0.gguf", snaps[0])
                self.assertNotIn("merged_bf16/model.safetensors", snaps[0])
                self.assertIn("base_model: Qwen/Qwen3.5-2B-Base", snaps[0]["README.md"])
                self.assertIn("6/6", snaps[0]["README.md"])

                # With include_merged=True
                fake_mod2, _, snaps2 = _make_fake_hf_module(whoami_user="rhilo")
                with mock.patch.dict(sys.modules, fake_mod2):
                    publish_model_to_hf(cfg, "rhilo/cyberllm-2b", private=False, include_merged=True)
                self.assertIn("merged_bf16/model.safetensors", snaps2[0])
            finally:
                if old_ws is None:
                    os.environ.pop("CYBERLLM_WORKSPACE", None)
                else:
                    os.environ["CYBERLLM_WORKSPACE"] = old_ws

    def test_publish_fails_loudly_on_auth_or_missing_artifacts_and_cli_all(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp).resolve()
            (ws / "data" / "ds").mkdir(parents=True)
            (ws / "data" / "ds" / "train_chatml.jsonl").write_text('{"text":"x"}\n', encoding="utf-8")
            (ws / "outputs" / "out" / "adapter").mkdir(parents=True)
            (ws / "outputs" / "out" / "adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")

            cfg = TrainConfig(
                dataset_dir="data/ds",
                output_dir="outputs/out",
                gguf_dir="exports/out",
                hf_dataset_repo="my-ds",
                hf_model_repo="my-model",
                hf_private=True,
            )
            cfg_path = ws / "train_config.yaml"
            cfg.to_yaml(cfg_path)

            old_ws = os.environ.get("CYBERLLM_WORKSPACE")
            os.environ["CYBERLLM_WORKSPACE"] = str(ws)
            try:
                bad_mod, _, _ = _make_fake_hf_module(fail_whoami=True)
                with mock.patch.dict(sys.modules, bad_mod):
                    with self.assertRaises(RuntimeError):
                        publish_dataset_to_hf("data/ds", "rhilo/my-ds")

                good_mod, calls, _ = _make_fake_hf_module(whoami_user="rhilo")
                with mock.patch.dict(sys.modules, good_mod):
                    with self.assertRaises(FileNotFoundError):
                        publish_dataset_to_hf("data/nonexistent", "rhilo/my-ds")
                    rc = publish_main(["--config", str(cfg_path), "--target", "all"])
                    self.assertEqual(rc, 0)
                    self.assertEqual(len(calls["upload_folder"]), 2)
            finally:
                if old_ws is None:
                    os.environ.pop("CYBERLLM_WORKSPACE", None)
                else:
                    os.environ["CYBERLLM_WORKSPACE"] = old_ws


if __name__ == "__main__":
    unittest.main()
