"""Headless Textual UI end-to-end tests covering all 6 tabs, upscale, live charts, and reconnect."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


class TestTuiHeadless(unittest.IsolatedAsyncioTestCase):
    async def test_full_six_tab_workflow_live_charts_and_detach_reconnect(self) -> None:
        try:
            import textual  # noqa: F401
        except ImportError:
            self.skipTest("textual not installed in current Python environment")

        from cyberllm.hardware.gpu import SystemSnapshot, parse_nvidia_smi_csv
        from cyberllm.preprocess.schema import PipelineConfig
        from cyberllm.train.config import TrainConfig
        from cyberllm.train.metrics import IterationRecord, MetricsLogWriter
        from cyberllm.tui.app import CyberLLMApp, QuitConfirmScreen
        from cyberllm.tui.jobs import is_pid_alive
        from textual.widgets import DataTable, Input, Select, Switch, TabbedContent

        pro6000_snap = SystemSnapshot(
            gpus=parse_nvidia_smi_csv(
                "0, NVIDIA RTX PRO 6000 Blackwell, 98304, 14336, 83968, 84, 38, 62, 310.0, 600.0, 2340, 570.124, 12.0"
            ),
            cpu_cores=32,
            ram_total_gb=128.0,
            ram_used_gb=22.0,
            disk_path="/workspace",
            disk_total_gb=500.0,
            disk_free_gb=420.0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            temp_repo = Path(tmp) / "repo"
            (temp_repo / "configs").mkdir(parents=True)
            (temp_repo / "scripts").mkdir(parents=True)
            shutil.copy2(_ROOT / "configs" / "dataset_config.yaml", temp_repo / "configs" / "dataset_config.yaml")
            shutil.copy2(_ROOT / "configs" / "train_config.yaml", temp_repo / "configs" / "train_config.yaml")
            shutil.copy2(_ROOT / "scripts" / "run_job.py", temp_repo / "scripts" / "run_job.py")

            old_ws = os.environ.get("CYBERLLM_WORKSPACE")
            old_tok = os.environ.pop("HF_TOKEN", None)
            os.environ["CYBERLLM_WORKSPACE"] = str(temp_repo)
            job_pid = 0
            try:
                with mock.patch("cyberllm.tui.app.query_system_snapshot", return_value=pro6000_snap):
                    app = CyberLLMApp(repo_dir=temp_repo, auto_setup=False)
                    async with app.run_test(size=(140, 44)) as pilot:
                        await pilot.pause(0.1)

                        # Tab 1: Click stepper -> Preprocess; return -> click Braille charts
                        await pilot.click("#stage-card-preprocess")
                        await pilot.pause(0.05)
                        self.assertEqual(app.query_one("#main-tabs", TabbedContent).active, "tab-preprocess")

                        await pilot.press("1")
                        await pilot.pause(0.05)
                        self.assertEqual(app._loss_window_idx, 0)
                        await pilot.click("#chart-loss")
                        self.assertEqual(app._loss_window_idx, 1)
                        self.assertEqual(app._metric_idx, 0)
                        await pilot.click("#chart-metric")
                        self.assertEqual(app._metric_idx, 1)

                        # Tab 2 (Setup): Save HF_TOKEN -> $HF_HOME/token (0600)
                        await pilot.press("2")
                        await pilot.pause(0.05)
                        app.query_one("#input-hf-token", Input).value = "hf_test_secret_value"
                        await pilot.click("#btn-save-hf-token")
                        await pilot.pause(0.05)
                        self.assertTrue(app.paths.hf_token_path.exists())
                        self.assertEqual(app.paths.hf_token_path.stat().st_mode & 0o777, 0o600)
                        self.assertEqual(app.query_one("#input-hf-token", Input).value, "")

                        # Tab 3 (Hardware & Upscale): Apply individual PresetCard AND recommended upscale
                        await pilot.press("3")
                        await pilot.pause(0.05)
                        await pilot.click("#apply-preset-4b_max")
                        await pilot.pause(0.05)
                        self.assertEqual(
                            app.query_one("#cfg-train-model", Select).value,
                            "Qwen/Qwen3.5-4B-Base",
                        )
                        await pilot.click("#btn-hw-apply-rec")
                        await pilot.pause(0.05)
                        self.assertEqual(
                            app.query_one("#cfg-train-model", Select).value,
                            "Qwen/Qwen3.5-9B-Base",
                        )
                        saved_ds = PipelineConfig.from_yaml(temp_repo / "configs" / "dataset_config.yaml")
                        saved_tr = TrainConfig.from_yaml(temp_repo / "configs" / "train_config.yaml")
                        self.assertEqual(saved_ds.target_per_domain, 50000)
                        self.assertEqual(saved_tr.model_name, "Qwen/Qwen3.5-9B-Base")
                        self.assertFalse(Path(saved_ds.output_dir).is_absolute())
                        self.assertFalse(Path(saved_tr.output_dir).is_absolute())

                        # Tab 4 (Configs): Verify packing + resp_only conflict is caught cleanly without crashing
                        await pilot.press("4")
                        await pilot.pause(0.05)
                        app.query_one("#cfg-train-packing", Switch).value = True
                        await pilot.click("#btn-cfg-save")
                        await pilot.pause(0.05)
                        # Must reject & keep packing=False on disk
                        self.assertFalse(
                            TrainConfig.from_yaml(temp_repo / "configs" / "train_config.yaml").packing
                        )
                        app.query_one("#cfg-train-packing", Switch).value = False
                        await pilot.click("#btn-size-30k")
                        await pilot.click("#btn-cfg-save")
                        await pilot.pause(0.05)
                        self.assertEqual(
                            PipelineConfig.from_yaml(temp_repo / "configs" / "dataset_config.yaml").target_per_domain,
                            30000,
                        )

                        # Tab 5 & 6: Populate reports and reload via UI buttons
                        ds_dir = app._resolve_path(app.dataset_cfg.output_dir)
                        ds_dir.mkdir(parents=True, exist_ok=True)
                        (ds_dir / "dataset_report.json").write_text(json.dumps({"total_train": 100}), encoding="utf-8")
                        (ds_dir / "train_chatml.jsonl").write_text(
                            json.dumps(
                                {
                                    "text": "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nyo<|im_end|>",
                                    "domain": "cybersec",
                                    "source": "vyber_cybersec",
                                    "topic": "network_infra",
                                    "quality_score": 82.0,
                                    "token_count": 20,
                                }
                            )
                            + "\n",
                            encoding="utf-8",
                        )
                        out_dir = app._resolve_path(app.train_cfg.output_dir)
                        out_dir.mkdir(parents=True, exist_ok=True)
                        (out_dir / "eval_report.json").write_text(
                            json.dumps(
                                {
                                    "results": [
                                        {
                                            "id": "sec_smb_enum",
                                            "domain": "cybersec",
                                            "stopped_on_eos": True,
                                            "refusal_free": True,
                                            "python_ast_valid": None,
                                            "tokens_per_sec": 85.2,
                                        }
                                    ]
                                }
                            ),
                            encoding="utf-8",
                        )
                        gguf_dir = app._resolve_path(app.train_cfg.gguf_dir)
                        gguf_dir.mkdir(parents=True, exist_ok=True)
                        (gguf_dir / "export_report.json").write_text(json.dumps({"exported_files": []}), encoding="utf-8")

                        await pilot.press("5")
                        await pilot.click("#btn-pre-reload")
                        await pilot.press("6")
                        await pilot.click("#btn-eval-reload")
                        await pilot.pause(0.05)
                        self.assertEqual(app.query_one("#eval-table", DataTable).row_count, 1)

                        # Live telemetry polling: append 4 train + 1 eval iteration -> verify DataTable & charts update
                        await pilot.press("1")
                        metrics_file = app._resolve_path(app.train_cfg.metrics_log_path)
                        with MetricsLogWriter(metrics_file, run_id="headless_run") as w:
                            for step, loss in ((1, 2.3), (2, 1.9), (3, 1.6), (4, 1.4)):
                                w.append(
                                    IterationRecord(
                                        timestamp=time.time(),
                                        run_id="headless_run",
                                        stage="train",
                                        step=step,
                                        max_steps=10,
                                        epoch=step / 10.0,
                                        loss=loss,
                                        learning_rate=1e-4,
                                        grad_norm=0.8,
                                        tokens_per_sec=4500.0,
                                        gpu_vram_used_mb=14336,
                                        gpu_vram_total_mb=98304,
                                        gpu_util_pct=84.0,
                                    )
                                )
                            w.append(
                                IterationRecord(
                                    timestamp=time.time(),
                                    run_id="headless_run",
                                    stage="eval",
                                    step=4,
                                    max_steps=10,
                                    epoch=0.4,
                                    eval_loss=1.5,
                                )
                            )
                        await app._poll_telemetry()
                        await pilot.pause(0.05)
                        self.assertEqual(len(app.state.train_loss_series), 4)
                        self.assertEqual(app.query_one("#iter-table", DataTable).row_count, 5)

                        # Detached job + Quit modal: Cancel -> Detach & Quit (keeps job alive!)
                        job = app.job_manager.launch(
                            steps=[
                                {
                                    "stage": "train",
                                    "label": "dummy sleep",
                                    "command": [sys.executable, "-c", "import time; time.sleep(25)"],
                                    "env_overrides": {},
                                }
                            ],
                            repo_dir=temp_repo,
                            python_exe=sys.executable,
                        )
                        job_pid = job.pid

                        # Clicking Train while busy must be blocked (PID stays unchanged)
                        await pilot.click("#btn-run-train")
                        await pilot.pause(0.05)
                        self.assertEqual(app.job_manager.get_active_job().pid, job_pid)  # type: ignore[union-attr]

                        await pilot.press("q")
                        await pilot.pause(0.05)
                        self.assertIsInstance(app.screen, QuitConfirmScreen)
                        await pilot.click("#btn-quit-cancel")
                        await pilot.pause(0.05)
                        self.assertNotIsInstance(app.screen, QuitConfirmScreen)

                        await pilot.press("q")
                        await pilot.pause(0.05)
                        await pilot.click("#btn-quit-detach")
                        await pilot.pause(0.05)

                    # After Detach & Quit, detached job MUST STILL BE ALIVE!
                    self.assertTrue(is_pid_alive(job_pid))

                    # Boot a SECOND CyberLLMApp instance -> must auto-reconnect, then Stop & Quit kills it!
                    app2 = CyberLLMApp(repo_dir=temp_repo, auto_setup=False)
                    async with app2.run_test(size=(140, 44)) as pilot2:
                        await pilot2.pause(0.1)
                        self.assertEqual(app2._tracked_job_id, job.job_id)
                        await pilot2.press("q")
                        await pilot2.pause(0.05)
                        self.assertIsInstance(app2.screen, QuitConfirmScreen)
                        await pilot2.click("#btn-quit-stop")
                        await pilot2.pause(0.1)

                    self.assertFalse(is_pid_alive(job_pid))
            finally:
                if job_pid > 0 and is_pid_alive(job_pid):
                    try:
                        os.killpg(os.getpgid(job_pid), 9)
                    except OSError:
                        pass
                if old_ws is None:
                    os.environ.pop("CYBERLLM_WORKSPACE", None)
                else:
                    os.environ["CYBERLLM_WORKSPACE"] = old_ws
                if old_tok is not None:
                    os.environ["HF_TOKEN"] = old_tok
                else:
                    os.environ.pop("HF_TOKEN", None)


if __name__ == "__main__":
    unittest.main()
