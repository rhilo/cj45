"""Offline unit tests for Braille graphs, provision plan, token/venv guards, and detached jobs."""

from __future__ import annotations

import errno
import json
import os
import subprocess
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

from cyberllm.hardware.gpu import parse_nvidia_smi_csv  # noqa: E402
from cyberllm.train.metrics import IterationRecord  # noqa: E402
from cyberllm.tui.braille_graph import (  # noqa: E402
    clip_resume_outliers,
    compute_ema,
    detect_ascii_mode,
    render_ascii_series,
    render_braille_series,
    render_colored_braille_rich,
    render_meter_bar,
)
from cyberllm.tui.jobs import JobManager, LogFileTailer  # noqa: E402
from cyberllm.tui.provision import (  # noqa: E402
    build_cache_env,
    build_provision_plan,
    has_hf_token,
    is_running_in_venv,
    resolve_runtime_paths,
    save_hf_token,
    write_env_file,
)
from cyberllm.tui.state import PipelineState  # noqa: E402


class TestBrailleGraphAndState(unittest.TestCase):
    def test_braille_series_empty_single_flat_and_dual(self) -> None:
        empty_rows, lo, hi = render_braille_series([], width=20, height=5)
        self.assertEqual(len(empty_rows), 5)
        self.assertTrue(all(len(r) == 20 for r in empty_rows))
        self.assertLess(lo, hi)

        single_rows, _, _ = render_braille_series([2.5], width=16, height=4)
        self.assertEqual(len(single_rows), 4)
        self.assertTrue(any(any(ord(ch) > 0x2800 for ch in r) for r in single_rows))

        flat_rows, flo, fhi = render_braille_series([1.0, 1.0, 1.0], width=12, height=4)
        self.assertEqual(len(flat_rows), 4)
        self.assertLess(flo, fhi)

        curve_rows, _, _ = render_braille_series(
            [2.5, 2.1, 1.8, 1.6, 1.3, 1.1],
            width=24,
            height=6,
            second_series=[None, 2.2, None, 1.7, None, 1.2],
        )
        self.assertEqual(len(curve_rows), 6)
        for row in curve_rows:
            self.assertEqual(len(row), 24)
            for ch in row:
                self.assertGreaterEqual(ord(ch), 0x2800)
                self.assertLessEqual(ord(ch), 0x28FF)

    def test_meter_bar(self) -> None:
        self.assertEqual(render_meter_bar(0.0, width=10), "░░░░░░░░░░")
        self.assertEqual(render_meter_bar(50.0, width=10), "━━━━━░░░░░")
        self.assertEqual(render_meter_bar(120.0, width=10), "━━━━━━━━━━")
        self.assertEqual(render_meter_bar(50.0, width=10, ascii_mode=True), "[#####-----]")

        ascii_rows, _, _ = render_ascii_series([2.0, 1.5, 1.0], width=16, height=4, second_series=[None, 1.4, None])
        self.assertEqual(len(ascii_rows), 4)
        self.assertTrue(all(row.isascii() for row in ascii_rows))
        rich_out = render_colored_braille_rich(
            title="Loss", series=[2.0, 1.5, 1.2, 1.0], width=40, height=12, ascii_mode=True, show_ema=True
        )
        self.assertTrue(rich_out.plain.isascii())
        self.assertIn("ema:", rich_out.plain)

        # Resume outlier clipping suppresses >4x median spikes without distorting normal throughput
        clipped = clip_resume_outliers([215016.0, 4000.0, 4200.0, 3900.0, 4100.0, 4050.0])
        self.assertLessEqual(max(clipped), 17000.0)
        self.assertEqual(len(compute_ema([2.0, 1.5, 1.0])), 3)

        os.environ.pop("CYBERLLM_ASCII", None)
        with mock.patch("cyberllm.tui.braille_graph.query_tmux_utf8", return_value=False):
            self.assertTrue(detect_ascii_mode())
        with mock.patch("cyberllm.tui.braille_graph.query_tmux_utf8", return_value=True):
            self.assertFalse(detect_ascii_mode())

    def test_pipeline_state_ingestion_and_run_reset(self) -> None:
        state = PipelineState()
        gpu = parse_nvidia_smi_csv(
            "0, NVIDIA GeForce RTX 4090, 24564, 8192, 16372, 92, 48, 67, 320.0, 450.0, 2500, 560.35, 8.9"
        )[0]
        state.ingest_gpu(gpu)
        self.assertEqual(len(state.gpu_util_history), 1)
        self.assertEqual(state.gpu_util_history[0], 92.0)

        state.ingest_iterations(
            [
                IterationRecord(
                    timestamp=1.0,
                    run_id="r1",
                    stage="train",
                    step=1,
                    max_steps=10,
                    epoch=0.1,
                    loss=2.0,
                    tokens_per_sec=3500.0,
                    grad_norm=1.1,
                    learning_rate=1e-4,
                ),
                IterationRecord(
                    timestamp=2.0,
                    run_id="r1",
                    stage="eval",
                    step=1,
                    max_steps=10,
                    epoch=0.1,
                    eval_loss=1.9,
                ),
            ]
        )
        self.assertEqual(state.train_loss_series, [2.0])
        self.assertEqual(state.eval_loss_series, [1.9])

        state.ingest_iterations(
            [
                IterationRecord(
                    timestamp=3.0,
                    run_id="r2",
                    stage="train",
                    step=1,
                    max_steps=20,
                    epoch=0.05,
                    loss=3.1,
                )
            ]
        )
        self.assertEqual(state.active_run_id, "r2")
        self.assertEqual(state.train_loss_series, [3.1])

    def test_provision_uv_python_token_reinstall_and_venv_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old_ws = os.environ.get("CYBERLLM_WORKSPACE")
            old_tok = os.environ.pop("HF_TOKEN", None)
            os.environ["CYBERLLM_WORKSPACE"] = tmp
            try:
                paths = resolve_runtime_paths(Path(tmp))
                env_map = build_cache_env(paths)
                self.assertIn("UV_PYTHON_INSTALL_DIR", env_map)
                self.assertIn("uv-python", env_map["UV_PYTHON_INSTALL_DIR"])

                env_file = write_env_file(paths)
                self.assertIn("UV_PYTHON_INSTALL_DIR", env_file.read_text(encoding="utf-8"))

                # Save token -> survives write_env_file() rewrite
                tok_file = save_hf_token(paths, "hf_dummy_token_123")
                self.assertTrue(tok_file.exists())
                self.assertEqual(tok_file.stat().st_mode & 0o777, 0o600)
                os.environ.pop("HF_TOKEN", None)
                write_env_file(paths)
                self.assertTrue(has_hf_token(paths))

                # venv prefix check
                self.assertTrue(is_running_in_venv(Path(sys.prefix)))
                self.assertFalse(is_running_in_venv(Path(tmp) / "nonexistent_venv"))

                fake_status = {"packages": {"textual": {"installed": True}, "torch": {"installed": True}}}
                reinstall_steps = build_provision_plan(paths, _ROOT, fake_status, force_reinstall=True)
                self.assertTrue(any("--reinstall" in s.command for s in reinstall_steps))
            finally:
                if old_ws is None:
                    os.environ.pop("CYBERLLM_WORKSPACE", None)
                else:
                    os.environ["CYBERLLM_WORKSPACE"] = old_ws
                if old_tok is not None:
                    os.environ["HF_TOKEN"] = old_tok
                else:
                    os.environ.pop("HF_TOKEN", None)

    def test_eperm_chmod_and_hardlink_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tracked_vars = (
                "CYBERLLM_WORKSPACE",
                "HF_TOKEN",
                "UV_LINK_MODE",
                "CYBERLLM_VENV",
                "UV_CACHE_DIR",
                "UV_PYTHON_INSTALL_DIR",
                "PIP_CACHE_DIR",
                "TORCH_EXTENSIONS_DIR",
                "TMPDIR",
            )
            saved_env = {k: os.environ.get(k) for k in tracked_vars}
            os.environ["CYBERLLM_WORKSPACE"] = tmp
            os.environ.pop("HF_TOKEN", None)
            os.environ.pop("UV_LINK_MODE", None)
            # Simulate RunPod image pre-setting cache env vars inside the no-chmod /workspace mount
            os.environ["CYBERLLM_VENV"] = str(Path(tmp) / ".venv")
            os.environ["UV_CACHE_DIR"] = str(Path(tmp) / ".cache" / "uv")
            os.environ["UV_PYTHON_INSTALL_DIR"] = str(Path(tmp) / ".cache" / "uv-python")
            os.environ["PIP_CACHE_DIR"] = str(Path(tmp) / ".cache" / "pip")
            os.environ["TORCH_EXTENSIONS_DIR"] = str(Path(tmp) / ".cache" / "torch_extensions")
            os.environ["TMPDIR"] = str(Path(tmp) / "tmp")
            try:
                eperm = PermissionError(errno.EPERM, "Operation not permitted")
                with (
                    mock.patch("cyberllm.paths.os.chmod", side_effect=eperm),
                    mock.patch("cyberllm.paths.os.link", side_effect=eperm),
                    mock.patch("cyberllm.tui.provision.os.chmod", side_effect=eperm),
                ):
                    paths = resolve_runtime_paths(Path(tmp))
                    expected_local = Path.home() / ".cache" / "cyberllm"
                    self.assertEqual(paths.venv_dir, expected_local / "venv")
                    self.assertEqual(paths.uv_cache_dir, expected_local / "uv")
                    self.assertEqual(paths.uv_python_dir, expected_local / "uv-python")
                    self.assertEqual(paths.pip_cache_dir, expected_local / "pip")
                    self.assertEqual(paths.torch_extensions_dir, expected_local / "torch_extensions")
                    self.assertEqual(paths.hf_home, expected_local / "huggingface")
                    self.assertEqual(paths.logs_dir, expected_local / "logs")

                    env_map = build_cache_env(paths)
                    self.assertEqual(env_map["UV_CACHE_DIR"], str(expected_local / "uv"))
                    self.assertEqual(env_map["UV_LINK_MODE"], "copy")
                    self.assertEqual(env_map["HF_HUB_DISABLE_XET"], "1")
                    self.assertEqual(env_map["TMPDIR"], "/tmp")

                    plan = build_provision_plan(paths, _ROOT, {"packages": {}})
                    self.assertTrue(any(s.step_id == "clean_uv_cache" for s in plan))

                    tok_file = save_hf_token(paths, "hf_eperm_test_token")
                    self.assertTrue(tok_file.exists())
                    self.assertTrue(has_hf_token(paths))
            finally:
                for k, v in saved_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_log_tailer_large_cr_progress_and_detached_job_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 120 KB line without '\n' separated by '\r' (would blow asyncio readline 64KB limit)
            log_file = tmp_path / "progress.log"
            chunk = ("progress 50%|#####     | 500/1000\r") * 4000
            log_file.write_text(chunk + "done line\n", encoding="utf-8")

            tailer = LogFileTailer(log_file)
            lines: list[str] = []
            for _ in range(10):
                batch = tailer.poll_lines()
                if not batch:
                    break
                lines.extend(batch)
            self.assertGreater(len(lines), 100)
            self.assertEqual(lines[-1], "done line")

            # Detached JobManager launch + single-run lock + reconnect + stop
            mgr = JobManager(tmp_path / "logs")
            job = mgr.launch(
                steps=[
                    {
                        "stage": "train",
                        "label": "sleep test",
                        "command": [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(15)"],
                        "env_overrides": {},
                    }
                ],
                repo_dir=_ROOT,
                python_exe=sys.executable,
            )
            try:
                self.assertTrue(mgr.is_running())
                with self.assertRaises(RuntimeError):
                    mgr.launch(
                        steps=[{"stage": "eval", "label": "dup", "command": [sys.executable, "-c", "print(1)"]}],
                        repo_dir=_ROOT,
                        python_exe=sys.executable,
                    )
                # Fresh JobManager instance simulates TUI relaunch reconnecting
                mgr2 = JobManager(tmp_path / "logs")
                reconnected = mgr2.get_active_job()
                self.assertIsNotNone(reconnected)
                assert reconnected is not None
                self.assertEqual(reconnected.job_id, job.job_id)
                self.assertEqual(reconnected.status, "running")
            finally:
                mgr.stop_active()
                for _ in range(30):
                    if not mgr.is_running():
                        break
                    time.sleep(0.1)
                self.assertFalse(mgr.is_running())

    def test_tui_check_only(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(_ROOT / "tui.py"), "--check-only", "--no-bootstrap"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(Path(payload["repo_dir"]).resolve(), _ROOT.resolve())
        self.assertIn("packages", payload["status"])


if __name__ == "__main__":
    unittest.main()
