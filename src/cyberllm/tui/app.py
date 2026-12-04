"""Main Textual TUI cockpit for CyberLLM (self-provisioning, detached jobs, btop telemetry)."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    ProgressBar,
    RichLog,
    Select,
    Static,
    Switch,
    TabbedContent,
    TabPane,
)

from cyberllm.hardware.gpu import SystemSnapshot, query_system_snapshot
from cyberllm.hardware.scaling import (
    BASE_MODELS,
    UpscalePreset,
    build_upscale_presets,
    classify_gpu_tier,
    estimate_bf16_lora_vram_gb,
    recommend_for_gpu,
)
from cyberllm.paths import resolve_live_log_path, resolve_workspace_path, to_workspace_relative
from cyberllm.preprocess.schema import PipelineConfig
from cyberllm.train.config import TrainConfig, apply_preset
from cyberllm.train.metrics import MetricsLogReader
from cyberllm.tui.braille_graph import detect_ascii_mode, query_tmux_utf8
from cyberllm.tui.jobs import JobManager, JobState, LogFileTailer
from cyberllm.tui.provision import (
    RuntimePaths,
    build_job_env,
    build_provision_plan,
    check_environment_status,
    is_full_stack_ready,
    resolve_runtime_paths,
    save_hf_token,
    write_env_file,
)
from cyberllm.tui.state import STAGE_LABELS, STAGE_ORDER, PipelineState
from cyberllm.tui.widgets import (
    BrailleChartWidget,
    ChartClicked,
    GpuTelemetryBar,
    PipelineStepper,
    PresetApplyRequested,
    PresetCard,
    StageClicked,
)

_LOSS_PALETTE = ("bright_red", "yellow", "bright_yellow", "bright_green")
_METRIC_PALETTE = ("bright_magenta", "magenta", "bright_cyan", "bright_green")
_GPU_PALETTE = ("bright_red", "bright_yellow", "bright_green", "bright_cyan")
_VRAM_PALETTE = ("bright_magenta", "magenta", "bright_cyan", "bright_green")


def _select_options(values: list[tuple[str, str]], current: str) -> list[tuple[str, str]]:
    if any(v == current for _, v in values):
        return values
    return [*values, (current, current)]


def _is_redundant_step_log(line: str) -> bool:
    """Filter per-step training spam already shown in Iteration Telemetry table & charts."""
    s = line.strip()
    if s.startswith("{'loss':") or s.startswith('{"loss":'):
        return True
    if s.startswith("[iter ") and "eval_loss=" not in s:
        # Keep step 1 and every 50th step as milestone markers in Live Execution Log
        try:
            step_part = s.split(" ", 2)[1].split("/", 1)[0]
            step_num = int(step_part)
            return step_num > 1 and (step_num % 50 != 0)
        except (IndexError, ValueError):
            return False
    return False


class QuitConfirmScreen(ModalScreen[str]):
    """Confirm modal shown when quitting while a detached job is still running."""

    def __init__(self, job_id: str, stage: str, pid: int) -> None:
        super().__init__()
        self.job_id = job_id
        self.stage = stage
        self.pid = pid

    def compose(self) -> ComposeResult:
        with Vertical(id="quit-dialog"):
            yield Label("Active Job Running in Background", id="quit-title")
            yield Static(
                f"Job {self.job_id} (stage={self.stage}, pid={self.pid}) is still running.\n"
                "You can detach cleanly (it keeps running and reconnects next launch), "
                "stop it first, or cancel.",
                id="quit-body",
            )
            with Horizontal(id="quit-buttons"):
                yield Button("Detach & Quit", id="btn-quit-detach", classes="primary")
                yield Button("Stop Job & Quit", id="btn-quit-stop", classes="danger")
                yield Button("Cancel", id="btn-quit-cancel")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-quit-detach":
            self.dismiss("detach")
        elif bid == "btn-quit-stop":
            self.dismiss("stop")
        else:
            self.dismiss("cancel")


class CyberLLMApp(App[None]):
    """Interactive mouse + keyboard TUI orchestrating the full CyberLLM BF16 pipeline."""

    TITLE = "CyberLLM BF16 Cockpit"
    SUB_TITLE = "Unfiltered Cybersec + Python | Qwen3.5 -Base"
    CSS_PATH = "styles.tcss"
    ENABLE_COMMAND_PALETTE = True

    BINDINGS = [
        Binding("1", "switch_tab('tab-dashboard')", "Dashboard"),
        Binding("2", "switch_tab('tab-setup')", "Setup"),
        Binding("3", "switch_tab('tab-hardware')", "Hardware"),
        Binding("4", "switch_tab('tab-configs')", "Configs"),
        Binding("5", "switch_tab('tab-preprocess')", "Preprocess"),
        Binding("6", "switch_tab('tab-eval-export')", "Eval/Export"),
        Binding("r", "refresh_all", "Refresh"),
        Binding("s", "save_configs", "Save Configs"),
        Binding("a", "toggle_ascii", "ASCII/UTF8"),
        Binding("x", "stop_active_job", "Stop Job"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(
        self,
        repo_dir: Path | None = None,
        auto_setup: bool = True,
    ) -> None:
        super().__init__()
        self.repo_dir = (repo_dir or Path.cwd()).resolve()
        self.paths: RuntimePaths = resolve_runtime_paths(self.repo_dir)
        self.auto_setup = auto_setup

        self.dataset_cfg_path = self.repo_dir / "configs" / "dataset_config.yaml"
        self.train_cfg_path = self.repo_dir / "configs" / "train_config.yaml"
        self.dataset_cfg = (
            PipelineConfig.from_yaml(self.dataset_cfg_path)
            if self.dataset_cfg_path.exists()
            else PipelineConfig()
        )
        self.train_cfg = (
            TrainConfig.from_yaml(self.train_cfg_path)
            if self.train_cfg_path.exists()
            else TrainConfig()
        )

        self.state = PipelineState()
        self.sys_snapshot = SystemSnapshot(
            gpus=[],
            cpu_cores=os.cpu_count() or 1,
            ram_total_gb=0.0,
            ram_used_gb=0.0,
            disk_path=str(self.paths.workspace_dir),
            disk_total_gb=0.0,
            disk_free_gb=0.0,
        )
        self.env_status: dict[str, Any] = {}
        self.job_manager = JobManager(self.paths.logs_dir)
        self._log_tailer = LogFileTailer()
        self._tracked_job_id: str | None = None
        self._tracked_job_terminal_handled = False
        self._last_hw_poll_ts = 0.0

        self.metrics_reader = MetricsLogReader(
            resolve_live_log_path(self.train_cfg.metrics_log_path, workspace_dir=self.paths.workspace_dir)
        )

        self._loss_window_modes = (0, 200, 60)
        self._loss_window_idx = 0
        self._metric_modes = ("tok_s", "grad_norm", "lr")
        self._metric_idx = 0
        self.ascii_mode = detect_ascii_mode()

    def _resolve_path(self, raw: str | Path) -> Path:
        return resolve_workspace_path(raw, workspace_dir=self.paths.workspace_dir)

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield GpuTelemetryBar(id="gpu-bar")

        with TabbedContent(initial="tab-dashboard", id="main-tabs"):
            with TabPane("1. Dashboard", id="tab-dashboard"):
                yield PipelineStepper(id="stepper-row")
                with Horizontal(classes="action-bar"):
                    yield Button("Run Next Stage", id="btn-run-next", classes="primary")
                    yield Button("Run Full Pipeline", id="btn-run-all", classes="success")
                    yield Button("Train BF16 Only", id="btn-run-train", classes="accent")
                    yield Button("Resume Latest Ckpt", id="btn-resume-train", classes="primary")
                    yield Button("Stop Job", id="btn-stop-job", classes="danger")
                    yield Button("Refresh Metrics", id="btn-dash-refresh")

                with Container(id="charts-grid"):
                    yield BrailleChartWidget(
                        chart_id="chart-loss",
                        title="Loss (click: zoom)",
                        palette=_LOSS_PALETTE,
                        fill=True,
                        second_label="eval",
                    )
                    yield BrailleChartWidget(
                        chart_id="chart-metric",
                        title="Throughput tok/s (click: cycle)",
                        unit="",
                        palette=_METRIC_PALETTE,
                        fill=True,
                    )
                    yield BrailleChartWidget(
                        chart_id="chart-gpu-util",
                        title="GPU Utilization %",
                        unit="%",
                        palette=_GPU_PALETTE,
                        y_min=0.0,
                        y_max=100.0,
                        fill=True,
                    )
                    yield BrailleChartWidget(
                        chart_id="chart-vram",
                        title="VRAM Used GB",
                        unit="G",
                        palette=_VRAM_PALETTE,
                        y_min=0.0,
                        fill=True,
                    )

                with Horizontal(id="dashboard-bottom"):
                    with Vertical(id="iter-table-panel", classes="panel"):
                        yield Label("Iteration Telemetry (logging_steps=1)", classes="section-title")
                        yield DataTable(id="iter-table")
                    with Vertical(id="live-log-panel", classes="panel"):
                        yield Label("Live Execution Log", classes="section-title")
                        yield RichLog(
                            id="dashboard-log", wrap=True, highlight=True, markup=False, max_lines=5000
                        )

            with TabPane("2. Setup", id="tab-setup"):
                with Horizontal(classes="action-bar"):
                    yield Button("Run / Repair Provisioning", id="btn-provision", classes="primary")
                    yield Button("Force Reinstall Stack", id="btn-force-provision", classes="accent")
                    yield Button("GPU / Unsloth Probe", id="btn-probe-stack")
                    yield Button("Re-check Env", id="btn-recheck-env")
                with Horizontal(id="setup-top"):
                    with Vertical(id="setup-table-panel", classes="panel"):
                        yield Label("Environment & Dependency Status", classes="section-title")
                        yield DataTable(id="setup-table")
                    with Vertical(id="setup-controls-panel", classes="panel"):
                        yield Label("Hugging Face Auth & Runtime Paths", classes="section-title")
                        with Horizontal(classes="field-row"):
                            yield Label("HF Token:", classes="compact-label")
                            yield Input(
                                placeholder="hf_... (saved to $HF_HOME/token)",
                                password=True,
                                id="input-hf-token",
                            )
                        yield Button("Save HF_TOKEN ($HF_HOME/token)", id="btn-save-hf-token", classes="success")
                        yield Static("", id="setup-paths-info")
                with Vertical(classes="panel"):
                    yield Label("Provisioning Progress", classes="section-title")
                    yield ProgressBar(total=100, show_eta=False, id="setup-progress")
                    yield RichLog(
                        id="setup-log", wrap=True, highlight=True, markup=False, max_lines=5000
                    )

            with TabPane("3. Hardware & Upscale", id="tab-hardware"):
                with Horizontal(classes="action-bar"):
                    yield Button("Snitch NVIDIA Driver", id="btn-hw-refresh", classes="primary")
                    yield Button("Apply Recommended Upscale", id="btn-hw-apply-rec", classes="success")
                with Vertical(id="hw-summary-panel", classes="panel"):
                    yield Label("Detected NVIDIA GPU & Host Telemetry", classes="section-title")
                    yield DataTable(id="hw-table")
                    yield Static("", id="hw-tier-summary")
                yield Label("Auto-Tuned BF16 -Base Presets (click Apply on any tier)", classes="section-title")
                with VerticalScroll(id="preset-scroll"):
                    yield Container(id="preset-grid")

            with TabPane("4. Configs", id="tab-configs"):
                with Horizontal(classes="action-bar"):
                    yield Button("Save Both Configs", id="btn-cfg-save", classes="primary")
                    yield Button("Auto-Scale from GPU", id="btn-cfg-autoscale", classes="accent")
                    yield Button("25k / 50k", id="btn-size-25k")
                    yield Button("30k / 60k", id="btn-size-30k")
                    yield Button("50k / 100k", id="btn-size-50k")
                    yield Button("Reload YAML", id="btn-cfg-reload")
                yield Static("", id="vram-fit-banner")
                with VerticalScroll(id="configs-scroll"):
                    with Horizontal(id="configs-columns"):
                        with Vertical(classes="panel config-col"):
                            yield Label("Dataset Config (configs/dataset_config.yaml)", classes="section-title")
                            with Horizontal(classes="field-row"):
                                yield Label("Target / Domain:", classes="field-label")
                                yield Input(id="cfg-ds-target")
                            with Horizontal(classes="field-row"):
                                yield Label("Magicoder Share:", classes="field-label")
                                yield Input(id="cfg-ds-magicoder")
                            with Horizontal(classes="field-row"):
                                yield Label("Val Ratio:", classes="field-label")
                                yield Input(id="cfg-ds-val")
                            with Horizontal(classes="field-row"):
                                yield Label("SimHash Hamming:", classes="field-label")
                                yield Input(id="cfg-ds-hamming")
                            with Horizontal(classes="field-row"):
                                yield Label("Diversity Band:", classes="field-label")
                                yield Input(id="cfg-ds-diversity")
                            with Horizontal(classes="field-row"):
                                yield Label("Max Topic Share:", classes="field-label")
                                yield Input(id="cfg-ds-topic-cap")
                            with Horizontal(classes="field-row"):
                                yield Label("Oversample Factor:", classes="field-label")
                                yield Input(id="cfg-ds-oversample")
                            with Horizontal(classes="field-row"):
                                yield Label("Cybersec Split:", classes="field-label")
                                yield Input(id="cfg-ds-cybersplit")
                            with Horizontal(classes="field-row"):
                                yield Label("Dataset Output Dir:", classes="field-label")
                                yield Input(id="cfg-ds-outdir")

                        with Vertical(classes="panel config-col"):
                            yield Label("Training & Export Config (configs/train_config.yaml)", classes="section-title")
                            with Horizontal(classes="field-row"):
                                yield Label("Base Model (-Base):", classes="field-label")
                                model_opts = _select_options(
                                    [(f"{m} ({spec['short']})", m) for m, spec in BASE_MODELS.items()],
                                    self.train_cfg.model_name,
                                )
                                yield Select(
                                    options=model_opts,
                                    value=self.train_cfg.model_name,
                                    allow_blank=False,
                                    id="cfg-train-model",
                                )
                            with Horizontal(classes="field-row"):
                                yield Label("Max Seq Length:", classes="field-label")
                                yield Input(id="cfg-train-maxlen")
                            with Horizontal(classes="field-row"):
                                yield Label("LoRA Rank (r):", classes="field-label")
                                yield Input(id="cfg-train-r")
                            with Horizontal(classes="field-row"):
                                yield Label("LoRA Alpha:", classes="field-label")
                                yield Input(id="cfg-train-alpha")
                            with Horizontal(classes="field-row"):
                                yield Label("Micro Batch Size:", classes="field-label")
                                yield Input(id="cfg-train-bs")
                            with Horizontal(classes="field-row"):
                                yield Label("Grad Accum Steps:", classes="field-label")
                                yield Input(id="cfg-train-ga")
                            with Horizontal(classes="field-row"):
                                yield Label("Learning Rate:", classes="field-label")
                                yield Input(id="cfg-train-lr")
                            with Horizontal(classes="field-row"):
                                yield Label("Warmup Steps:", classes="field-label")
                                yield Input(id="cfg-train-warmup")
                            with Horizontal(classes="field-row"):
                                yield Label("Epochs / MaxSteps:", classes="field-label")
                                yield Input(id="cfg-train-epochs")
                                yield Input(id="cfg-train-maxsteps")
                            with Horizontal(classes="field-row"):
                                yield Label("LR Scheduler:", classes="field-label")
                                sched_opts = _select_options(
                                    [
                                        ("cosine", "cosine"),
                                        ("linear", "linear"),
                                        ("constant_with_warmup", "constant_with_warmup"),
                                    ],
                                    self.train_cfg.lr_scheduler_type,
                                )
                                yield Select(
                                    options=sched_opts,
                                    value=self.train_cfg.lr_scheduler_type,
                                    allow_blank=False,
                                    id="cfg-train-sched",
                                )
                            with Horizontal(classes="field-row"):
                                yield Label("Target Modules:", classes="field-label")
                                mod_opts = _select_options(
                                    [
                                        ("language-linear (safe default)", "language-linear"),
                                        ("all-linear (incl. vision if VLM)", "all-linear"),
                                        ("qwen_explicit (attn+mlp)", "qwen_explicit"),
                                    ],
                                    self.train_cfg.target_modules,
                                )
                                yield Select(
                                    options=mod_opts,
                                    value=self.train_cfg.target_modules,
                                    allow_blank=False,
                                    id="cfg-train-mods",
                                )
                            with Horizontal(classes="field-row"):
                                yield Label("RespOnly / Packing:", classes="field-label")
                                yield Switch(value=self.train_cfg.train_on_responses_only, id="cfg-train-resp-only")
                                yield Switch(value=self.train_cfg.packing, id="cfg-train-packing")
                            with Horizontal(classes="field-row"):
                                yield Label("Save Merged BF16:", classes="field-label")
                                yield Switch(value=self.train_cfg.save_merged_bf16, id="cfg-train-merged")
                            with Horizontal(classes="field-row"):
                                yield Label("GGUF Quants (csv):", classes="field-label")
                                yield Input(id="cfg-train-quants")
                            with Horizontal(classes="field-row"):
                                yield Label("Output Dir:", classes="field-label")
                                yield Input(id="cfg-train-outdir")
                            with Horizontal(classes="field-row"):
                                yield Label("GGUF Dir:", classes="field-label")
                                yield Input(id="cfg-train-ggufdir")

            with TabPane("5. Preprocess", id="tab-preprocess"):
                with Horizontal(classes="action-bar"):
                    yield Button("Build Curated Dataset", id="btn-pre-full", classes="primary")
                    yield Button("Smoke Build (500/src, no tok)", id="btn-pre-smoke", classes="accent")
                    yield Button("Reload Report & Preview", id="btn-pre-reload")
                with Horizontal(classes="split-row"):
                    with Vertical(classes="panel half-panel"):
                        yield Label("Dataset Report & Filtering Funnel", classes="section-title")
                        yield RichLog(
                            id="preprocess-report-view", wrap=True, markup=False, max_lines=2000
                        )
                    with Vertical(classes="panel half-panel"):
                        yield Label("ChatML & <|im_end|> EOS Preview", classes="section-title")
                        yield RichLog(
                            id="preprocess-preview-view", wrap=True, markup=False, max_lines=2000
                        )

            with TabPane("6. Eval & Export", id="tab-eval-export"):
                with Horizontal(classes="action-bar"):
                    yield Button("Run Unfiltered Smoke Eval", id="btn-eval-run", classes="primary")
                    yield Button("Export GGUF (Q4_K_M / Q8_0)", id="btn-export-run", classes="success")
                    yield Button("Push Dataset to HF", id="btn-hf-push-dataset", classes="accent")
                    yield Button("Push Model + GGUF to HF", id="btn-hf-push-model", classes="primary")
                    yield Button("Reload Reports", id="btn-eval-reload")
                with Vertical(id="hf-publish-panel", classes="panel"):
                    yield Label("Hugging Face Hub Publish (Write HF_TOKEN from Tab 2)", classes="section-title")
                    with Horizontal(classes="field-row"):
                        yield Label("Dataset Repo:", classes="compact-label")
                        yield Input(placeholder="user/cyberllm-dataset (or short name)", id="hf-dataset-repo")
                        yield Label("Model Repo:", classes="compact-label")
                        yield Input(placeholder="user/cyberllm-qwen35-2b", id="hf-model-repo")
                        yield Label("Private:", classes="compact-label")
                        yield Switch(value=self.train_cfg.hf_private, id="hf-private-switch")
                with Horizontal(classes="split-row"):
                    with Vertical(classes="panel half-panel"):
                        yield Label("Smoke Eval Results (Refusal-free, EOS, AST)", classes="section-title")
                        yield DataTable(id="eval-table")
                    with Vertical(classes="panel half-panel"):
                        yield Label("GGUF Export Artifacts & Local Commands", classes="section-title")
                        yield RichLog(
                            id="export-report-view", wrap=True, markup=False, max_lines=2000
                        )

        yield Footer()

    async def on_mount(self) -> None:
        if "ansi-dark" in self.available_themes:
            self.theme = "ansi-dark"
        self._init_tables()
        self._populate_config_widgets()
        self._load_existing_reports()

        if query_tmux_utf8() is False:
            self._append_log(
                "NOTE: Current tmux client attached without UTF-8 (#{client_utf8}=0). "
                "For 8-dot Unicode Braille graphs, detach (Ctrl+a d) and run `tmux -u attach -t cyberllm`."
            )

        await self._refresh_hardware()
        await self._refresh_env_status()
        self._hydrate_existing_iterations()

        active_job = self.job_manager.get_active_job()
        if active_job is not None and active_job.status == "running":
            self._attach_to_job(active_job)
            self._append_log(
                f"Reconnected to active detached job {active_job.job_id} "
                f"(pid={active_job.pid}, stage={active_job.current_stage})."
            )
        elif self.auto_setup and not is_full_stack_ready(self.env_status):
            self._append_log("Environment incomplete — switching to Setup for auto-provisioning.")
            self.query_one("#main-tabs", TabbedContent).active = "tab-setup"
            self.launch_provisioning(force_reinstall=False)
        elif is_full_stack_ready(self.env_status):
            self.state.set_stage_status("setup", "done")
            self.query_one("#stepper-row", PipelineStepper).refresh_statuses(
            self.state.stage_status, ascii_mode=self.ascii_mode
        )

        self.set_interval(0.75, self._poll_telemetry)

    def _init_tables(self) -> None:
        iter_tbl = self.query_one("#iter-table", DataTable)
        iter_tbl.add_columns("Step", "Epoch", "Loss", "Eval", "LR", "GNorm", "Tok/s", "VRAM", "GPU%")

        setup_tbl = self.query_one("#setup-table", DataTable)
        setup_tbl.add_columns("Component", "Status", "Version / Detail")

        hw_tbl = self.query_one("#hw-table", DataTable)
        hw_tbl.add_columns("Idx", "GPU", "VRAM (Used/Total)", "Util", "Temp", "Power", "SM Clk", "Driver", "CC / BF16")

        eval_tbl = self.query_one("#eval-table", DataTable)
        eval_tbl.add_columns("ID", "Domain", "EOS", "No-Refusal", "AST", "Tok/s")

    def _append_log(self, msg: str, also_setup: bool = False) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        self.query_one("#dashboard-log", RichLog).write(line)
        if also_setup:
            self.query_one("#setup-log", RichLog).write(line)

    def _attach_to_job(self, job: JobState) -> None:
        self._tracked_job_id = job.job_id
        self._tracked_job_terminal_handled = job.status != "running"
        self._log_tailer.set_path(Path(job.log_path), from_end=False)
        self._sync_job_state_to_ui(job)

    def _sync_job_state_to_ui(self, job: JobState) -> None:
        for stg, st_val in job.stage_results.items():
            if stg in self.state.stage_status:
                self.state.stage_status[stg] = st_val
        self.state.active_stage = job.current_stage if job.status == "running" else None
        self.query_one("#stepper-row", PipelineStepper).refresh_statuses(
            self.state.stage_status, ascii_mode=self.ascii_mode
        )

        if "setup" in job.stages:
            prog = self.query_one("#setup-progress", ProgressBar)
            total = max(1, job.total_steps)
            done_steps = total if job.status == "done" else min(job.step_index, total)
            prog.update(total=total, progress=done_steps)

    def _hydrate_existing_iterations(self) -> None:
        self.metrics_reader = MetricsLogReader(
            resolve_live_log_path(self.train_cfg.metrics_log_path, workspace_dir=self.paths.workspace_dir)
        )
        records = self.metrics_reader.read_all()
        if records:
            self.state.ingest_iterations(records)
            self._refresh_iteration_table()
            self._redraw_charts()

    async def _poll_telemetry(self) -> None:
        now = time.time()
        if (now - self._last_hw_poll_ts) >= 2.0:
            await self._refresh_hardware()
            self._last_hw_poll_ts = now

        job = self.job_manager.get_active_job()
        if job is not None and (job.job_id == self._tracked_job_id or job.status == "running"):
            if job.job_id != self._tracked_job_id:
                self._attach_to_job(job)

            new_lines = await asyncio.to_thread(self._log_tailer.poll_lines)
            if new_lines:
                dash_log = self.query_one("#dashboard-log", RichLog)
                setup_log = self.query_one("#setup-log", RichLog)
                is_setup = "setup" in job.stages
                for line in new_lines:
                    if not is_setup and _is_redundant_step_log(line):
                        continue
                    dash_log.write(line)
                    if is_setup:
                        setup_log.write(line)

            self._sync_job_state_to_ui(job)
            if job.status != "running" and not self._tracked_job_terminal_handled:
                self._tracked_job_terminal_handled = True
                if "setup" in job.stages:
                    await self._refresh_env_status()
                await self._refresh_hardware()
                self._load_existing_reports()
                if job.status == "done":
                    self.notify(f"Job {job.job_id} completed cleanly.", severity="information")
                elif job.status == "stopped":
                    self.notify(f"Job {job.job_id} stopped.", severity="warning")
                else:
                    self.notify(
                        f"Job {job.job_id} failed (exit={job.exit_code}). Check logs.",
                        severity="error",
                    )

        metrics_path = resolve_live_log_path(
            self.train_cfg.metrics_log_path, workspace_dir=self.paths.workspace_dir
        )
        if metrics_path != self.metrics_reader.path:
            self.metrics_reader = MetricsLogReader(metrics_path)
        new_records = await asyncio.to_thread(self.metrics_reader.poll_new)
        if new_records:
            self.state.ingest_iterations(new_records)
            self._refresh_iteration_table()
        self._redraw_charts()

    async def _refresh_hardware(self) -> None:
        snap = await asyncio.to_thread(query_system_snapshot, str(self.paths.workspace_dir))
        self.sys_snapshot = snap
        self.state.ingest_gpu(snap.primary_gpu)

        bar = self.query_one("#gpu-bar", GpuTelemetryBar)
        bar.update_telemetry(
            snap, self.state.active_stage, self.train_cfg.model_name, ascii_mode=self.ascii_mode
        )

        hw_tbl = self.query_one("#hw-table", DataTable)
        hw_tbl.clear()
        deg = "C" if self.ascii_mode else "°C"
        ok_sym = "OK" if self.ascii_mode else "✓"
        no_sym = "NO" if self.ascii_mode else "✗"
        if snap.gpus:
            for g in snap.gpus:
                hw_tbl.add_row(
                    str(g.index),
                    g.name,
                    f"{g.vram_used_gb:.1f} / {g.vram_total_gb:.0f} GB",
                    f"{g.gpu_util_pct:.0f}%",
                    f"{g.temp_c:.0f}{deg}",
                    f"{g.power_w:.0f}/{g.power_limit_w:.0f}W",
                    f"{g.sm_clock_mhz}MHz",
                    g.driver_version,
                    f"sm_{g.compute_cap.replace('.', '')} {ok_sym if g.bf16_supported else no_sym}",
                )
        else:
            hw_tbl.add_row("-", "No NVIDIA GPU detected (CPU/macOS preview mode)", "-", "-", "-", "-", "-", "-", "-")

        tier = classify_gpu_tier(snap.primary_gpu)
        rec = recommend_for_gpu(snap.primary_gpu)
        self.query_one("#hw-tier-summary", Static).update(
            f"Tier: {tier} | Recommended: {rec.model_name} (~{rec.estimated_vram_gb:.1f} GB BF16, "
            f"{rec.target_per_domain:,}/domain) | Host: {snap.cpu_cores} cores, "
            f"RAM {snap.ram_used_gb:.0f}/{snap.ram_total_gb:.0f} GB, DiskFree {snap.disk_free_gb:.0f} GB"
        )
        await self._rebuild_preset_cards()

    async def _rebuild_preset_cards(self) -> None:
        grid = self.query_one("#preset-grid", Container)
        presets = build_upscale_presets(self.sys_snapshot.primary_gpu)
        existing = list(grid.children)
        if len(existing) == len(presets) and all(
            isinstance(c, PresetCard) and c.preset.fit_status == p.fit_status and c.preset.preset_id == p.preset_id
            for c, p in zip(existing, presets)
        ):
            return
        await grid.remove_children()
        for preset in presets:
            await grid.mount(PresetCard(preset))

    async def _refresh_env_status(self) -> None:
        target_py = str(self.paths.venv_python) if self.paths.venv_python.exists() else sys.executable
        status = await asyncio.to_thread(check_environment_status, target_py, self.paths)
        self.env_status = status

        tbl = self.query_one("#setup-table", DataTable)
        tbl.clear()
        tbl.add_row("Python", "OK" if status.get("python_version") else "MISSING", str(status.get("python", "-")))
        tbl.add_row("VirtualEnv", "ACTIVE" if status.get("venv_active") else "EXTERNAL", str(self.paths.venv_dir))
        tbl.add_row("Astral uv", "OK" if status.get("uv_available") else "MISSING", "hardlink wheel cache")
        tbl.add_row("tmux", "OK" if status.get("tmux_available") else "MISSING", "recommended for SSH runs")
        tbl.add_row("HF_TOKEN", "SET" if status.get("hf_token_set") else "UNSET", str(self.paths.hf_token_path))

        for pkg, info in status.get("packages", {}).items():
            ok = bool(info.get("installed"))
            ver = info.get("version") or "-"
            tbl.add_row(pkg, "OK" if ok else "MISSING", str(ver))

        self.query_one("#setup-paths-info", Static).update(
            f"Workspace : {self.paths.workspace_dir}\n"
            f"Venv      : {self.paths.venv_dir}\n"
            f"UV Cache  : {self.paths.uv_cache_dir}\n"
            f"UV Python : {self.paths.uv_python_dir}\n"
            f"HF_HOME   : {self.paths.hf_home}\n"
            f"Logs Dir  : {self.paths.logs_dir}"
        )

        if is_full_stack_ready(status):
            self.state.set_stage_status("setup", "done")
            self.query_one("#stepper-row", PipelineStepper).refresh_statuses(
            self.state.stage_status, ascii_mode=self.ascii_mode
        )

    def _populate_config_widgets(self) -> None:
        self.query_one("#cfg-ds-target", Input).value = str(self.dataset_cfg.target_per_domain)
        self.query_one("#cfg-ds-magicoder", Input).value = str(self.dataset_cfg.magicoder_python_share)
        self.query_one("#cfg-ds-val", Input).value = str(self.dataset_cfg.val_ratio)
        self.query_one("#cfg-ds-hamming", Input).value = str(self.dataset_cfg.simhash_max_hamming)
        self.query_one("#cfg-ds-diversity", Input).value = str(self.dataset_cfg.diversity_band_ratio)
        self.query_one("#cfg-ds-topic-cap", Input).value = str(self.dataset_cfg.max_topic_share)
        self.query_one("#cfg-ds-oversample", Input).value = str(self.dataset_cfg.oversample_factor_for_tokenizer)
        self.query_one("#cfg-ds-cybersplit", Input).value = self.dataset_cfg.cybersec_split
        self.query_one("#cfg-ds-outdir", Input).value = self.dataset_cfg.output_dir

        self.query_one("#cfg-train-model", Select).value = self.train_cfg.model_name
        self.query_one("#cfg-train-maxlen", Input).value = str(self.train_cfg.max_seq_length)
        self.query_one("#cfg-train-r", Input).value = str(self.train_cfg.lora_r)
        self.query_one("#cfg-train-alpha", Input).value = str(self.train_cfg.lora_alpha)
        self.query_one("#cfg-train-bs", Input).value = str(self.train_cfg.per_device_train_batch_size)
        self.query_one("#cfg-train-ga", Input).value = str(self.train_cfg.gradient_accumulation_steps)
        self.query_one("#cfg-train-lr", Input).value = str(self.train_cfg.learning_rate)
        self.query_one("#cfg-train-warmup", Input).value = str(self.train_cfg.warmup_steps)
        self.query_one("#cfg-train-epochs", Input).value = str(self.train_cfg.num_train_epochs)
        self.query_one("#cfg-train-maxsteps", Input).value = str(self.train_cfg.max_steps)
        self.query_one("#cfg-train-sched", Select).value = self.train_cfg.lr_scheduler_type
        self.query_one("#cfg-train-mods", Select).value = self.train_cfg.target_modules
        self.query_one("#cfg-train-resp-only", Switch).value = self.train_cfg.train_on_responses_only
        self.query_one("#cfg-train-packing", Switch).value = self.train_cfg.packing
        self.query_one("#cfg-train-merged", Switch).value = self.train_cfg.save_merged_bf16
        self.query_one("#cfg-train-quants", Input).value = ",".join(self.train_cfg.gguf_quants)
        self.query_one("#cfg-train-outdir", Input).value = self.train_cfg.output_dir
        self.query_one("#cfg-train-ggufdir", Input).value = self.train_cfg.gguf_dir
        self.query_one("#hf-dataset-repo", Input).value = self.train_cfg.hf_dataset_repo
        self.query_one("#hf-model-repo", Input).value = self.train_cfg.hf_model_repo
        self.query_one("#hf-private-switch", Switch).value = self.train_cfg.hf_private
        self._update_vram_fit_banner()

    def _update_vram_fit_banner(self) -> None:
        try:
            model_val = str(self.query_one("#cfg-train-model", Select).value or self.train_cfg.model_name)
            bs = max(1, int(self.query_one("#cfg-train-bs", Input).value or self.train_cfg.per_device_train_batch_size))
            ctx = max(256, int(self.query_one("#cfg-train-maxlen", Input).value or self.train_cfg.max_seq_length))
            r = max(4, int(self.query_one("#cfg-train-r", Input).value or self.train_cfg.lora_r))
            ga = max(1, int(self.query_one("#cfg-train-ga", Input).value or self.train_cfg.gradient_accumulation_steps))
            target_dom = max(100, int(self.query_one("#cfg-ds-target", Input).value or self.dataset_cfg.target_per_domain))
        except ValueError:
            return

        est_gb = estimate_bf16_lora_vram_gb(model_val, bs, ctx, r)
        gpu = self.sys_snapshot.primary_gpu
        msg = Text()
        msg.append(" BF16 LoRA Fit ", style="bold #0b0f17 on #a78bfa")
        msg.append(f" {model_val} | Est VRAM: ~{est_gb:.1f} GB | Eff Batch: {bs * ga} | Dataset: {target_dom * 2:,} rows ", style="bold #e2e8f0")
        if gpu and gpu.available:
            if est_gb <= gpu.vram_total_gb * 0.82:
                msg.append(f"│ FITS comfortably on {gpu.name} ({gpu.vram_total_gb:.0f} GB)", style="bold #34d399")
            elif est_gb <= gpu.vram_total_gb * 0.95:
                msg.append(f"│ TIGHT on {gpu.name} ({gpu.vram_total_gb:.0f} GB)", style="bold #fbbf24")
            else:
                msg.append(f"│ OOM RISK on {gpu.name} ({gpu.vram_total_gb:.0f} GB) — upscale GPU or lower batch/ctx", style="bold #fb7185")
        else:
            msg.append("│ No NVIDIA GPU detected locally", style="#fbbf24")
        self.query_one("#vram-fit-banner", Static).update(msg)

    def _collect_configs_from_widgets(self) -> tuple[PipelineConfig, TrainConfig]:
        ds = PipelineConfig.from_yaml(self.dataset_cfg_path) if self.dataset_cfg_path.exists() else PipelineConfig()
        tr = TrainConfig.from_yaml(self.train_cfg_path) if self.train_cfg_path.exists() else TrainConfig()

        ds.target_per_domain = int(self.query_one("#cfg-ds-target", Input).value)
        ds.magicoder_python_share = float(self.query_one("#cfg-ds-magicoder", Input).value)
        ds.val_ratio = float(self.query_one("#cfg-ds-val", Input).value)
        ds.simhash_max_hamming = int(self.query_one("#cfg-ds-hamming", Input).value)
        ds.diversity_band_ratio = float(self.query_one("#cfg-ds-diversity", Input).value)
        ds.max_topic_share = float(self.query_one("#cfg-ds-topic-cap", Input).value)
        ds.oversample_factor_for_tokenizer = float(self.query_one("#cfg-ds-oversample", Input).value)
        ds.cybersec_split = self.query_one("#cfg-ds-cybersplit", Input).value.strip() or "test"
        ds.output_dir = to_workspace_relative(
            self.query_one("#cfg-ds-outdir", Input).value.strip(),
            self.paths.workspace_dir,
        )

        model_name = str(self.query_one("#cfg-train-model", Select).value)
        ds.model_name = model_name
        ds.max_seq_length = int(self.query_one("#cfg-train-maxlen", Input).value)

        tr.model_name = model_name
        tr.precision = "bf16"
        tr.load_in_4bit = False
        tr.max_seq_length = ds.max_seq_length
        tr.lora_r = int(self.query_one("#cfg-train-r", Input).value)
        tr.lora_alpha = int(self.query_one("#cfg-train-alpha", Input).value)
        tr.per_device_train_batch_size = int(self.query_one("#cfg-train-bs", Input).value)
        tr.gradient_accumulation_steps = int(self.query_one("#cfg-train-ga", Input).value)
        tr.learning_rate = float(self.query_one("#cfg-train-lr", Input).value)
        tr.warmup_steps = int(self.query_one("#cfg-train-warmup", Input).value)
        tr.num_train_epochs = float(self.query_one("#cfg-train-epochs", Input).value)
        tr.max_steps = int(self.query_one("#cfg-train-maxsteps", Input).value)
        tr.lr_scheduler_type = str(self.query_one("#cfg-train-sched", Select).value)
        tr.target_modules = str(self.query_one("#cfg-train-mods", Select).value)
        tr.train_on_responses_only = bool(self.query_one("#cfg-train-resp-only", Switch).value)
        tr.packing = bool(self.query_one("#cfg-train-packing", Switch).value)
        tr.save_merged_bf16 = bool(self.query_one("#cfg-train-merged", Switch).value)
        raw_quants = self.query_one("#cfg-train-quants", Input).value
        tr.gguf_quants = [q.strip().lower() for q in raw_quants.split(",") if q.strip()] or ["q4_k_m"]
        tr.dataset_dir = ds.output_dir
        tr.output_dir = to_workspace_relative(
            self.query_one("#cfg-train-outdir", Input).value.strip(),
            self.paths.workspace_dir,
        )
        tr.gguf_dir = to_workspace_relative(
            self.query_one("#cfg-train-ggufdir", Input).value.strip(),
            self.paths.workspace_dir,
        )
        tr.metrics_log_path = to_workspace_relative(
            self.train_cfg.metrics_log_path,
            self.paths.workspace_dir,
        )
        tr.hf_dataset_repo = self.query_one("#hf-dataset-repo", Input).value.strip()
        tr.hf_model_repo = self.query_one("#hf-model-repo", Input).value.strip()
        tr.hf_private = bool(self.query_one("#hf-private-switch", Switch).value)

        tr.validate()
        return ds, tr

    def _save_both_configs(self) -> bool:
        try:
            ds, tr = self._collect_configs_from_widgets()
            ds.to_yaml(self.dataset_cfg_path)
            tr.to_yaml(self.train_cfg_path)
        except Exception as exc:
            self.notify(f"Config validation error: {exc}", severity="error")
            self._append_log(f"Config save failed: {exc}")
            return False

        self.dataset_cfg = ds
        self.train_cfg = tr
        self._update_vram_fit_banner()
        self.notify("Saved configs/dataset_config.yaml and configs/train_config.yaml", severity="information")
        self._append_log("Saved dataset_config.yaml and train_config.yaml")
        return True

    def _refresh_iteration_table(self) -> None:
        tbl = self.query_one("#iter-table", DataTable)
        tbl.clear()
        for rec in list(self.state.recent_iterations)[-25:][::-1]:
            tbl.add_row(
                f"{rec.step}/{rec.max_steps}" if rec.max_steps else str(rec.step),
                f"{rec.epoch:.2f}",
                f"{rec.loss:.4f}" if rec.loss is not None else "-",
                f"{rec.eval_loss:.4f}" if rec.eval_loss is not None else "-",
                f"{rec.learning_rate:.1e}" if rec.learning_rate is not None else "-",
                f"{rec.grad_norm:.2f}" if rec.grad_norm is not None else "-",
                f"{rec.tokens_per_sec:.0f}" if rec.tokens_per_sec is not None else "-",
                f"{rec.gpu_vram_used_mb / 1024:.1f}G" if rec.gpu_vram_used_mb else "-",
                f"{rec.gpu_util_pct:.0f}%" if rec.gpu_util_pct is not None else "-",
            )

    def _redraw_charts(self) -> None:
        win = self._loss_window_modes[self._loss_window_idx]
        win_lbl = "All" if win == 0 else f"Last {win}"
        loss_series = self.state.train_loss_series[-win:] if win else self.state.train_loss_series
        eval_series = self.state.eval_loss_series[-win:] if win else self.state.eval_loss_series

        eta_txt = ""
        if self.state.eta_seconds is not None and self.state.eta_seconds > 0:
            total_m = int(self.state.eta_seconds) // 60
            hrs, mins = divmod(total_m, 60)
            eta_txt = f"ETA {hrs}h{mins:02d}m | " if hrs else f"ETA {mins}m | "

        pct_txt = (
            f" ({(self.state.current_step / self.state.max_steps) * 100:.1f}%)"
            if self.state.max_steps > 0
            else ""
        )
        last_rec = self.state.recent_iterations[-1] if self.state.recent_iterations else None
        extra_meta = ""
        if last_rec is not None:
            if last_rec.learning_rate is not None:
                extra_meta += f" | lr {last_rec.learning_rate:.2e}"
            if last_rec.grad_norm is not None:
                extra_meta += f" | gnorm {last_rec.grad_norm:.3f}"

        self.query_one("#chart-loss", BrailleChartWidget).set_data(
            loss_series,
            second_series=eval_series,
            title=f"Loss [{win_lbl}] (raw + EMA, click: zoom)",
            footer_meta=f"{eta_txt}step {self.state.current_step}/{self.state.max_steps}{pct_txt} | ep {self.state.current_epoch:.2f}{extra_meta}",
            ascii_mode=self.ascii_mode,
            show_ema=True,
        )

        mode = self._metric_modes[self._metric_idx]
        if mode == "tok_s":
            m_series = self.state.tok_s_series[-win:] if win else self.state.tok_s_series
            m_title, m_unit = "Throughput tok/s (click: cycle)", ""
            clip_out = True
        elif mode == "grad_norm":
            m_series = self.state.grad_norm_series[-win:] if win else self.state.grad_norm_series
            m_title, m_unit = "Grad Norm (click: cycle)", ""
            clip_out = True
        else:
            m_series = self.state.lr_series[-win:] if win else self.state.lr_series
            m_title, m_unit = "Learning Rate (click: cycle)", ""
            clip_out = False

        self.query_one("#chart-metric", BrailleChartWidget).set_data(
            m_series,
            title=m_title,
            unit=m_unit,
            footer_meta=f"samples={len(m_series)} | logging_steps={self.train_cfg.logging_steps}",
            ascii_mode=self.ascii_mode,
            clip_outliers=clip_out,
        )

        gpu = self.sys_snapshot.primary_gpu
        deg = "C" if self.ascii_mode else "°C"
        self.query_one("#chart-gpu-util", BrailleChartWidget).set_data(
            list(self.state.gpu_util_history),
            title="GPU Utilization %",
            unit="%",
            y_min=0.0,
            y_max=100.0,
            footer_meta=(
                f"{gpu.power_w:.0f}W | {gpu.temp_c:.0f}{deg} | {gpu.sm_clock_mhz} MHz"
                if gpu
                else "No GPU telemetry"
            ),
            ascii_mode=self.ascii_mode,
        )

        vram_max = gpu.vram_total_gb if gpu and gpu.vram_total_gb > 0 else 24.0
        self.query_one("#chart-vram", BrailleChartWidget).set_data(
            list(self.state.vram_gb_history),
            title=f"VRAM Used / {vram_max:.0f} GB",
            unit="G",
            y_min=0.0,
            y_max=vram_max,
            footer_meta=(
                f"free {gpu.vram_free_gb:.1f} GB ({100.0 - gpu.vram_pct:.0f}% free)"
                if gpu
                else "CPU preview"
            ),
            ascii_mode=self.ascii_mode,
        )

    def _load_existing_reports(self) -> None:
        ds_dir = self._resolve_path(self.dataset_cfg.output_dir)
        rep_file = ds_dir / "dataset_report.json"
        pre_log = self.query_one("#preprocess-report-view", RichLog)
        prev_log = self.query_one("#preprocess-preview-view", RichLog)
        pre_log.clear()
        prev_log.clear()

        if rep_file.exists():
            try:
                rep = json.loads(rep_file.read_text(encoding="utf-8"))
                pre_log.write(json.dumps(rep, indent=2))
                self.state.set_stage_status("preprocess", "done")
            except Exception as exc:
                pre_log.write(f"Error loading report: {exc}")
        else:
            pre_log.write(f"No dataset_report.json yet at {rep_file}")

        train_jsonl = ds_dir / "train_chatml.jsonl"
        if train_jsonl.exists():
            try:
                with train_jsonl.open("r", encoding="utf-8") as fh:
                    for idx in range(4):
                        line = fh.readline()
                        if not line:
                            break
                        rec = json.loads(line)
                        txt = rec.get("text", "")
                        prev_log.write(
                            f"=== Sample {idx + 1} [{rec.get('domain')} | {rec.get('source')} | "
                            f"{rec.get('topic')} | score={rec.get('quality_score')} | tok={rec.get('token_count')}] ==="
                        )
                        prev_log.write(txt[:600])
                        prev_log.write(f"ends_with_<|im_end|>={txt.endswith('<|im_end|>')}\n")
            except Exception as exc:
                prev_log.write(f"Preview error: {exc}")
        else:
            prev_log.write(f"No train_chatml.jsonl yet at {train_jsonl}")

        out_dir = self._resolve_path(self.train_cfg.output_dir)
        eval_file = out_dir / "eval_report.json"
        eval_tbl = self.query_one("#eval-table", DataTable)
        eval_tbl.clear()
        ok_sym = "OK" if self.ascii_mode else "✓"
        no_sym = "FAIL" if self.ascii_mode else "✗"
        if eval_file.exists():
            try:
                er = json.loads(eval_file.read_text(encoding="utf-8"))
                for row in er.get("results", []):
                    eval_tbl.add_row(
                        str(row.get("id")),
                        str(row.get("domain")),
                        ok_sym if row.get("stopped_on_eos") else no_sym,
                        ok_sym if row.get("refusal_free") else no_sym,
                        "-" if row.get("python_ast_valid") is None else (ok_sym if row.get("python_ast_valid") else no_sym),
                        str(row.get("tokens_per_sec")),
                    )
                self.state.set_stage_status("eval", "done")
            except Exception:
                pass

        if (out_dir / "run_summary.json").exists():
            self.state.set_stage_status("train", "done")

        gguf_dir = self._resolve_path(self.train_cfg.gguf_dir)
        exp_file = gguf_dir / "export_report.json"
        exp_log = self.query_one("#export-report-view", RichLog)
        exp_log.clear()
        if exp_file.exists():
            exp_log.write(exp_file.read_text(encoding="utf-8"))
            self.state.set_stage_status("export", "done")
        else:
            exp_log.write(f"No export_report.json yet at {exp_file}")

        self.query_one("#stepper-row", PipelineStepper).refresh_statuses(
            self.state.stage_status, ascii_mode=self.ascii_mode
        )

    def _target_python(self) -> str:
        if self.paths.venv_python.exists():
            return str(self.paths.venv_python)
        return sys.executable

    def _ensure_no_running_job(self) -> bool:
        if self.job_manager.is_running():
            self.notify("A job is already running. Click 'Stop Job' first.", severity="warning")
            return False
        return True

    def launch_provisioning(self, force_reinstall: bool = False) -> None:
        if not self._ensure_no_running_job():
            return
        write_env_file(self.paths)
        steps_objs = build_provision_plan(
            self.paths, self.repo_dir, self.env_status, force_reinstall=force_reinstall
        )
        steps = [
            {
                "stage": "setup",
                "label": s.label,
                "command": s.command,
                "env_overrides": s.env_overrides,
            }
            for s in steps_objs
        ]
        job = self.job_manager.launch(
            steps=steps,
            repo_dir=self.repo_dir,
            python_exe=sys.executable,
            env_overrides=build_job_env(self.paths),
        )
        self._attach_to_job(job)
        self._append_log(f"Started detached provisioning job {job.job_id} (pid={job.pid}).", also_setup=True)

    def launch_stages(
        self,
        stages: list[str],
        smoke_preprocess: bool = False,
        resume_latest: bool = False,
    ) -> None:
        if not self._ensure_no_running_job():
            return
        if not self._save_both_configs():
            return

        py = self._target_python()
        env_over = build_job_env(self.paths)
        steps: list[dict[str, Any]] = []
        for stage in stages:
            if stage == "preprocess":
                cmd = [
                    py,
                    str(self.repo_dir / "scripts" / "build_dataset.py"),
                    "--config",
                    str(self.dataset_cfg_path),
                ]
                if smoke_preprocess:
                    cmd.extend(["--max-rows-per-source", "500", "--skip-tokenizer"])
                label = "Preprocess & curate dataset (smoke)" if smoke_preprocess else "Preprocess & curate dataset"
            elif stage == "train":
                if not resume_latest:
                    self.state.reset_training_series()
                self.metrics_reader = MetricsLogReader(
                    resolve_live_log_path(
                        self.train_cfg.metrics_log_path, workspace_dir=self.paths.workspace_dir
                    )
                )
                cmd = [
                    py,
                    str(self.repo_dir / "scripts" / "train.py"),
                    "--config",
                    str(self.train_cfg_path),
                ]
                if resume_latest:
                    cmd.append("--resume-latest")
                label = (
                    f"Resume BF16 LoRA ({self.train_cfg.model_name})"
                    if resume_latest
                    else f"Train BF16 LoRA ({self.train_cfg.model_name})"
                )
            elif stage == "eval":
                cmd = [
                    py,
                    str(self.repo_dir / "scripts" / "evaluate.py"),
                    "--config",
                    str(self.train_cfg_path),
                ]
                label = "Run unfiltered smoke evaluation"
            elif stage == "export":
                cmd = [
                    py,
                    str(self.repo_dir / "scripts" / "export_gguf.py"),
                    "--config",
                    str(self.train_cfg_path),
                ]
                label = f"Export GGUF ({', '.join(self.train_cfg.gguf_quants)})"
            else:
                continue
            steps.append({"stage": stage, "label": label, "command": cmd, "env_overrides": env_over})

        if not steps:
            return
        job = self.job_manager.launch(
            steps=steps,
            repo_dir=self.repo_dir,
            python_exe=py,
            env_overrides=env_over,
        )
        self._attach_to_job(job)
        self._append_log(f"Started detached job {job.job_id} (stages={stages}, pid={job.pid}).")

    def action_switch_tab(self, tab_id: str) -> None:
        # Clear focus before hiding the active TabPane; otherwise Textual 8.x
        # auto-focuses a sibling inside the outgoing pane and snaps back.
        self.set_focus(None)
        self.query_one("#main-tabs", TabbedContent).active = tab_id

    async def action_refresh_all(self) -> None:
        await self._refresh_hardware()
        await self._refresh_env_status()
        self._load_existing_reports()
        self._redraw_charts()
        self.notify("Telemetry & reports refreshed.")

    def action_save_configs(self) -> None:
        self._save_both_configs()

    async def action_toggle_ascii(self) -> None:
        self.ascii_mode = not self.ascii_mode
        self.query_one("#stepper-row", PipelineStepper).refresh_statuses(
            self.state.stage_status, ascii_mode=self.ascii_mode
        )
        await self._refresh_hardware()
        self._load_existing_reports()
        self._redraw_charts()
        mode_lbl = "Pure ASCII (SSH/tmux safe)" if self.ascii_mode else "Unicode Braille"
        self.notify(f"Switched renderer -> {mode_lbl}")

    def action_stop_active_job(self) -> None:
        if self.job_manager.stop_active():
            self._append_log("SIGTERM sent to detached job process group.")
            self.notify("Stopping active job...", severity="warning")
        else:
            self.notify("No active job running.")

    def _on_quit_modal_result(self, choice: str | None) -> None:
        if choice == "detach":
            self.exit()
        elif choice == "stop":
            self.job_manager.stop_active()
            self.exit()

    async def action_quit(self) -> None:
        job = self.job_manager.get_active_job()
        if job is not None and job.status == "running":
            self.push_screen(
                QuitConfirmScreen(job.job_id, job.current_stage, job.pid),
                callback=self._on_quit_modal_result,
            )
        else:
            self.exit()

    def on_stage_clicked(self, event: StageClicked) -> None:
        mapping = {
            "setup": "tab-setup",
            "preprocess": "tab-preprocess",
            "train": "tab-dashboard",
            "eval": "tab-eval-export",
            "export": "tab-eval-export",
        }
        tab = mapping.get(event.stage_id, "tab-dashboard")
        self.action_switch_tab(tab)

    def on_chart_clicked(self, event: ChartClicked) -> None:
        if event.chart_id == "chart-loss":
            self._loss_window_idx = (self._loss_window_idx + 1) % len(self._loss_window_modes)
            self._redraw_charts()
        elif event.chart_id == "chart-metric":
            self._metric_idx = (self._metric_idx + 1) % len(self._metric_modes)
            self._redraw_charts()
        elif event.chart_id in ("chart-gpu-util", "chart-vram"):
            self.run_worker(self._refresh_hardware())

    def on_preset_apply_requested(self, event: PresetApplyRequested) -> None:
        self._apply_upscale_preset(event.preset)

    def _apply_upscale_preset(self, preset: UpscalePreset) -> None:
        apply_preset(preset, self.train_cfg, self.dataset_cfg)
        self.dataset_cfg.to_yaml(self.dataset_cfg_path)
        self.train_cfg.to_yaml(self.train_cfg_path)
        self._populate_config_widgets()
        self.notify(
            f"Applied preset: {preset.model_name} ({preset.target_per_domain:,}/domain, ctx={preset.max_seq_length}, r={preset.lora_r})",
            severity="information",
        )
        self._append_log(f"Applied GPU upscale preset: {preset.label} [{preset.model_name}]")

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id and event.input.id.startswith("cfg-"):
            self._update_vram_fit_banner()

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id and event.select.id.startswith("cfg-"):
            self._update_vram_fit_banner()

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-run-next":
            nxt = self.state.next_recommended_stage()
            if nxt == "setup":
                self.launch_provisioning(force_reinstall=False)
            else:
                self.launch_stages([nxt])
        elif bid == "btn-run-all":
            self.launch_stages(["preprocess", "train", "eval", "export"])
        elif bid == "btn-run-train":
            self.launch_stages(["train"])
        elif bid == "btn-resume-train":
            self.launch_stages(["train"], resume_latest=True)
        elif bid == "btn-stop-job":
            self.action_stop_active_job()
        elif bid == "btn-dash-refresh":
            await self.action_refresh_all()
        elif bid == "btn-provision":
            self.launch_provisioning(force_reinstall=False)
        elif bid == "btn-force-provision":
            self.launch_provisioning(force_reinstall=True)
        elif bid == "btn-recheck-env":
            await self._refresh_env_status()
        elif bid == "btn-probe-stack":
            if not self._ensure_no_running_job():
                return
            py = self._target_python()
            job = self.job_manager.launch(
                steps=[
                    {
                        "stage": "setup",
                        "label": "Verify Unsloth, CUDA, BF16, and transformers",
                        "command": [
                            py,
                            "-c",
                            "from unsloth import FastLanguageModel; import torch, transformers; "
                            "print('Probe OK:', torch.__version__, torch.cuda.is_available(), transformers.__version__)",
                        ],
                        "env_overrides": build_job_env(self.paths),
                    }
                ],
                repo_dir=self.repo_dir,
                python_exe=py,
                env_overrides=build_job_env(self.paths),
            )
            self._attach_to_job(job)
        elif bid == "btn-save-hf-token":
            token = self.query_one("#input-hf-token", Input).value.strip()
            if token:
                tok_path = save_hf_token(self.paths, token)
                self.query_one("#input-hf-token", Input).value = ""
                await self._refresh_env_status()
                self.notify(f"Saved HF token cleanly to {tok_path}.")
            else:
                self.notify("Paste a Hugging Face token first.", severity="warning")
        elif bid == "btn-hw-refresh":
            await self._refresh_hardware()
        elif bid == "btn-hw-apply-rec":
            rec = recommend_for_gpu(self.sys_snapshot.primary_gpu)
            self._apply_upscale_preset(rec)
        elif bid == "btn-cfg-save":
            self._save_both_configs()
        elif bid == "btn-cfg-autoscale":
            rec = recommend_for_gpu(self.sys_snapshot.primary_gpu)
            self._apply_upscale_preset(rec)
        elif bid == "btn-size-25k":
            self.query_one("#cfg-ds-target", Input).value = "25000"
            self._update_vram_fit_banner()
        elif bid == "btn-size-30k":
            self.query_one("#cfg-ds-target", Input).value = "30000"
            self._update_vram_fit_banner()
        elif bid == "btn-size-50k":
            self.query_one("#cfg-ds-target", Input).value = "50000"
            self._update_vram_fit_banner()
        elif bid == "btn-cfg-reload":
            self.dataset_cfg = PipelineConfig.from_yaml(self.dataset_cfg_path)
            self.train_cfg = TrainConfig.from_yaml(self.train_cfg_path)
            self._populate_config_widgets()
            self.notify("Reloaded configs from YAML.")
        elif bid == "btn-pre-full":
            self.launch_stages(["preprocess"], smoke_preprocess=False)
        elif bid == "btn-pre-smoke":
            self.launch_stages(["preprocess"], smoke_preprocess=True)
        elif bid == "btn-pre-reload":
            self._load_existing_reports()
        elif bid == "btn-eval-run":
            self.launch_stages(["eval"])
        elif bid == "btn-export-run":
            self.launch_stages(["export"])
        elif bid == "btn-hf-push-dataset":
            self.launch_hf_publish("dataset")
        elif bid == "btn-hf-push-model":
            self.launch_hf_publish("model")
        elif bid == "btn-eval-reload":
            self._load_existing_reports()

    def launch_hf_publish(self, target: str) -> None:
        if not self._ensure_no_running_job():
            return
        if not self._save_both_configs():
            return

        repo_id = (
            self.train_cfg.hf_dataset_repo if target == "dataset" else self.train_cfg.hf_model_repo
        ).strip()
        if not repo_id:
            field_lbl = "Dataset Repo" if target == "dataset" else "Model Repo"
            self.notify(
                f"Enter a {field_lbl} (e.g. username/cyberllm-{target}) first.",
                severity="warning",
            )
            return

        py = self._target_python()
        env_over = build_job_env(self.paths)
        cmd = [
            py,
            str(self.repo_dir / "scripts" / "publish_hf.py"),
            "--config",
            str(self.train_cfg_path),
            "--target",
            target,
        ]
        if target == "dataset":
            cmd.extend(["--dataset-repo", repo_id])
        else:
            cmd.extend(["--model-repo", repo_id])
            if self.train_cfg.save_merged_bf16:
                cmd.append("--include-merged")
        if not self.train_cfg.hf_private:
            cmd.append("--public")

        label = f"Publish {target} to HF Hub ({repo_id}, private={self.train_cfg.hf_private})"
        job = self.job_manager.launch(
            steps=[{"stage": "export", "label": label, "command": cmd, "env_overrides": env_over}],
            repo_dir=self.repo_dir,
            python_exe=py,
            env_overrides=env_over,
        )
        self._attach_to_job(job)
        self._append_log(f"Started detached HF Hub publish job {job.job_id}: {label}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch CyberLLM BF16 TUI.")
    parser.add_argument("--repo-dir", type=str, default=None)
    parser.add_argument("--no-auto-setup", action="store_true")
    args = parser.parse_args(argv)

    repo = Path(args.repo_dir).resolve() if args.repo_dir else Path.cwd().resolve()
    app = CyberLLMApp(repo_dir=repo, auto_setup=not args.no_auto_setup)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
