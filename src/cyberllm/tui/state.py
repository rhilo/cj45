"""Shared in-memory telemetry & stage-status state for the CyberLLM TUI."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from cyberllm.hardware.gpu import GpuSnapshot
from cyberllm.train.metrics import IterationRecord

STAGE_ORDER: tuple[str, ...] = ("setup", "preprocess", "train", "eval", "export")
STAGE_LABELS: dict[str, str] = {
    "setup": "Setup",
    "preprocess": "Preprocess",
    "train": "Train BF16",
    "eval": "Smoke Eval",
    "export": "Export GGUF",
}


@dataclass
class PipelineState:
    """Rolling hardware telemetry and per-iteration training series."""

    gpu_util_history: deque[float] = field(default_factory=lambda: deque(maxlen=180))
    vram_pct_history: deque[float] = field(default_factory=lambda: deque(maxlen=180))
    vram_gb_history: deque[float] = field(default_factory=lambda: deque(maxlen=180))
    temp_history: deque[float] = field(default_factory=lambda: deque(maxlen=180))
    power_history: deque[float] = field(default_factory=lambda: deque(maxlen=180))

    train_loss_series: list[float] = field(default_factory=list)
    eval_loss_series: list[float | None] = field(default_factory=list)
    tok_s_series: list[float] = field(default_factory=list)
    grad_norm_series: list[float] = field(default_factory=list)
    lr_series: list[float] = field(default_factory=list)
    recent_iterations: deque[IterationRecord] = field(default_factory=lambda: deque(maxlen=100))

    stage_status: dict[str, str] = field(
        default_factory=lambda: {s: "idle" for s in STAGE_ORDER}
    )
    active_stage: str | None = None
    active_run_id: str = ""
    current_step: int = 0
    max_steps: int = 0
    current_epoch: float = 0.0
    eta_seconds: float | None = None

    def ingest_gpu(self, gpu: GpuSnapshot | None) -> None:
        if gpu is None or not gpu.available:
            return
        self.gpu_util_history.append(gpu.gpu_util_pct)
        self.vram_pct_history.append(gpu.vram_pct)
        self.vram_gb_history.append(gpu.vram_used_gb)
        self.temp_history.append(gpu.temp_c)
        self.power_history.append(gpu.power_w)

    def reset_training_series(self) -> None:
        self.train_loss_series.clear()
        self.eval_loss_series.clear()
        self.tok_s_series.clear()
        self.grad_norm_series.clear()
        self.lr_series.clear()
        self.recent_iterations.clear()
        self.current_step = 0
        self.max_steps = 0
        self.current_epoch = 0.0
        self.eta_seconds = None
        self.active_run_id = ""

    def ingest_iterations(self, records: list[IterationRecord]) -> None:
        for rec in records:
            if self.active_run_id and rec.run_id and rec.run_id != self.active_run_id:
                self.reset_training_series()
            if rec.run_id:
                self.active_run_id = rec.run_id

            self.current_step = max(self.current_step, rec.step)
            self.max_steps = max(self.max_steps, rec.max_steps)
            self.current_epoch = rec.epoch
            self.eta_seconds = rec.eta_seconds
            self.recent_iterations.append(rec)

            if rec.loss is not None:
                self.train_loss_series.append(rec.loss)
                self.eval_loss_series.append(rec.eval_loss)
            elif rec.eval_loss is not None:
                if self.eval_loss_series:
                    self.eval_loss_series[-1] = rec.eval_loss
                else:
                    self.eval_loss_series.append(rec.eval_loss)

            if rec.tokens_per_sec is not None:
                self.tok_s_series.append(rec.tokens_per_sec)
            if rec.grad_norm is not None:
                self.grad_norm_series.append(rec.grad_norm)
            if rec.learning_rate is not None:
                self.lr_series.append(rec.learning_rate)

    def set_stage_status(self, stage: str, status: str) -> None:
        if stage in self.stage_status:
            self.stage_status[stage] = status
        if status == "running":
            self.active_stage = stage
        elif self.active_stage == stage:
            self.active_stage = None

    def next_recommended_stage(self) -> str:
        for stage in STAGE_ORDER:
            if self.stage_status.get(stage) != "done":
                return stage
        return "export"
