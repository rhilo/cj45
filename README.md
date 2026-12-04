# CyberLLM — Unfiltered Cybersecurity + Python SFT (`Qwen/Qwen3.5-Base`, BF16)

End-to-end SSH + `tmux` + self-bootstrapping `btop`-style TUI & modular Python pipeline for fine-tuning `Qwen/Qwen3.5-2B-Base` (with automatic hardware upscaling to `4B-Base`, `9B-Base`, or `27B-Base`) strictly in full `bfloat16` precision — zero `-Instruct` checkpoints, zero 4-bit QLoRA, and GGUF (`Q4_K_M` / `Q8_0`) export for local inference.

## Hard Constraints
- **Base Checkpoints Only:** `Qwen/Qwen3.5-2B-Base` / `4B-Base` / `9B-Base` / `27B-Base` (`FastLanguageModel`, `dtype=torch.bfloat16`, `load_in_4bit=False`).
- **No 4-bit QLoRA:** Qwen3.5 hybrid Gated DeltaNet layers degrade under 4-bit training quantization; `TrainConfig.validate()` rejects `load_in_4bit=True`.
- **ChatML, Response-Only Loss & Safe EOS:** Pure Qwen ChatML (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n...<|im_end|>`) with zero system prompts, `train_on_responses_only=True` (`packing=False` by default so Gated DeltaNet state never leaks across samples), `eos_token="<|im_end|>"`, `pad_token="<|endoftext|>"` (distinct so `<|im_end|>` gets loss), and a clean ChatML template stamped before GGUF export.
- **Trainer Compatibility:** Uses `warmup_steps` in `SFTConfig` (not `warmup_ratio`), imports `unsloth` before `torch`/`trl`/`datasets`, keeps only the pre-formatted `text` column, and sets `per_device_eval_batch_size` equal to train micro-batch size.
- **No `.ipynb` Files:** All code lives in clean modular `.py` files.

---

## RunPod 1-Command Quickstart (SSH + `tmux` + Self-Bootstrapping TUI)

> [!IMPORTANT]
> Always store datasets/logs/checkpoints inside `/workspace` on RunPod — container filesystem outside `/workspace` is wiped on pod restart.
> If `/workspace` is a network volume that rejects `chmod` (`error: chmod on .../config.lock failed: Operation not permitted`), clone the repo into `/root` instead (`cd /root && git clone <your-repo-url> cyberllm && cd cyberllm`) — `tui.py` and all scripts still automatically store datasets, caches, logs, and GGUF exports in `/workspace`.

```bash
tmux new -s cyberllm
cd /workspace
export HF_TOKEN="hf_..."
git clone <your-repo-url> cyberllm && cd cyberllm
python3 tui.py
```

What `python3 tui.py` does automatically:
1. Installs Astral `uv` (if missing), sets `UV_PYTHON_INSTALL_DIR=/workspace/.cache/uv-python` + persistent `/workspace/.cache` hardlinks, creates `/workspace/.venv`, installs lightweight Textual/Rich/PyYAML (~2–4s), and re-execs into `/workspace/.venv/bin/python`.
2. Opens the mouse-clickable `btop`-style TUI and automatically runs visual step-by-step detached provisioning in **Tab 2 (`Setup`)** for `unsloth --torch-backend=auto`, `datasets`, `pyarrow`, `hf_transfer`, and `cyberllm`.
3. Jobs run detached via [`scripts/run_job.py`](scripts/run_job.py) and stream to `/workspace/logs/`; quitting and relaunching `python3 tui.py` reconnects cleanly to any active run.
4. Prefer headless CLI pre-provisioning? Run `bash scripts/setup_runpod.sh && source /workspace/.env.sh`.

---

## TUI Cockpit Overview (`src/cyberllm/tui/`)

- **Persistent Top GPU Bar:** Live NVIDIA driver snitch (`nvidia-smi` every 2s) showing GPU name, driver, compute capability (`sm_89`, `sm_90`, `sm_100`...), native `BF16 ✓` badge, segmented VRAM bar, utilization %, power draw, temp °C, RAM, and disk free.
- **1. Dashboard:** Clickable 5-stage stepper (`Setup` → `Preprocess` → `Train BF16` → `Smoke Eval` → `Export GGUF`), `Run Next Stage` / `Run Full Pipeline` / `Stop Job` controls, 2×2 Unicode Braille `btop` charts (Train+Eval Loss with click-to-zoom, Throughput `tok/s` / `grad_norm` / `lr` click-to-cycle, GPU Util %, VRAM Used GB), live per-iteration `DataTable` (`logging_steps=1`), and detached streaming log tailer.
- **2. Setup:** Live package checklist (checked cleanly via `importlib` without touching CUDA inside the TUI process), progress bar, `$HF_HOME/token` saver (`chmod 600`), and GPU/Unsloth probe.
- **3. Hardware & Upscale:** Inspects detected GPU VRAM and generates 4 one-click BF16 `-Base` presets (`FITS` / `TIGHT` / `OOM`).
- **4. Configs:** Dual live editor for portable relative paths in [`configs/dataset_config.yaml`](configs/dataset_config.yaml) and [`configs/train_config.yaml`](configs/train_config.yaml), quick dataset pills (`25k/50k`, `30k/60k`, `50k/100k`), `RespOnly` / `Packing` toggles, and live BF16 VRAM estimator.
- **5. Preprocess:** Full or 500-row smoke dataset build, funnel/drop/topic/token stats, and ChatML/`<|im_end|>` boundary preview.
- **6. Eval & Export:** Unfiltered 6-prompt smoke test (EOS stop, refusal check, Python `ast.parse()` gate, `tok/s`) and GGUF export (`Q4_K_M`, `Q8_0`, optional merged BF16) with disk + `cmake`/`g++` preflight checks and SHA-256 checksums.

---

## Hardware Auto-Upscaling & Dataset Math

| GPU Tier | VRAM | Recommended `-Base` Checkpoint | Dataset Target (50/50) | Ctx / Batch / LoRA Rank | Est. BF16 VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `tier_12g` (RTX 3060) | 12 GB | `Qwen/Qwen3.5-2B-Base` | `25k + 25k = 50k` | `2048` / `bs=2×8` / `r=32` | ~5.8 GB |
| **`tier_24g` (RTX 4090)** | **24 GB** | **`Qwen/Qwen3.5-2B-Base`** *(or 4B-Base)* | **`30k + 30k = 60k`** | **`4096` / `bs=4×4` / `r=32`** | **~9.4 GB** *(~12.5 GB 4B)* |
| `tier_48g` (A100-40 / L40S / A6000) | 40–48 GB | `Qwen/Qwen3.5-9B-Base` | `40k + 40k = 80k` | `4096` / `bs=4×4` / `r=64` | ~32.2 GB |
| `tier_80g_96g` (A100-80 / H100 / RTX PRO 6000) | 80–96 GB | `Qwen/Qwen3.5-9B-Base` *(or 27B-Base)* | `50k + 50k = 100k` | `4096` / `bs=8×4` / `r=64` | ~43.9 GB *(~66.5 GB 27B)* |
| `tier_140g_plus` (H200 / B200) | 141+ GB | `Qwen/Qwen3.5-27B-Base` | `50k + 50k = 100k` | `8192` / `bs=4×8` / `r=64` | ~111.0 GB |

Why `60k` (`30k` + `30k`) default instead of `400k`: `Magicoder-OSS-Instruct-75K` has ~43k Python rows and `Tested-143k-Python-Alpaca` has ~143.3k (~186k raw Python before AST/dedup filtering). Default `30k` per domain keeps ~68% Python in Magicoder plus only the top ~7% highest-scoring Python-Alpaca rows, paired with the top 30k artifact-dense `Vyber07/cyber-security` rows (~36M tokens/epoch).

---

## Standalone CLI Entrypoints

```bash
python3 scripts/build_dataset.py --config configs/dataset_config.yaml
python3 scripts/train.py --config configs/train_config.yaml
python3 scripts/evaluate.py --config configs/train_config.yaml
python3 scripts/export_gguf.py --config configs/train_config.yaml
```

## Local Development & Verification (Virtual Environment Required)

```bash
python3 -m venv .venv
source .venv/bin/activate
PYTHONPATH=src python -m unittest discover -s tests -v
python tui.py --check-only --no-bootstrap
```
