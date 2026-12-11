# Isolated Training Environment (Planned — Milestone 4)

The optional LoRA / QLoRA fine-tuning scripts live here so heavy ML dependencies (`torch`, `transformers`, `peft`, `trl`) stay completely isolated from the lightweight core TUI package.

## Recommended Python Version

Use **Python 3.11 or 3.12** for the training virtual environment, as PyTorch and `bitsandbytes` wheels often lag behind newer Python releases (such as Python 3.14).

### Linux / macOS
```bash
uv venv --python 3.12 .venv-train
source .venv-train/bin/activate
pip install -r training/requirements-train.txt
# Optional: enable 4-bit NF4 QLoRA on NVIDIA CUDA GPUs (ideal for 4 GB VRAM)
pip install bitsandbytes
```

### Windows (PowerShell)
```powershell
uv venv --python 3.12 .venv-train
.\.venv-train\Scripts\Activate.ps1
pip install -r training/requirements-train.txt
# Optional: enable 4-bit NF4 QLoRA on NVIDIA CUDA GPUs
pip install bitsandbytes
```

## Hardware Strategy (Planned Scripts)

1. **NVIDIA CUDA + `bitsandbytes`** -> 4-bit NF4 QLoRA (`Qwen/Qwen2.5-0.5B-Instruct`, fits in 4 GB VRAM)
2. **NVIDIA CUDA (without `bitsandbytes`) / Apple Silicon (`mps`)** -> `float16` / `bfloat16` LoRA
3. **CPU-only** -> `float32` LoRA fallback for small demo datasets
