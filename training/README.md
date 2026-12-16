# Isolated LoRA / QLoRA Fine-Tuning Pipeline

The optional LoRA / QLoRA fine-tuning scripts live in this directory so heavy ML dependencies (`torch`, `transformers`, `peft`, `trl`) stay completely isolated from the lightweight core TUI package.

## Files

- `export_dataset.py` — Exports your SQLite chosen/upvoted trails (or generates a curated 25-example starter set with `--seed-demo`) to UTF-8 SFT JSONL.
- `train_lora.py` — Fine-tunes `Qwen/Qwen2.5-0.5B-Instruct` with LoRA/QLoRA and automatic hardware fallback (supports `--dry-run` for quick dataset/config validation).
- `compare_models.py` — Runs side-by-side generation comparing the untuned base model vs. your saved LoRA adapter on any seed query.
- `Modelfile.template` — Template for registering a merged GGUF back into Ollama.

## 1. Export Trails (Works in the Main `.venv`)

```bash
# Option A: Export your personal SQLite trails (or press 'e' inside the TUI):
rewards-helper --export data/trails_sft.jsonl

# Option B: Generate the curated 25-example starter dataset to test right away:
python training/export_dataset.py --seed-demo --output data/demo_trails_sft.jsonl --validate

# Validate dataset + inspect detected hardware without downloading weights:
python training/train_lora.py --dataset data/demo_trails_sft.jsonl --dry-run
```

## 2. Set Up the Isolated Training Environment

Use **Python 3.11 or 3.12** for `.venv-train`, as CUDA wheels for PyTorch and `bitsandbytes` often lag behind newer Python releases (such as Python 3.14).

### Linux / macOS
```bash
uv venv --python 3.12 .venv-train
source .venv-train/bin/activate
pip install -r training/requirements-train.txt
# Optional: enable 4-bit NF4 QLoRA on NVIDIA CUDA GPUs (fits in 4 GB VRAM)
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

## 3. Train & Compare

`train_lora.py` automatically detects your hardware:
1. **NVIDIA CUDA + `bitsandbytes`** -> 4-bit NF4 QLoRA (`Qwen/Qwen2.5-0.5B-Instruct`, fits comfortably in 4 GB VRAM)
2. **NVIDIA CUDA (without `bitsandbytes`) / Apple Silicon (`mps`)** -> `float16` LoRA
3. **CPU-only** -> `float32` LoRA fallback (try `--epochs 1` for a quick test)

```bash
python training/train_lora.py --dataset data/demo_trails_sft.jsonl --output-dir models/trail-lora --epochs 2
python training/compare_models.py "how do solid-state batteries work" --adapter models/trail-lora
```

You can also pass a multi-step trail separated by `->`:

```bash
python training/compare_models.py "how do solid-state batteries work -> solid state vs lithium ion energy density" --adapter models/trail-lora
```

See `Modelfile.template` if you later merge and convert the adapter to GGUF for Ollama.
