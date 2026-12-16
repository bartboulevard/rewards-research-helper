"""Platvormiülene LoRA/QLoRA järeltreenimise skript uurimistee järelpäringutele.

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - Hugging Face PEFT (LoRA) dokumentatsioon (https://huggingface.co/docs/peft/)
    - Hugging Face TRL SFTTrainer dokumentatsioon (https://huggingface.co/docs/trl/)
    - QLoRA 4-bit NF4 kvantimise juhend (https://huggingface.co/docs/transformers/quantization/bitsandbytes)
Muu oluline info:
    - Valib riistvarapõhise treeningrežiimi automaatselt:
      CUDA + bitsandbytes (4-bit QLoRA, sobib 4 GB VRAM-iga GPU-le) ->
      CUDA/MPS fp16 LoRA -> CPU fp32 LoRA.
    - Soovitatav käivitada eraldi Python 3.11/3.12 virtuaalkeskkonnas (.venv-train).
    - Toetab --dry-run lippu andmestiku ja konfiguratsiooni kontrollimiseks
      ilma mudelit alla laadimata.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def detect_training_backend() -> tuple[str, str]:
    """Detect the best available training backend without crashing if torch is absent."""
    if importlib.util.find_spec("torch") is None:
        return (
            "unavailable",
            "PyTorch is not installed in this environment. Activate .venv-train "
            "(Python 3.11/3.12) and install training/requirements-train.txt.",
        )

    import torch

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        has_bnb = importlib.util.find_spec("bitsandbytes") is not None
        if has_bnb:
            return ("cuda_qlora_4bit", f"NVIDIA CUDA ({gpu_name}) + bitsandbytes 4-bit NF4 QLoRA")
        return ("cuda_fp16", f"NVIDIA CUDA ({gpu_name}) fp16 LoRA (bitsandbytes not installed)")

    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return ("mps_fp16", "Apple Silicon MPS fp16 LoRA")

    return ("cpu_fp32", "CPU float32 LoRA fallback (slower; recommended with small --epochs)")


def count_valid_jsonl_records(dataset_path: Path) -> int:
    """Quick UTF-8 structural validation of the SFT JSONL dataset."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {dataset_path}. "
            "Run `python training/export_dataset.py --seed-demo` or `rewards-helper --export` first."
        )
    count = 0
    with dataset_path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            msgs = obj.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 2:
                raise ValueError(f"Line {lineno}: expected a 'messages' list.")
            count += 1
    if count == 0:
        raise ValueError(f"Dataset file {dataset_path} contains 0 training examples.")
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train_lora.py",
        description="Fine-tune a compact open LLM with LoRA/QLoRA on exported research trails.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/demo_trails_sft.jsonl"),
        help="Path to UTF-8 SFT JSONL dataset.",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Hugging Face model ID (default fits comfortably in 4 GB VRAM).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/trail-lora"),
        help="Directory where the trained LoRA adapter and tokenizer will be saved.",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate.")
    parser.add_argument("--lora-r", type=int, default=8, help="LoRA rank r.")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA scaling alpha.")
    parser.add_argument("--max-seq-length", type=int, default=512, help="Max token sequence length.")
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=4,
        help="Gradient accumulation steps (batch size is fixed to 1 for low VRAM).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset and print detected hardware + training config without training.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    record_count = count_valid_jsonl_records(args.dataset)
    backend, backend_desc = detect_training_backend()

    print(f"Dataset:        {args.dataset} ({record_count} example(s))")
    print(f"Base model:     {args.base_model}")
    print(f"Output dir:     {args.output_dir}")
    print(f"Hardware mode:  {backend_desc}")
    print(
        f"LoRA config:    r={args.lora_r}, alpha={args.lora_alpha}, "
        f"epochs={args.epochs}, lr={args.lr}, max_len={args.max_seq_length}"
    )

    if args.dry_run:
        print("\nDry run complete (dataset valid; no model weights downloaded or trained).")
        return 0

    if backend == "unavailable":
        print(f"\nError: {backend_desc}", file=sys.stderr)
        return 1

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    dataset = load_dataset("json", data_files=str(args.dataset), split="train")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {}
    if backend == "cuda_qlora_4bit":
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model_kwargs["device_map"] = "auto"
    elif backend == "cuda_fp16":
        model_kwargs["torch_dtype"] = torch.float16
        model_kwargs["device_map"] = "auto"
    elif backend == "mps_fp16":
        model_kwargs["torch_dtype"] = torch.float16
    else:
        model_kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)
    model.config.use_cache = False

    if backend == "cuda_qlora_4bit":
        model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    sft_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "logging_steps": 1,
        "save_strategy": "epoch",
        "gradient_checkpointing": backend != "cpu_fp32",
        "fp16": backend in {"cuda_qlora_4bit", "cuda_fp16"},
        "bf16": False,
        "report_to": "none",
    }

    sft_sig = inspect.signature(SFTConfig.__init__)
    if "max_length" in sft_sig.parameters:
        sft_kwargs["max_length"] = args.max_seq_length
    elif "max_seq_length" in sft_sig.parameters:
        sft_kwargs["max_seq_length"] = args.max_seq_length

    training_args = SFTConfig(**sft_kwargs)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": dataset,
        "peft_config": peft_config,
    }
    trainer_sig = inspect.signature(SFTTrainer.__init__)
    if "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig.parameters:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()

    trainer.model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"\nSaved LoRA adapter and tokenizer to {args.output_dir}")
    print(
        "Next step: compare base vs. tuned outputs with:\n"
        f"  python training/compare_models.py \"how do solid-state batteries work\" "
        f"--base-model {args.base_model} --adapter {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
