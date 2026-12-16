"""Võrdlusskript baasmudeli ja LoRA-ga järeltreenitud mudeli väljundite kõrvutamiseks.

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - Hugging Face Transformers tekstigeneratsiooni juhend (https://huggingface.co/docs/transformers/main_classes/text_generation)
    - Hugging Face PEFT PeftModel.from_pretrained dokumentatsioon (https://huggingface.co/docs/peft/)
Muu oluline info:
    - Käivitab sama algpäringu nii puhta baasmudeli kui ka salvestatud LoRA
      adapteriga ning kuvab mõlemad vastused kõrvuti.
    - Tuvastab automaatselt CUDA, Apple Silicon (MPS) või CPU riistvara.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from rewards_helper.export import SFT_SYSTEM_PROMPT  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="compare_models.py",
        description="Compare base model vs. LoRA-adapted model follow-up outputs side by side.",
    )
    parser.add_argument(
        "query",
        help="Seed query (or '->'-separated trail) to test.",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Hugging Face base model ID used during training.",
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path("models/trail-lora"),
        help="Path to the saved LoRA adapter directory.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.4)
    return parser


def _generate_response(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
) -> str:
    import torch

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = output_ids[0][inputs["input_ids"].shape[1] :]
    return str(tokenizer.decode(generated, skip_special_tokens=True)).strip()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if importlib.util.find_spec("torch") is None:
        print(
            "Error: PyTorch/Transformers not installed in this environment. "
            "Activate .venv-train and install training/requirements-train.txt.",
            file=sys.stderr,
        )
        return 1

    if not args.adapter.exists():
        print(
            f"Error: LoRA adapter directory not found at {args.adapter}. "
            "Run `python training/train_lora.py` first.",
            file=sys.stderr,
        )
        return 1

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32

    trail_parts = [p.strip() for p in args.query.split("->") if p.strip()]
    numbered = "\n".join(f"{idx}. {part}" for idx, part in enumerate(trail_parts, start=1))
    messages = [
        {"role": "system", "content": SFT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Current research trail:\n{numbered}"},
    ]

    print(f"Device:     {device} ({dtype})")
    print(f"Base model: {args.base_model}")
    print(f"Adapter:    {args.adapter}")
    print(f"Trail:      {' -> '.join(trail_parts)}\n")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype).to(device)
    base_model.eval()
    base_out = _generate_response(
        base_model,
        tokenizer,
        messages,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    tuned_model = PeftModel.from_pretrained(base_model, str(args.adapter))
    tuned_model.eval()
    tuned_out = _generate_response(
        tuned_model,
        tokenizer,
        messages,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    print("=== BASE MODEL ===")
    print(base_out)
    print("\n=== LORA-ADAPTED MODEL ===")
    print(tuned_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
