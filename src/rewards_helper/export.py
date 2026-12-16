"""JSONL andmestiku eksport uurimisteedest LoRA/QLoRA järeltreenimiseks.

Projekti teema: Microsoft Rewardsi igapäevane abiline ja kohaliku LLM-iga
    uurimistee (Rewards Companion & Adaptive LLM Research Trail).
Autorid: Kaspar Pedaja, Taavi Vaino
Eeskujuna kasutatud allikad:
    - Hugging Face TRL SFTTrainer vestlusformaadi dokumentatsioon (https://huggingface.co/docs/trl/)
    - Pythoni standardteegi json ja pathlib dokumentatsioon (https://docs.python.org/3/library/json.html)
Muu oluline info:
    - Kirjutab alati UTF-8 kodeeringus JSONL-failid (turvaline Windows/Linux/macOS vahel).
    - Ei nõua raskeid masinõppeteeke, et eksport töötaks otse TUI-st ja käsurealt.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rewards_helper.db import Database
from rewards_helper.models import AngleType, FollowUpSuggestion, TrailTransition

SFT_SYSTEM_PROMPT = (
    "You suggest one natural, curious follow-up search query based on the user's "
    "current research trail. Respond strictly as JSON with keys: query, angle, reason."
)


def _format_user_prompt(prior_queries: list[str]) -> str:
    lines = ["Current research trail:"]
    for idx, q in enumerate(prior_queries, start=1):
        lines.append(f"{idx}. {q.strip()}")
    return "\n".join(lines)


def transition_to_sft_record(transition: TrailTransition) -> dict[str, Any]:
    """Convert a single TrailTransition into a TRL/ChatML messages JSON object."""
    assistant_obj = FollowUpSuggestion(
        query=transition.chosen_query,
        angle=transition.angle,
        reason=transition.reason or "Natural follow-up search step.",
    )
    return {
        "messages": [
            {"role": "system", "content": SFT_SYSTEM_PROMPT},
            {"role": "user", "content": _format_user_prompt(transition.prior_queries)},
            {
                "role": "assistant",
                "content": assistant_obj.model_dump_json(),
            },
        ]
    }


def export_transitions_jsonl(
    db: Database,
    output_path: Path,
    only_upvoted: bool = False,
) -> int:
    """Export positive trail transitions from SQLite to UTF-8 JSONL.

    Returns the number of exported records.
    """
    transitions = db.get_positive_transitions(include_unrated_chosen=not only_upvoted)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with dest.open("w", encoding="utf-8", newline="\n") as fh:
        for transition in transitions:
            record = transition_to_sft_record(transition)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


_DEMO_TRANSITIONS: list[tuple[list[str], str, AngleType, str]] = [
    (
        ["how do solid-state batteries work"],
        "solid state vs lithium ion energy density",
        "comparison",
        "Compares energy density and charging performance against commercial lithium-ion cells.",
    ),
    (
        ["how do solid-state batteries work", "solid state vs lithium ion energy density"],
        "sulfide vs oxide solid electrolytes dendrite prevention",
        "deep_dive",
        "Explores the core material science challenge preventing lithium dendrite growth.",
    ),
    (
        ["how do solid-state batteries work", "solid state vs lithium ion energy density"],
        "automakers testing solid state batteries in production cars",
        "practical",
        "Shows which electric vehicle manufacturers are closest to real-world deployment.",
    ),
    (
        ["how do solid-state batteries work"],
        "manufacturing cost bottlenecks for solid state batteries",
        "counterpoint",
        "Highlights why mass production remains expensive despite lab breakthroughs.",
    ),
    (
        ["how do solid-state batteries work"],
        "sodium ion batteries for grid storage",
        "adjacent",
        "Branches to a parallel next-generation battery chemistry focused on low cost.",
    ),
    (
        ["what is eBPF in Linux"],
        "how the Linux eBPF verifier guarantees kernel safety",
        "deep_dive",
        "Explains static verification checks that prevent kernel crashes.",
    ),
    (
        ["what is eBPF in Linux", "how the Linux eBPF verifier guarantees kernel safety"],
        "eBPF vs kernel modules for network observability",
        "comparison",
        "Contrasts eBPF safety and maintainability against traditional loadable modules.",
    ),
    (
        ["what is eBPF in Linux"],
        "beginner bpftrace one liners for Linux profiling",
        "practical",
        "Gives hands-on commands to observe syscalls and latency immediately.",
    ),
    (
        ["what is eBPF in Linux"],
        "eBPF security risks and container escape concerns",
        "counterpoint",
        "Examines privilege requirements and historical verifier vulnerabilities.",
    ),
    (
        ["why is the sky blue Rayleigh scattering"],
        "why are sunsets red instead of blue",
        "deep_dive",
        "Extends scattering physics to longer atmospheric path lengths at dusk.",
    ),
    (
        ["why is the sky blue Rayleigh scattering"],
        "Rayleigh scattering vs Mie scattering in clouds",
        "comparison",
        "Explains why clouds look white while clear air looks blue.",
    ),
    (
        ["why is the sky blue Rayleigh scattering"],
        "what color is the sky on Mars",
        "adjacent",
        "Applies atmospheric dust scattering principles to another planet.",
    ),
    (
        ["how does LoRA fine tuning work"],
        "low rank matrix decomposition math in LoRA",
        "deep_dive",
        "Breaks down how A and B adapter matrices approximate weight updates.",
    ),
    (
        ["how does LoRA fine tuning work", "low rank matrix decomposition math in LoRA"],
        "QLoRA 4 bit NF4 quantization vs full precision LoRA",
        "comparison",
        "Compares VRAM savings and accuracy tradeoffs on consumer GPUs.",
    ),
    (
        ["how does LoRA fine tuning work"],
        "choosing LoRA rank r and alpha hyperparameters",
        "practical",
        "Provides concrete starting values for small instruction-tuning datasets.",
    ),
    (
        ["how does LoRA fine tuning work"],
        "when is RAG better than fine tuning an LLM",
        "counterpoint",
        "Clarifies tasks where retrieval outperforms weight updates.",
    ),
    (
        ["how does LoRA fine tuning work"],
        "DPO preference optimization after SFT",
        "adjacent",
        "Introduces the next post-training stage using chosen vs rejected pairs.",
    ),
    (
        ["how do heat pumps work in freezing weather"],
        "cold climate heat pump COP efficiency below zero",
        "deep_dive",
        "Explains vapor-injection compressors and coefficient of performance drops.",
    ),
    (
        ["how do heat pumps work in freezing weather"],
        "air source heat pump vs ground source geothermal cost",
        "comparison",
        "Compares upfront installation cost against winter heating efficiency.",
    ),
    (
        ["how do heat pumps work in freezing weather"],
        "heat pump defrost cycle energy usage",
        "practical",
        "Shows what actually happens when outdoor coils frost over in winter.",
    ),
    (
        ["history of the Viking Age in the Baltic"],
        "Estonian Salme ship burials archaeological findings",
        "deep_dive",
        "Examines one of the earliest and most significant pre-Viking ship burials.",
    ),
    (
        ["history of the Viking Age in the Baltic"],
        "Varangian trade routes vs western Viking raids",
        "comparison",
        "Contrasts eastern river commerce toward Byzantium with North Sea expeditions.",
    ),
    (
        ["how does SQLite achieve ACID transactions"],
        "SQLite WAL mode vs rollback journal performance",
        "comparison",
        "Compares write-ahead logging concurrency against classic rollback journals.",
    ),
    (
        ["how does SQLite achieve ACID transactions"],
        "SQLite pragmas for desktop app reliability",
        "practical",
        "Lists practical settings like foreign_keys and synchronous modes.",
    ),
    (
        ["how does SQLite achieve ACID transactions"],
        "when to switch from SQLite to PostgreSQL",
        "counterpoint",
        "Identifies multi-writer and network scale limits where Postgres fits better.",
    ),
]


def write_demo_dataset(output_path: Path) -> int:
    """Write a curated starter SFT JSONL dataset for testing the LoRA pipeline."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    with dest.open("w", encoding="utf-8", newline="\n") as fh:
        for prior_queries, chosen_query, angle, reason in _DEMO_TRANSITIONS:
            assistant_obj = FollowUpSuggestion(
                query=chosen_query,
                angle=angle,
                reason=reason,
            )
            record = {
                "messages": [
                    {"role": "system", "content": SFT_SYSTEM_PROMPT},
                    {"role": "user", "content": _format_user_prompt(prior_queries)},
                    {"role": "assistant", "content": assistant_obj.model_dump_json()},
                ]
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(_DEMO_TRANSITIONS)


def validate_jsonl_dataset(path: Path) -> int:
    """Validate every line of an exported SFT JSONL file and return record count."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Dataset file not found: {src}")

    count = 0
    with src.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            messages = obj.get("messages")
            if not isinstance(messages, list) or len(messages) != 3:
                raise ValueError(f"Line {lineno}: expected 'messages' list of length 3.")
            roles = [m.get("role") for m in messages]
            if roles != ["system", "user", "assistant"]:
                raise ValueError(f"Line {lineno}: unexpected message roles {roles!r}.")
            FollowUpSuggestion.model_validate_json(messages[2]["content"])
            count += 1
    return count
