# Architecture & Design Overview

This document describes the planned architecture, cross-platform design choices, and implementation milestones for **Rewards Companion & Adaptive LLM Research Trail** (`rewards-research-helper`).

## High-Level Flow

```mermaid
flowchart LR
    User["User (Keyboard in Textual TUI)"]
    TUI["Textual TUI\n(Checklist + Research Trail)"]
    DB[("SQLite DB\nStreaks, Trails, Ratings")]
    Mem["Adaptive Memory\n(Few-Shot Retriever)"]
    Ollama["Local Ollama Server\n(qwen2.5:3b)"]
    Browser["Default Web Browser\n(Manual Key Launch Only)"]
    Export["JSONL Exporter\n(data/trails_sft.jsonl)"]
    LoRA["LoRA / QLoRA Trainer\n(Qwen2.5-0.5B + PEFT/TRL)"]

    User <--> TUI
    TUI <--> DB
    TUI -->|"Manual key (o / r)"| Browser
    DB --> Mem
    Mem -->|"System prompt + few-shot examples"| Ollama
    TUI <-->|"Structured JSON follow-ups"| Ollama
    DB --> Export --> LoRA
    LoRA -.->|"Optional merged GGUF / Modelfile"| Ollama
```

## Design Principles

1. **Human-in-the-Loop Only**: Browser links open exclusively via Python's `webbrowser.open_new_tab` on explicit user keypresses. No browser automation or background navigation is used.
2. **Cross-Platform First (Linux, Windows, macOS)**:
   - OS-native application data directories via `platformdirs` (`%LOCALAPPDATA%` on Windows, `~/.local/share` on Linux, `~/Library/Application Support` on macOS).
   - `pathlib.Path` and explicit `encoding="utf-8"` on all file I/O to avoid Windows `cp1252` issues.
   - LF line endings enforced by `.editorconfig`.
   - Local LLM inference delegated to Ollama over standard HTTP (`http://localhost:11434`), with a `--mock` offline mode for zero-setup testing and code review.
3. **Hybrid Learning Loop**:
   - **Immediate**: Rank and inject past chosen/upvoted `(trail_history -> next_query)` transitions as few-shot context in prompts.
   - **Hands-On ML**: Export accumulated trails to ChatML/messages JSONL and fine-tune a small model (`Qwen/Qwen2.5-0.5B-Instruct`) with automatic hardware fallback (CUDA 4-bit QLoRA -> CUDA/MPS `fp16` LoRA -> CPU LoRA).

## Module Layout

| Path | Responsibility | Status |
| :--- | :--- | :--- |
| `src/rewards_helper/config.py` | Cross-platform `Settings` via `pydantic-settings` + `platformdirs` | Ready |
| `src/rewards_helper/models.py` | Pydantic models for structured LLM outputs, tasks, streaks, and trail steps | Ready |
| `src/rewards_helper/db.py` | SQLite persistence for daily checklists, streaks, and branching research trails | Ready |
| `src/rewards_helper/__main__.py` | CLI entry point (Textual TUI + `--info`, `--check-ollama`, `--suggest`, `--export`, `--mock`) | Ready |
| `src/rewards_helper/memory.py` | Adaptive few-shot retriever & preference summary | Ready |
| `src/rewards_helper/llm.py` | Async `OllamaClient` + `MockLLMClient` fallback | Ready |
| `src/rewards_helper/browser.py` | Explicit manual browser launcher (`webbrowser`) | Ready |
| `src/rewards_helper/export.py` | UTF-8 SFT JSONL dataset exporter, validator, and 25-example demo seeder | Ready |
| `src/rewards_helper/tui.py` & `styles.tcss` | Two-pane Textual TUI (Daily Companion + Research Trail + `e` export) | Ready |
| `training/` | Dataset exporter CLI, cross-platform LoRA/QLoRA trainer, base-vs-tuned comparison, Ollama `Modelfile` | Ready |

## Milestones

- **M1 — Scaffolding & Core Data Layer** *(Done)*: Package layout, cross-platform config, SQLite schema/persistence, CLI stub, docs, and smoke tests.
- **M2 — LLM Client & Adaptive Memory** *(Done)*: Ollama structured-output client, mock client, few-shot transition retriever, manual browser helper, and CLI preview commands.
- **M3 — Textual Terminal UI** *(Done)*: Interactive two-pane dashboard with keybindings, branching trail history, ratings, custom tasks modal, and headless Textual tests.
- **M4 — LoRA / QLoRA Pipeline** *(Done)*: Shared UTF-8 JSONL export (`e` in TUI & `--export` CLI), 25-example demo seeder, cross-platform LoRA/QLoRA trainer with `--dry-run`, side-by-side comparison CLI, and Ollama `Modelfile.template`.
