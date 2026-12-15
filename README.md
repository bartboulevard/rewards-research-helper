# Rewards Companion & Adaptive LLM Research Trail

> **Project Status**: **Milestone 3 (Textual Terminal UI)**.
> Includes the full interactive two-pane Textual TUI (Daily Rewards Companion + Adaptive LLM Research Trail), SQLite persistence, adaptive few-shot memory, async Ollama client + offline `--mock` mode, manual browser helpers, and automated tests.
> See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the system design and Milestone 4 (LoRA / QLoRA fine-tuning pipeline).

A cross-platform **Textual** terminal application (**Linux, Windows, macOS**) designed to pair:

1. **Manual Daily Rewards Companion**: A local SQLite checklist and streak tracker with explicit keyboard shortcuts to open the Microsoft Rewards dashboard or a search query in your default browser—only when you press the key.
2. **Adaptive LLM Research Trail**: Type a quick seed query and let a local **Ollama** model suggest 3–5 natural follow-up directions across varied exploration angles (`deep_dive`, `comparison`, `practical`, `counterpoint`, `adjacent`).
3. **Hybrid Learning Loop**:
   - **Immediate (In-Context Steering)**: Chosen and upvoted trail steps are ranked and injected as few-shot examples into subsequent prompts.
   - **Hands-On ML (LoRA / QLoRA Fine-Tuning)**: Export trails to UTF-8 JSONL and fine-tune a small local model (`Qwen/Qwen2.5-0.5B-Instruct`) with Hugging Face `transformers`, `peft`, and `trl`.

---

## Quickstart (Cross-Platform)

Requires **Python 3.11+**.

### Linux / macOS

```bash
cd rewards-research-helper
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Windows (PowerShell)

```powershell
cd rewards-research-helper
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### Run the Textual TUI

```bash
# Offline demo mode (works immediately on any OS without Ollama):
rewards-helper --mock

# Live mode (uses local Ollama):
rewards-helper
```

### TUI Keybindings

| Key | Action |
| :--- | :--- |
| `n` | Focus seed query input to start a new research trail |
| `Enter` | Follow the highlighted suggestion and branch the next follow-ups |
| `o` | Open the highlighted query in Bing in your default browser |
| `r` | Open the Microsoft Rewards dashboard in your default browser |
| `+` / `-` | Upvote (`+1`) or downvote (`-1`) the highlighted suggestion |
| `b` | Step back one level in the current trail to explore another branch |
| `a` | Add a custom task to your daily checklist |
| `q` / `Ctrl+Q` | Quit |

### CLI Diagnostics & Tests

```bash
rewards-helper --info
rewards-helper --suggest "how do solid-state batteries work" --mock
rewards-helper --check-ollama
pytest -v
```

*(Pass `--save` with `--suggest` if you want to persist the generated preview session into SQLite.)*

---

## Configuration & Data Locations

Copy `.env.example` to `.env` to override defaults (or set `REWARDS_HELPER_*` environment variables).

By default, SQLite data is stored in your OS-standard user data directory via `platformdirs`:

| OS | Default Database Path |
| :--- | :--- |
| **Linux** | `~/.local/share/rewards-research-helper/app.db` |
| **Windows** | `%LOCALAPPDATA%\rewards-research-helper\app.db` |
| **macOS** | `~/Library/Application Support/rewards-research-helper/app.db` |

---

## Planned Local LLM Setup (Ollama)

When Milestone 2–3 lands, live trail suggestions will talk to a local Ollama server (`http://localhost:11434`), alongside an offline `--mock` mode for zero-setup reviews:

- **Arch Linux**: `sudo pacman -S ollama-cuda` (or `ollama` for CPU) then `sudo systemctl enable --now ollama`
- **Ubuntu / Debian / other Linux**: `curl -fsSL https://ollama.com/install.sh | sh`
- **Windows**: `winget install Ollama.Ollama` (or download from [ollama.com](https://ollama.com))
- **macOS**: `brew install ollama` then `ollama serve`

Recommended default model (fits comfortably in 4 GB VRAM):

```bash
ollama pull qwen2.5:3b
```

For the optional isolated LoRA fine-tuning setup, see [training/README.md](training/README.md).

---

## License

[MIT](LICENSE)
