---
name: llm-explorer-guide
description: Guide users through inspecting models in LLM Explorer.
version: 0.1.0
author: Donovan Larsen (ozdok), Hermes Agent
license: MIT
platforms: [windows, linux, macos]
metadata:
  hermes:
    tags: [llm-explorer, quantization, safetensors, gguf, guide]
    related_skills: [llm-explorer-cli]
---

# LLM Explorer Guide Skill

Walk someone through using **LLM Explorer** — a zero-load tool for inspecting `.safetensors` and `.gguf` checkpoints, planning mixed-precision recipes, and estimating VRAM/RAM placement and MoE PCIe streaming floors. Covers both the standalone Windows `.exe` (`src/llm_explorer_cpp/build/Release/llm-explorer.exe`) and the Python TUI (`src/llm_explorer_py/`).

## When to Use

- Someone asks how to inspect a local checkpoint, test a quant mix, or check if a model fits in VRAM/RAM with LLM Explorer.
- Someone wants to build or load a custom JSON category profile with sensitivity ratings and descriptions.
- Don't use for: running automated headless audits directly from an agent (use `llm-explorer-cli` instead).

## Walkthrough: Windows Desktop App (`llm-explorer.exe`)

1. **Load a model** — Click **`Select Model…`** to pick either a single `.safetensors`/`.gguf` file or a sharded model directory. Only headers are read; nothing is loaded into GPU/RAM.
   - *Done when:* The window title updates to `LLM Explorer - <model-name>` and rows populate the table.
2. **Add an external MTP/drafter (optional)** — If the checkpoint uses a separate speculative drafter (e.g. DFlash/DSpark directory or separate `.gguf`), click **`Select MTP…`** and choose its file or folder. Use `Clear MTP` to remove it.
   - *Done when:* A flat drafter row appears in the table and the **`MTP`** dropdown unlocks.
3. **Configure hardware** — Click **`Hardware…`** to open the dark modal popup:
   - **`GPU`**: Choose from the 9 desktop presets (`RTX 3070/3080/3090`, `RTX 4070/4080/4090`, `RTX 5070/5080/5090`) or **`Custom`** to enter any VRAM capacity in GB.
   - **`System RAM (GB)`**: Enter your total RAM capacity (drives the System RAM progress bar).
   - **`PCIe Gen`** (`Gen 3`–`6`) & **`PCIe Lanes`** (`x1`/`x4`/`x8`/`x16`): Combines linearly (`x16_speed * lanes / 16`) and displays the effective unidirectional H2D link speed live.
   - *Done when:* VRAM/RAM bars and PCIe floor lines reflect your machine.
4. **Build a quantization recipe** — Expand collapsible category parents (`Attention`, `FFN`, `Other`, or your profile's categories) by clicking the parent row. Standalone rows (`Embeddings`, `Output`, external MTP) sit flat at the top level.
   - Columns: `Component`, `Layers`, `Parameters`, `Original Size`, `Original Type`, `Group` (original), `Target Type`, `Group` (target), `Estimated Size`, `Savings`, `Placement`, `Info`.
   - Click a row's **`Target Type`** cell to pick a precision (`KEEP`, `BF16`, `MXFP8`, `FP8`, `INT8`, `NVFP4`, `INT4`), then its **`Group`** cell to choose group size.
   - Click **`Placement`** to toggle `VRAM` ↔ `RAM`. Offloading routed MoE experts triggers decode (`B = 1`) and prefill (`Batch Size:`) PCIe streaming estimates.
   - *Done when:* Every row shows your intended precision/placement and the VRAM/RAM bars fit with comfortable headroom.
5. **Use portable JSON profiles (optional)** — No `profiles/` folder is required:
   - Click **`Profile… → Export AI Prompt (.txt)…`** to save an upload-ready prompt containing the checkpoint metadata and unique normalized tensor list.
   - Upload that `.txt` to any AI platform (Gemini, Claude, ChatGPT, Hermes, local) — it asks for a downloadable `<model-name>.json` containing categories, `flat`/`is_experts`/`is_mtp` flags, `sensitivity` (`LOW`/`MED`/`HIGH`/`CRIT`), and one-sentence `description` notes.
   - Click **`Profile… → Load Profile…`** and select that `.json` from anywhere on disk.
   - **`Info`** displays color-coded sensitivity badges (`LOW` green, `MED` amber, `HIGH` orange, `CRIT` red); clicking **`Info`** opens the description (with an option to search the web).
   - *Done when:* The meta bar shows `profile: <name>` and the `Info` column displays badges.
6. **Check assumptions before sizing** — Click **`App Info`** on the toolbar before finalizing a deployment budget.
   - Key caveat: OS, browser/drivers, CUDA contexts, compute buffers, scratchpads, and the KV cache are **not** subtracted from VRAM or System RAM capacity.
   - MTP estimates assume **100% draft acceptance** (MTP weights stream once per decode pass; routed MoE experts expand by the unique-expert union `1 - (1 - K/E)^N`).

## Quick Reference: Python TUI Keybindings

Launch with `.venv/bin/llm-explorer /path/to/model`.

- `q` / `Q` — cycle target precision forward / backward
- `p` — toggle `VRAM` ↔ `RAM` placement
- `b` / `B` — step prefill batch size `B` (`16` → `4096`)
- `g` — toggle grouping (`component` ↔ `layer`)
- `?` / click `[?]` — open quantization-sensitivity web search
- `x` / `Ctrl+C` — quit

## Pitfalls

- **Treating `Free` headroom as usable KV cache:** Always reserve several GB for the OS, display drivers, CUDA context, and engine scratchpads — LLM Explorer only counts weights and quant metadata.
- **Expecting 0 extra PCIe transfer with MTP on offloaded MoE:** MTP weights themselves stream once per pass, but verifying `N` draft tokens activates the union of their routed experts, and `<100%` acceptance also drags rejected draft experts over PCIe.
- **Expecting `profiles/` autoload:** The `.exe` intentionally does not auto-scan a `profiles/` directory so it stays a portable single file — load profiles explicitly via `Profile… → Load Profile…`.

## Verification

Confirm the user can load a checkpoint, see its `Original Type` / `Group` split cleanly (with `.scale` aux tensors separated so `NVFP4 + gs16` shows `0 B` saved when unchanged), and read both the VRAM and System RAM bars in the bottom panel.
