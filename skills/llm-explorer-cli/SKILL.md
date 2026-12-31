---
name: llm-explorer-cli
description: Audit checkpoints headlessly via LLM Explorer CLI or API.
version: 0.1.0
author: Donovan Larsen (ozdok), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [llm-explorer, cli, safetensors, gguf, quantization, headless]
    related_skills: [llm-explorer-guide]
---

# LLM Explorer CLI Skill

Run zero-load `.safetensors` and `.gguf` audits, generate AI profile prompt files, load portable JSON profiles, and compute VRAM/RAM + PCIe MoE streaming estimates headlessly through the `llm-explorer` Python CLI and `llm_explorer_py` package. Zero GPU or RAM weight allocation occurs.

## When to Use

- Inspecting a local `.safetensors` or `.gguf` checkpoint (or sharded directory) without loading weights.
- Reporting exact tensor counts, dtypes, layer ranges, pre-quantization status, or VRAM/RAM budgets for a given GPU/PCIe setup.
- Exporting a `<model>-profile-prompt.txt` file for profile generation or validating an existing profile JSON against a checkpoint.
- Don't use for: walking a human through the Windows GUI buttons (use `llm-explorer-guide`).

## Prerequisites

- Repo virtualenv with `.[dev]` installed, or `uv` with `PYTHONPATH=src`.
- Local path to a `.safetensors` file, `.gguf` file, or checkpoint directory.

## How to Run

### 1. Headless Summary CLI

Invoke through `terminal`:

```text
terminal(command="PYTHONPATH=src uv run --python 3.13 --with textual python -m llm_explorer_py.app /path/to/model --summary --vram 'RTX 5090 (32 GB)' --pcie 'Gen4 x8' --batch 512 --mode component")
```

Or if installed editable in `.venv`:

```text
terminal(command=".venv/bin/llm-explorer /path/to/model --summary")
```

### CLI Flags (from `src/llm_explorer_py/app.py`)

| Flag | Values / Default | Purpose |
| :--- | :--- | :--- |
| `path` | file or dir (required) | `.safetensors`, `.gguf`, or sharded checkpoint directory |
| `--vram` | 9 RTX 30/40/50 presets (default: `"RTX 5090 (32 GB)"`) | GPU VRAM capacity preset |
| `--pcie` | `DEFAULT_PCIE_PRESETS` (default: `"Gen4 x8"`) | Effective unidirectional PCIe preset |
| `--batch` | `16`–`4096` steps (default: `512`) | Prefill batch size `B` |
| `--mtp` | flag | Enable MTP speculative decoding estimate |
| `--mtp-tokens` | `MTP_TOKENS_PER_STEP_OPTIONS` (default: `2`) | Draft tokens per decode pass (assumes 100% acceptance) |
| `--bf16-threshold-gb` | float (default: `0.50`) | Retained compatibility flag |
| `--mode` | `component` \| `layer` (default: `component`) | Grouping mode |
| `--summary` | flag | Print text summary and exit (no TUI) |

### 2. Programmatic Python API (pure stdlib, no Textual needed)

Use when you need custom VRAM/RAM numbers, exact PCIe `Gen × Lanes` math, JSON profile loading, or prompt export:

```text
terminal(command="PYTHONPATH=src python3 -c \"
from llm_explorer_py.parser import load_checkpoint
from llm_explorer_py.grouper import group_checkpoint, load_category_profile, build_profile_prompt_text
from llm_explorer_py.estimator import estimate_plan, effective_pcie_gbps
from llm_explorer_py.models import Placement

rep = load_checkpoint('/path/to/model')
prof = load_category_profile('/path/to/profile.json')  # or None for Auto
groups = group_checkpoint(rep, mode='component', profile=prof)
for g in groups:
    if g.is_experts:
        g.placement = Placement.RAM
plan = estimate_plan(rep.meta, groups, vram_capacity_bytes=32 * 1024**3, pcie_gbps=effective_pcie_gbps(4, 8), batch_size=512)
print(rep.meta.name, len(groups), plan.vram_used_bytes, plan.ram_used_bytes, plan.decode_stream)
\"")
```

## Procedure

1. **Inspect metadata and groups** — Run `--summary` (or call `load_checkpoint` + `group_checkpoint`). Note `meta.format`, `meta.architecture`, `meta.num_layers`, `meta.is_moe`, `meta.is_prequantized`, and any `meta.warnings` (e.g. missing shards).
   - *Done when:* Every tensor group reports uppercase dtype, `orig_bytes`, `params`, and `layers_summary` with zero missing-shard surprises.
2. **Apply profile & placement overrides (if needed)** — Pass `profile=load_category_profile(...)` or call `build_profile_prompt_text(rep)` to generate a `<model>.json` prompt template for any AI.
   - *Done when:* External `.scale` aux tensors stay isolated (`params == 0`, `has_external_scale == True` on their matching weight rows).
3. **Estimate memory & streaming floors** — Call `estimate_plan(...)` using `effective_pcie_gbps(gen, lanes)` and report **exact bytes/GiB**, VRAM/RAM used, and decode/prefill PCIe transfer floors.
   - *Done when:* Your report explicitly states that OS/driver/runtime/KV-cache memory is excluded and that MTP assumes 100% draft acceptance.

## Pitfalls

- **Uppercased dtypes:** Parser normalizes all dtypes to uppercase (`NVFP4`, `Q8_0`, `BF16`, `F32`, `U8(4B)`). Match case-insensitively in scripts.
- **Pure-stdlib imports:** `parser`, `grouper`, `estimator`, `models`, and `lookup` need zero third-party packages; only `app.py` (TUI) imports `textual`.
- **Missing shards:** Sharded safetensors directories parse available headers and append warnings to `report.meta.warnings` instead of failing — always surface them.
- **Estimation limits:** `kv_headroom_bytes` is `vram_capacity - vram_used` for weights only (does not subtract OS/runtime/CUDA/compute buffers), and MTP estimates assume 100% acceptance with no VRAM expert cache.

## Verification

Run the Python test suite via `terminal`:

```text
terminal(command="PYTHONPATH=src uv run --python 3.13 --with textual --with pytest --with pytest-asyncio pytest -v")
```

Confirm all tests pass (`21 passed`).
