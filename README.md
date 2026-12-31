# quant-recipe-planner-tui

A fast, zero-load terminal UI (TUI) for inspecting local **`.safetensors` and `.gguf`** checkpoints, designing mixed-precision quantization recipes, and simulating **VRAM vs. System RAM placement**—including per-token (decode) and per-batch (prefill) PCIe streaming estimates for offloaded MoE experts.

> **Status:** Working MVP TUI + unit tests. Export formats are intentionally deferred while target formats are finalized. See [`safetensors_quant_recipe_auditor_tui_design_spec.md`](safetensors_quant_recipe_auditor_tui_design_spec.md) for the design spec.

## Features

- **Zero-load inspection (`.safetensors` + `.gguf`):** Pure-stdlib header and metadata parsing (`config.json`, `model.safetensors.index.json`, pre-packed `U8` 4-bit parameter recovery, `tie_word_embeddings` dedupe, missing-shard warnings, and streaming GGUF v2/v3 KV & tensor-info tables) with zero GPU/RAM weight allocation.
- **Interactive recipe design:** Cycle per-component precisions (`BF16`, `MXFP8`, `FP8`, `INT8`, `NVFP4`, `INT4`), adjust the automatic BF16 cutoff (`t` / `+` / `-`), toggle `VRAM` ↔ `RAM` placement (`p`), and switch between `component` and `layer` grouping (`g`).
- **MoE PCIe streaming estimates:** Unified decode (`B = 1`) and prefill (modifiable batch size `B` via `b` / `B`) streaming math reporting both `stream/batch` and `stream/token`, realistic unidirectional PCIe presets (`Gen4 x4` ~5.5 GB/s through `Gen5 x16` ~52.0 GB/s), and an explicit disclaimer assuming 100% expert coverage at `B > 256`.
- **Component sensitivity lookup:** Click `[?]` or press `?` on any row to open a tailored browser search for that component's quantization sensitivity (with clipboard/toast fallback on headless SSH/WSL).

## Quickstart

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Launch the interactive TUI
.venv/bin/quant-tui /path/to/model_dir_or_file.gguf

# Non-interactive text summary
.venv/bin/quant-tui /path/to/model_dir_or_file.safetensors --summary

# Run unit tests (including headless Textual Pilot smoke test)
.venv/bin/pytest -v
```

## Keybindings

| Key | Action |
| :--- | :--- |
| `q` / `Q` | Cycle target precision forward / backward |
| `p` | Toggle placement (`VRAM` ↔ `RAM`) |
| `t` / `+` / `-` | Adjust automatic BF16 preservation threshold |
| `b` / `B` | Step prefill batch size `B` (`16` → `4096`) |
| `g` | Toggle grouping (`component` ↔ `layer`) |
| `?` / click `[?]` | Open tailored quantization-sensitivity search |
| `x` / `Ctrl+C` | Quit |

## Project Layout

```text
quant-recipe-planner-tui/
├── pyproject.toml
├── README.md
├── tests/
│   ├── test_parser.py          # .safetensors (single/sharded/tied/U8-packed) + .gguf v2/v3
│   ├── test_estimator.py       # QuantScheme bpp/bytes, PCIe presets, B<=256 vs B>256
│   └── test_grouper_and_app.py # HF + GGUF grouping, [?] URL builder, Textual Pilot test
└── src/quant_tui/
    ├── models.py               # Core dataclasses
    ├── parser.py               # Zero-load .safetensors + .gguf header reader
    ├── grouper.py              # HF + GGUF regex presets
    ├── estimator.py            # QuantScheme math, KV headroom & PCIe streaming
    ├── lookup.py               # [?] sensitivity search helper
    └── app.py                  # Textual TUI + --summary CLI
```

## License

TBD
