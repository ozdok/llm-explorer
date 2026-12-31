# LLM Explorer

A fast, zero-load tool for inspecting local **`.safetensors` and `.gguf`** checkpoints, designing mixed-precision quantization recipes, and simulating **VRAM vs. System RAM placement** — including per-pass/per-token (decode) and per-batch (prefill) PCIe streaming estimates for offloaded MoE experts.

![LLM Explorer Windows GUI](screenshot/llm-explorer-screenshot.png)

Available in two flavors under `src/`:
- **`src/llm_explorer_cpp/`** — Native C++20 + Win32 dark-mode GUI (`llm-explorer.exe`, static CRT, zero external dependencies, ~673 KB single file)
- **`src/llm_explorer_py/`** — Python + Textual TUI (`llm-explorer`, aligned parser, grouper, profile loader, and estimator)

## Features

- **Zero-load inspection (`.safetensors` + `.gguf`):** Header-only parsing (`config.json`, `model.safetensors.index.json`, pre-packed `U8(4B)` 4-bit parameter recovery, `tie_word_embeddings` dedupe, missing-shard warnings, and streaming GGUF v2/v3 KV & tensor-info tables) with zero GPU/RAM weight allocation.
- **External MTP / drafter support:** Load an auxiliary MTP/DFlash/DSpark checkpoint via **`Select MTP…`** (`.exe`), automatically greyed out when no MTP tensors are present.
- **Clean grouping + portable JSON profiles:**
  - Built-in minimal **`Auto`** fallback (`Attention` → `FFN` → flat `Embeddings` → flat `Output` → `Other`) — rows split cleanly by normalized tensor name + uppercase dtype (`NVFP4`, `Q8_0`, `BF16`, `F32`, etc.) with compact layer ranges (`Layers`).
  - **`Profile → Export AI Prompt (.txt)…`** generates an upload-ready prompt file containing your checkpoint metadata and unique tensor list for any AI platform (Gemini, Claude, ChatGPT, Hermes, local) to emit a downloadable `<model>.json` profile with categories, `sensitivity` (`LOW`/`MED`/`HIGH`/`CRIT`), and `description`.
  - **`Profile → Load Profile…`** loads any `.json` profile from anywhere on disk (no required `profiles/` directory, keeping `llm-explorer.exe` fully portable).
  - Color-coded sensitivity badges appear right in the **`Info`** column; clicking **`Info`** displays the profile note with a fallback to web search.
- **Accurate pre-quantized & aux scale math:** Separate rows for external `.scale` aux tensors so savings match disk bytes exactly (e.g., `0 B` saved when setting `NVFP4` weights with external `.scale` to `NVFP4 + gs16`).
- **Hardware popup & dual memory bars (`.exe`):**
  - 9 desktop GPU presets (`RTX 3070/3080/3090`, `RTX 4070/4080/4090`, `RTX 5070/5080/5090`) + **`Custom`** VRAM (GB) input.
  - **`System RAM (GB)`** input + matching **System RAM** progress bar beneath VRAM.
  - Independent **`PCIe Gen`** (`Gen 3`–`6`) × **`PCIe Lanes`** (`x1`/`x4`/`x8`/`x16`) scaling linearly by `lanes / 16`.
- **MoE PCIe streaming & `App Info`:**
  - Reports decode (`B = 1`) and prefill (editable `Batch Size:`) PCIe floors.
  - MTP weights stream **once per decode pass** (never multiplied by `N`); offloaded MoE experts expand by the unique-expert union `1 - (1 - K/E)^N` assuming **100% draft acceptance** and no VRAM expert cache.
  - **`App Info`** clearly documents all assumptions (including that OS, driver/browser, CUDA context, compute buffers, scratchpads, and KV cache memory are **not** subtracted from capacity).

## Quickstart

### Native Windows `.exe` (`src/llm_explorer_cpp/`)

Requires Visual Studio Build Tools 2022 + CMake:

```powershell
cd src\llm_explorer_cpp
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\llm-explorer.exe
```

### Python TUI (`src/llm_explorer_py/`)

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Launch the interactive TUI
.venv/bin/llm-explorer /path/to/model_dir_or_file.gguf

# Non-interactive text summary
.venv/bin/llm-explorer /path/to/model_dir_or_file.safetensors --summary

# Run unit tests (including headless Textual Pilot smoke test)
.venv/bin/pytest -v
```

### Python TUI Keybindings

| Key | Action |
| :--- | :--- |
| `q` / `Q` | Cycle target precision forward / backward |
| `p` | Toggle placement (`VRAM` ↔ `RAM`) |
| `b` / `B` | Step prefill batch size `B` (`16` → `4096`) |
| `g` | Toggle grouping (`component` ↔ `layer`) |
| `?` / click `[?]` | Open tailored quantization-sensitivity search |
| `x` / `Ctrl+C` | Quit |

## Project Layout

```text
llm-explorer/
├── pyproject.toml
├── README.md
├── tests/
│   ├── test_parser.py          # .safetensors (single/sharded/tied/U8-packed) + .gguf v2/v3
│   ├── test_estimator.py       # QuantScheme bpp/bytes, PCIe presets, B<=256 vs B>256
│   └── test_grouper_and_app.py # Auto + JSON profiles, prompt export, Textual Pilot test
└── src/
    ├── llm_explorer_cpp/       # Native Win32 C++20 dark-mode GUI (static CRT, single .exe)
    │   ├── CMakeLists.txt
    │   ├── src/                # main.cpp, parser.cpp, grouper.cpp, estimator.cpp, json.hpp
    │   └── tests/              # core_tests (CTest)
    └── llm_explorer_py/        # Python + Textual TUI (aligned core logic)
        ├── models.py
        ├── parser.py
        ├── grouper.py
        ├── estimator.py
        ├── lookup.py
        └── app.py
```

## License

MIT — see [`LICENSE`](LICENSE).
