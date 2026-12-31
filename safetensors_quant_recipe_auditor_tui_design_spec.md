# Checkpoint Quant-Recipe Auditor TUI — Design Spec

A fast, zero-load interactive terminal UI (TUI) for inspecting local **`.safetensors` and `.gguf`** checkpoints, designing mixed-precision quantization recipes, and simulating **VRAM vs. System RAM placement**—including **per-token (decode) and per-batch (prefill) PCIe streaming estimates** for offloaded MoE experts.

---

## 1. Goals & Non-Goals

### Goals
- **Zero-load inspection (`.safetensors` + `.gguf`):** Parse only `.safetensors` JSON headers + `model.safetensors.index.json` + `config.json` **or** `.gguf` binary headers + KV metadata (pure stdlib `struct`)—instant startup on 30B–100B+ checkpoints with zero GPU/RAM weight allocation.
- **Interactive recipe design:** Adjust bit-width and byte-threshold cutoffs (e.g., `< 0.5 GB → Keep BF16`) and watch VRAM, System RAM, and KV headroom update live.
- **Hardware-aware placement:** Model exact placement per component (`VRAM` or `System RAM / CPU Offload`; `Split` deferred past MVP) and compute **bytes streamed over PCIe** for both decode (`B = 1`) and prefill (modifiable batch size `B`).
- **Component sensitivity lookup:** One-click `[?]` button (or `?` key) opens a tailored browser search (`{model_name} {component_group} quantization sensitivity`) with headless/WSL clipboard fallback.
- **Multi-format export:** Generate ready-to-use recipes for multiple toolchains from the same active plan — `compressed-tensors` / `vLLM`, `llama.cpp` (`llama-quantize --tensor-type` for precision + `llama-server -ot` for placement), NVIDIA `ModelOpt` (config stub / layer exclusions), or Markdown summary tables.

### Non-Goals
- Running actual quantization or calibration inside the TUI.
- Loading tensor payloads into memory.

---

## 2. Architecture Overview

| Layer | Responsibility | Suggested Tech |
| :--- | :--- | :--- |
| **Header Parser** | Unified loader emitting normalized `TensorInfo` + `ModelMeta` records. **`.safetensors`:** reads `config.json`, `model.safetensors.index.json` (sharded), and 8-byte JSON headers; handles `tie_word_embeddings` (no double-counting `lm_head`), missing-shard warnings, and already-quantized tensors (`.weight_scale` / `.zero_point` / `.weight_packed`). **`.gguf`:** parses magic/version, KV metadata (`general.architecture`, `<arch>.expert_count`, `<arch>.expert_used_count`), and tensor-info table (single or sharded `*-00001-of-0000N.gguf`) so `llama.cpp` exporters emit exact GGUF tensor regexes (`blk.0.ffn_gate_exps.weight`, etc.) instead of guessing from HF names. | Python stdlib (`json`, `struct`, `pathlib`) |
| **Component Grouper** | Maps tensor names via regex rules (with HF + GGUF presets for Qwen, Gemma, Llama, LFM, DeepSeek) into logical groups: `routed_experts`, `shared_experts`, `attention`, `dense_mlp`, `embeddings/ple`, `lm_head`, `router`, `norms`. | Python dataclasses |
| **Quant & Placement Engine** | Models schemes via a `QuantScheme` dataclass (weight bits, group size, scale bytes, zero-point bytes, optional per-tensor global scale). Computes estimated quantized byte sizes, KV cache headroom, decode (`B = 1`) PCIe streaming, and prefill per-batch (`stream/batch` + `stream/token`) streaming. | Pure Python module (testable standalone) |
| **TUI Frontend** | Renders interactive tables, threshold sliders, target-GPU fit bars, modifiable batch size `B`, and keybindings. | `Textual` (async-friendly, rich widgets, easy CSS styling) |
| **Exporters** | Pluggable exporter registry serializing the active recipe to `compressed-tensors` YAML/JSON + `vLLM` ignore-list, `llama.cpp` (`llama-quantize --tensor-type` precision overrides + `llama-server -ot` device placement), `ModelOpt` exclusion/override stubs, or Markdown report table. | Python stdlib (`urllib.parse`, `webbrowser` for `[?]`) |

---

## 3. Placement & PCIe Streaming Model

This is the core differentiator from simple VRAM calculators: users can assign each component group to **`VRAM`** or **`RAM (Offload)`**, vary the prefill batch size `B`, and immediately see why larger batches amortize offload cost (at the expense of activation VRAM headroom).

### 3.1 Quantization Footprint Formula
Schemes are represented as a `QuantScheme` dataclass: `(weight_bits, group_size, scale_bytes, zp_bytes, tensor_scale_bytes)`. For a component group with $P$ parameters:

$$B_{\text{quant}} = P \cdot \frac{\text{weight\_bits}}{8} + \frac{P}{\text{group\_size}} \cdot (\text{scale\_bytes} + \text{zp\_bytes}) + B_{\text{tensor\_scale}}$$

Examples:
- **NVFP4 (`E2M1` + FP8 block-16 scale + FP32 global scale):** `0.5 + 1/16 = 0.5625 B/param` (**4.50 bits/param**, plus negligible per-tensor FP32 scale).
- **MXFP8 (`FP8` + `E8M0` block-32 scale):** `1.0 + 1/32 = 1.03125 B/param` (**8.25 bits/param**).
- **INT4 asym (`gs=128`, FP16 scale + FP16 zero-point):** `0.5 + 4/128 = 0.53125 B/param` (**4.25 bits/param**).

### 3.2 Decode (`B = 1`) & Prefill (`B`) PCIe Streaming (MoE Offload)
When routed experts are placed in **System RAM**, the expected fraction of unique routed experts touched in a batch of $B$ tokens (assuming uniform routing, no cross-batch expert cache) is:

$$f_{\text{hit}}(B) = \begin{cases} 1 - \left(1 - \dfrac{K_{\text{active}}}{E_{\text{total}}}\right)^B & \text{if } B \le 256 \\[8pt] 1.0 & \text{if } B > 256 \end{cases}$$

Where:
- $B_{\text{experts\_ram}}$ = Total compressed size of offloaded routed experts (GB).
- $K_{\text{active}}$ = Active experts per token (from `config.json`, e.g., `num_experts_per_tok`).
- $E_{\text{total}}$ = Total routed experts per layer (e.g., `num_experts`).
- At **`B = 1` (decode)**, this collapses to $K_{\text{active}} / E_{\text{total}}$.

> **Prefill disclaimer:** For batch sizes **`B > 256`**, this estimator assumes **100% of routed experts are touched per prefill batch** (`f_hit = 1.0`) and streamed once per batch. In practice, skewed routers hit slightly fewer unique experts, making this a conservative upper bound before accounting for any expert cache.

For any modifiable batch size `B`, the TUI reports both:

$$B_{\text{stream/batch}} = B_{\text{experts\_ram}} \cdot f_{\text{hit}}(B), \qquad B_{\text{stream/tok}} = \frac{B_{\text{stream/batch}}}{B}$$

And the raw unidirectional PCIe floor per batch / per token:

$$t_{\text{batch}} = \frac{B_{\text{stream/batch}}}{BW_{\text{pcie}}}, \qquad t_{\text{tok}} = \frac{B_{\text{stream/tok}}}{BW_{\text{pcie}}}$$

### 3.3 Realistic Unidirectional PCIe Bandwidth Presets
Defaults reflect **effective unidirectional host→device payload throughput** (user-overridable):

| Link | Theoretical Max (unidir.) | Default Effective `BW_pcie` |
| :--- | ---: | ---: |
| PCIe Gen4 x4 | ~7.9 GB/s | **~5.5 GB/s** |
| PCIe Gen4 x8 | ~15.8 GB/s | **~12.5 GB/s** |
| PCIe Gen4 x16 | ~31.5 GB/s | **~25.0 GB/s** |
| PCIe Gen5 x16 | ~63.0 GB/s | **~52.0 GB/s** |

*(Custom override lets users plug in their own measured DMA rate—e.g., `4.8–5.6 GB/s` sustained on a real Gen4 x4 link.)*

---

## 4. Proposed TUI Layout

```text
┌─ safetensors-quant-tui ─ Qwen4-35B-A3B (73.4 GB BF16) ─────────────────────┐
│ Target: [RTX 5090 32GB ▼]  PCIe: [Gen4 x8 (~12.5 GB/s) ▼]  BF16 < [0.50GB] │
│ Prefill Batch (B): [512]   (assumes 100% experts touched when B > 256)     │
├────────────────────────────────────────────────────────────────────────────┤
│ Component        │ Params │ Orig  │ Target │ Size  │ Saved │ Place  │ Info │
│ ─────────────────┼────────┼───────┼────────┼───────┼───────┼────────┼──────│
│ > routed_experts │ 31.2B  │ 62.4G │ NVFP4  │ 17.6G │ 44.8G │ [RAM]  │ [?]  │
│   attention      │  2.1B  │  4.2G │ MXFP8  │  2.2G │  2.0G │ [VRAM] │ [?]  │
│   embeddings/ple │  1.1B  │  2.2G │ MXFP8  │  1.1G │  1.1G │ [VRAM] │ [?]  │
│   lm_head        │  0.4B  │  0.8G │ BF16   │  0.8G │  0.0G │ [VRAM] │ [?]  │
│   router         │  0.04B │  0.08G│ BF16   │  0.08G│  0.0G │ [VRAM] │ [?]  │
│   norms          │  0.01B │  0.02G│ BF16   │  0.02G│  0.0G │ [VRAM] │ [?]  │
├────────────────────────────────────────────────────────────────────────────┤
│ VRAM Used:  4.20 GB / 32.0 GB  [██░░░░░░░░░░░░░]  KV Headroom: ~27.8 GB    │
│ System RAM: 17.60 GB (offloaded routed_experts)                            │
│ Decode (B=1):     X.XX GB/tok  →  ~XX.X ms floor (@ 12.5 GB/s)             │
│ Prefill (B=512): 17.60 GB/batch (0.034 GB/tok) → ~1.41 s/batch (2.7 ms/tok)│
├────────────────────────────────────────────────────────────────────────────┤
│ [q] Quant  [p] VRAM/RAM  [t] BF16 Cut  [b] Batch  [?] Search  [e] Export   │
└────────────────────────────────────────────────────────────────────────────┘
```

*(Note: illustrative layout numbers; real sizes depend on the checkpoint's `config.json` and `safetensors` headers. Increasing `B` lowers `stream/tok` directly while requiring more activation VRAM—a trade-off worth surfacing clearly in a future activation-budget estimate.)*

---

## 5. Key Interactions & Keybindings

- **`↑ / ↓` or `j / k`**: Navigate component groups (layer drill-down with `Enter` optional / post-MVP).
- **`q` / `Q`**: Cycle target precision for the selected group (`BF16` → `FP8/MXFP8` → `INT8` → `NVFP4` → `INT4`).
- **`p`**: Toggle placement between `VRAM` and `RAM` (Offload).
- **`t` / `+` / `-`**: Adjust the automatic BF16 preservation threshold (default: `0.50 GB`). Any group smaller than the threshold flips to `BF16`.
- **`b` / `B`**: Step / modify prefill batch size `B` (e.g., `16 → 64 → 128 → 256 → 512 → 1024 → 2048`) to watch `stream/batch` vs. `stream/token` trade off live.
- **`?` or click `[?]`**: Open a tailored browser search for that component's quantization sensitivity (e.g., `"Qwen4-35B-A3B" routed_experts quantization sensitivity`). Uses `urllib.parse.quote_plus` + `webbrowser.open` (zero network calls until triggered); on headless SSH/WSL without a browser handler, copies/shows the URL in a footer toast.
- **`g`**: Toggle grouping mode (`By Component Type` vs. `By Layer Index`).
- **`e`**: Open export modal to pick a target format from the pluggable exporter registry below.

### 5.1 Multi-Format Exporters (Pluggable Registry)

Each exporter consumes the same active recipe state (`target` precision + `place` + resolved tensor regexes/names):

| Format | What it emits |
| :--- | :--- |
| **`compressed-tensors` / `vLLM`** | YAML/JSON recipe + exact `ignore` list for groups kept in BF16. |
| **`llama.cpp` — `llama-quantize`** | Per-component precision flags: `--tensor-type <regex>=<type>` (plus `--output-tensor-type` / `--token-embedding-type`). |
| **`llama.cpp` — `llama-server` / `llama-cli`** | Per-component **placement** flags for offloaded groups: `-ot "<regex>=CPU"` (distinct from `llama-quantize`'s `--tensor-type`). |
| **NVIDIA `ModelOpt`** | Config stub mapping excluded/disabled layers (e.g., `disabled_layers` / `skip_names`) and target-format notes. |
| **Markdown** | Copy-pasteable summary table (for model cards, GitHub READMEs, and benchmark logs). |

---

## 6. Project Structure & MVP Scope

```text
safetensors-quant-tui/
├── pyproject.toml
├── README.md                 # Demo GIF + quickstart + PCIe math & disclaimers
├── tests/                    # Unit tests for parser edge cases, QuantScheme & PCIe math
└── src/quant_tui/
    ├── __init__.py
    ├── parser.py             # Zero-load .safetensors + .gguf header & metadata reader
    ├── grouper.py            # HF + GGUF regex presets (Qwen, Gemma, Llama, LFM, DeepSeek)
    ├── estimator.py          # QuantScheme math, KV headroom, decode & prefill PCIe streaming
    ├── exporters.py          # compressed-tensors/vLLM, llama.cpp, ModelOpt, Markdown exporters
    └── app.py                # Textual TUI frontend
```

### Recommended Build Order (Weekend MVP)
1. **Refactor existing script** into `parser.py` (zero-load `.safetensors` + `.gguf`, sharded-index, `tie_word_embeddings`, and quantized-tensor handling) and `grouper.py` with HF + GGUF presets.
2. **Add `estimator.py`** with unit tests covering `QuantScheme` scale/zero-point overhead, realistic unidirectional `BW_pcie` presets, `B <= 256` coupon-collector curve, and the `B > 256` full-expert prefill assumption.
3. **Wire up `app.py`** with a single `DataTable`, footer fit bars, decode + prefill streaming rows (with the `B > 256` disclaimer), clickable `[?]` sensitivity search, and `q` / `p` / `t` / `b` / `?` / `e` keybindings.
4. **Add `exporters.py`** (`compressed-tensors`/`vLLM`, `llama-quantize --tensor-type`, `llama-server -ot`, `ModelOpt`, Markdown) and record a 15–20 second `vhs` / `asciinema` GIF for the `README.md`.
