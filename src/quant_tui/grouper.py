"""Group checkpoint tensors by component role (HF + GGUF) or by layer index."""

from __future__ import annotations

import re
from collections import defaultdict

from quant_tui.models import CheckpointReport, ComponentGroup, Placement, TensorInfo

# Layer extraction pattern adapted from refs/safetensors-to-md.py + GGUF blk.<n>.
LAYER_RE = re.compile(
    r"(?:^|\.)(?:layers|blocks|blk|h|block|transformer_blocks|down_blocks|up_blocks)\.(\d+)(?:\.|$)"
)

# Ordered (group_key, display_label, compiled_regex) rules covering HF + GGUF naming
# across Qwen, Gemma, Llama, LFM, DeepSeek, Inkling, and generic transformer checkpoints.
_COMPONENT_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    # Check drafter prefixes FIRST so drafter MoE experts (e.g., DFlash/MTP with experts)
    # stay grouped in mtp/draft and toggle cleanly off with the MTP selector.
    (
        "mtp_draft",
        "mtp/draft",
        re.compile(r"(?:^|\.)(?:mtp|nextn|eagle|dflash\d*|draft)\b", re.IGNORECASE),
    ),
    (
        "router",
        "router",
        re.compile(
            r"(?:ffn_gate_inp|expert_bias|exp_probs_b\.bias|mlp\.gate\.(?:weight|bias)|block_sparse_moe\.gate|"
            r"\.router\.|\.gate_proj_router|moe\.gate\.)",
            re.IGNORECASE,
        ),
    ),
    (
        "shared_experts",
        "shared_experts",
        re.compile(r"(?:shared_expert|shared_mlp|ffn_.*_shexp)", re.IGNORECASE),
    ),
    (
        "routed_experts",
        "routed_experts",
        re.compile(
            r"(?:\.experts\.|_exps\b|block_sparse_moe\.experts|ffn_.*_exp)",
            re.IGNORECASE,
        ),
    ),
    (
        "norms",
        "norms",
        re.compile(
            r"(?:layernorm|rms_norm|_norm\b|\.norm\b|\.norm\d|ln_f|input_norm|"
            r"post_attention_norm|final_norm|output_norm|ffn_norm|attn_norm|q_norm|k_norm)",
            re.IGNORECASE,
        ),
    ),
    (
        "lm_head",
        "lm_head",
        re.compile(r"(?:^|\.)(?:lm_head|unembed|output\.weight)(?:\.|$)", re.IGNORECASE),
    ),
    (
        "embeddings",
        "embeddings/ple",
        re.compile(
            r"(?:embed_tokens|\.embed\.weight|token_embd|wte|word_embeddings|ple_|\bple\.|"
            r"per_layer_.*embed|tok_embeddings|embed_positions|position_emb)",
            re.IGNORECASE,
        ),
    ),
    (
        "vision_mm",
        "vision/mm",
        re.compile(r"(?:^|\.)(?:visual|vision_tower|mm_projector|multi_modal_projector|v\.)", re.IGNORECASE),
    ),
    (
        "conv_ssm",
        "conv/ssm",
        re.compile(r"(?:short_conv|sconv|post_conv|conv1d|\.conv\.|ssm_|in_proj_b|in_proj_a|A_log|dt_bias)", re.IGNORECASE),
    ),
    (
        "hyperconn",
        "hyperconn",
        re.compile(r"(?:hyper_conn|attn_res|hc_|_hc\b|residual_gate)", re.IGNORECASE),
    ),
    (
        "attention",
        "attention",
        re.compile(
            r"(?:self_attn|linear_attn|\.attn\.|attn_q|attn_k|attn_v|attn_gate|attn_rel|attn_output|attn_out|"
            r"qkv_proj|q_proj|k_proj|v_proj|o_proj|out_proj|q_a_proj|q_b_proj|kv_a_proj|kv_b_proj)",
            re.IGNORECASE,
        ),
    ),
    (
        "dense_mlp",
        "dense_mlp",
        re.compile(
            r"(?:(?<!controllers)\.mlp\.|ffn_gate|ffn_up|ffn_down|feed_forward|gate_up_proj|"
            r"gate_proj|up_proj|down_proj|\.(?:w1|w2|w3)\.)",
            re.IGNORECASE,
        ),
    ),
)

_GROUP_ORDER = {
    "routed_experts": 0,
    "shared_experts": 1,
    "dense_mlp": 2,
    "attention": 3,
    "conv_ssm": 4,
    "hyperconn": 5,
    "embeddings": 6,
    "lm_head": 7,
    "vision_mm": 8,
    "mtp_draft": 9,
    "router": 10,
    "norms": 11,
    "other": 12,
}


def classify_tensor(name: str) -> tuple[str, str]:
    """Return (group_key, display_label) for a tensor name."""
    for key, label, pattern in _COMPONENT_RULES:
        if pattern.search(name):
            return key, label
    return "other", "other"


def extract_layer_index(name: str) -> int | None:
    m = LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def _strip_quant_aux_suffix(name: str) -> str:
    return re.sub(r"\.[^.]+$", ".weight", name)


_GGUF_DEFAULT_GS: dict[str, int] = {
    "q4_0": 32, "q4_1": 32, "q5_0": 32, "q5_1": 32,
    "q8_0": 32, "q8_1": 32, "iq4_nl": 32, "mxfp4": 32,
    "nvfp4": 16,
    "q2_k": 256, "q3_k": 256, "q4_k": 256, "q5_k": 256, "q6_k": 256, "q8_k": 256,
    "iq1_s": 256, "iq1_m": 256, "iq2_xxs": 256, "iq2_xs": 256, "iq2_s": 256,
    "iq3_xxs": 256, "iq3_s": 256, "iq4_xs": 256,
}


def _infer_orig_format(
    dtypes: tuple[str, ...],
    params: int,
    aux_bytes: int,
) -> tuple[str, int | None]:
    """Build a concise original dtype + inferred group-size label."""
    if not dtypes:
        return "—", None
    primary = dtypes[0]
    gs: int | None = None

    if len(dtypes) == 1 and primary.lower() in _GGUF_DEFAULT_GS:
        gs = _GGUF_DEFAULT_GS[primary.lower()]
    elif len(dtypes) == 1 and aux_bytes > 0 and params > 0:
        # Infer common power-of-2 group size from aux bytes/param ratio.
        ratio = params / aux_bytes
        for candidate in (16, 32, 64, 128, 256):
            for scale_b in (1, 2, 4):
                est = candidate / scale_b
                if abs(ratio - est) / est < 0.08:
                    gs = candidate
                    break
            if gs is not None:
                break

    if len(dtypes) == 1:
        label = f"{primary} gs{gs}" if gs else primary
    elif len(dtypes) == 2:
        label = f"{dtypes[0]}+{dtypes[1]}"
    else:
        label = f"mix({dtypes[0]},+{len(dtypes)-1})"
    return label, gs


def group_checkpoint(
    report: CheckpointReport,
    mode: str = "component",
    bf16_threshold_bytes: int = int(0.5 * 1024**3),
    default_expert_scheme: str = "NVFP4",
    default_other_scheme: str = "MXFP8",
) -> list[ComponentGroup]:
    """Aggregate tensors into ComponentGroup rows for the TUI.

    mode: "component" (by module role) or "layer" (by transformer layer index).
    """
    buckets: dict[str, list[TensorInfo]] = defaultdict(list)
    labels: dict[str, str] = {}
    layer_indices: dict[str, int | None] = {}

    for t in report.tensors:
        if t.tied_alias:
            continue
        match_name = _strip_quant_aux_suffix(t.name) if t.is_quant_aux else t.name
        if mode == "layer":
            idx = extract_layer_index(match_name)
            if idx is not None:
                key = f"layer.{idx:03d}"
                label = f"layer {idx}"
            else:
                gkey, glabel = classify_tensor(match_name)
                key = f"global.{gkey}"
                label = f"global: {glabel}"
            layer_indices[key] = idx
        else:
            key, label = classify_tensor(match_name)
            layer_indices[key] = None
        buckets[key].append(t)
        labels[key] = label

    groups: list[ComponentGroup] = []
    for key, items in buckets.items():
        orig_bytes = sum(t.size_bytes for t in items)
        params = sum(t.params for t in items if not t.is_quant_aux)
        num_tensors = sum(1 for t in items if not t.is_quant_aux)
        num_aux = sum(1 for t in items if t.is_quant_aux)
        aux_bytes = sum(t.size_bytes for t in items if t.is_quant_aux)
        dtype_bytes: dict[str, int] = defaultdict(int)
        for t in items:
            if not t.is_quant_aux:
                dtype_bytes[t.dtype] += t.size_bytes
        dtypes = tuple(
            dt for dt, _ in sorted(dtype_bytes.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
        )
        orig_format, orig_gs = _infer_orig_format(dtypes, params, aux_bytes)
        samples = tuple(t.name for t in items if not t.is_quant_aux)[:3]

        # Default every component to KEEP (its exact current precision/bytes on disk).
        # Users opt in to changes per row via the Target / Group Sz dropdowns.
        scheme = "KEEP"

        groups.append(
            ComponentGroup(
                key=key,
                label=labels[key],
                params=params,
                orig_bytes=orig_bytes,
                num_tensors=num_tensors,
                num_aux_tensors=num_aux,
                aux_bytes=aux_bytes,
                dtypes=dtypes,
                orig_format=orig_format,
                orig_group_size=orig_gs,
                sample_names=samples,
                layer_index=layer_indices[key],
                target_scheme=scheme,
                target_group_size=None,
                placement=Placement.VRAM,
            )
        )

    if mode == "layer":
        groups.sort(
            key=lambda g: (
                0 if g.layer_index is not None else 1,
                g.layer_index if g.layer_index is not None else 99999,
                g.key,
            )
        )
    else:
        groups.sort(key=lambda g: (_GROUP_ORDER.get(g.key, 99), -g.orig_bytes))

    return groups
