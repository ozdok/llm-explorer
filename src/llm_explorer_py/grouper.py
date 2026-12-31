"""Rule-based and JSON-profile checkpoint grouper for LLM Explorer."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from llm_explorer_py.models import CheckpointReport, ComponentGroup, Placement, TensorInfo

LAYER_RE = re.compile(
    r"(?:^|\.)(?:layers|blocks|blk|h|block|transformer_blocks|down_blocks|up_blocks)\.(\d+)(?:\.|$)"
)
_STRIP_LAYER_PREFIX_RE = re.compile(
    r"^(?:model\.(?:llm\.)?)?(?:layers|blocks|blk|h|block|transformer_blocks|down_blocks|up_blocks)\.\d+\.",
    re.IGNORECASE,
)
_MTP_RE = re.compile(r"(?:^|\.)(?:mtp|nextn|eagle|dflash\d*|draft)\b", re.IGNORECASE)
_AUX_STEM_RE = re.compile(
    r"(?:\.(?:weight_scale|weight_scale_2|weight_scale_inv|input_scale|output_scale|"
    r"zero_point|weight_zero_point|input_zero_point|weight_global_scale|input_global_scale|"
    r"global_scale|scale|scale_2|scales|qzeros|g_idx|q_scale|k_scale|v_scale|"
    r"k_zero_point|v_zero_point|weight_shape|weight_amax|weight_outer_scale_denominator)|"
    r"_weight_scale|_weight_scale_2|_weight_amax|_weight_outer_scale_denominator|_input_scale|_scale_2)$",
    re.IGNORECASE,
)
_AUX_SCALAR_RE = re.compile(
    r"(?:\.(?:weight_scale_2|input_scale|output_scale|weight_global_scale|input_global_scale|"
    r"global_scale|scale_2|q_scale|k_scale|v_scale|k_zero_point|v_zero_point|weight_shape|"
    r"weight_amax|weight_outer_scale_denominator)|_weight_scale_2|_weight_amax|"
    r"_weight_outer_scale_denominator|_input_scale|_scale_2)$",
    re.IGNORECASE,
)

_GGUF_DEFAULT_GS: dict[str, int] = {
    "q4_0": 32, "q4_1": 32, "q5_0": 32, "q5_1": 32,
    "q8_0": 32, "q8_1": 32, "iq4_nl": 32, "mxfp4": 32,
    "nvfp4": 16,
    "q2_k": 256, "q3_k": 256, "q4_k": 256, "q5_k": 256, "q6_k": 256, "q8_k": 256,
    "iq1_s": 256, "iq1_m": 256, "iq2_xxs": 256, "iq2_xs": 256, "iq2_s": 256,
    "iq3_xxs": 256, "iq3_s": 256, "iq4_xs": 256,
}


@dataclass(frozen=True)
class CategoryRule:
    key: str
    label: str
    match: tuple[str, ...]
    flat: bool = False
    is_experts: bool = False
    is_mtp: bool = False
    sensitivity: str = ""
    description: str = ""


@dataclass(frozen=True)
class CategoryProfile:
    name: str = "Auto"
    match_arch: tuple[str, ...] = ()
    match_format: tuple[str, ...] = ()
    rules: tuple[CategoryRule, ...] = field(default_factory=tuple)


def auto_category_profile() -> CategoryProfile:
    """Built-in minimal ordered fallback profile: Attention -> FFN -> Embeddings/Output -> Other."""
    return CategoryProfile(
        name="Auto",
        rules=(
            CategoryRule(
                key="attn",
                label="Attention",
                match=("attn", "self_attn", "linear_attn", "q_proj", "k_proj", "v_proj", "o_proj", "qkv"),
            ),
            CategoryRule(
                key="ffn",
                label="FFN",
                match=("ffn", "mlp", "feed_forward", "experts", "exps", "gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"),
            ),
            CategoryRule(
                key="embd",
                label="Embeddings",
                match=("embd", "embed_tokens", "wte", "word_embeddings", "tok_embeddings", "position_emb"),
                flat=True,
            ),
            CategoryRule(
                key="output",
                label="Output",
                match=("output.weight", "lm_head", "unembed", "output_norm"),
                flat=True,
            ),
        ),
    )


def load_category_profile(json_path: str | Path) -> CategoryProfile | None:
    """Load a portable JSON category profile (matching the C++ LLM Explorer schema)."""
    path = Path(json_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    rules: list[CategoryRule] = []
    for item in raw.get("rules", ()):
        if not isinstance(item, dict):
            continue
        key = str(item.get("key", "")).strip()
        match_list = tuple(str(m) for m in item.get("match", ()) if isinstance(m, str))
        if not key or not match_list:
            continue
        rules.append(
            CategoryRule(
                key=key,
                label=str(item.get("label") or key),
                match=match_list,
                flat=bool(item.get("flat", False)),
                is_experts=bool(item.get("is_experts", False)),
                is_mtp=bool(item.get("is_mtp", False)),
                sensitivity=str(item.get("sensitivity", "")),
                description=str(item.get("description", "")),
            )
        )
    if not rules:
        return None
    return CategoryProfile(
        name=str(raw.get("name") or path.stem),
        match_arch=tuple(str(a) for a in raw.get("match_arch", ()) if isinstance(a, str)),
        match_format=tuple(str(f) for f in raw.get("match_format", ()) if isinstance(f, str)),
        rules=tuple(rules),
    )


def _match_rule(name: str, profile: CategoryProfile) -> CategoryRule | None:
    low = name.lower()
    for rule in profile.rules:
        if any(needle.lower() in low for needle in rule.match):
            return rule
    return None


def _is_expert_like(name: str) -> bool:
    low = name.lower()
    return "exps" in low or ".experts." in low or "block_sparse_moe.experts" in low


def _is_mtp_like(name: str) -> bool:
    return bool(_MTP_RE.search(name))


def _is_aux_scalar_tensor(name: str, fmt: str) -> bool:
    if _AUX_SCALAR_RE.search(name):
        return True
    if fmt.lower() == "gguf" and name.lower().endswith(".scale"):
        return True
    return False


def _strip_aux_to_stem(name: str) -> str:
    stem = _AUX_STEM_RE.sub("", name)
    return re.sub(r"\.weight$", "", stem, flags=re.IGNORECASE)


def _strip_quant_aux_suffix(name: str) -> str:
    return re.sub(r"\.[^.]+$", ".weight", name)


def normalize_tensor_name(name: str) -> str:
    """Strip leading model/layer prefixes so blk.0.ffn_down_exps.weight -> ffn_down_exps.weight."""
    out = _STRIP_LAYER_PREFIX_RE.sub("", name)
    if out.startswith("model."):
        out = out[6:]
    if out.startswith("llm."):
        out = out[4:]
    return out


def format_layer_ranges(layers: set[int]) -> str:
    if not layers:
        return "—"
    ordered = sorted(layers)
    parts: list[str] = []
    start = end = ordered[0]
    for idx in ordered[1:]:
        if idx == end + 1:
            end = idx
        else:
            parts.append(str(start) if start == end else f"{start}-{end}")
            start = end = idx
    parts.append(str(start) if start == end else f"{start}-{end}")
    return ", ".join(parts)


def classify_tensor(name: str, profile: CategoryProfile | None = None) -> tuple[str, str]:
    """Return (group_key, display_label) for a tensor name using the active profile."""
    prof = profile or auto_category_profile()
    rule = _match_rule(name, prof)
    if rule is not None:
        return rule.key, rule.label
    return "other", "Other"


def extract_layer_index(name: str) -> int | None:
    m = LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def _infer_orig_format(
    dtypes: tuple[str, ...],
    params: int,
    aux_bytes: int,
) -> tuple[str, int | None]:
    if not dtypes:
        return "—", None
    primary = dtypes[0]
    gs: int | None = None
    if len(dtypes) == 1 and primary.lower() in _GGUF_DEFAULT_GS:
        gs = _GGUF_DEFAULT_GS[primary.lower()]
    elif len(dtypes) == 1 and aux_bytes > 0 and params > 0:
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
        return (f"{primary} gs{gs}" if gs else primary), gs
    if len(dtypes) == 2:
        return f"{dtypes[0]}+{dtypes[1]}", None
    return f"mix({dtypes[0]},+{len(dtypes)-1})", None


def group_checkpoint(
    report: CheckpointReport,
    mode: str = "component",
    bf16_threshold_bytes: int = int(0.5 * 1024**3),
    profile: CategoryProfile | None = None,
) -> list[ComponentGroup]:
    """Group tensors into normalized-name + uppercase-dtype leaf rows with parent metadata."""
    del bf16_threshold_bytes  # retained for call-site compatibility
    prof = profile or auto_category_profile()
    rule_order = {r.key: i for i, r in enumerate(prof.rules)}
    rule_order["other"] = 999

    stems_with_ext_scale = {
        _strip_aux_to_stem(t.name)
        for t in report.tensors
        if not t.tied_alias and t.is_quant_aux and _is_aux_scalar_tensor(t.name, report.meta.format)
    }

    buckets: dict[str, list[TensorInfo]] = defaultdict(list)
    meta_map: dict[str, dict[str, object]] = {}
    layer_idx_map: dict[str, int | None] = {}
    bucket_layers: dict[str, set[int]] = defaultdict(set)

    for t in report.tensors:
        if t.tied_alias:
            continue
        match_name = _strip_quant_aux_suffix(t.name) if t.is_quant_aux else t.name
        idx = extract_layer_index(match_name)
        norm_name = normalize_tensor_name(t.name)

        if mode == "layer" and idx is not None:
            pkey = f"layer.{idx:03d}"
            plabel = f"Layer {idx}"
            rule = _match_rule(t.name, prof)
            is_flat = False
            is_experts = _is_expert_like(t.name)
            is_mtp = _is_mtp_like(t.name)
            sens = rule.sensitivity if rule else ""
            desc = rule.description if rule else ""
        else:
            rule = _match_rule(t.name, prof)
            pkey = rule.key if rule else "other"
            plabel = rule.label if rule else "Other"
            is_flat = rule.flat if rule else False
            is_experts = (rule.is_experts if rule else False) or _is_expert_like(t.name)
            is_mtp = (rule.is_mtp if rule else False) or _is_mtp_like(t.name)
            sens = rule.sensitivity if rule else ""
            desc = rule.description if rule else ""

        dt = t.dtype.upper()
        key = f"{pkey}:{norm_name}:{dt}"
        buckets[key].append(t)
        if idx is not None:
            bucket_layers[key].add(idx)
        layer_idx_map.setdefault(key, idx if mode == "layer" else None)
        info = meta_map.setdefault(
            key,
            {
                "label": norm_name,
                "parent_key": pkey,
                "parent_label": plabel,
                "is_flat": is_flat,
                "is_experts": is_experts,
                "is_mtp": is_mtp,
                "has_ext_scale": False,
                "sensitivity": sens,
                "description": desc,
            },
        )
        if not t.is_quant_aux and _strip_aux_to_stem(t.name) in stems_with_ext_scale:
            info["has_ext_scale"] = True

    groups: list[ComponentGroup] = []
    for key, items in buckets.items():
        info = meta_map[key]
        orig_bytes = sum(t.size_bytes for t in items)
        params = sum(t.params for t in items if not t.is_quant_aux)
        num_tensors = sum(1 for t in items if not t.is_quant_aux)
        num_aux = sum(1 for t in items if t.is_quant_aux)
        aux_bytes = sum(t.size_bytes for t in items if t.is_quant_aux)
        dtype_bytes: dict[str, int] = defaultdict(int)
        for t in items:
            if not t.is_quant_aux:
                dtype_bytes[t.dtype.upper()] += t.size_bytes
        if not dtype_bytes and num_aux > 0:
            for t in items:
                dtype_bytes[t.dtype.upper()] += t.size_bytes
        dtypes = tuple(dt for dt, _ in sorted(dtype_bytes.items(), key=lambda kv: (-kv[1], kv[0]))[:4])
        orig_format, orig_gs = _infer_orig_format(dtypes, params, aux_bytes)
        samples = tuple(t.name for t in items if not t.is_quant_aux)[:3]

        groups.append(
            ComponentGroup(
                key=key,
                label=str(info["label"]),
                params=params,
                orig_bytes=orig_bytes,
                num_tensors=num_tensors,
                num_aux_tensors=num_aux,
                aux_bytes=aux_bytes,
                dtypes=dtypes,
                orig_format=orig_format,
                orig_group_size=orig_gs,
                sample_names=samples,
                layer_index=layer_idx_map[key],
                parent_key=str(info["parent_key"]),
                parent_label=str(info["parent_label"]),
                layers_summary=format_layer_ranges(bucket_layers[key]),
                has_external_scale=bool(info["has_ext_scale"]),
                is_flat=bool(info["is_flat"]),
                is_experts=bool(info["is_experts"]),
                is_mtp=bool(info["is_mtp"]),
                sensitivity=str(info["sensitivity"]),
                description=str(info["description"]),
                target_scheme="KEEP",
                target_group_size=None,
                placement=Placement.VRAM,
            )
        )

    if mode == "layer":
        groups.sort(
            key=lambda g: (
                0 if g.layer_index is not None else 1,
                g.layer_index if g.layer_index is not None else 99999,
                -g.orig_bytes,
            )
        )
    else:
        groups.sort(key=lambda g: (rule_order.get(g.parent_key, 998), -g.orig_bytes))
    return groups


def build_profile_prompt_text(report: CheckpointReport) -> str:
    """Build an upload-ready prompt file asking any AI to emit a downloadable JSON profile."""
    row_layers: dict[tuple[str, str], set[int]] = defaultdict(set)
    row_bytes: dict[tuple[str, str], int] = defaultdict(int)
    row_aux: dict[tuple[str, str], bool] = defaultdict(bool)
    for t in report.tensors:
        if t.tied_alias:
            continue
        norm = normalize_tensor_name(t.name)
        dt = t.dtype.upper()
        rk = (norm, dt)
        row_bytes[rk] += t.size_bytes
        row_aux[rk] = row_aux[rk] or t.is_quant_aux
        idx = extract_layer_index(t.name)
        if idx is not None:
            row_layers[rk].add(idx)

    meta = report.meta
    lines = [
        "# LLM Explorer Profile Request",
        "",
        "Please generate a valid JSON profile file for LLM Explorer using the checkpoint metadata and tensor list below.",
        "Deliver it as a downloadable file named:",
        f"  {meta.name}.json",
        "(If your environment cannot create downloadable files, return it in a single ```json code block instead.)",
        "Once downloaded, the user will load it in LLM Explorer via Profile -> Load Profile...",
        "",
        "## Rules",
        '- Each rule maps matching tensor names (case-insensitive substring match in "match") to a UI category.',
        "- Rules are evaluated TOP-TO-BOTTOM (first match wins).",
        "- Group related tensors cleanly (e.g. Experts, Attention, FFN, Router, Norms, Vision / MM, Embeddings, Output).",
        '- Set "flat": true ONLY for standalone top-level rows like Embeddings or Output (no collapsible parent).',
        '- Set "is_experts": true on routed MoE expert tensors so PCIe streaming math includes them.',
        '- Set "is_mtp": true on speculative decoding / MTP / drafter tensors.',
        '- Set "sensitivity" to one of: "LOW", "MED", "HIGH", "CRIT".',
        '- Set "description" to a concise 1-sentence note explaining what the tensor does and why it is sensitive/robust to quantization.',
        "",
        "## Required JSON Schema",
        "{",
        f'  "name": "{meta.name}",',
        f'  "match_arch": ["{meta.architecture}"],',
        f'  "match_format": ["{meta.format}"],',
        '  "rules": [',
        "    {",
        '      "key": "short_snake_key",',
        '      "label": "Display Category Name",',
        '      "match": ["substring1", "substring2"],',
        '      "flat": false,',
        '      "is_experts": false,',
        '      "is_mtp": false,',
        '      "sensitivity": "LOW | MED | HIGH | CRIT",',
        '      "description": "One-sentence quantization note."',
        "    }",
        "  ]",
        "}",
        "",
        "## Checkpoint Metadata",
        f"- Name: {meta.name}",
        f"- Format: {meta.format}",
        f"- Architecture: {meta.architecture}",
        f"- Shards: {meta.shard_count}",
    ]
    if meta.num_layers is not None:
        lines.append(f"- Layers: {meta.num_layers}")
    if meta.is_moe:
        lines.append(f"- MoE: {meta.num_experts_per_tok} active / {meta.num_experts} total experts")
    if meta.is_prequantized:
        lines.append(f"- Pre-quantized: {meta.quant_method or 'yes'}")
    lines.extend(["", "## Unique Tensors (normalized_name | dtype | layers | bytes | aux)"])
    for (norm, dt) in sorted(row_bytes):
        layer_str = format_layer_ranges(row_layers[(norm, dt)])
        aux_tag = " | aux" if row_aux[(norm, dt)] else ""
        lines.append(f"{norm} | {dt} | {layer_str} | {row_bytes[(norm, dt)]}{aux_tag}")
    return "\n".join(lines) + "\n"
