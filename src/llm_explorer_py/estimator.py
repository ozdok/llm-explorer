"""Quantization footprint math, KV headroom, and decode/prefill PCIe streaming."""

from __future__ import annotations

from llm_explorer_py.models import (
    ComponentGroup,
    GroupEstimate,
    ModelMeta,
    PCIeLink,
    Placement,
    PlanEstimate,
    QuantScheme,
    StreamingEstimate,
)

# Preset quantization schemes with realistic scale/zero-point metadata overhead.
DEFAULT_QUANT_SCHEMES: dict[str, QuantScheme] = {
    "KEEP": QuantScheme("KEEP", weight_bits=0.0),
    "BF16": QuantScheme("BF16", weight_bits=16.0),
    "MXFP8": QuantScheme("MXFP8", weight_bits=8.0, group_size=32, scale_bytes=1.0),
    "FP8": QuantScheme("FP8", weight_bits=8.0, tensor_scale_bytes=4),
    "INT8": QuantScheme("INT8", weight_bits=8.0, group_size=128, scale_bytes=2.0),
    "NVFP4": QuantScheme("NVFP4", weight_bits=4.0, group_size=16, scale_bytes=1.0, tensor_scale_bytes=4),
    "INT4": QuantScheme("INT4", weight_bits=4.0, group_size=128, scale_bytes=2.0, zp_bytes=2.0),
}

SCHEME_ORDER: tuple[str, ...] = ("KEEP", "BF16", "MXFP8", "FP8", "INT8", "NVFP4", "INT4")
# Target group-size override choices (0 = per-tensor / no grouping).
GROUP_SIZE_OPTIONS: tuple[int, ...] = (16, 32, 64, 128, 256, 0)

# Realistic unidirectional host->device effective payload throughput presets.
DEFAULT_PCIE_PRESETS: dict[str, PCIeLink] = {
    "Gen4 x4": PCIeLink("Gen4 x4", theoretical_gbps=7.9, effective_gbps=5.5),
    "Gen4 x8": PCIeLink("Gen4 x8", theoretical_gbps=15.8, effective_gbps=12.5),
    "Gen4 x16": PCIeLink("Gen4 x16", theoretical_gbps=31.5, effective_gbps=25.0),
    "Gen5 x16": PCIeLink("Gen5 x16", theoretical_gbps=63.0, effective_gbps=52.0),
}

DEFAULT_VRAM_PRESETS: dict[str, int] = {
    "RTX 3070 (8 GB)": 8 * 1024**3,
    "RTX 3080 (10 GB)": 10 * 1024**3,
    "RTX 3090 (24 GB)": 24 * 1024**3,
    "RTX 4070 (12 GB)": 12 * 1024**3,
    "RTX 4080 (16 GB)": 16 * 1024**3,
    "RTX 4090 (24 GB)": 24 * 1024**3,
    "RTX 5070 (12 GB)": 12 * 1024**3,
    "RTX 5080 (16 GB)": 16 * 1024**3,
    "RTX 5090 (32 GB)": 32 * 1024**3,
}

PCIE_GEN_X16_EFFECTIVE_GBPS: dict[int, float] = {
    3: 12.5,
    4: 25.0,
    5: 52.0,
    6: 104.0,
}
PCIE_LANE_OPTIONS: tuple[int, ...] = (1, 4, 8, 16)


def effective_pcie_gbps(gen: int, lanes: int) -> float:
    """Compute effective unidirectional H2D payload GB/s from PCIe gen and lane width."""
    x16 = PCIE_GEN_X16_EFFECTIVE_GBPS.get(gen, 25.0)
    return x16 * (max(1, lanes) / 16.0)

PREFILL_FULL_EXPERT_THRESHOLD = 256
PREFILL_BATCH_STEPS: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
# MTP tokens emitted per decode verify step (1 target + draft tokens), assuming 100% acceptance.
MTP_TOKENS_PER_STEP_OPTIONS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)


def expert_hit_fraction(batch_size: int, num_experts: int, num_experts_per_tok: int) -> tuple[float, bool]:
    """Return (expected_fraction_of_experts_touched, assumed_full_batch).

    For B > 256, assumes 100% of routed experts are touched per prefill batch.
    For B <= 256, uses uniform coupon-collector expectation: 1 - (1 - K/E)^B.
    """
    if batch_size > PREFILL_FULL_EXPERT_THRESHOLD:
        return 1.0, True
    if batch_size <= 0 or num_experts <= 0 or num_experts_per_tok <= 0:
        return 0.0, False
    if num_experts_per_tok >= num_experts:
        return 1.0, False
    p_single = num_experts_per_tok / num_experts
    f_hit = 1.0 - (1.0 - p_single) ** batch_size
    return min(1.0, max(0.0, f_hit)), False


def estimate_streaming(
    experts_ram_bytes: int,
    num_experts: int,
    num_experts_per_tok: int,
    batch_size: int,
    pcie_gbps: float,
    mtp_ram_bytes: int = 0,
    mtp_tokens_per_step: int = 1,
) -> StreamingEstimate:
    """Compute PCIe streaming bytes and raw floor time for a given batch size B.

    When MTP is enabled on decode (mtp_tokens_per_step > 1), any offloaded MTP
    bytes are added to the per-step stream and total bytes are divided across
    mtp_tokens_per_step tokens (assuming 100% draft token acceptance).
    """
    divisor = max(1, mtp_tokens_per_step) if batch_size == 1 else max(1, batch_size)
    if batch_size == 1 and mtp_tokens_per_step > 1:
        f_hit, assumed_full = expert_hit_fraction(mtp_tokens_per_step, num_experts, num_experts_per_tok)
    else:
        f_hit, assumed_full = expert_hit_fraction(batch_size, num_experts, num_experts_per_tok)
    bytes_per_batch = experts_ram_bytes * f_hit + (mtp_ram_bytes if batch_size == 1 else 0)
    bytes_per_token = bytes_per_batch / divisor
    bw_bytes_per_sec = max(1e6, pcie_gbps * 1e9)
    return StreamingEstimate(
        batch_size=batch_size,
        experts_ram_bytes=experts_ram_bytes,
        hit_fraction=f_hit,
        assumed_full_batch=assumed_full,
        bytes_per_batch=bytes_per_batch,
        bytes_per_token=bytes_per_token,
        seconds_per_batch=bytes_per_batch / bw_bytes_per_sec,
        seconds_per_token=bytes_per_token / bw_bytes_per_sec,
        pcie_gbps=pcie_gbps,
        mtp_ram_bytes=mtp_ram_bytes if batch_size == 1 else 0,
        mtp_tokens_per_step=divisor if batch_size == 1 else 1,
    )


def resolve_effective_scheme(group: ComponentGroup, base_scheme: QuantScheme) -> QuantScheme:
    """Apply a per-row target_group_size override when specified."""
    if base_scheme.name in {"KEEP", "BF16"} or group.target_group_size is None:
        return base_scheme
    gs = group.target_group_size
    if gs == 0:
        return QuantScheme(
            name=base_scheme.name,
            weight_bits=base_scheme.weight_bits,
            group_size=0,
            scale_bytes=0.0,
            zp_bytes=0.0,
            tensor_scale_bytes=max(base_scheme.tensor_scale_bytes, 4),
        )
    scale_b = base_scheme.scale_bytes if base_scheme.scale_bytes > 0 else 2.0
    return QuantScheme(
        name=base_scheme.name,
        weight_bits=base_scheme.weight_bits,
        group_size=gs,
        scale_bytes=scale_b,
        zp_bytes=base_scheme.zp_bytes,
        tensor_scale_bytes=base_scheme.tensor_scale_bytes,
    )


def estimate_group_bytes(group: ComponentGroup, scheme: QuantScheme) -> int:
    """Estimate quantized bytes for a group.

    When scheme is KEEP, preserves exact on-disk orig_bytes (including mixed dtypes).
    If a group has no known parameter count (e.g., aux-only), falls back to orig_bytes.
    """
    if scheme.name == "KEEP" or group.params <= 0:
        return group.orig_bytes
    eff = resolve_effective_scheme(group, scheme)
    if group.has_external_scale and eff.group_size > 0 and eff.tensor_scale_bytes > 0:
        eff = QuantScheme(
            name=eff.name,
            weight_bits=eff.weight_bits,
            group_size=eff.group_size,
            scale_bytes=eff.scale_bytes,
            zp_bytes=eff.zp_bytes,
            tensor_scale_bytes=0,
        )
    return eff.estimate_bytes(group.params, num_tensors=max(1, group.num_tensors))


def estimate_plan(
    meta: ModelMeta,
    groups: list[ComponentGroup],
    vram_capacity_bytes: int,
    pcie_gbps: float,
    prefill_batch_size: int = 512,
    schemes: dict[str, QuantScheme] | None = None,
    mtp_enabled: bool = False,
    mtp_tokens_per_step: int = 1,
) -> PlanEstimate:
    """Compute full VRAM/RAM placement and decode + prefill PCIe streaming estimates."""
    scheme_map = schemes or DEFAULT_QUANT_SCHEMES
    group_estimates: list[GroupEstimate] = []
    vram_used = 0
    ram_used = 0
    total_orig = 0
    total_est = 0
    experts_ram = 0
    mtp_ram = 0
    offloaded: list[str] = []
    effective_mtp_tokens = max(1, mtp_tokens_per_step) if mtp_enabled else 1

    for g in groups:
        is_mtp_group = g.is_mtp or g.key == "mtp_draft" or g.key.endswith(".mtp_draft")
        is_experts_group = g.is_experts or g.key == "routed_experts" or g.key.startswith("routed_experts:")
        active = not (is_mtp_group and not mtp_enabled)
        base_scheme = scheme_map.get(g.target_scheme, scheme_map["BF16"])
        eff_scheme = resolve_effective_scheme(g, base_scheme)
        est = estimate_group_bytes(g, base_scheme)
        if active:
            total_orig += g.orig_bytes
            total_est += est
            if g.placement == Placement.VRAM:
                vram_used += est
            else:
                ram_used += est
                offloaded.append(g.label)
                if is_experts_group:
                    experts_ram += est
                elif is_mtp_group:
                    mtp_ram += est
        group_estimates.append(
            GroupEstimate(
                key=g.key,
                label=g.label,
                params=g.params,
                orig_bytes=g.orig_bytes,
                orig_format=g.orig_format,
                est_bytes=est if active else 0,
                saved_bytes=(g.orig_bytes - est) if active else 0,
                target_scheme=eff_scheme.name,
                effective_group_size=eff_scheme.group_size,
                placement=g.placement,
                active=active,
            )
        )

    decode_stream: StreamingEstimate | None = None
    prefill_stream: StreamingEstimate | None = None
    if experts_ram > 0 and meta.is_moe:
        assert meta.num_experts is not None and meta.num_experts_per_tok is not None
        decode_stream = estimate_streaming(
            experts_ram_bytes=experts_ram,
            num_experts=meta.num_experts,
            num_experts_per_tok=meta.num_experts_per_tok,
            batch_size=1,
            pcie_gbps=pcie_gbps,
            mtp_ram_bytes=mtp_ram,
            mtp_tokens_per_step=effective_mtp_tokens,
        )
        prefill_stream = estimate_streaming(
            experts_ram_bytes=experts_ram,
            num_experts=meta.num_experts,
            num_experts_per_tok=meta.num_experts_per_tok,
            batch_size=prefill_batch_size,
            pcie_gbps=pcie_gbps,
        )
    elif mtp_ram > 0 and mtp_enabled:
        bw_bytes_per_sec = max(1e6, pcie_gbps * 1e9)
        per_tok = mtp_ram / effective_mtp_tokens
        decode_stream = StreamingEstimate(
            batch_size=1,
            experts_ram_bytes=0,
            hit_fraction=0.0,
            assumed_full_batch=False,
            bytes_per_batch=float(mtp_ram),
            bytes_per_token=per_tok,
            seconds_per_batch=mtp_ram / bw_bytes_per_sec,
            seconds_per_token=per_tok / bw_bytes_per_sec,
            pcie_gbps=pcie_gbps,
            mtp_ram_bytes=mtp_ram,
            mtp_tokens_per_step=effective_mtp_tokens,
        )

    return PlanEstimate(
        groups=group_estimates,
        total_orig_bytes=total_orig,
        total_est_bytes=total_est,
        vram_used_bytes=vram_used,
        ram_used_bytes=ram_used,
        vram_capacity_bytes=vram_capacity_bytes,
        kv_headroom_bytes=vram_capacity_bytes - vram_used,
        decode_stream=decode_stream,
        prefill_stream=prefill_stream,
        offloaded_groups=tuple(offloaded),
        mtp_enabled=mtp_enabled,
        mtp_tokens_per_step=effective_mtp_tokens,
    )


def format_bytes(size_bytes: float) -> str:
    """Format byte counts concisely in binary units (GiB / MiB / KiB)."""
    sign = "-" if size_bytes < 0 else ""
    value = abs(size_bytes)
    if value < 1024:
        return f"{sign}{int(value)} B"
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        value /= 1024.0
        if value < 1024.0 or unit == "TiB":
            if value >= 100:
                return f"{sign}{value:.1f} {unit}"
            return f"{sign}{value:.2f} {unit}"
    return f"{sign}{value:.2f} TiB"  # pragma: no cover


def format_params(params: int) -> str:
    if params <= 0:
        return "—"
    if params >= 1e9:
        return f"{params / 1e9:.2f}B"
    if params >= 1e6:
        return f"{params / 1e6:.1f}M"
    if params >= 1e3:
        return f"{params / 1e3:.1f}K"
    return str(params)


def format_duration(seconds: float) -> str:
    if seconds >= 1.0:
        return f"{seconds:.2f} s"
    return f"{seconds * 1000.0:.1f} ms"
