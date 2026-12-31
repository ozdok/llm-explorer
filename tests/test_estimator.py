"""Tests for QuantScheme math, PCIe presets, and decode/prefill streaming."""

from __future__ import annotations

import pytest

from llm_explorer_py.estimator import (
    DEFAULT_PCIE_PRESETS,
    DEFAULT_QUANT_SCHEMES,
    PREFILL_FULL_EXPERT_THRESHOLD,
    estimate_plan,
    estimate_streaming,
    expert_hit_fraction,
)
from llm_explorer_py.models import ComponentGroup, ModelMeta, Placement


def test_quant_scheme_effective_bpp() -> None:
    assert DEFAULT_QUANT_SCHEMES["BF16"].effective_bpp == pytest.approx(16.0)
    assert DEFAULT_QUANT_SCHEMES["MXFP8"].effective_bpp == pytest.approx(8.25)
    assert DEFAULT_QUANT_SCHEMES["NVFP4"].effective_bpp == pytest.approx(4.50)
    assert DEFAULT_QUANT_SCHEMES["INT4"].effective_bpp == pytest.approx(4.25)


def test_nvfp4_byte_estimate_with_tensor_scale() -> None:
    scheme = DEFAULT_QUANT_SCHEMES["NVFP4"]
    params = 1_000_000
    expected = int(round(params * 0.5 + (params / 16) * 1.0 + 4 * 10))
    assert scheme.estimate_bytes(params, num_tensors=10) == expected


def test_realistic_unidirectional_pcie_presets() -> None:
    # Ensure presets stay well below theoretical unidirectional maxes.
    assert DEFAULT_PCIE_PRESETS["Gen4 x4"].effective_gbps < 7.9
    assert DEFAULT_PCIE_PRESETS["Gen4 x8"].effective_gbps < 15.8
    assert DEFAULT_PCIE_PRESETS["Gen4 x16"].effective_gbps < 31.5
    assert DEFAULT_PCIE_PRESETS["Gen5 x16"].effective_gbps < 63.0


def test_expert_hit_fraction_decode_and_prefill_cutoff() -> None:
    f1, full1 = expert_hit_fraction(1, num_experts=64, num_experts_per_tok=4)
    assert not full1
    assert f1 == pytest.approx(4 / 64)

    f64, full64 = expert_hit_fraction(64, num_experts=64, num_experts_per_tok=4)
    assert not full64
    assert f64 == pytest.approx(1.0 - (1.0 - 4 / 64) ** 64)
    assert f64 > 0.98

    f256, full256 = expert_hit_fraction(PREFILL_FULL_EXPERT_THRESHOLD, 64, 4)
    assert not full256
    assert 0.99 < f256 <= 1.0

    f257, full257 = expert_hit_fraction(PREFILL_FULL_EXPERT_THRESHOLD + 1, 64, 4)
    assert full257 is True
    assert f257 == 1.0


def test_prefill_amortizes_per_token_streaming() -> None:
    experts_bytes = 16 * 10**9
    s512 = estimate_streaming(experts_bytes, 64, 4, batch_size=512, pcie_gbps=12.5)
    s2048 = estimate_streaming(experts_bytes, 64, 4, batch_size=2048, pcie_gbps=12.5)

    assert s512.assumed_full_batch is True
    assert s2048.assumed_full_batch is True
    # stream/batch stays constant above 256; stream/token drops 4x when B increases 4x.
    assert s512.bytes_per_batch == pytest.approx(s2048.bytes_per_batch)
    assert s512.bytes_per_token == pytest.approx(s2048.bytes_per_token * 4.0)
    assert s512.seconds_per_batch == pytest.approx(16 / 12.5)


def test_estimate_plan_vram_ram_and_headroom() -> None:
    meta = ModelMeta(name="TestMoE", format="safetensors", num_experts=64, num_experts_per_tok=4)
    groups = [
        ComponentGroup("routed_experts", "routed_experts", 1_000_000_000, 2 * 10**9, 10, target_scheme="NVFP4", placement=Placement.RAM),
        ComponentGroup("attention", "attention", 1_000_000_000, 2 * 10**9, 10, target_scheme="BF16", placement=Placement.VRAM),
    ]
    plan = estimate_plan(meta, groups, vram_capacity_bytes=32 * 1024**3, pcie_gbps=12.5, prefill_batch_size=512)
    assert plan.vram_used_bytes == 2_000_000_000
    assert plan.ram_used_bytes == DEFAULT_QUANT_SCHEMES["NVFP4"].estimate_bytes(1_000_000_000, 10)
    assert plan.kv_headroom_bytes == 32 * 1024**3 - 2_000_000_000
    assert plan.decode_stream is not None
    assert plan.prefill_stream is not None
    assert plan.offloaded_groups == ("routed_experts",)


def test_mtp_off_ignores_group_and_on_streams_and_divides() -> None:
    meta = ModelMeta(name="TestMoE", format="safetensors", num_experts=64, num_experts_per_tok=4)
    groups = [
        ComponentGroup("routed_experts", "routed_experts", 1_000_000_000, 2 * 10**9, 10, target_scheme="BF16", placement=Placement.RAM),
        ComponentGroup("mtp_draft", "mtp/draft", 100_000_000, 200_000_000, 2, target_scheme="BF16", placement=Placement.RAM),
    ]

    # MTP OFF: mtp/draft excluded completely from VRAM/RAM and decode stream
    plan_off = estimate_plan(meta, groups, 32 * 1024**3, pcie_gbps=12.5, mtp_enabled=False, mtp_tokens_per_step=4)
    assert plan_off.ram_used_bytes == 2_000_000_000
    assert plan_off.offloaded_groups == ("routed_experts",)
    assert plan_off.groups[1].active is False
    assert plan_off.decode_stream is not None
    assert plan_off.decode_stream.mtp_ram_bytes == 0
    assert plan_off.decode_stream.mtp_tokens_per_step == 1

    # MTP ON (4 tok/step, offloaded MTP=200MB): included in RAM & per-step stream, divided by 4
    plan_on_ram = estimate_plan(meta, groups, 32 * 1024**3, pcie_gbps=12.5, mtp_enabled=True, mtp_tokens_per_step=4)
    assert plan_on_ram.ram_used_bytes == 2_200_000_000
    assert plan_on_ram.groups[1].active is True
    assert plan_on_ram.decode_stream is not None
    assert plan_on_ram.decode_stream.mtp_ram_bytes == 200_000_000
    assert plan_on_ram.decode_stream.mtp_tokens_per_step == 4
    assert plan_on_ram.decode_stream.bytes_per_token == pytest.approx(plan_on_ram.decode_stream.bytes_per_batch / 4.0)

    # MTP ON (4 tok/step, MTP kept in VRAM): zero extra PCIe bytes, strictly lowers bytes/tok vs B=1
    groups[1].placement = Placement.VRAM
    plan_on_vram = estimate_plan(meta, groups, 32 * 1024**3, pcie_gbps=12.5, mtp_enabled=True, mtp_tokens_per_step=4)
    assert plan_on_vram.vram_used_bytes == 200_000_000
    assert plan_on_vram.decode_stream is not None
    assert plan_on_vram.decode_stream.mtp_ram_bytes == 0
    assert plan_on_vram.decode_stream.bytes_per_token < plan_off.decode_stream.bytes_per_token

    # Offloaded MTP streams ONCE per decode step (not x N), and NEVER during prefill
    groups[1].placement = Placement.RAM
    plan_2 = estimate_plan(meta, groups, 32 * 1024**3, pcie_gbps=12.5, mtp_enabled=True, mtp_tokens_per_step=2)
    plan_8 = estimate_plan(meta, groups, 32 * 1024**3, pcie_gbps=12.5, mtp_enabled=True, mtp_tokens_per_step=8)
    assert plan_2.decode_stream.mtp_ram_bytes == 200_000_000
    assert plan_8.decode_stream.mtp_ram_bytes == 200_000_000
    assert plan_2.prefill_stream.mtp_ram_bytes == 0
    assert plan_8.prefill_stream.mtp_ram_bytes == 0


def test_group_size_override_changes_footprint() -> None:
    meta = ModelMeta(name="Test", format="safetensors")
    g = ComponentGroup("attention", "attention", 100_000_000, 200_000_000, 4, target_scheme="INT8")
    p_default = estimate_plan(meta, [g], 32 * 1024**3, 12.5)
    assert p_default.groups[0].effective_group_size == 128

    g.target_group_size = 16
    p_gs16 = estimate_plan(meta, [g], 32 * 1024**3, 12.5)
    assert p_gs16.groups[0].effective_group_size == 16
    assert p_gs16.groups[0].est_bytes > p_default.groups[0].est_bytes

    g.target_group_size = 0  # per-tensor
    p_tensor = estimate_plan(meta, [g], 32 * 1024**3, 12.5)
    assert p_tensor.groups[0].effective_group_size == 0
    assert p_tensor.groups[0].est_bytes < p_default.groups[0].est_bytes
