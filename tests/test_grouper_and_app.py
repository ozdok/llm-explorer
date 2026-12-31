"""Tests for component grouper, sensitivity lookup URL, and Textual TUI smoke test."""

from __future__ import annotations

from pathlib import Path

from quant_tui.app import QuantAuditorApp
from quant_tui.grouper import classify_tensor, group_checkpoint
from quant_tui.lookup import build_sensitivity_search_url
from quant_tui.models import CheckpointReport, ModelMeta, Placement, TensorInfo


def _sample_report() -> CheckpointReport:
    meta = ModelMeta(
        name="Qwen4-35B-A3B",
        format="safetensors",
        architecture="qwen4_moe",
        path=Path("/tmp/fake"),
        num_layers=2,
        num_experts=64,
        num_experts_per_tok=4,
    )
    tensors = [
        TensorInfo("model.layers.0.mlp.experts.gate_up_proj", "BF16", (64, 1024, 1024), 128 * 1024**2 * 10, 64 * 1024 * 1024, "m.safetensors"),
        TensorInfo("model.layers.0.self_attn.q_proj.weight", "BF16", (4096, 4096), 600 * 1024**2, 16 * 1024 * 1024, "m.safetensors"),
        TensorInfo("model.layers.0.mlp.gate.weight", "BF16", (64, 4096), 512 * 1024, 262_144, "m.safetensors"),
        TensorInfo("model.layers.0.input_layernorm.weight", "BF16", (4096,), 8192, 4096, "m.safetensors"),
    ]
    return CheckpointReport(meta=meta, tensors=tensors)


def test_classify_hf_and_gguf_names() -> None:
    assert classify_tensor("blk.0.ffn_gate_exps.weight")[0] == "routed_experts"
    assert classify_tensor("blk.0.ffn_gate_shexp.weight")[0] == "shared_experts"
    assert classify_tensor("blk.0.ffn_gate_inp.weight")[0] == "router"
    assert classify_tensor("blk.0.attn_q.weight")[0] == "attention"
    assert classify_tensor("token_embd.weight")[0] == "embeddings"
    assert classify_tensor("output.weight")[0] == "lm_head"
    assert classify_tensor("model.layers.3.self_attn.q_proj.weight")[0] == "attention"
    assert classify_tensor("model.layers.3.mlp.experts.down_proj")[0] == "routed_experts"
    assert classify_tensor("model.layers.3.attn_res.attn_queries")[0] == "hyperconn"
    # Drafter tensors (including DFlash / drafter MoE experts) stay isolated in mtp_draft
    assert classify_tensor("dflash.layers.0.mlp.experts.0.w1.weight")[0] == "mtp_draft"
    assert classify_tensor("dflash2.layers.0.self_attn.q_proj.weight")[0] == "mtp_draft"
    assert classify_tensor("mtp.layers.0.mlp.experts.gate_up_proj")[0] == "mtp_draft"
    # Inkling naming conventions
    assert classify_tensor("model.llm.unembed.weight")[0] == "lm_head"
    assert classify_tensor("model.llm.layers.0.mlp.gate.bias")[0] == "router"
    assert classify_tensor("model.llm.layers.6.controllers.mlp.down_weight")[0] == "other"


def test_orig_format_orders_dtypes_by_bytes_not_alphabet() -> None:
    meta = ModelMeta(name="mixed", format="safetensors")
    tensors = [
        TensorInfo("model.llm.layers.0.mlp.experts.w13_weight", "U8(4b)", (1, 16, 16), 1024 * 1024, 512, "m.safetensors"),
        TensorInfo("model.llm.layers.0.attn.wq_du.weight", "BF16", (16, 16), 4096, 256, "m.safetensors"),
        TensorInfo("model.llm.layers.0.mlp.gate.bias", "F32", (16,), 64, 16, "m.safetensors"),
    ]
    groups = group_checkpoint(CheckpointReport(meta=meta, tensors=tensors), mode="layer")
    assert len(groups) == 1
    assert groups[0].dtypes == ("U8(4b)", "BF16", "F32")
    assert groups[0].orig_format == "mix(U8(4b),+2)"


def test_group_component_and_layer_modes() -> None:
    report = _sample_report()
    comp_groups = group_checkpoint(report, mode="component")
    keys = [g.key for g in comp_groups]
    assert keys == ["routed_experts", "attention", "router", "norms"]
    assert all(g.target_scheme == "KEEP" for g in comp_groups)

    layer_groups = group_checkpoint(report, mode="layer")
    assert [g.key for g in layer_groups] == ["layer.000"]


def test_build_sensitivity_search_url() -> None:
    url = build_sensitivity_search_url("Qwen4-35B-A3B", "embeddings/ple")
    assert url.startswith("https://www.google.com/search?q=")
    assert "Qwen4-35B-A3B" in url
    assert "embeddings" in url
    assert "quantization+sensitivity" in url


async def test_tui_keybindings_and_live_updates() -> None:
    app = QuantAuditorApp(_sample_report())
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        # First row is routed_experts (KEEP, VRAM) -> Size == Orig, Saved == 0
        assert app.groups[0].key == "routed_experts"
        assert app.groups[0].target_scheme == "KEEP"
        assert app.groups[0].placement == Placement.VRAM
        assert app._current_plan().groups[0].saved_bytes == 0

        # Per-row Target Quant dropdown -> INT4 enables Group Size dropdown
        quant_sel = app.query_one("#quant-r0")
        gs_sel = app.query_one("#gs-r0")
        assert gs_sel.disabled is True
        quant_sel.value = "INT4"
        await pilot.pause()
        assert app.groups[0].target_scheme == "INT4"
        assert gs_sel.disabled is False

        # Per-row Group Size dropdown -> gs32
        gs_sel.value = 32
        await pilot.pause()
        assert app.groups[0].target_group_size == 32
        assert app._current_plan().groups[0].effective_group_size == 32

        # Setting BF16 disables the Group Size dropdown
        quant_sel.value = "BF16"
        await pilot.pause()
        assert gs_sel.disabled is True
        quant_sel.value = "NVFP4"
        await pilot.pause()

        # Click Place button to toggle VRAM -> RAM
        place_btn = app.query_one("#place-r0")
        await pilot.click(place_btn)
        await pilot.pause()
        assert app.groups[0].placement == Placement.RAM
        plan = app._current_plan()
        assert plan.decode_stream is not None
        assert plan.prefill_stream is not None

        # Change batch dropdown to 1024
        batch_select = app.query_one("#batch-select")
        batch_select.value = 1024
        await pilot.pause()
        assert app.prefill_batch_size == 1024

        # Single MTP dropdown: 1 = Disabled, 2..8 = enabled tok/step
        mtp_select = app.query_one("#mtp-select")
        assert mtp_select.value == 1
        assert app.mtp_enabled is False
        mtp_select.value = 4
        await pilot.pause()
        assert app.mtp_enabled is True
        assert app.mtp_tokens_per_step == 4
        assert app._current_plan().decode_stream.mtp_tokens_per_step == 4
        mtp_select.value = 1
        await pilot.pause()
        assert app.mtp_enabled is False

        # Toggle grouping mode
        await pilot.press("g")
        assert app.grouping_mode == "layer"
        await pilot.press("g")
        assert app.grouping_mode == "component"
