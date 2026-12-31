"""Tests for component grouper, JSON profiles, prompt export, and Textual TUI smoke test."""

from __future__ import annotations

import json
from pathlib import Path

from llm_explorer_py.app import QuantAuditorApp
from llm_explorer_py.estimator import estimate_plan
from llm_explorer_py.grouper import (
    build_profile_prompt_text,
    classify_tensor,
    group_checkpoint,
    load_category_profile,
)
from llm_explorer_py.lookup import build_sensitivity_search_url
from llm_explorer_py.models import CheckpointReport, ModelMeta, Placement, TensorInfo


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


def test_classify_auto_profile_hf_and_gguf_names() -> None:
    assert classify_tensor("blk.0.attn_q.weight")[0] == "attn"
    assert classify_tensor("model.layers.3.self_attn.q_proj.weight")[0] == "attn"
    assert classify_tensor("model.layers.3.attn_res.attn_queries")[0] == "attn"
    assert classify_tensor("blk.0.ffn_gate_exps.weight")[0] == "ffn"
    assert classify_tensor("blk.0.ffn_gate_shexp.weight")[0] == "ffn"
    assert classify_tensor("blk.0.ffn_gate_inp.weight")[0] == "ffn"
    assert classify_tensor("model.layers.3.mlp.experts.down_proj")[0] == "ffn"
    assert classify_tensor("token_embd.weight")[0] == "embd"
    assert classify_tensor("output.weight")[0] == "output"
    assert classify_tensor("model.llm.unembed.weight")[0] == "output"


def test_orig_format_splits_by_dtype_and_uppercase() -> None:
    meta = ModelMeta(name="mixed", format="safetensors")
    tensors = [
        TensorInfo("model.llm.layers.0.mlp.experts.w13_weight", "u8(4b)", (1, 16, 16), 1024 * 1024, 512, "m.safetensors"),
        TensorInfo("model.llm.layers.0.attn.wq_du.weight", "bf16", (16, 16), 4096, 256, "m.safetensors"),
        TensorInfo("model.llm.layers.0.mlp.gate.bias", "f32", (16,), 64, 16, "m.safetensors"),
    ]
    groups = group_checkpoint(CheckpointReport(meta=meta, tensors=tensors), mode="layer")
    assert len(groups) == 3
    assert [g.dtypes[0] for g in groups] == ["U8(4B)", "BF16", "F32"]


def test_group_component_and_layer_modes() -> None:
    report = _sample_report()
    comp_groups = group_checkpoint(report, mode="component")
    assert [g.parent_key for g in comp_groups] == ["attn", "ffn", "ffn", "other"]
    assert all(g.target_scheme == "KEEP" for g in comp_groups)
    assert any(g.is_experts for g in comp_groups)

    layer_groups = group_checkpoint(report, mode="layer")
    assert all(g.parent_key == "layer.000" for g in layer_groups)


def test_profile_json_and_prompt_export(tmp_path: Path) -> None:
    meta = ModelMeta(name="Inkling-Test", format="gguf", architecture="inkling", num_experts=64, num_experts_per_tok=4)
    tensors = [
        TensorInfo("blk.0.ffn_down_exps.weight", "NVFP4", (64, 64), 1125, 2000, "m.gguf"),
        TensorInfo("blk.0.ffn_down_exps.scale", "F32", (128,), 512, 0, "m.gguf", is_quant_aux=True),
        TensorInfo("token_embd.weight", "BF16", (64, 8), 1024, 512, "m.gguf"),
    ]
    rep = CheckpointReport(meta=meta, tensors=tensors)
    prompt = build_profile_prompt_text(rep)
    assert "Inkling-Test.json" in prompt
    assert "Profile -> Load Profile..." in prompt
    assert "ffn_down_exps.weight | NVFP4 | 0 | 1125" in prompt

    prof_path = tmp_path / "inkling.json"
    prof_path.write_text(
        json.dumps(
            {
                "name": "Custom-Inkling",
                "rules": [
                    {
                        "key": "experts",
                        "label": "Experts",
                        "match": ["exps"],
                        "is_experts": True,
                        "sensitivity": "LOW",
                        "description": "Routed experts tolerate NVFP4.",
                    },
                    {"key": "embd", "label": "Embeddings", "match": ["token_embd"], "flat": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    prof = load_category_profile(prof_path)
    assert prof is not None
    groups = group_checkpoint(rep, mode="component", profile=prof)
    assert groups[0].parent_label == "Experts"
    assert groups[0].sensitivity == "LOW"
    assert groups[0].has_external_scale is True
    assert groups[2].is_flat is True

    # NVFP4 + gs16 matches disk bytes (0 B saved) when external .scale is present
    groups[0].target_scheme = "NVFP4"
    groups[0].target_group_size = 16
    plan = estimate_plan(meta, groups, 32 * 1024**3, 12.5)
    assert plan.groups[0].saved_bytes == 0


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
        # First row is attention (KEEP, VRAM) -> Size == Orig, Saved == 0
        assert app.groups[0].parent_key == "attn"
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

        # Click Place button on routed experts (row 1) to toggle VRAM -> RAM
        place_btn = app.query_one("#place-r1")
        await pilot.click(place_btn)
        await pilot.pause()
        assert app.groups[1].placement == Placement.RAM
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
