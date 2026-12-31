"""Tests for zero-load .safetensors and .gguf header parsing."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from llm_explorer_py.parser import GGUF_MAGIC, CheckpointError, load_checkpoint


def _write_safetensors(path: Path, header: dict) -> None:
    payload = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(payload)) + payload)


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_gguf(path: Path, version: int, kv: list[tuple[str, int, bytes]], tensors: list[tuple[str, tuple[int, ...], int]]) -> None:
    buf = bytearray()
    buf += struct.pack("<IIQQ", GGUF_MAGIC, version, len(tensors), len(kv))
    for k, vtype, vbytes in kv:
        buf += _pack_gguf_str(k)
        buf += struct.pack("<I", vtype)
        buf += vbytes
    for name, dims, type_id in tensors:
        buf += _pack_gguf_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", type_id, 0)
    path.write_bytes(bytes(buf))


def test_safetensors_single_with_config_and_tied_embeddings(tmp_path: Path) -> None:
    cfg = {
        "model_type": "qwen3_moe",
        "num_hidden_layers": 2,
        "num_experts": 64,
        "num_experts_per_tok": 4,
        "tie_word_embeddings": True,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    header = {
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [100, 16], "data_offsets": [0, 3200]},
        "lm_head.weight": {"dtype": "BF16", "shape": [100, 16], "data_offsets": [3200, 6400]},
        "model.layers.0.mlp.experts.0.w1.weight": {"dtype": "BF16", "shape": [32, 16], "data_offsets": [6400, 7424]},
        "model.layers.0.mlp.experts.0.w1.weight_scale": {"dtype": "F32", "shape": [32], "data_offsets": [7424, 7552]},
    }
    _write_safetensors(tmp_path / "model.safetensors", header)

    report = load_checkpoint(tmp_path)
    assert report.meta.format == "safetensors"
    assert report.meta.architecture == "qwen3_moe"
    assert report.meta.is_moe is True
    assert report.meta.is_prequantized is True
    assert report.meta.tie_word_embeddings is True

    by_name = {t.name: t for t in report.tensors}
    assert by_name["lm_head.weight"].tied_alias is True
    assert by_name["model.layers.0.mlp.experts.0.w1.weight_scale"].is_quant_aux is True
    assert by_name["model.layers.0.mlp.experts.0.w1.weight_scale"].params == 0
    # Tied lm_head excluded from totals; aux tensor bytes kept but params excluded.
    assert report.total_params == 100 * 16 + 32 * 16
    assert report.total_bytes == 3200 + 1024 + 128


def test_safetensors_sharded_missing_shard_warns(tmp_path: Path) -> None:
    index = {"weight_map": {"a.weight": "model-00001-of-00002.safetensors", "b.weight": "model-00002-of-00002.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    _write_safetensors(
        tmp_path / "model-00001-of-00002.safetensors",
        {"a.weight": {"dtype": "BF16", "shape": [8, 8], "data_offsets": [0, 128]}},
    )

    report = load_checkpoint(tmp_path)
    assert report.meta.shard_count == 1
    assert len(report.meta.warnings) == 1
    assert "model-00002-of-00002.safetensors" in report.meta.warnings[0]
    assert report.total_params == 64


@pytest.mark.parametrize("version", [2, 3])
def test_gguf_header_kv_and_dims(tmp_path: Path, version: int) -> None:
    gguf_path = tmp_path / "tiny-moe.gguf"
    kv = [
        ("general.architecture", 8, _pack_gguf_str("qwen2moe")),
        ("general.name", 8, _pack_gguf_str("Tiny-MoE-Test")),
        ("qwen2moe.block_count", 4, struct.pack("<I", 4)),
        ("qwen2moe.expert_count", 4, struct.pack("<I", 64)),
        ("qwen2moe.expert_used_count", 4, struct.pack("<I", 4)),
        # Skipped array of 3 uint32 values
        ("dummy.arr", 9, struct.pack("<IQ", 4, 3) + struct.pack("<III", 1, 2, 3)),
    ]
    tensors = [
        ("blk.0.ffn_gate_exps.weight", (64, 64, 64), 40),  # nvfp4: 64B block = 36 bytes
        ("blk.0.attn_q.weight", (64, 64), 30),             # bf16: 2 bytes/param
    ]
    _write_gguf(gguf_path, version, kv, tensors)

    report = load_checkpoint(gguf_path)
    assert report.meta.format == "gguf"
    assert report.meta.name == "Tiny-MoE-Test"
    assert report.meta.architecture == "qwen2moe"
    assert report.meta.num_layers == 4
    assert report.meta.num_experts == 64
    assert report.meta.num_experts_per_tok == 4
    assert report.meta.is_prequantized is True

    by_name = {t.name: t for t in report.tensors}
    assert by_name["blk.0.ffn_gate_exps.weight"].dtype == "NVFP4"
    assert by_name["blk.0.ffn_gate_exps.weight"].params == 64**3
    assert by_name["blk.0.ffn_gate_exps.weight"].size_bytes == (64**3 // 64) * 36
    assert by_name["blk.0.attn_q.weight"].size_bytes == 64 * 64 * 2


def test_invalid_file_raises(tmp_path: Path) -> None:
    bad = tmp_path / "model.gguf"
    bad.write_bytes(b"NOT_GGUF_DATA_AT_ALL")
    with pytest.raises(CheckpointError):
        load_checkpoint(bad)


def test_safetensors_packed_u8_recovers_logical_params(tmp_path: Path) -> None:
    header = {
        "model.layers.0.mlp.experts.0.down_proj.weight": {"dtype": "U8", "shape": [64, 32], "data_offsets": [0, 2048]},
        "model.layers.0.mlp.experts.0.down_proj.weight_scale": {"dtype": "F8_E4M3", "shape": [64, 4], "data_offsets": [2048, 2304]},
        "model.layers.0.mlp.experts.0.down_proj.weight_scale_2": {"dtype": "F32", "shape": [], "data_offsets": [2304, 2308]},
    }
    _write_safetensors(tmp_path / "model.safetensors", header)

    report = load_checkpoint(tmp_path)
    by_name = {t.name: t for t in report.tensors}
    assert report.meta.is_prequantized is True
    assert by_name["model.layers.0.mlp.experts.0.down_proj.weight"].params == 64 * 32 * 2
    assert by_name["model.layers.0.mlp.experts.0.down_proj.weight_scale"].is_quant_aux is True
    assert by_name["model.layers.0.mlp.experts.0.down_proj.weight_scale_2"].is_quant_aux is True


def test_safetensors_inkling_outer_scale_denominator_is_aux(tmp_path: Path) -> None:
    header = {
        "model.llm.layers.0.mlp.experts.w13_weight": {"dtype": "U8", "shape": [2, 16, 32], "data_offsets": [0, 1024]},
        "model.llm.layers.0.mlp.experts.w13_weight_scale": {"dtype": "F8_E4M3", "shape": [2, 16, 4], "data_offsets": [1024, 1152]},
        "model.llm.layers.0.mlp.experts.w13_weight_amax": {"dtype": "F32", "shape": [2], "data_offsets": [1152, 1160]},
        "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator": {"dtype": "F32", "shape": [1], "data_offsets": [1160, 1164]},
    }
    _write_safetensors(tmp_path / "model.safetensors", header)

    report = load_checkpoint(tmp_path)
    by_name = {t.name: t for t in report.tensors}
    w = by_name["model.llm.layers.0.mlp.experts.w13_weight"]
    denom = by_name["model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator"]
    assert w.dtype == "U8(4B)"
    assert w.params == 2 * 16 * 32 * 2
    assert denom.is_quant_aux is True
    assert denom.params == 0

