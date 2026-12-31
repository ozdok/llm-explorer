"""Zero-load header parsers for .safetensors and .gguf (v2/v3) checkpoints.

Reads only headers, index JSON, config.json, and GGUF KV/tensor-info tables —
tensor payloads are never loaded into memory.
"""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from typing import Any, BinaryIO

from llm_explorer_py.models import CheckpointReport, ModelMeta, TensorInfo

# Regex matching auxiliary quantization tensors in safetensors / GGUF checkpoints.
_QUANT_AUX_RE = re.compile(
    r"(?:\.(?:weight_scale|weight_scale_2|weight_scale_inv|input_scale|output_scale|"
    r"zero_point|weight_zero_point|input_zero_point|weight_global_scale|"
    r"input_global_scale|global_scale|scale|scale_2|scales|qzeros|g_idx|"
    r"q_scale|k_scale|v_scale|k_zero_point|v_zero_point|weight_shape|weight_amax|"
    r"weight_outer_scale_denominator)|"
    r"_weight_scale|_weight_scale_2|_weight_amax|_weight_outer_scale_denominator|"
    r"_input_scale|_scale_2)$",
    re.IGNORECASE,
)

# Suffix matching sharded GGUF filenames like model-00001-of-00004.gguf.
_GGUF_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)

# ggml_type enum (ggml/include/ggml.h), reused and expanded from refs/gguf-quant-summary.py.
GGML_TYPE_NAMES: dict[int, str] = {
    0: "f32",
    1: "f16",
    2: "q4_0",
    3: "q4_1",
    6: "q5_0",
    7: "q5_1",
    8: "q8_0",
    9: "q8_1",
    10: "q2_k",
    11: "q3_k",
    12: "q4_k",
    13: "q5_k",
    14: "q6_k",
    15: "q8_k",
    16: "iq2_xxs",
    17: "iq2_xs",
    18: "iq3_xxs",
    19: "iq1_s",
    20: "iq4_nl",
    21: "iq3_s",
    22: "iq2_s",
    23: "iq4_xs",
    24: "i8",
    25: "i16",
    26: "i32",
    27: "i64",
    28: "f64",
    29: "iq1_m",
    30: "bf16",
    34: "tq1_0",
    35: "tq2_0",
    39: "mxfp4",
    40: "nvfp4",
    41: "q1_0",
    42: "q2_0",
}

# (block_elements, block_bytes) for computing exact tensor byte size from dims + ggml_type.
GGML_BLOCK_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4),       # f32
    1: (1, 2),       # f16
    2: (32, 18),     # q4_0
    3: (32, 20),     # q4_1
    6: (32, 22),     # q5_0
    7: (32, 24),     # q5_1
    8: (32, 34),     # q8_0
    9: (32, 36),     # q8_1
    10: (256, 84),   # q2_k
    11: (256, 110),  # q3_k
    12: (256, 144),  # q4_k
    13: (256, 176),  # q5_k
    14: (256, 210),  # q6_k
    15: (256, 292),  # q8_k
    16: (256, 66),   # iq2_xxs
    17: (256, 74),   # iq2_xs
    18: (256, 98),   # iq3_xxs
    19: (256, 50),   # iq1_s
    20: (32, 18),    # iq4_nl
    21: (256, 110),  # iq3_s
    22: (256, 82),   # iq2_s
    23: (256, 136),  # iq4_xs
    24: (1, 1),      # i8
    25: (1, 2),      # i16
    26: (1, 4),      # i32
    27: (1, 8),      # i64
    28: (1, 8),      # f64
    29: (256, 56),   # iq1_m
    30: (1, 2),      # bf16
    34: (256, 54),   # tq1_0
    35: (256, 66),   # tq2_0
    39: (32, 17),    # mxfp4
    40: (64, 36),    # nvfp4 (E2M1 32B + 4x FP8 E4M3 scales)
}

GGUF_MAGIC = 0x46554747  # "GGUF" LE
_GGUF_FIXED_SIZES: dict[int, int] = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
}
_GGUF_KEEP_SUFFIXES = (
    ".expert_count",
    ".expert_used_count",
    ".block_count",
    ".attention.head_count",
    ".attention.head_count_kv",
)
_GGUF_KEEP_EXACT = {"general.architecture", "general.name", "general.file_type"}


class CheckpointError(Exception):
    """Raised when a checkpoint header cannot be parsed."""


def is_quant_aux_tensor(name: str) -> bool:
    return bool(_QUANT_AUX_RE.search(name))


# --- safetensors reader ------------------------------------------------------

def read_safetensors_header(file_path: Path) -> dict[str, Any]:
    """Read only the 8-byte little-endian header length and JSON header."""
    with file_path.open("rb") as fh:
        length_bytes = fh.read(8)
        if len(length_bytes) < 8:
            raise CheckpointError(f"File too small to be valid safetensors: {file_path}")
        header_len = struct.unpack("<Q", length_bytes)[0]
        if header_len > 256 * 1024 * 1024:
            raise CheckpointError(f"Implausible safetensors header length ({header_len}) in {file_path}")
        header_bytes = fh.read(header_len)
        if len(header_bytes) < header_len:
            raise CheckpointError(f"Truncated safetensors header in {file_path}")
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"Invalid JSON header in {file_path}: {exc}") from exc
    if not isinstance(header, dict):
        raise CheckpointError(f"Expected JSON object header in {file_path}")
    header.pop("__metadata__", None)
    return header


def _extract_hf_config(config_path: Path, meta: ModelMeta) -> None:
    if not config_path.is_file():
        return
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        meta.warnings.append(f"Could not read config.json: {exc}")
        return

    # Nested text_config is common in multimodal checkpoints (Qwen3/4-VL, Gemma3, etc.).
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}

    def pick(*keys: str) -> Any:
        for k in keys:
            if k in cfg and cfg[k] is not None:
                return cfg[k]
            if k in text_cfg and text_cfg[k] is not None:
                return text_cfg[k]
        return None

    model_type = pick("model_type")
    if model_type:
        meta.architecture = str(model_type)
    elif isinstance(cfg.get("architectures"), list) and cfg["architectures"]:
        meta.architecture = str(cfg["architectures"][0])

    meta.num_layers = _as_int(pick("num_hidden_layers", "n_layer", "num_layers"))
    meta.num_experts = _as_int(
        pick("num_local_experts", "num_experts", "n_routed_experts", "num_routed_experts")
    )
    meta.num_experts_per_tok = _as_int(
        pick("num_experts_per_tok", "num_selected_experts", "experts_per_token", "top_k")
    )
    tie = pick("tie_word_embeddings")
    if isinstance(tie, bool):
        meta.tie_word_embeddings = tie

    qcfg = cfg.get("quantization_config") or text_cfg.get("quantization_config")
    if isinstance(qcfg, dict):
        meta.is_prequantized = True
        method = qcfg.get("quant_method") or qcfg.get("quant_algo")
        if method:
            meta.quant_method = str(method)


def _load_safetensors_path(path: Path) -> CheckpointReport:
    if path.is_file():
        root = path.parent
        shard_files = [path]
        model_name = path.stem
        warnings: list[str] = []
    elif path.is_dir():
        root = path
        model_name = path.name
        warnings = []
        index_path = root / "model.safetensors.index.json"
        if index_path.is_file():
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
                wmap = index.get("weight_map", {})
                referenced = sorted(set(wmap.values()))
                shard_files = []
                for fname in referenced:
                    fp = root / fname
                    if fp.is_file():
                        shard_files.append(fp)
                    else:
                        warnings.append(f"Missing shard listed in index.json: {fname}")
            except (OSError, json.JSONDecodeError) as exc:
                warnings.append(f"Could not parse model.safetensors.index.json: {exc}")
                shard_files = sorted(root.glob("*.safetensors"))
        else:
            shard_files = sorted(root.glob("*.safetensors"))
    else:
        raise CheckpointError(f"Path not found: {path}")

    if not shard_files:
        raise CheckpointError(f"No .safetensors files found in {path}")

    meta = ModelMeta(
        name=model_name,
        format="safetensors",
        path=path.resolve(),
        shard_count=len(shard_files),
        warnings=warnings,
    )
    _extract_hf_config(root / "config.json", meta)

    # Check optional hf_quant_config.json (used by ModelOpt/FP4/QAD checkpoints).
    hf_qcfg_path = root / "hf_quant_config.json"
    if hf_qcfg_path.is_file() and not meta.is_prequantized:
        meta.is_prequantized = True
        try:
            qdata = json.loads(hf_qcfg_path.read_text(encoding="utf-8"))
            algo = (
                qdata.get("quantization", {}).get("quant_algo")
                if isinstance(qdata.get("quantization"), dict)
                else None
            )
            if algo:
                meta.quant_method = str(algo)
        except (OSError, json.JSONDecodeError):
            pass

    tensors: list[TensorInfo] = []
    seen_names: set[str] = set()
    has_embed = False
    for sf in shard_files:
        header = read_safetensors_header(sf)
        for name, info in header.items():
            if name in seen_names:
                continue
            seen_names.add(name)
            start, end = info["data_offsets"]
            size_bytes = max(0, int(end) - int(start))
            shape = tuple(int(d) for d in info.get("shape", ()))
            dtype = str(info.get("dtype", "UNKNOWN")).upper()
            aux = is_quant_aux_tensor(name)
            if "embed_tokens" in name or name.endswith(".embed.weight"):
                has_embed = True
            params = 0 if aux else (math.prod(shape) if shape else 1)
            tensors.append(
                TensorInfo(
                    name=name,
                    dtype=dtype,
                    shape=shape,
                    size_bytes=size_bytes,
                    params=params,
                    source_file=sf.name,
                    is_quant_aux=aux,
                )
            )

    # Mark packed pre-quantized checkpoints even if config.json lacked quantization_config.
    if not meta.is_prequantized and any(t.is_quant_aux for t in tensors):
        meta.is_prequantized = True

    # Recover logical parameter count for packed 4-bit safetensors weights (U8 = 2 params/elem).
    # Only applied when the checkpoint is pre-quantized and the tensor itself is U8 weight data.
    if meta.is_prequantized:
        scale_prefixes = {
            re.sub(
                r"(?:\.weight_scale(?:_2|_inv)?|\.weight_global_scale|\.weight_outer_scale_denominator|"
                r"\.scales|_weight_scale(?:_2)?|_weight_amax|_weight_outer_scale_denominator)$",
                "",
                t.name,
            )
            for t in tensors
            if t.is_quant_aux
        }
        repacked: list[TensorInfo] = []
        for t in tensors:
            if not t.is_quant_aux and t.dtype == "U8":
                base = re.sub(r"\.weight$", "", t.name)
                if base in scale_prefixes or t.name in scale_prefixes or t.name.endswith("_weight"):
                    repacked.append(
                        TensorInfo(
                            name=t.name,
                            dtype="U8(4B)",
                            shape=t.shape,
                            size_bytes=t.size_bytes,
                            params=t.params * 2,
                            source_file=t.source_file,
                            is_quant_aux=False,
                            tied_alias=t.tied_alias,
                        )
                    )
                    continue
            repacked.append(t)
        tensors = repacked

    # Avoid double-counting tied lm_head when tie_word_embeddings is True.
    if meta.tie_word_embeddings and has_embed:
        updated: list[TensorInfo] = []
        for t in tensors:
            if t.name.endswith("lm_head.weight") or t.name == "lm_head.weight":
                updated.append(
                    TensorInfo(
                        name=t.name,
                        dtype=t.dtype,
                        shape=t.shape,
                        size_bytes=t.size_bytes,
                        params=t.params,
                        source_file=t.source_file,
                        is_quant_aux=t.is_quant_aux,
                        tied_alias=True,
                    )
                )
            else:
                updated.append(t)
        tensors = updated

    return CheckpointReport(meta=meta, tensors=tensors)


# --- GGUF v2/v3 streaming reader ---------------------------------------------

def _read_exact(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) < n:
        raise CheckpointError(f"Unexpected EOF in GGUF header (wanted {n} bytes, got {len(data)})")
    return data


def _read_gguf_str(fh: BinaryIO) -> str:
    n = struct.unpack("<Q", _read_exact(fh, 8))[0]
    if n > 10_000_000:
        raise CheckpointError(f"Implausible GGUF string length: {n}")
    return _read_exact(fh, n).decode("utf-8", errors="replace")


def _skip_gguf_str(fh: BinaryIO) -> None:
    n = struct.unpack("<Q", _read_exact(fh, 8))[0]
    if n > 10_000_000:
        raise CheckpointError(f"Implausible GGUF string length: {n}")
    fh.seek(n, 1)


def _read_or_skip_gguf_value(fh: BinaryIO, vtype: int, keep: bool) -> Any:
    if vtype == 0:
        raw = _read_exact(fh, 1)
        return raw[0] if keep else None
    if vtype == 1:
        raw = _read_exact(fh, 1)
        return struct.unpack("<b", raw)[0] if keep else None
    if vtype == 2:
        raw = _read_exact(fh, 2)
        return struct.unpack("<H", raw)[0] if keep else None
    if vtype == 3:
        raw = _read_exact(fh, 2)
        return struct.unpack("<h", raw)[0] if keep else None
    if vtype == 4:
        raw = _read_exact(fh, 4)
        return struct.unpack("<I", raw)[0] if keep else None
    if vtype == 5:
        raw = _read_exact(fh, 4)
        return struct.unpack("<i", raw)[0] if keep else None
    if vtype == 6:
        raw = _read_exact(fh, 4)
        return struct.unpack("<f", raw)[0] if keep else None
    if vtype == 7:
        raw = _read_exact(fh, 1)
        return bool(raw[0]) if keep else None
    if vtype == 8:
        if keep:
            return _read_gguf_str(fh)
        _skip_gguf_str(fh)
        return None
    if vtype == 9:
        atype, alen = struct.unpack("<IQ", _read_exact(fh, 12))
        width = _GGUF_FIXED_SIZES.get(atype)
        if width is not None:
            fh.seek(alen * width, 1)
        elif atype == 8:
            for _ in range(alen):
                _skip_gguf_str(fh)
        elif atype == 9:
            for _ in range(alen):
                _read_or_skip_gguf_value(fh, 9, keep=False)
        else:
            raise CheckpointError(f"Unsupported GGUF array element type {atype}")
        return None
    if vtype == 10:
        raw = _read_exact(fh, 8)
        return struct.unpack("<Q", raw)[0] if keep else None
    if vtype == 11:
        raw = _read_exact(fh, 8)
        return struct.unpack("<q", raw)[0] if keep else None
    if vtype == 12:
        raw = _read_exact(fh, 8)
        return struct.unpack("<d", raw)[0] if keep else None
    raise CheckpointError(f"Unsupported GGUF value type {vtype}")


def _gguf_tensor_bytes(params: int, type_id: int) -> int:
    info = GGML_BLOCK_INFO.get(type_id)
    if info is None or params <= 0:
        return 0
    block_elems, block_bytes = info
    blocks = (params + block_elems - 1) // block_elems
    return blocks * block_bytes


def _read_single_gguf(file_path: Path) -> tuple[dict[str, Any], list[TensorInfo]]:
    kv: dict[str, Any] = {}
    tensors: list[TensorInfo] = []
    with file_path.open("rb") as fh:
        magic, version = struct.unpack("<II", _read_exact(fh, 8))
        if magic != GGUF_MAGIC:
            raise CheckpointError(f"Not a GGUF file (bad magic 0x{magic:08x}): {file_path}")
        if version not in (2, 3):
            raise CheckpointError(f"Unsupported GGUF version {version} (expected 2 or 3)")
        n_tensors, n_kv = struct.unpack("<QQ", _read_exact(fh, 16))
        if n_tensors > 1_000_000 or n_kv > 1_000_000:
            raise CheckpointError(f"Implausible GGUF counts: tensors={n_tensors}, kv={n_kv}")

        for _ in range(n_kv):
            key = _read_gguf_str(fh)
            vtype = struct.unpack("<I", _read_exact(fh, 4))[0]
            keep = key in _GGUF_KEEP_EXACT or any(key.endswith(s) for s in _GGUF_KEEP_SUFFIXES)
            val = _read_or_skip_gguf_value(fh, vtype, keep=keep)
            if keep and val is not None:
                kv[key] = val

        for _ in range(n_tensors):
            name = _read_gguf_str(fh)
            n_dims = struct.unpack("<I", _read_exact(fh, 4))[0]
            if n_dims > 8:
                raise CheckpointError(f"Tensor {name!r} has implausible n_dims={n_dims}")
            dims = tuple(struct.unpack("<Q", _read_exact(fh, 8))[0] for _ in range(n_dims))
            type_id, _offset = struct.unpack("<IQ", _read_exact(fh, 12))
            aux = is_quant_aux_tensor(name)
            params = 0 if aux else (math.prod(dims) if dims else 1)
            raw_elems = math.prod(dims) if dims else 1
            size_bytes = _gguf_tensor_bytes(raw_elems, type_id)
            dtype = GGML_TYPE_NAMES.get(type_id, f"type_{type_id}").upper()
            tensors.append(
                TensorInfo(
                    name=name,
                    dtype=dtype,
                    shape=dims,
                    size_bytes=size_bytes,
                    params=params,
                    source_file=file_path.name,
                    is_quant_aux=aux,
                )
            )
    return kv, tensors


def _discover_gguf_shards(path: Path) -> tuple[list[Path], str, list[str]]:
    warnings: list[str] = []
    if path.is_file():
        m = _GGUF_SHARD_RE.match(path.name)
        if m:
            stem = m.group("stem")
            total = int(m.group("total"))
            shards: list[Path] = []
            for i in range(1, total + 1):
                cand = path.parent / f"{stem}-{i:05d}-of-{total:05d}.gguf"
                if cand.is_file():
                    shards.append(cand)
                else:
                    warnings.append(f"Missing GGUF shard: {cand.name}")
            return shards, stem, warnings
        return [path], path.stem, warnings

    all_gguf = sorted(path.glob("*.gguf"))
    if not all_gguf:
        raise CheckpointError(f"No .gguf files found in {path}")
    return all_gguf, path.name, warnings


def _load_gguf_path(path: Path) -> CheckpointReport:
    shards, name, warnings = _discover_gguf_shards(path)
    meta = ModelMeta(
        name=name,
        format="gguf",
        path=path.resolve(),
        shard_count=len(shards),
        warnings=warnings,
    )
    all_kv: dict[str, Any] = {}
    all_tensors: list[TensorInfo] = []
    seen_names: set[str] = set()

    for sf in shards:
        kv, tensors = _read_single_gguf(sf)
        all_kv.update(kv)
        for t in tensors:
            if t.name in seen_names:
                continue
            seen_names.add(t.name)
            all_tensors.append(t)

    arch = all_kv.get("general.architecture")
    if arch:
        meta.architecture = str(arch)
        prefix = str(arch)
        meta.num_layers = _as_int(all_kv.get(f"{prefix}.block_count"))
        meta.num_experts = _as_int(all_kv.get(f"{prefix}.expert_count"))
        meta.num_experts_per_tok = _as_int(all_kv.get(f"{prefix}.expert_used_count"))
    if all_kv.get("general.name"):
        meta.name = str(all_kv["general.name"])

    # Detect pre-quantized GGUFs from tensor dtypes.
    quant_types = {t.dtype for t in all_tensors if t.dtype.lower() not in {"f32", "f16", "bf16", "f64"}}
    if quant_types:
        meta.is_prequantized = True
        meta.quant_method = ",".join(sorted(quant_types)[:3])

    return CheckpointReport(meta=meta, tensors=all_tensors)


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def load_checkpoint(path: str | Path) -> CheckpointReport:
    """Load a .safetensors or .gguf checkpoint (file or directory) without reading weights."""
    target = Path(path).expanduser()
    if not target.exists():
        raise CheckpointError(f"Checkpoint path does not exist: {target}")

    if target.is_file():
        suffix = target.suffix.lower()
        if suffix == ".safetensors":
            return _load_safetensors_path(target)
        if suffix == ".gguf":
            return _load_gguf_path(target)
        raise CheckpointError(f"Unsupported file extension {suffix!r} (expected .safetensors or .gguf)")

    if any(target.glob("*.safetensors")) or (target / "model.safetensors.index.json").is_file():
        return _load_safetensors_path(target)
    if any(target.glob("*.gguf")):
        return _load_gguf_path(target)
    raise CheckpointError(f"No .safetensors or .gguf files found in {target}")
