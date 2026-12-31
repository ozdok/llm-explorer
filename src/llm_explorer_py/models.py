"""Core dataclasses for zero-load checkpoint inspection and placement estimation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class Placement(str, Enum):
    VRAM = "VRAM"
    RAM = "RAM"


@dataclass(frozen=True)
class QuantScheme:
    """Bit/byte layout for estimating quantized tensor footprint.

    Total bytes for P parameters:
        P * (weight_bits / 8)
        + (P / group_size) * (scale_bytes + zp_bytes)   [when group_size > 0]
        + tensor_scale_bytes * num_tensors
    """

    name: str
    weight_bits: float
    group_size: int = 0
    scale_bytes: float = 0.0
    zp_bytes: float = 0.0
    tensor_scale_bytes: int = 0

    def estimate_bytes(self, params: int, num_tensors: int = 1) -> int:
        if params <= 0:
            return 0
        raw = params * (self.weight_bits / 8.0)
        if self.group_size > 0 and (self.scale_bytes or self.zp_bytes):
            groups = params / self.group_size
            raw += groups * (self.scale_bytes + self.zp_bytes)
        if self.tensor_scale_bytes > 0 and num_tensors > 0:
            raw += self.tensor_scale_bytes * num_tensors
        return int(round(raw))

    @property
    def effective_bpp(self) -> float:
        bits = self.weight_bits
        if self.group_size > 0 and (self.scale_bytes or self.zp_bytes):
            bits += (self.scale_bytes + self.zp_bytes) * 8.0 / self.group_size
        return bits


@dataclass(frozen=True)
class PCIeLink:
    name: str
    theoretical_gbps: float
    effective_gbps: float


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    size_bytes: int
    params: int
    source_file: str
    is_quant_aux: bool = False
    tied_alias: bool = False


@dataclass
class ModelMeta:
    name: str
    format: str  # "safetensors" | "gguf"
    architecture: str = "unknown"
    path: Path = Path(".")
    num_layers: int | None = None
    num_experts: int | None = None
    num_experts_per_tok: int | None = None
    tie_word_embeddings: bool = False
    is_prequantized: bool = False
    quant_method: str | None = None
    shard_count: int = 1
    warnings: list[str] = field(default_factory=list)

    @property
    def is_moe(self) -> bool:
        return bool(self.num_experts and self.num_experts > 1 and self.num_experts_per_tok)


@dataclass
class CheckpointReport:
    meta: ModelMeta
    tensors: list[TensorInfo]

    @property
    def total_bytes(self) -> int:
        return sum(t.size_bytes for t in self.tensors if not t.tied_alias)

    @property
    def total_params(self) -> int:
        return sum(t.params for t in self.tensors if not t.is_quant_aux and not t.tied_alias)


@dataclass
class ComponentGroup:
    key: str
    label: str
    params: int
    orig_bytes: int
    num_tensors: int
    num_aux_tensors: int = 0
    aux_bytes: int = 0
    dtypes: tuple[str, ...] = ()
    orig_format: str = ""
    orig_group_size: int | None = None
    sample_names: tuple[str, ...] = ()
    layer_index: int | None = None
    parent_key: str = ""
    parent_label: str = ""
    layers_summary: str = "—"
    has_external_scale: bool = False
    is_flat: bool = False
    is_experts: bool = False
    is_mtp: bool = False
    sensitivity: str = ""
    description: str = ""
    # Mutable recipe state
    target_scheme: str = "BF16"
    target_group_size: int | None = None  # None = scheme default; 0 = per-tensor (no group)
    placement: Placement = Placement.VRAM


@dataclass(frozen=True)
class GroupEstimate:
    key: str
    label: str
    params: int
    orig_bytes: int
    orig_format: str
    est_bytes: int
    saved_bytes: int
    target_scheme: str
    effective_group_size: int
    placement: Placement
    active: bool = True


@dataclass(frozen=True)
class StreamingEstimate:
    batch_size: int
    experts_ram_bytes: int
    hit_fraction: float
    assumed_full_batch: bool
    bytes_per_batch: float
    bytes_per_token: float
    seconds_per_batch: float
    seconds_per_token: float
    pcie_gbps: float
    mtp_ram_bytes: int = 0
    mtp_tokens_per_step: int = 1


@dataclass(frozen=True)
class PlanEstimate:
    groups: list[GroupEstimate]
    total_orig_bytes: int
    total_est_bytes: int
    vram_used_bytes: int
    ram_used_bytes: int
    vram_capacity_bytes: int
    kv_headroom_bytes: int
    decode_stream: StreamingEstimate | None
    prefill_stream: StreamingEstimate | None
    offloaded_groups: tuple[str, ...]
    mtp_enabled: bool = False
    mtp_tokens_per_step: int = 1
