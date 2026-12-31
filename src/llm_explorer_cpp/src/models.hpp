#pragma once

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace llm_exp {

enum class Placement {
    VRAM,
    RAM,
};

inline std::string placement_label(Placement p) {
    return p == Placement::VRAM ? "VRAM" : "RAM";
}

struct QuantScheme {
    std::string name;
    double weight_bits = 0.0;
    int group_size = 0;
    double scale_bytes = 0.0;
    double zp_bytes = 0.0;
    int tensor_scale_bytes = 0;

    int64_t estimate_bytes(int64_t params, int num_tensors = 1) const {
        if (params <= 0) return 0;
        double raw = static_cast<double>(params) * (weight_bits / 8.0);
        if (group_size > 0 && (scale_bytes > 0.0 || zp_bytes > 0.0)) {
            double groups = static_cast<double>(params) / static_cast<double>(group_size);
            raw += groups * (scale_bytes + zp_bytes);
        }
        if (tensor_scale_bytes > 0 && num_tensors > 0) {
            raw += static_cast<double>(tensor_scale_bytes) * static_cast<double>(num_tensors);
        }
        return static_cast<int64_t>(std::llround(raw));
    }

    double effective_bpp() const {
        double bits = weight_bits;
        if (group_size > 0 && (scale_bytes > 0.0 || zp_bytes > 0.0)) {
            bits += (scale_bytes + zp_bytes) * 8.0 / static_cast<double>(group_size);
        }
        return bits;
    }
};

struct PCIeLink {
    std::string name;
    double theoretical_gbps = 0.0;
    double effective_gbps = 0.0;
};

struct VRAMPreset {
    std::string name;
    int64_t bytes = 0;
};

struct TensorInfo {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    int64_t size_bytes = 0;
    int64_t params = 0;
    std::string source_file;
    bool is_quant_aux = false;
    bool tied_alias = false;
};

struct ModelMeta {
    std::string name;
    std::string format;  // "safetensors" | "gguf"
    std::string architecture = "unknown";
    std::filesystem::path path = ".";
    std::optional<int> num_layers;
    std::optional<int> num_experts;
    std::optional<int> num_experts_per_tok;
    bool tie_word_embeddings = false;
    bool is_prequantized = false;
    std::optional<std::string> quant_method;
    int shard_count = 1;
    std::vector<std::string> warnings;

    bool is_moe() const {
        return num_experts.has_value() && *num_experts > 1 &&
               num_experts_per_tok.has_value() && *num_experts_per_tok > 0;
    }
};

struct CheckpointReport {
    ModelMeta meta;
    std::vector<TensorInfo> tensors;

    int64_t total_bytes() const {
        int64_t total = 0;
        for (const auto& t : tensors) {
            if (!t.tied_alias) total += t.size_bytes;
        }
        return total;
    }

    int64_t total_params() const {
        int64_t total = 0;
        for (const auto& t : tensors) {
            if (!t.is_quant_aux && !t.tied_alias) total += t.params;
        }
        return total;
    }
};

struct ComponentGroup {
    std::string key;
    std::string label;
    std::string parent_key;      // e.g. "routed_experts"
    std::string parent_label;    // e.g. "Experts"
    int64_t params = 0;
    int64_t orig_bytes = 0;
    int num_tensors = 0;
    int num_aux_tensors = 0;
    int64_t aux_bytes = 0;
    bool has_external_scale = false;  // true when sibling .scale/aux tensor is already accounted for
    bool is_flat = false;             // true = render directly on top level (no collapsible parent)
    bool is_experts = false;          // true = counts as routed MoE experts for PCIe streaming
    bool is_mtp = false;              // true = toggled by MTP selector & streamed once per decode step
    std::string sensitivity;          // optional profile rating: "LOW", "MED", "HIGH", "CRIT"
    std::string description;          // optional profile note shown in Info dialog
    std::vector<std::string> dtypes;
    std::string orig_format;
    std::optional<int> orig_group_size;
    std::vector<std::string> sample_names;
    std::optional<int> layer_index;
    std::string layers_summary;  // compact range string, e.g. "0-3, 5, 8-11"
    // Mutable recipe state
    std::string target_scheme = "KEEP";
    std::optional<int> target_group_size;  // nullopt = auto/scheme default, 0 = per-tensor
    Placement placement = Placement::VRAM;
};

struct GroupEstimate {
    std::string key;
    std::string label;
    int64_t params = 0;
    int64_t orig_bytes = 0;
    std::string orig_format;
    int64_t est_bytes = 0;
    int64_t saved_bytes = 0;
    std::string target_scheme;
    int effective_group_size = 0;
    Placement placement = Placement::VRAM;
    bool active = true;
};

struct StreamingEstimate {
    int batch_size = 1;
    int64_t experts_ram_bytes = 0;
    double hit_fraction = 0.0;
    bool assumed_full_batch = false;
    double bytes_per_batch = 0.0;
    double bytes_per_token = 0.0;
    double seconds_per_batch = 0.0;
    double seconds_per_token = 0.0;
    double pcie_gbps = 0.0;
    int64_t mtp_ram_bytes = 0;
    int mtp_tokens_per_step = 1;
};

struct PlanEstimate {
    std::vector<GroupEstimate> groups;
    int64_t total_orig_bytes = 0;
    int64_t total_est_bytes = 0;
    int64_t vram_used_bytes = 0;
    int64_t ram_used_bytes = 0;
    int64_t vram_capacity_bytes = 0;
    int64_t kv_headroom_bytes = 0;
    std::optional<StreamingEstimate> decode_stream;
    std::optional<StreamingEstimate> prefill_stream;
    std::vector<std::string> offloaded_groups;
    bool mtp_enabled = false;
    int mtp_tokens_per_step = 1;
};

}  // namespace llm_exp
