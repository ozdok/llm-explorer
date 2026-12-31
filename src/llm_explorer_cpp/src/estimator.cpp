#include "estimator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace llm_exp {

const std::vector<std::string>& scheme_order() {
    static const std::vector<std::string> order = {
        "KEEP", "BF16", "MXFP8", "FP8", "INT8", "NVFP4", "INT4"
    };
    return order;
}

const std::map<std::string, QuantScheme>& default_quant_schemes() {
    static const std::map<std::string, QuantScheme> schemes = {
        {"KEEP",  QuantScheme{"KEEP",  0.0,  0,   0.0, 0.0, 0}},
        {"BF16",  QuantScheme{"BF16",  16.0, 0,   0.0, 0.0, 0}},
        {"MXFP8", QuantScheme{"MXFP8", 8.0,  32,  1.0, 0.0, 0}},
        {"FP8",   QuantScheme{"FP8",   8.0,  0,   0.0, 0.0, 4}},
        {"INT8",  QuantScheme{"INT8",  8.0,  128, 2.0, 0.0, 0}},
        {"NVFP4", QuantScheme{"NVFP4", 4.0,  16,  1.0, 0.0, 4}},
        {"INT4",  QuantScheme{"INT4",  4.0,  128, 2.0, 2.0, 0}},
    };
    return schemes;
}

const std::vector<PCIeLink>& default_pcie_presets() {
    static const std::vector<PCIeLink> presets = {
        {"Gen4 x4",  7.9,  5.5},
        {"Gen4 x8",  15.8, 12.5},
        {"Gen4 x16", 31.5, 25.0},
        {"Gen5 x16", 63.0, 52.0},
    };
    return presets;
}

const std::vector<VRAMPreset>& default_vram_presets() {
    static const int64_t GiB = 1024LL * 1024LL * 1024LL;
    static const std::vector<VRAMPreset> presets = {
        {"RTX 3090 / 4090 (24 GB)", 24 * GiB},
        {"RTX 5090 (32 GB)",        32 * GiB},
        {"2x 24 GB (48 GB)",        48 * GiB},
        {"A100 / H100 (80 GB)",     80 * GiB},
    };
    return presets;
}

std::pair<double, bool> expert_hit_fraction(int batch_size, int num_experts, int num_experts_per_tok) {
    if (batch_size > PREFILL_FULL_EXPERT_THRESHOLD) {
        return {1.0, true};
    }
    if (batch_size <= 0 || num_experts <= 0 || num_experts_per_tok <= 0) {
        return {0.0, false};
    }
    if (num_experts_per_tok >= num_experts) {
        return {1.0, false};
    }
    double p_single = static_cast<double>(num_experts_per_tok) / static_cast<double>(num_experts);
    double f_hit = 1.0 - std::pow(1.0 - p_single, static_cast<double>(batch_size));
    return {std::clamp(f_hit, 0.0, 1.0), false};
}

StreamingEstimate estimate_streaming(
    int64_t experts_ram_bytes,
    int num_experts,
    int num_experts_per_tok,
    int batch_size,
    double pcie_gbps,
    int64_t mtp_ram_bytes,
    int mtp_tokens_per_step) {
    int divisor = (batch_size == 1) ? std::max(1, mtp_tokens_per_step) : std::max(1, batch_size);
    auto [f_hit, assumed_full] = (batch_size == 1 && mtp_tokens_per_step > 1)
        ? expert_hit_fraction(mtp_tokens_per_step, num_experts, num_experts_per_tok)
        : expert_hit_fraction(batch_size, num_experts, num_experts_per_tok);

    double bytes_per_batch = static_cast<double>(experts_ram_bytes) * f_hit +
                             static_cast<double>(batch_size == 1 ? mtp_ram_bytes : 0);
    double bytes_per_token = bytes_per_batch / static_cast<double>(divisor);
    double bw_bytes_per_sec = std::max(1e6, pcie_gbps * 1e9);

    StreamingEstimate est;
    est.batch_size = batch_size;
    est.experts_ram_bytes = experts_ram_bytes;
    est.hit_fraction = f_hit;
    est.assumed_full_batch = assumed_full;
    est.bytes_per_batch = bytes_per_batch;
    est.bytes_per_token = bytes_per_token;
    est.seconds_per_batch = bytes_per_batch / bw_bytes_per_sec;
    est.seconds_per_token = bytes_per_token / bw_bytes_per_sec;
    est.pcie_gbps = pcie_gbps;
    est.mtp_ram_bytes = (batch_size == 1) ? mtp_ram_bytes : 0;
    est.mtp_tokens_per_step = (batch_size == 1) ? divisor : 1;
    return est;
}

QuantScheme resolve_effective_scheme(const ComponentGroup& group, const QuantScheme& base_scheme) {
    if (base_scheme.name == "KEEP" || base_scheme.name == "BF16" || !group.target_group_size.has_value()) {
        return base_scheme;
    }
    int gs = *group.target_group_size;
    if (gs == 0) {
        return QuantScheme{
            base_scheme.name,
            base_scheme.weight_bits,
            0,
            0.0,
            0.0,
            std::max(base_scheme.tensor_scale_bytes, 4),
        };
    }
    double scale_b = base_scheme.scale_bytes > 0.0 ? base_scheme.scale_bytes : 2.0;
    return QuantScheme{
        base_scheme.name,
        base_scheme.weight_bits,
        gs,
        scale_b,
        base_scheme.zp_bytes,
        base_scheme.tensor_scale_bytes,
    };
}

int64_t estimate_group_bytes(const ComponentGroup& group, const QuantScheme& scheme) {
    if (scheme.name == "KEEP" || group.params <= 0) {
        return group.orig_bytes;
    }
    QuantScheme eff = resolve_effective_scheme(group, scheme);
    // When the checkpoint already carries separate per-tensor/per-expert scale tensors
    // (modeled in their own row), avoid double-counting generic tensor_scale_bytes.
    if (group.has_external_scale && eff.group_size > 0) {
        eff.tensor_scale_bytes = 0;
    }
    return eff.estimate_bytes(group.params, std::max(1, group.num_tensors));
}

static bool is_routed_experts_group(const ComponentGroup& g) {
    return g.is_experts || g.key == "routed_experts" || g.key.rfind("routed_experts:", 0) == 0;
}

static bool is_mtp_group(const ComponentGroup& g) {
    if (g.is_mtp || g.key == "mtp_draft") return true;
    const std::string suffix = ".mtp_draft";
    return g.key.size() >= suffix.size() &&
           g.key.compare(g.key.size() - suffix.size(), suffix.size(), suffix) == 0;
}

PlanEstimate estimate_plan(
    const ModelMeta& meta,
    const std::vector<ComponentGroup>& groups,
    int64_t vram_capacity_bytes,
    double pcie_gbps,
    int prefill_batch_size,
    bool mtp_enabled,
    int mtp_tokens_per_step) {
    const auto& scheme_map = default_quant_schemes();
    const QuantScheme& bf16 = scheme_map.at("BF16");

    PlanEstimate plan;
    plan.vram_capacity_bytes = vram_capacity_bytes;
    plan.mtp_enabled = mtp_enabled;
    int effective_mtp_tokens = mtp_enabled ? std::max(1, mtp_tokens_per_step) : 1;
    plan.mtp_tokens_per_step = effective_mtp_tokens;

    int64_t experts_ram = 0;
    int64_t mtp_ram = 0;

    plan.groups.reserve(groups.size());
    for (const auto& g : groups) {
        bool is_mtp = is_mtp_group(g);
        bool active = !(is_mtp && !mtp_enabled);

        auto it = scheme_map.find(g.target_scheme);
        const QuantScheme& base_scheme = (it != scheme_map.end()) ? it->second : bf16;
        QuantScheme eff_scheme = resolve_effective_scheme(g, base_scheme);
        int64_t est = estimate_group_bytes(g, base_scheme);

        if (active) {
            plan.total_orig_bytes += g.orig_bytes;
            plan.total_est_bytes += est;
            if (g.placement == Placement::VRAM) {
                plan.vram_used_bytes += est;
            } else {
                plan.ram_used_bytes += est;
                plan.offloaded_groups.push_back(g.label);
                if (is_routed_experts_group(g)) {
                    experts_ram += est;
                } else if (is_mtp) {
                    mtp_ram += est;
                }
            }
        }

        GroupEstimate ge;
        ge.key = g.key;
        ge.label = g.label;
        ge.params = g.params;
        ge.orig_bytes = g.orig_bytes;
        ge.orig_format = g.orig_format;
        ge.est_bytes = active ? est : 0;
        ge.saved_bytes = active ? (g.orig_bytes - est) : 0;
        ge.target_scheme = eff_scheme.name;
        ge.effective_group_size = eff_scheme.group_size;
        ge.placement = g.placement;
        ge.active = active;
        plan.groups.push_back(std::move(ge));
    }

    if (experts_ram > 0 && meta.is_moe()) {
        plan.decode_stream = estimate_streaming(
            experts_ram,
            *meta.num_experts,
            *meta.num_experts_per_tok,
            1,
            pcie_gbps,
            mtp_ram,
            effective_mtp_tokens);
        plan.prefill_stream = estimate_streaming(
            experts_ram,
            *meta.num_experts,
            *meta.num_experts_per_tok,
            prefill_batch_size,
            pcie_gbps);
    } else if (mtp_ram > 0 && mtp_enabled) {
        double bw_bytes_per_sec = std::max(1e6, pcie_gbps * 1e9);
        double per_tok = static_cast<double>(mtp_ram) / static_cast<double>(effective_mtp_tokens);
        StreamingEstimate ds;
        ds.batch_size = 1;
        ds.experts_ram_bytes = 0;
        ds.hit_fraction = 0.0;
        ds.assumed_full_batch = false;
        ds.bytes_per_batch = static_cast<double>(mtp_ram);
        ds.bytes_per_token = per_tok;
        ds.seconds_per_batch = static_cast<double>(mtp_ram) / bw_bytes_per_sec;
        ds.seconds_per_token = per_tok / bw_bytes_per_sec;
        ds.pcie_gbps = pcie_gbps;
        ds.mtp_ram_bytes = mtp_ram;
        ds.mtp_tokens_per_step = effective_mtp_tokens;
        plan.decode_stream = ds;
    }

    plan.kv_headroom_bytes = vram_capacity_bytes - plan.vram_used_bytes;
    return plan;
}

std::string format_bytes(double size_bytes) {
    const char* sign = (size_bytes < 0.0) ? "-" : "";
    double value = std::fabs(size_bytes);
    char buf[64];
    if (value < 1024.0) {
        std::snprintf(buf, sizeof(buf), "%s%lld B", sign, static_cast<long long>(value));
        return buf;
    }
    const char* units[] = {"KiB", "MiB", "GiB", "TiB"};
    for (int i = 0; i < 4; ++i) {
        value /= 1024.0;
        if (value < 1024.0 || i == 3) {
            if (value >= 100.0) {
                std::snprintf(buf, sizeof(buf), "%s%.1f %s", sign, value, units[i]);
            } else {
                std::snprintf(buf, sizeof(buf), "%s%.2f %s", sign, value, units[i]);
            }
            return buf;
        }
    }
    return "0 B";
}

std::string format_params(int64_t params) {
    if (params <= 0) return "\xE2\x80\x94";  // em dash
    char buf[64];
    if (params >= 1'000'000'000LL) {
        std::snprintf(buf, sizeof(buf), "%.2fB", static_cast<double>(params) / 1e9);
        return buf;
    }
    if (params >= 1'000'000LL) {
        std::snprintf(buf, sizeof(buf), "%.1fM", static_cast<double>(params) / 1e6);
        return buf;
    }
    if (params >= 1'000LL) {
        std::snprintf(buf, sizeof(buf), "%.1fK", static_cast<double>(params) / 1e3);
        return buf;
    }
    std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(params));
    return buf;
}

std::string format_duration(double seconds) {
    char buf[64];
    if (seconds >= 1.0) {
        std::snprintf(buf, sizeof(buf), "%.2f s", seconds);
    } else {
        std::snprintf(buf, sizeof(buf), "%.1f ms", seconds * 1000.0);
    }
    return buf;
}

}  // namespace llm_exp
