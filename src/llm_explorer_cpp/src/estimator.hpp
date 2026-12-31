#pragma once

#include "models.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace llm_exp {

constexpr int PREFILL_FULL_EXPERT_THRESHOLD = 256;
constexpr std::array<int, 9> PREFILL_BATCH_STEPS = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
constexpr std::array<int, 6> GROUP_SIZE_OPTIONS = {16, 32, 64, 128, 256, 0};
constexpr std::array<int, 7> MTP_TOKENS_PER_STEP_OPTIONS = {2, 3, 4, 5, 6, 7, 8};

const std::vector<std::string>& scheme_order();
const std::map<std::string, QuantScheme>& default_quant_schemes();
const std::vector<PCIeLink>& default_pcie_presets();
const std::vector<VRAMPreset>& default_vram_presets();

std::pair<double, bool> expert_hit_fraction(int batch_size, int num_experts, int num_experts_per_tok);

StreamingEstimate estimate_streaming(
    int64_t experts_ram_bytes,
    int num_experts,
    int num_experts_per_tok,
    int batch_size,
    double pcie_gbps,
    int64_t mtp_ram_bytes = 0,
    int mtp_tokens_per_step = 1);

QuantScheme resolve_effective_scheme(const ComponentGroup& group, const QuantScheme& base_scheme);
int64_t estimate_group_bytes(const ComponentGroup& group, const QuantScheme& scheme);

PlanEstimate estimate_plan(
    const ModelMeta& meta,
    const std::vector<ComponentGroup>& groups,
    int64_t vram_capacity_bytes,
    double pcie_gbps,
    int prefill_batch_size = 512,
    bool mtp_enabled = false,
    int mtp_tokens_per_step = 1);

std::string format_bytes(double size_bytes);
std::string format_params(int64_t params);
std::string format_duration(double seconds);

}  // namespace llm_exp
