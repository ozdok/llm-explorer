#pragma once

#include "models.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace llm_exp {

struct CategoryRule {
    std::string key;
    std::string label;
    std::vector<std::string> match;  // case-insensitive substrings
    bool flat = false;               // render directly on top level (no collapsible parent)
    bool is_experts = false;         // counts toward routed MoE PCIe streaming
    bool is_mtp = false;             // toggled by MTP selector
    std::string sensitivity;         // optional: "LOW" | "MED" | "HIGH" | "CRIT"
    std::string description;         // optional: concise quantization guidance
};

struct CategoryProfile {
    std::string name = "Auto";
    std::vector<std::string> match_arch;
    std::vector<std::string> match_format;
    std::vector<CategoryRule> rules;
};

CategoryProfile auto_category_profile();
std::optional<CategoryProfile> load_category_profile(const std::filesystem::path& json_path);
std::optional<CategoryProfile> find_matching_profile(
    const std::filesystem::path& profiles_dir,
    const ModelMeta& meta);

std::string build_profile_prompt_text(const CheckpointReport& report);

std::pair<std::string, std::string> classify_tensor(
    const std::string& name,
    const CategoryProfile* profile = nullptr);
std::optional<int> extract_layer_index(const std::string& name);

std::vector<ComponentGroup> group_checkpoint(
    const CheckpointReport& report,
    const std::string& mode = "component",
    int64_t bf16_threshold_bytes = static_cast<int64_t>(0.5 * 1024.0 * 1024.0 * 1024.0),
    const CategoryProfile* profile = nullptr);

}  // namespace llm_exp
