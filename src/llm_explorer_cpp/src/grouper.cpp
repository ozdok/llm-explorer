#include "grouper.hpp"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>

namespace llm_exp {

namespace fs = std::filesystem;

static std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

static bool contains_ci(const std::string& haystack_lower, const std::string& needle) {
    return haystack_lower.find(to_lower(needle)) != std::string::npos;
}

static bool is_expert_like_name(const std::string& lower_name) {
    return lower_name.find("exps") != std::string::npos ||
           lower_name.find(".experts.") != std::string::npos ||
           lower_name.find("block_sparse_moe.experts") != std::string::npos;
}

static bool is_mtp_like_name(const std::string& name) {
    static const std::regex re_mtp(R"((?:^|\.)(?:mtp|nextn|eagle|dflash\d*|draft)\b)",
                                   std::regex::icase | std::regex::optimize);
    return std::regex_search(name, re_mtp);
}

CategoryProfile auto_category_profile() {
    CategoryProfile p;
    p.name = "Auto";
    p.rules = {
        {
            "attn", "Attention",
            {"attn", "self_attn", "linear_attn", "q_proj", "k_proj", "v_proj", "o_proj", "qkv"},
            false, false, false
        },
        {
            "ffn", "FFN",
            {"ffn", "mlp", "feed_forward", "experts", "exps", "gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"},
            false, false, false
        },
        {
            "embd", "Embeddings",
            {"embd", "embed_tokens", "wte", "word_embeddings", "tok_embeddings", "position_emb"},
            true, false, false
        },
        {
            "output", "Output",
            {"output.weight", "lm_head", "unembed", "output_norm"},
            true, false, false
        },
    };
    return p;
}

static std::vector<std::string> json_string_array(const json::Value* v) {
    std::vector<std::string> out;
    if (!v || !v->is_array()) return out;
    for (const auto& item : v->as_array()) {
        if (item.is_string()) out.push_back(item.as_string());
    }
    return out;
}

std::optional<CategoryProfile> load_category_profile(const fs::path& json_path) {
    std::ifstream ifs(json_path, std::ios::binary);
    if (!ifs) return std::nullopt;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    json::Value root;
    try {
        root = json::parse(oss.str());
    } catch (...) {
        return std::nullopt;
    }
    if (!root.is_object()) return std::nullopt;

    CategoryProfile p;
    if (const auto* n = root.get("name"); n && n->is_string()) {
        p.name = n->as_string();
    } else {
        p.name = json_path.stem().string();
    }
    p.match_arch = json_string_array(root.get("match_arch"));
    p.match_format = json_string_array(root.get("match_format"));

    if (const auto* rules = root.get("rules"); rules && rules->is_array()) {
        for (const auto& rv : rules->as_array()) {
            if (!rv.is_object()) continue;
            CategoryRule r;
            if (const auto* k = rv.get("key"); k && k->is_string()) r.key = k->as_string();
            if (const auto* l = rv.get("label"); l && l->is_string()) r.label = l->as_string();
            r.match = json_string_array(rv.get("match"));
            if (const auto* f = rv.get("flat"); f && f->is_bool()) r.flat = f->as_bool();
            if (const auto* e = rv.get("is_experts"); e && e->is_bool()) r.is_experts = e->as_bool();
            if (const auto* m = rv.get("is_mtp"); m && m->is_bool()) r.is_mtp = m->as_bool();
            if (const auto* sv = rv.get("sensitivity"); sv && sv->is_string()) r.sensitivity = sv->as_string();
            if (const auto* ds = rv.get("description"); ds && ds->is_string()) r.description = ds->as_string();
            if (!r.key.empty() && !r.match.empty()) {
                if (r.label.empty()) r.label = r.key;
                p.rules.push_back(std::move(r));
            }
        }
    }
    if (p.rules.empty()) return std::nullopt;
    return p;
}

std::optional<CategoryProfile> find_matching_profile(
    const fs::path& profiles_dir,
    const ModelMeta& meta) {
    std::error_code ec;
    if (!fs::is_directory(profiles_dir, ec)) return std::nullopt;

    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(profiles_dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        if (to_lower(entry.path().extension().string()) == ".json") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());

    std::string arch_low = to_lower(meta.architecture);
    std::string name_low = to_lower(meta.name);
    std::string fmt_low = to_lower(meta.format);

    for (const auto& fp : files) {
        auto prof = load_category_profile(fp);
        if (!prof.has_value()) continue;

        bool fmt_ok = prof->match_format.empty();
        for (const auto& f : prof->match_format) {
            if (to_lower(f) == fmt_low) { fmt_ok = true; break; }
        }
        if (!fmt_ok) continue;

        bool arch_ok = prof->match_arch.empty();
        for (const auto& a : prof->match_arch) {
            std::string al = to_lower(a);
            if (arch_low.find(al) != std::string::npos || name_low.find(al) != std::string::npos) {
                arch_ok = true;
                break;
            }
        }
        if (arch_ok) return prof;
    }
    return std::nullopt;
}

static const CategoryRule* match_rule(const std::string& name, const CategoryProfile& profile) {
    std::string low = to_lower(name);
    for (const auto& rule : profile.rules) {
        for (const auto& needle : rule.match) {
            if (contains_ci(low, needle)) return &rule;
        }
    }
    return nullptr;
}

std::pair<std::string, std::string> classify_tensor(
    const std::string& name,
    const CategoryProfile* profile) {
    static const CategoryProfile kDefault = auto_category_profile();
    const CategoryProfile& prof = profile ? *profile : kDefault;
    if (const CategoryRule* r = match_rule(name, prof)) {
        return {r->key, r->label};
    }
    return {"other", "Other"};
}

std::optional<int> extract_layer_index(const std::string& name) {
    static const std::regex re_layer(
        R"((?:^|\.)(?:layers|blocks|blk|h|block|transformer_blocks|down_blocks|up_blocks)\.(\d+)(?:\.|$))",
        std::regex::optimize);
    std::smatch m;
    if (std::regex_search(name, m, re_layer) && m.size() >= 2) {
        try {
            return std::stoi(m[1].str());
        } catch (...) {
            return std::nullopt;
        }
    }
    return std::nullopt;
}

static std::string strip_quant_aux_suffix(const std::string& name) {
    size_t dot = name.rfind('.');
    if (dot == std::string::npos) return name;
    return name.substr(0, dot) + ".weight";
}

static std::optional<int> gguf_default_gs(const std::string& dtype) {
    static const std::map<std::string, int> table = {
        {"q4_0", 32}, {"q4_1", 32}, {"q5_0", 32}, {"q5_1", 32},
        {"q8_0", 32}, {"q8_1", 32}, {"iq4_nl", 32}, {"mxfp4", 32},
        {"nvfp4", 16},
        {"q2_k", 256}, {"q3_k", 256}, {"q4_k", 256}, {"q5_k", 256}, {"q6_k", 256}, {"q8_k", 256},
        {"iq1_s", 256}, {"iq1_m", 256}, {"iq2_xxs", 256}, {"iq2_xs", 256}, {"iq2_s", 256},
        {"iq3_xxs", 256}, {"iq3_s", 256}, {"iq4_xs", 256},
    };
    auto it = table.find(to_lower(dtype));
    if (it == table.end()) return std::nullopt;
    return it->second;
}

static std::pair<std::string, std::optional<int>> infer_orig_format(
    const std::vector<std::string>& dtypes,
    int64_t params,
    int64_t aux_bytes) {
    if (dtypes.empty()) {
        return {"\xE2\x80\x94", std::nullopt};
    }
    const std::string& primary = dtypes[0];
    std::optional<int> gs;

    if (dtypes.size() == 1) {
        gs = gguf_default_gs(primary);
        if (!gs.has_value() && aux_bytes > 0 && params > 0) {
            double ratio = static_cast<double>(params) / static_cast<double>(aux_bytes);
            for (int candidate : {16, 32, 64, 128, 256}) {
                for (int scale_b : {1, 2, 4}) {
                    double est = static_cast<double>(candidate) / static_cast<double>(scale_b);
                    if (std::fabs(ratio - est) / est < 0.08) {
                        gs = candidate;
                        break;
                    }
                }
                if (gs.has_value()) break;
            }
        }
        if (gs.has_value()) {
            return {primary + " gs" + std::to_string(*gs), gs};
        }
        return {primary, std::nullopt};
    }
    if (dtypes.size() == 2) {
        return {dtypes[0] + "+" + dtypes[1], std::nullopt};
    }
    return {"mix(" + dtypes[0] + ",+" + std::to_string(dtypes.size() - 1) + ")", std::nullopt};
}

static std::string format_layer_ranges(const std::set<int>& layers) {
    if (layers.empty()) return "\xE2\x80\x94";
    std::string out;
    auto it = layers.begin();
    while (it != layers.end()) {
        int start = *it;
        int end = start;
        ++it;
        while (it != layers.end() && *it == end + 1) {
            end = *it;
            ++it;
        }
        if (!out.empty()) out += ", ";
        out += (start == end) ? std::to_string(start) : (std::to_string(start) + "-" + std::to_string(end));
    }
    return out;
}

static std::string strip_aux_to_stem(const std::string& name) {
    static const std::regex re_aux_stem(
        R"((?:\.(?:weight_scale|weight_scale_2|weight_scale_inv|input_scale|output_scale|zero_point|weight_zero_point|input_zero_point|weight_global_scale|input_global_scale|global_scale|scale|scale_2|scales|qzeros|g_idx|q_scale|k_scale|v_scale|k_zero_point|v_zero_point|weight_shape|weight_amax|weight_outer_scale_denominator)|_weight_scale|_weight_scale_2|_weight_amax|_weight_outer_scale_denominator|_input_scale|_scale_2)$)",
        std::regex::icase | std::regex::optimize);
    std::string stem = std::regex_replace(name, re_aux_stem, "");
    static const std::regex re_w(R"(\.weight$)", std::regex::icase | std::regex::optimize);
    return std::regex_replace(stem, re_w, "");
}

static bool is_aux_scalar_tensor(const std::string& name, const std::string& format) {
    static const std::regex re_scalar(
        R"((?:\.(?:weight_scale_2|input_scale|output_scale|weight_global_scale|input_global_scale|global_scale|scale_2|q_scale|k_scale|v_scale|k_zero_point|v_zero_point|weight_shape|weight_amax|weight_outer_scale_denominator)|_weight_scale_2|_weight_amax|_weight_outer_scale_denominator|_input_scale|_scale_2)$)",
        std::regex::icase | std::regex::optimize);
    if (std::regex_search(name, re_scalar)) return true;
    if (format == "gguf") {
        static const std::regex re_gguf_scale(R"(\.scale$)", std::regex::icase | std::regex::optimize);
        return std::regex_search(name, re_gguf_scale);
    }
    return false;
}

static std::string normalize_tensor_name(const std::string& name) {
    static const std::regex re_strip(
        R"(^(?:model\.(?:llm\.)?)?(?:layers|blocks|blk|h|block|transformer_blocks|down_blocks|up_blocks)\.\d+\.)",
        std::regex::icase | std::regex::optimize);
    std::string out = std::regex_replace(name, re_strip, "");
    if (out.rfind("model.", 0) == 0) out.erase(0, 6);
    if (out.rfind("llm.", 0) == 0) out.erase(0, 4);
    return out;
}

std::vector<ComponentGroup> group_checkpoint(
    const CheckpointReport& report,
    const std::string& mode,
    int64_t /*bf16_threshold_bytes*/,
    const CategoryProfile* profile) {
    static const CategoryProfile kDefault = auto_category_profile();
    const CategoryProfile& prof = profile ? *profile : kDefault;

    std::map<std::string, int> rule_order;
    for (size_t i = 0; i < prof.rules.size(); ++i) {
        rule_order[prof.rules[i].key] = static_cast<int>(i);
    }
    rule_order["other"] = 999;

    // Track stems with standalone aux/scale tensors so estimator avoids double-counting
    // generic tensor_scale_bytes when those scales are already present as separate rows.
    std::set<std::string> stems_with_external_scale;
    for (const auto& t : report.tensors) {
        if (t.tied_alias || !t.is_quant_aux) continue;
        if (is_aux_scalar_tensor(t.name, report.meta.format)) {
            stems_with_external_scale.insert(strip_aux_to_stem(t.name));
        }
    }

    std::map<std::string, std::vector<const TensorInfo*>> buckets;
    std::map<std::string, std::string> labels;
    std::map<std::string, std::string> parent_keys;
    std::map<std::string, std::string> parent_labels;
    std::map<std::string, std::optional<int>> layer_indices;
    std::map<std::string, std::set<int>> bucket_layers;
    std::map<std::string, bool> bucket_ext_scale;
    std::map<std::string, bool> bucket_flat;
    std::map<std::string, bool> bucket_experts;
    std::map<std::string, bool> bucket_mtp;
    std::map<std::string, std::string> bucket_sensitivity;
    std::map<std::string, std::string> bucket_description;

    for (const auto& t : report.tensors) {
        if (t.tied_alias) continue;
        std::string match_name = t.is_quant_aux ? strip_quant_aux_suffix(t.name) : t.name;
        std::optional<int> idx = extract_layer_index(match_name);
        std::string norm_name = normalize_tensor_name(t.name);
        std::string low_name = to_lower(t.name);

        std::string pkey;
        std::string plabel;
        bool is_flat = false;
        bool is_experts = false;
        bool is_mtp = false;
        std::string sens;
        std::string desc;

        if (mode == "layer") {
            if (idx.has_value()) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "layer.%03d", *idx);
                pkey = buf;
                plabel = "Layer " + std::to_string(*idx);
                is_experts = is_expert_like_name(low_name);
                is_mtp = is_mtp_like_name(t.name);
                if (const CategoryRule* r = match_rule(t.name, prof)) {
                    sens = r->sensitivity;
                    desc = r->description;
                }
            } else {
                const CategoryRule* r = match_rule(t.name, prof);
                pkey = r ? r->key : "other";
                plabel = r ? r->label : "Other";
                is_flat = r ? r->flat : false;
                is_experts = (r && r->is_experts) || is_expert_like_name(low_name);
                is_mtp = (r && r->is_mtp) || is_mtp_like_name(t.name);
                if (r) { sens = r->sensitivity; desc = r->description; }
            }
        } else {
            const CategoryRule* r = match_rule(t.name, prof);
            pkey = r ? r->key : "other";
            plabel = r ? r->label : "Other";
            is_flat = r ? r->flat : false;
            is_experts = (r && r->is_experts) || is_expert_like_name(low_name);
            is_mtp = (r && r->is_mtp) || is_mtp_like_name(t.name);
            if (r) { sens = r->sensitivity; desc = r->description; }
        }

        std::string key = pkey + ":" + norm_name + ":" + t.dtype;
        buckets[key].push_back(&t);
        labels[key] = norm_name;
        parent_keys[key] = pkey;
        parent_labels[key] = plabel;
        layer_indices[key] = (mode == "layer") ? idx : std::nullopt;
        if (idx.has_value()) bucket_layers[key].insert(*idx);
        if (!t.is_quant_aux && stems_with_external_scale.count(strip_aux_to_stem(t.name))) {
            bucket_ext_scale[key] = true;
        }
        bucket_flat[key] = is_flat;
        bucket_experts[key] = is_experts;
        bucket_mtp[key] = is_mtp;
        bucket_sensitivity[key] = sens;
        bucket_description[key] = desc;
    }

    std::vector<ComponentGroup> groups;
    groups.reserve(buckets.size());
    for (const auto& [key, items] : buckets) {
        ComponentGroup g;
        g.key = key;
        g.label = labels[key];
        g.parent_key = parent_keys[key];
        g.parent_label = parent_labels[key];
        g.layer_index = layer_indices[key];
        g.layers_summary = format_layer_ranges(bucket_layers[key]);
        g.has_external_scale = bucket_ext_scale[key];
        g.is_flat = bucket_flat[key];
        g.is_experts = bucket_experts[key];
        g.is_mtp = bucket_mtp[key];
        g.sensitivity = bucket_sensitivity[key];
        g.description = bucket_description[key];
        g.target_scheme = "KEEP";
        g.target_group_size = std::nullopt;
        g.placement = Placement::VRAM;

        std::map<std::string, int64_t> dtype_bytes;
        for (const TensorInfo* t : items) {
            g.orig_bytes += t->size_bytes;
            if (t->is_quant_aux) {
                ++g.num_aux_tensors;
                g.aux_bytes += t->size_bytes;
            } else {
                g.params += t->params;
                ++g.num_tensors;
                dtype_bytes[t->dtype] += t->size_bytes;
                if (g.sample_names.size() < 3) {
                    g.sample_names.push_back(t->name);
                }
            }
        }

        std::vector<std::pair<std::string, int64_t>> sorted_dt(dtype_bytes.begin(), dtype_bytes.end());
        std::sort(sorted_dt.begin(), sorted_dt.end(), [](const auto& a, const auto& b) {
            return a.second != b.second ? a.second > b.second : a.first < b.first;
        });
        for (size_t i = 0; i < sorted_dt.size() && i < 4; ++i) {
            g.dtypes.push_back(sorted_dt[i].first);
        }

        if (g.dtypes.empty() && g.num_aux_tensors > 0) {
            std::map<std::string, int64_t> aux_dt;
            for (const TensorInfo* t : items) aux_dt[t->dtype] += t->size_bytes;
            std::vector<std::pair<std::string, int64_t>> sorted_aux(aux_dt.begin(), aux_dt.end());
            std::sort(sorted_aux.begin(), sorted_aux.end(), [](const auto& a, const auto& b) {
                return a.second != b.second ? a.second > b.second : a.first < b.first;
            });
            if (!sorted_aux.empty()) g.dtypes.push_back(sorted_aux[0].first);
        }

        auto [fmt, orig_gs] = infer_orig_format(g.dtypes, g.params, g.aux_bytes);
        g.orig_format = fmt;
        g.orig_group_size = orig_gs;
        groups.push_back(std::move(g));
    }

    if (mode == "layer") {
        std::sort(groups.begin(), groups.end(), [](const ComponentGroup& a, const ComponentGroup& b) {
            int ha = a.layer_index.has_value() ? 0 : 1;
            int hb = b.layer_index.has_value() ? 0 : 1;
            if (ha != hb) return ha < hb;
            int ia = a.layer_index.value_or(99999);
            int ib = b.layer_index.value_or(99999);
            if (ia != ib) return ia < ib;
            return a.orig_bytes > b.orig_bytes;
        });
    } else {
        std::sort(groups.begin(), groups.end(), [&](const ComponentGroup& a, const ComponentGroup& b) {
            auto oa_it = rule_order.find(a.parent_key);
            auto ob_it = rule_order.find(b.parent_key);
            int oa = oa_it == rule_order.end() ? 998 : oa_it->second;
            int ob = ob_it == rule_order.end() ? 998 : ob_it->second;
            if (oa != ob) return oa < ob;
            return a.orig_bytes > b.orig_bytes;
        });
    }

    return groups;
}

std::string build_profile_prompt_text(const CheckpointReport& report) {
    struct RowSummary {
        std::string norm_name;
        std::string dtype;
        std::set<int> layers;
        int64_t bytes = 0;
        int64_t params = 0;
        bool is_aux = false;
    };
    std::map<std::string, RowSummary> by_key;
    for (const auto& t : report.tensors) {
        if (t.tied_alias) continue;
        std::string norm = normalize_tensor_name(t.name);
        std::string key = norm + "|" + t.dtype;
        auto& rs = by_key[key];
        rs.norm_name = norm;
        rs.dtype = t.dtype;
        rs.bytes += t.size_bytes;
        rs.params += t.params;
        rs.is_aux = rs.is_aux || t.is_quant_aux;
        if (auto idx = extract_layer_index(t.name); idx.has_value()) {
            rs.layers.insert(*idx);
        }
    }

    std::ostringstream os;
    os << "# LLM Explorer Profile Request\n\n"
       << "Please generate a valid JSON profile file for LLM Explorer using the checkpoint metadata and tensor list below.\n"
       << "Deliver it as a downloadable file named:\n"
       << "  " << report.meta.name << ".json\n"
       << "(If your environment cannot create downloadable files, return it in a single ```json code block instead.)\n"
       << "Once downloaded, the user will load it in LLM Explorer via Profile -> Load Profile...\n\n"
       << "## Rules\n"
       << "- Each rule maps matching tensor names (case-insensitive substring match in \"match\") to a UI category.\n"
       << "- Rules are evaluated TOP-TO-BOTTOM (first match wins).\n"
       << "- Group related tensors cleanly (e.g. Experts, Attention, FFN, Router, Norms, Vision / MM, Embeddings, Output).\n"
       << "- Set \"flat\": true ONLY for standalone top-level rows like Embeddings or Output (no collapsible parent).\n"
       << "- Set \"is_experts\": true on routed MoE expert tensors so PCIe streaming math includes them.\n"
       << "- Set \"is_mtp\": true on speculative decoding / MTP / drafter tensors.\n"
       << "- Set \"sensitivity\" to one of: \"LOW\", \"MED\", \"HIGH\", \"CRIT\".\n"
       << "- Set \"description\" to a concise 1-sentence note explaining what the tensor does and why it is sensitive/robust to quantization.\n\n"
       << "## Required JSON Schema\n"
       << "{\n"
       << "  \"name\": \"" << report.meta.name << "\",\n"
       << "  \"match_arch\": [\"" << report.meta.architecture << "\"],\n"
       << "  \"match_format\": [\"" << report.meta.format << "\"],\n"
       << "  \"rules\": [\n"
       << "    {\n"
       << "      \"key\": \"short_snake_key\",\n"
       << "      \"label\": \"Display Category Name\",\n"
       << "      \"match\": [\"substring1\", \"substring2\"],\n"
       << "      \"flat\": false,\n"
       << "      \"is_experts\": false,\n"
       << "      \"is_mtp\": false,\n"
       << "      \"sensitivity\": \"LOW | MED | HIGH | CRIT\",\n"
       << "      \"description\": \"One-sentence quantization note.\"\n"
       << "    }\n"
       << "  ]\n"
       << "}\n\n"
       << "## Checkpoint Metadata\n"
       << "- Name: " << report.meta.name << "\n"
       << "- Format: " << report.meta.format << "\n"
       << "- Architecture: " << report.meta.architecture << "\n"
       << "- Shards: " << report.meta.shard_count << "\n";
    if (report.meta.num_layers.has_value()) {
        os << "- Layers: " << *report.meta.num_layers << "\n";
    }
    if (report.meta.is_moe()) {
        os << "- MoE: " << *report.meta.num_experts_per_tok << " active / " << *report.meta.num_experts << " total experts\n";
    }
    if (report.meta.is_prequantized) {
        os << "- Pre-quantized: " << report.meta.quant_method.value_or("yes") << "\n";
    }

    os << "\n## Unique Tensors (normalized_name | dtype | layers | bytes | aux)\n";
    for (const auto& [k, rs] : by_key) {
        (void)k;
        os << rs.norm_name
           << " | " << rs.dtype
           << " | " << format_layer_ranges(rs.layers)
           << " | " << rs.bytes
           << (rs.is_aux ? " | aux" : "")
           << "\n";
    }
    return os.str();
}

}  // namespace llm_exp
