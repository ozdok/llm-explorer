#include "estimator.hpp"
#include "grouper.hpp"
#include "lookup.hpp"
#include "models.hpp"
#include "parser.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace llm_exp;

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

void check_near(double a, double b, double eps, const char* msg, int line) {
    if (std::fabs(a - b) > eps) {
        std::cerr << "FAIL line " << line << ": " << msg << " (got " << a << ", expected " << b << ")\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)
#define CHECK_NEAR(a, b, eps) check_near((a), (b), (eps), #a " ~= " #b, __LINE__)

void write_u64_le(std::ostream& os, uint64_t v) {
    os.write(reinterpret_cast<const char*>(&v), 8);
}

void write_u32_le(std::ostream& os, uint32_t v) {
    os.write(reinterpret_cast<const char*>(&v), 4);
}

void write_gguf_str(std::ostream& os, const std::string& s) {
    write_u64_le(os, s.size());
    os.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void write_safetensors_file(const fs::path& p, const std::string& json_header) {
    std::ofstream os(p, std::ios::binary);
    write_u64_le(os, json_header.size());
    os.write(json_header.data(), static_cast<std::streamsize>(json_header.size()));
}

void test_estimator() {
    const auto& schemes = default_quant_schemes();
    CHECK_NEAR(schemes.at("BF16").effective_bpp(), 16.0, 1e-6);
    CHECK_NEAR(schemes.at("MXFP8").effective_bpp(), 8.25, 1e-6);
    CHECK_NEAR(schemes.at("NVFP4").effective_bpp(), 4.50, 1e-6);
    CHECK_NEAR(schemes.at("INT4").effective_bpp(), 4.25, 1e-6);

    int64_t params = 1'000'000;
    int64_t expected_nvfp4 = static_cast<int64_t>(std::llround(params * 0.5 + (params / 16.0) * 1.0 + 4 * 10));
    CHECK(schemes.at("NVFP4").estimate_bytes(params, 10) == expected_nvfp4);

    auto [f1, full1] = expert_hit_fraction(1, 64, 4);
    CHECK(!full1);
    CHECK_NEAR(f1, 4.0 / 64.0, 1e-6);

    auto [f257, full257] = expert_hit_fraction(PREFILL_FULL_EXPERT_THRESHOLD + 1, 64, 4);
    CHECK(full257);
    CHECK_NEAR(f257, 1.0, 1e-6);

    ModelMeta meta;
    meta.name = "TestMoE";
    meta.format = "safetensors";
    meta.num_experts = 64;
    meta.num_experts_per_tok = 4;

    ComponentGroup g_exp;
    g_exp.key = "routed_experts";
    g_exp.label = "routed_experts";
    g_exp.params = 1'000'000'000LL;
    g_exp.orig_bytes = 2'000'000'000LL;
    g_exp.num_tensors = 10;
    g_exp.target_scheme = "BF16";
    g_exp.placement = Placement::RAM;

    ComponentGroup g_mtp;
    g_mtp.key = "mtp_draft";
    g_mtp.label = "mtp/draft";
    g_mtp.params = 100'000'000LL;
    g_mtp.orig_bytes = 200'000'000LL;
    g_mtp.num_tensors = 2;
    g_mtp.target_scheme = "BF16";
    g_mtp.placement = Placement::RAM;

    auto p_off = estimate_plan(meta, {g_exp, g_mtp}, 32LL * 1024 * 1024 * 1024, 12.5, 512, false, 4);
    CHECK(p_off.ram_used_bytes == 2'000'000'000LL);
    CHECK(!p_off.groups[1].active);

    auto p_on = estimate_plan(meta, {g_exp, g_mtp}, 32LL * 1024 * 1024 * 1024, 12.5, 512, true, 4);
    CHECK(p_on.ram_used_bytes == 2'200'000'000LL);
    CHECK(p_on.groups[1].active);
    CHECK(p_on.decode_stream.has_value());
    CHECK(p_on.decode_stream->mtp_tokens_per_step == 4);
    CHECK(p_on.decode_stream->mtp_ram_bytes == 200'000'000LL);
    CHECK_NEAR(p_on.decode_stream->bytes_per_token, p_on.decode_stream->bytes_per_batch / 4.0, 1e-3);
}

void test_grouper_and_lookup() {
    // Auto profile: Attention -> FFN -> Embeddings (flat) -> Output (flat) -> Other
    CHECK(classify_tensor("blk.0.attn_q.weight").first == "attn");
    CHECK(classify_tensor("model.layers.3.self_attn.q_proj.weight").first == "attn");
    CHECK(classify_tensor("blk.0.ffn_gate_exps.weight").first == "ffn");
    CHECK(classify_tensor("blk.0.ffn_gate_shexp.weight").first == "ffn");
    CHECK(classify_tensor("blk.0.ffn_gate_inp.weight").first == "ffn");
    CHECK(classify_tensor("token_embd.weight").first == "embd");
    CHECK(classify_tensor("output.weight").first == "output");
    CHECK(classify_tensor("model.llm.unembed.weight").first == "output");
    CHECK(classify_tensor("model.layers.3.attn_res.attn_queries").first == "attn");

    std::string url = build_sensitivity_search_url("Qwen4-35B-A3B", "embeddings/ple");
    CHECK(url.find("https://www.google.com/search?q=") == 0);
    CHECK(url.find("Qwen4-35B-A3B") != std::string::npos);
    CHECK(url.find("embeddings") != std::string::npos);
    CHECK(url.find("quantization+sensitivity") != std::string::npos);

    // Mixed dtypes + .scale under Auto FFN (with is_experts tagged) & exact 0 B savings
    CheckpointReport rep;
    rep.meta.name = "Inkling-Test";
    rep.meta.format = "gguf";
    rep.meta.num_experts = 64;
    rep.meta.num_experts_per_tok = 4;
    for (int l : {0, 1, 2, 4}) {
        TensorInfo t;
        t.name = "blk." + std::to_string(l) + ".ffn_down_exps.weight";
        t.dtype = "NVFP4";
        t.size_bytes = 1125;  // 2000 * 0.5625 = exact NVFP4 gs16 bytes
        t.params = 2000;
        rep.tensors.push_back(t);
    }
    for (int l : {3, 5}) {
        TensorInfo t;
        t.name = "blk." + std::to_string(l) + ".ffn_down_exps.weight";
        t.dtype = "Q8_0";
        t.size_bytes = 500;
        t.params = 500;
        rep.tensors.push_back(t);
    }
    TensorInfo aux;
    aux.name = "blk.0.ffn_down_exps.scale";
    aux.dtype = "F32";
    aux.size_bytes = 512;
    aux.params = 0;
    aux.is_quant_aux = true;
    rep.tensors.push_back(aux);

    TensorInfo emb;
    emb.name = "token_embd.weight";
    emb.dtype = "BF16";
    emb.size_bytes = 1024;
    emb.params = 512;
    rep.tensors.push_back(emb);

    auto groups = group_checkpoint(rep, "component");
    CHECK(groups.size() == 4);
    if (groups.size() == 4) {
        CHECK(groups[0].parent_key == "ffn");
        CHECK(groups[0].parent_label == "FFN");
        CHECK(groups[0].label == "ffn_down_exps.weight");
        CHECK(groups[0].is_experts);
        CHECK(groups[0].orig_format == "NVFP4 gs16");
        CHECK(groups[0].layers_summary == "0-2, 4");
        CHECK(groups[0].orig_bytes == 4500);
        CHECK(groups[0].has_external_scale);

        CHECK(groups[1].is_experts);
        CHECK(groups[1].orig_format == "Q8_0 gs32");
        CHECK(groups[1].layers_summary == "3, 5");

        CHECK(groups[2].parent_key == "ffn");
        CHECK(groups[2].label == "ffn_down_exps.scale");
        CHECK(groups[2].is_experts);
        CHECK(groups[2].orig_bytes == 512);

        CHECK(groups[3].parent_key == "embd");
        CHECK(groups[3].is_flat);

        // Setting NVFP4 weight row to NVFP4 gs16 yields exact 0 B savings when .scale is present.
        groups[0].target_scheme = "NVFP4";
        groups[0].target_group_size = 16;
        groups[0].placement = Placement::RAM;
        groups[1].placement = Placement::RAM;
        groups[2].placement = Placement::RAM;
        auto plan = estimate_plan(rep.meta, groups, 32LL * 1024 * 1024 * 1024, 12.5);
        CHECK(plan.groups[0].saved_bytes == 0);
        CHECK(plan.groups[2].saved_bytes == 0);
        CHECK(plan.decode_stream.has_value());
        CHECK(plan.decode_stream->experts_ram_bytes == 4500 + 1000 + 512);
    }

    // Custom JSON profile overrides categories (e.g. putting *exps* in "Experts")
    fs::path prof_path = fs::temp_directory_path() / "llm_explorer_test_profile.json";
    {
        std::ofstream pf(prof_path);
        pf << R"({
            "name": "Custom-Inkling",
            "match_arch": ["inkling"],
            "match_format": ["gguf"],
            "rules": [
                { "key": "experts", "label": "Experts", "match": ["exps"], "is_experts": true },
                { "key": "embd", "label": "Embeddings", "match": ["token_embd"], "flat": true }
            ]
        })";
    }
    auto prof = load_category_profile(prof_path);
    fs::remove(prof_path);
    CHECK(prof.has_value());
    if (prof.has_value()) {
        CHECK(prof->name == "Custom-Inkling");
        auto pgroups = group_checkpoint(rep, "component", 0, &(*prof));
        CHECK(pgroups[0].parent_label == "Experts");
        CHECK(pgroups[0].is_experts);
    }
}

void test_parsers() {
    fs::path tmp = fs::temp_directory_path() / "llm_explorer_cpp_tests";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    // 1. safetensors + config.json + tied embeddings + packed U8(4b)
    {
        fs::path st_dir = tmp / "st_model";
        fs::create_directories(st_dir);
        {
            std::ofstream cfg(st_dir / "config.json");
            cfg << R"({"model_type":"qwen3_moe","num_hidden_layers":2,"num_experts":64,"num_experts_per_tok":4,"tie_word_embeddings":true})";
        }
        write_safetensors_file(
            st_dir / "model.safetensors",
            R"({
                "model.embed_tokens.weight": {"dtype":"BF16","shape":[100,16],"data_offsets":[0,3200]},
                "lm_head.weight": {"dtype":"BF16","shape":[100,16],"data_offsets":[3200,6400]},
                "model.llm.layers.0.mlp.experts.w13_weight": {"dtype":"U8","shape":[2,16,32],"data_offsets":[6400,7424]},
                "model.llm.layers.0.mlp.experts.w13_weight_scale": {"dtype":"F8_E4M3","shape":[2,16,4],"data_offsets":[7424,7552]},
                "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator": {"dtype":"F32","shape":[1],"data_offsets":[7552,7556]}
            })");

        auto rep = load_checkpoint(st_dir);
        CHECK(rep.meta.format == "safetensors");
        CHECK(rep.meta.architecture == "qwen3_moe");
        CHECK(rep.meta.is_moe());
        CHECK(rep.meta.is_prequantized);
        CHECK(rep.meta.tie_word_embeddings);
        CHECK(rep.total_params() == 100 * 16 + 2 * 16 * 32 * 2);
        CHECK(rep.total_bytes() == 3200 + 1024 + 128 + 4);
    }

    // 2. GGUF v3 header
    {
        fs::path gp = tmp / "tiny-moe.gguf";
        std::ofstream os(gp, std::ios::binary);
        write_u32_le(os, GGUF_MAGIC);
        write_u32_le(os, 3);
        write_u64_le(os, 2);  // n_tensors
        write_u64_le(os, 5);  // n_kv

        write_gguf_str(os, "general.architecture"); write_u32_le(os, 8); write_gguf_str(os, "qwen2moe");
        write_gguf_str(os, "general.name");         write_u32_le(os, 8); write_gguf_str(os, "Tiny-MoE-Test");
        write_gguf_str(os, "qwen2moe.block_count"); write_u32_le(os, 4); write_u32_le(os, 4);
        write_gguf_str(os, "qwen2moe.expert_count");write_u32_le(os, 4); write_u32_le(os, 64);
        write_gguf_str(os, "qwen2moe.expert_used_count"); write_u32_le(os, 4); write_u32_le(os, 4);

        write_gguf_str(os, "blk.0.ffn_gate_exps.weight");
        write_u32_le(os, 3);
        write_u64_le(os, 64); write_u64_le(os, 64); write_u64_le(os, 64);
        write_u32_le(os, 40); write_u64_le(os, 0);  // nvfp4

        write_gguf_str(os, "blk.0.attn_q.weight");
        write_u32_le(os, 2);
        write_u64_le(os, 64); write_u64_le(os, 64);
        write_u32_le(os, 30); write_u64_le(os, 0);  // bf16
        os.close();

        auto rep = load_checkpoint(gp);
        CHECK(rep.meta.format == "gguf");
        CHECK(rep.meta.name == "Tiny-MoE-Test");
        CHECK(rep.meta.architecture == "qwen2moe");
        CHECK(rep.meta.num_layers == 4);
        CHECK(rep.meta.num_experts == 64);
        CHECK(rep.meta.num_experts_per_tok == 4);
        CHECK(rep.meta.is_prequantized);
        CHECK(rep.tensors.size() == 2);
        CHECK(rep.tensors[0].size_bytes == (64LL * 64 * 64 / 64) * 36);
        CHECK(rep.tensors[1].size_bytes == 64LL * 64 * 2);
    }

    fs::remove_all(tmp);
}

}  // namespace

int main() {
    test_estimator();
    test_grouper_and_lookup();
    test_parsers();
    if (g_failures == 0) {
        std::cout << "All C++ core tests passed.\n";
        return 0;
    }
    std::cerr << g_failures << " test check(s) failed.\n";
    return 1;
}
