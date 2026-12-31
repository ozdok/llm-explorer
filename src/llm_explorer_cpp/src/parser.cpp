#include "parser.hpp"
#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <variant>

namespace llm_exp {

namespace fs = std::filesystem;

static std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

static std::string read_text_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
        throw CheckpointError("Failed to open file: " + p.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static std::optional<int> as_opt_int(const json::Value* v) {
    if (!v || !v->is_number()) return std::nullopt;
    double d = v->as_double();
    if (!std::isfinite(d) || std::floor(d) != d) return std::nullopt;
    return static_cast<int>(d);
}

static int64_t shape_product(const std::vector<int64_t>& shape) {
    if (shape.empty()) return 1;
    int64_t prod = 1;
    for (int64_t d : shape) {
        if (d <= 0) return 0;
        prod *= d;
    }
    return prod;
}

static std::string to_upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return s;
}

static std::string ggml_type_name(uint32_t type_id) {
    static const std::map<uint32_t, const char*> names = {
        {0, "F32"}, {1, "F16"}, {2, "Q4_0"}, {3, "Q4_1"},
        {6, "Q5_0"}, {7, "Q5_1"}, {8, "Q8_0"}, {9, "Q8_1"},
        {10, "Q2_K"}, {11, "Q3_K"}, {12, "Q4_K"}, {13, "Q5_K"},
        {14, "Q6_K"}, {15, "Q8_K"}, {16, "IQ2_XXS"}, {17, "IQ2_XS"},
        {18, "IQ3_XXS"}, {19, "IQ1_S"}, {20, "IQ4_NL"}, {21, "IQ3_S"},
        {22, "IQ2_S"}, {23, "IQ4_XS"}, {24, "I8"}, {25, "I16"},
        {26, "I32"}, {27, "I64"}, {28, "F64"}, {29, "IQ1_M"},
        {30, "BF16"}, {34, "TQ1_0"}, {35, "TQ2_0"}, {39, "MXFP4"},
        {40, "NVFP4"}, {41, "Q1_0"}, {42, "Q2_0"},
    };
    auto it = names.find(type_id);
    if (it != names.end()) return it->second;
    return "TYPE_" + std::to_string(type_id);
}

static int64_t gguf_tensor_bytes(int64_t params, uint32_t type_id) {
    struct BlockInfo { int64_t elems; int64_t bytes; };
    static const std::map<uint32_t, BlockInfo> info = {
        {0, {1, 4}}, {1, {1, 2}}, {2, {32, 18}}, {3, {32, 20}},
        {6, {32, 22}}, {7, {32, 24}}, {8, {32, 34}}, {9, {32, 36}},
        {10, {256, 84}}, {11, {256, 110}}, {12, {256, 144}}, {13, {256, 176}},
        {14, {256, 210}}, {15, {256, 292}}, {16, {256, 66}}, {17, {256, 74}},
        {18, {256, 98}}, {19, {256, 50}}, {20, {32, 18}}, {21, {256, 110}},
        {22, {256, 82}}, {23, {256, 136}}, {24, {1, 1}}, {25, {1, 2}},
        {26, {1, 4}}, {27, {1, 8}}, {28, {1, 8}}, {29, {256, 56}},
        {30, {1, 2}}, {34, {256, 54}}, {35, {256, 66}}, {39, {32, 17}},
        {40, {64, 36}},
    };
    if (params <= 0) return 0;
    auto it = info.find(type_id);
    if (it == info.end()) return 0;
    int64_t blocks = (params + it->second.elems - 1) / it->second.elems;
    return blocks * it->second.bytes;
}

bool is_quant_aux_tensor(const std::string& name) {
    static const std::regex re_aux(
        R"((?:\.(?:weight_scale|weight_scale_2|weight_scale_inv|input_scale|output_scale|zero_point|weight_zero_point|input_zero_point|weight_global_scale|input_global_scale|global_scale|scale|scale_2|scales|qzeros|g_idx|q_scale|k_scale|v_scale|k_zero_point|v_zero_point|weight_shape|weight_amax|weight_outer_scale_denominator)|_weight_scale|_weight_scale_2|_weight_amax|_weight_outer_scale_denominator|_input_scale|_scale_2)$)",
        std::regex::icase | std::regex::optimize);
    return std::regex_search(name, re_aux);
}

static json::Object read_safetensors_header(const fs::path& file_path) {
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs) {
        throw CheckpointError("Failed to open safetensors file: " + file_path.string());
    }
    uint64_t header_len = 0;
    if (!ifs.read(reinterpret_cast<char*>(&header_len), 8)) {
        throw CheckpointError("File too small to be valid safetensors: " + file_path.string());
    }
    if (header_len > 256ULL * 1024ULL * 1024ULL) {
        throw CheckpointError("Implausible safetensors header length in " + file_path.string());
    }
    std::string buf(static_cast<size_t>(header_len), '\0');
    if (!ifs.read(buf.data(), static_cast<std::streamsize>(header_len))) {
        throw CheckpointError("Truncated safetensors header in " + file_path.string());
    }
    json::Value val;
    try {
        val = json::parse(buf);
    } catch (const std::exception& exc) {
        throw CheckpointError("Invalid JSON header in " + file_path.string() + ": " + exc.what());
    }
    if (!val.is_object()) {
        throw CheckpointError("Expected JSON object header in " + file_path.string());
    }
    json::Object obj = std::get<json::Object>(std::move(val.data));
    obj.erase("__metadata__");
    return obj;
}

static void extract_hf_config(const fs::path& config_path, ModelMeta& meta) {
    if (!fs::is_regular_file(config_path)) return;
    json::Value cfg;
    try {
        cfg = json::parse(read_text_file(config_path));
    } catch (const std::exception& exc) {
        meta.warnings.push_back(std::string("Could not read config.json: ") + exc.what());
        return;
    }
    if (!cfg.is_object()) return;
    const json::Value* text_cfg = cfg.get("text_config");
    if (text_cfg && !text_cfg->is_object()) text_cfg = nullptr;

    auto pick = [&](std::initializer_list<const char*> keys) -> const json::Value* {
        for (const char* k : keys) {
            if (const auto* v = cfg.get(k); v && !v->is_null()) return v;
            if (text_cfg) {
                if (const auto* v = text_cfg->get(k); v && !v->is_null()) return v;
            }
        }
        return nullptr;
    };

    if (const auto* mt = pick({"model_type"}); mt && mt->is_string()) {
        meta.architecture = mt->as_string();
    } else if (const auto* archs = cfg.get("architectures");
               archs && archs->is_array() && !archs->as_array().empty() &&
               archs->as_array()[0].is_string()) {
        meta.architecture = archs->as_array()[0].as_string();
    }

    meta.num_layers = as_opt_int(pick({"num_hidden_layers", "n_layer", "num_layers"}));
    meta.num_experts = as_opt_int(pick({"num_local_experts", "num_experts", "n_routed_experts", "num_routed_experts"}));
    meta.num_experts_per_tok = as_opt_int(pick({"num_experts_per_tok", "num_selected_experts", "experts_per_token", "top_k"}));

    if (const auto* tie = pick({"tie_word_embeddings"}); tie && tie->is_bool()) {
        meta.tie_word_embeddings = tie->as_bool();
    }

    const json::Value* qcfg = cfg.get("quantization_config");
    if (!qcfg && text_cfg) qcfg = text_cfg->get("quantization_config");
    if (qcfg && qcfg->is_object()) {
        meta.is_prequantized = true;
        const json::Value* m = qcfg->get("quant_method");
        if (!m) m = qcfg->get("quant_algo");
        if (m && m->is_string()) meta.quant_method = m->as_string();
    }
}

static std::vector<fs::path> glob_ext(const fs::path& dir, const std::string& ext_lower) {
    std::vector<fs::path> files;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        if (to_lower(entry.path().extension().string()) == ext_lower) {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

static std::string strip_scale_suffix(const std::string& name) {
    static const std::regex re_scale(
        R"((?:\.weight_scale(?:_2|_inv)?|\.weight_global_scale|\.weight_outer_scale_denominator|\.scales|_weight_scale(?:_2)?|_weight_amax|_weight_outer_scale_denominator)$)",
        std::regex::icase | std::regex::optimize);
    return std::regex_replace(name, re_scale, "");
}

static std::string strip_weight_suffix(const std::string& name) {
    static const std::regex re_w(R"(\.weight$)", std::regex::icase | std::regex::optimize);
    return std::regex_replace(name, re_w, "");
}

static CheckpointReport load_safetensors_path(const fs::path& path) {
    fs::path root;
    std::vector<fs::path> shard_files;
    std::string model_name;
    std::vector<std::string> warnings;

    if (fs::is_regular_file(path)) {
        root = path.parent_path();
        shard_files.push_back(path);
        model_name = path.stem().string();
    } else if (fs::is_directory(path)) {
        root = path;
        model_name = path.filename().string();
        if (model_name.empty()) model_name = path.string();
        fs::path index_path = root / "model.safetensors.index.json";
        if (fs::is_regular_file(index_path)) {
            try {
                json::Value index = json::parse(read_text_file(index_path));
                if (const auto* wmap = index.get("weight_map"); wmap && wmap->is_object()) {
                    std::set<std::string> referenced;
                    for (const auto& [k, v] : wmap->as_object()) {
                        (void)k;
                        if (v.is_string()) referenced.insert(v.as_string());
                    }
                    for (const auto& fname : referenced) {
                        fs::path fp = root / fname;
                        if (fs::is_regular_file(fp)) {
                            shard_files.push_back(fp);
                        } else {
                            warnings.push_back("Missing shard listed in index.json: " + fname);
                        }
                    }
                }
            } catch (const std::exception& exc) {
                warnings.push_back(std::string("Could not parse model.safetensors.index.json: ") + exc.what());
                shard_files = glob_ext(root, ".safetensors");
            }
        } else {
            shard_files = glob_ext(root, ".safetensors");
        }
    } else {
        throw CheckpointError("Path not found: " + path.string());
    }

    if (shard_files.empty()) {
        throw CheckpointError("No .safetensors files found in " + path.string());
    }

    CheckpointReport report;
    report.meta.name = model_name;
    report.meta.format = "safetensors";
    std::error_code ec;
    report.meta.path = fs::absolute(path, ec);
    report.meta.shard_count = static_cast<int>(shard_files.size());
    report.meta.warnings = std::move(warnings);

    extract_hf_config(root / "config.json", report.meta);

    fs::path hf_qcfg_path = root / "hf_quant_config.json";
    if (fs::is_regular_file(hf_qcfg_path) && !report.meta.is_prequantized) {
        report.meta.is_prequantized = true;
        try {
            json::Value qdata = json::parse(read_text_file(hf_qcfg_path));
            if (const auto* q = qdata.get("quantization"); q && q->is_object()) {
                if (const auto* algo = q->get("quant_algo"); algo && algo->is_string()) {
                    report.meta.quant_method = algo->as_string();
                }
            }
        } catch (...) {
        }
    }

    std::set<std::string> seen_names;
    bool has_embed = false;

    for (const auto& sf : shard_files) {
        json::Object header = read_safetensors_header(sf);
        for (const auto& [name, info] : header) {
            if (!seen_names.insert(name).second) continue;
            if (!info.is_object()) continue;

            int64_t size_bytes = 0;
            if (const auto* offs = info.get("data_offsets");
                offs && offs->is_array() && offs->as_array().size() >= 2) {
                int64_t start = offs->as_array()[0].as_i64();
                int64_t end = offs->as_array()[1].as_i64();
                size_bytes = std::max<int64_t>(0, end - start);
            }

            std::vector<int64_t> shape;
            if (const auto* sh = info.get("shape"); sh && sh->is_array()) {
                for (const auto& d : sh->as_array()) {
                    if (d.is_number()) shape.push_back(d.as_i64());
                }
            }

            std::string dtype = "UNKNOWN";
            if (const auto* dt = info.get("dtype"); dt && dt->is_string()) {
                dtype = to_upper(dt->as_string());
            }

            bool aux = is_quant_aux_tensor(name);
            const std::string embed_suffix = ".embed.weight";
            if (name.find("embed_tokens") != std::string::npos ||
                (name.size() >= embed_suffix.size() &&
                 name.compare(name.size() - embed_suffix.size(), embed_suffix.size(), embed_suffix) == 0)) {
                has_embed = true;
            }

            TensorInfo t;
            t.name = name;
            t.dtype = std::move(dtype);
            t.params = aux ? 0 : shape_product(shape);
            t.shape = std::move(shape);
            t.size_bytes = size_bytes;
            t.source_file = sf.filename().string();
            t.is_quant_aux = aux;
            report.tensors.push_back(std::move(t));
        }
    }

    if (!report.meta.is_prequantized) {
        for (const auto& t : report.tensors) {
            if (t.is_quant_aux) {
                report.meta.is_prequantized = true;
                break;
            }
        }
    }

    // Recover logical parameter count for packed 4-bit safetensors weights (U8 = 2 params/elem).
    if (report.meta.is_prequantized) {
        std::set<std::string> scale_prefixes;
        for (const auto& t : report.tensors) {
            if (t.is_quant_aux) {
                scale_prefixes.insert(strip_scale_suffix(t.name));
            }
        }
        for (auto& t : report.tensors) {
            if (!t.is_quant_aux && t.dtype == "U8") {
                std::string base = strip_weight_suffix(t.name);
                const std::string wsuf = "_weight";
                bool ends_weight = t.name.size() >= wsuf.size() &&
                                   t.name.compare(t.name.size() - wsuf.size(), wsuf.size(), wsuf) == 0;
                if (scale_prefixes.count(base) || scale_prefixes.count(t.name) || ends_weight) {
                    t.dtype = "U8(4B)";
                    t.params *= 2;
                }
            }
        }
    }

    if (report.meta.tie_word_embeddings && has_embed) {
        const std::string lm_suf = "lm_head.weight";
        for (auto& t : report.tensors) {
            if (t.name == lm_suf ||
                (t.name.size() >= lm_suf.size() &&
                 t.name.compare(t.name.size() - lm_suf.size(), lm_suf.size(), lm_suf) == 0)) {
                t.tied_alias = true;
            }
        }
    }

    return report;
}

// --- GGUF v2/v3 streaming binary reader -------------------------------------

template <typename T>
static T read_le(std::ifstream& ifs) {
    T v{};
    if (!ifs.read(reinterpret_cast<char*>(&v), sizeof(T))) {
        throw CheckpointError("Unexpected EOF in GGUF header");
    }
    return v;
}

static std::string read_gguf_str(std::ifstream& ifs) {
    uint64_t n = read_le<uint64_t>(ifs);
    if (n > 10'000'000ULL) {
        throw CheckpointError("Implausible GGUF string length");
    }
    std::string s(static_cast<size_t>(n), '\0');
    if (n > 0 && !ifs.read(s.data(), static_cast<std::streamsize>(n))) {
        throw CheckpointError("Unexpected EOF reading GGUF string");
    }
    return s;
}

static void skip_gguf_str(std::ifstream& ifs) {
    uint64_t n = read_le<uint64_t>(ifs);
    if (n > 10'000'000ULL) {
        throw CheckpointError("Implausible GGUF string length");
    }
    ifs.seekg(static_cast<std::streamoff>(n), std::ios::cur);
    if (!ifs) {
        throw CheckpointError("Unexpected EOF skipping GGUF string");
    }
}

static int64_t gguf_fixed_size(uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return -1;
    }
}

using GgufVal = std::variant<std::monostate, std::string, int64_t, double, bool>;

static GgufVal read_or_skip_gguf_value(std::ifstream& ifs, uint32_t vtype, bool keep) {
    switch (vtype) {
        case 0: { uint8_t v = read_le<uint8_t>(ifs); return keep ? GgufVal(static_cast<int64_t>(v)) : GgufVal{}; }
        case 1: { int8_t v = read_le<int8_t>(ifs); return keep ? GgufVal(static_cast<int64_t>(v)) : GgufVal{}; }
        case 2: { uint16_t v = read_le<uint16_t>(ifs); return keep ? GgufVal(static_cast<int64_t>(v)) : GgufVal{}; }
        case 3: { int16_t v = read_le<int16_t>(ifs); return keep ? GgufVal(static_cast<int64_t>(v)) : GgufVal{}; }
        case 4: { uint32_t v = read_le<uint32_t>(ifs); return keep ? GgufVal(static_cast<int64_t>(v)) : GgufVal{}; }
        case 5: { int32_t v = read_le<int32_t>(ifs); return keep ? GgufVal(static_cast<int64_t>(v)) : GgufVal{}; }
        case 6: { float v = read_le<float>(ifs); return keep ? GgufVal(static_cast<double>(v)) : GgufVal{}; }
        case 7: { uint8_t v = read_le<uint8_t>(ifs); return keep ? GgufVal(v != 0) : GgufVal{}; }
        case 8: {
            if (keep) return GgufVal(read_gguf_str(ifs));
            skip_gguf_str(ifs);
            return {};
        }
        case 9: {
            uint32_t atype = read_le<uint32_t>(ifs);
            uint64_t alen = read_le<uint64_t>(ifs);
            int64_t w = gguf_fixed_size(atype);
            if (w > 0) {
                ifs.seekg(static_cast<std::streamoff>(alen * static_cast<uint64_t>(w)), std::ios::cur);
            } else if (atype == 8) {
                for (uint64_t i = 0; i < alen; ++i) skip_gguf_str(ifs);
            } else if (atype == 9) {
                for (uint64_t i = 0; i < alen; ++i) read_or_skip_gguf_value(ifs, 9, false);
            } else {
                throw CheckpointError("Unsupported GGUF array element type " + std::to_string(atype));
            }
            return {};
        }
        case 10: { uint64_t v = read_le<uint64_t>(ifs); return keep ? GgufVal(static_cast<int64_t>(v)) : GgufVal{}; }
        case 11: { int64_t v = read_le<int64_t>(ifs); return keep ? GgufVal(v) : GgufVal{}; }
        case 12: { double v = read_le<double>(ifs); return keep ? GgufVal(v) : GgufVal{}; }
        default:
            throw CheckpointError("Unsupported GGUF value type " + std::to_string(vtype));
    }
}

static bool should_keep_gguf_key(const std::string& key) {
    if (key == "general.architecture" || key == "general.name" || key == "general.file_type") {
        return true;
    }
    static const char* suffixes[] = {
        ".expert_count",
        ".expert_used_count",
        ".block_count",
        ".attention.head_count",
        ".attention.head_count_kv",
    };
    for (const char* suf : suffixes) {
        size_t slen = std::strlen(suf);
        if (key.size() >= slen && key.compare(key.size() - slen, slen, suf) == 0) {
            return true;
        }
    }
    return false;
}

static std::optional<int> gguf_val_as_int(const std::map<std::string, GgufVal>& kv, const std::string& key) {
    auto it = kv.find(key);
    if (it == kv.end()) return std::nullopt;
    if (std::holds_alternative<int64_t>(it->second)) {
        return static_cast<int>(std::get<int64_t>(it->second));
    }
    if (std::holds_alternative<double>(it->second)) {
        double d = std::get<double>(it->second);
        if (std::isfinite(d) && std::floor(d) == d) return static_cast<int>(d);
    }
    return std::nullopt;
}

static std::pair<std::map<std::string, GgufVal>, std::vector<TensorInfo>> read_single_gguf(const fs::path& file_path) {
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs) {
        throw CheckpointError("Failed to open GGUF file: " + file_path.string());
    }
    uint32_t magic = read_le<uint32_t>(ifs);
    uint32_t version = read_le<uint32_t>(ifs);
    if (magic != GGUF_MAGIC) {
        throw CheckpointError("Not a GGUF file (bad magic): " + file_path.string());
    }
    if (version != 2 && version != 3) {
        throw CheckpointError("Unsupported GGUF version " + std::to_string(version));
    }
    uint64_t n_tensors = read_le<uint64_t>(ifs);
    uint64_t n_kv = read_le<uint64_t>(ifs);
    if (n_tensors > 1'000'000ULL || n_kv > 1'000'000ULL) {
        throw CheckpointError("Implausible GGUF counts in " + file_path.string());
    }

    std::map<std::string, GgufVal> kv;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = read_gguf_str(ifs);
        uint32_t vtype = read_le<uint32_t>(ifs);
        bool keep = should_keep_gguf_key(key);
        GgufVal val = read_or_skip_gguf_value(ifs, vtype, keep);
        if (keep && !std::holds_alternative<std::monostate>(val)) {
            kv.insert_or_assign(std::move(key), std::move(val));
        }
    }

    std::vector<TensorInfo> tensors;
    tensors.reserve(static_cast<size_t>(n_tensors));
    const std::string src_file = file_path.filename().string();
    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string name = read_gguf_str(ifs);
        uint32_t n_dims = read_le<uint32_t>(ifs);
        if (n_dims > 8) {
            throw CheckpointError("Tensor has implausible n_dims=" + std::to_string(n_dims));
        }
        std::vector<int64_t> dims;
        dims.reserve(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            dims.push_back(static_cast<int64_t>(read_le<uint64_t>(ifs)));
        }
        uint32_t type_id = read_le<uint32_t>(ifs);
        (void)read_le<uint64_t>(ifs);  // offset

        bool aux = is_quant_aux_tensor(name);
        int64_t raw_elems = shape_product(dims);
        TensorInfo t;
        t.name = std::move(name);
        t.dtype = ggml_type_name(type_id);
        t.params = aux ? 0 : raw_elems;
        t.size_bytes = gguf_tensor_bytes(raw_elems, type_id);
        t.shape = std::move(dims);
        t.source_file = src_file;
        t.is_quant_aux = aux;
        tensors.push_back(std::move(t));
    }
    return {std::move(kv), std::move(tensors)};
}

static CheckpointReport load_gguf_path(const fs::path& path) {
    std::vector<fs::path> shards;
    std::string model_name;
    std::vector<std::string> warnings;

    if (fs::is_regular_file(path)) {
        static const std::regex re_shard(R"(^(.+)-(\d{5})-of-(\d{5})\.gguf$)", std::regex::icase | std::regex::optimize);
        std::string fname = path.filename().string();
        std::smatch m;
        if (std::regex_match(fname, m, re_shard)) {
            std::string stem = m[1].str();
            int total = std::stoi(m[3].str());
            model_name = stem;
            for (int i = 1; i <= total; ++i) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", i, total);
                fs::path cand = path.parent_path() / (stem + buf);
                if (fs::is_regular_file(cand)) {
                    shards.push_back(cand);
                } else {
                    warnings.push_back("Missing GGUF shard: " + cand.filename().string());
                }
            }
        } else {
            shards.push_back(path);
            model_name = path.stem().string();
        }
    } else if (fs::is_directory(path)) {
        shards = glob_ext(path, ".gguf");
        model_name = path.filename().string();
        if (model_name.empty()) model_name = path.string();
        if (shards.empty()) {
            throw CheckpointError("No .gguf files found in " + path.string());
        }
    } else {
        throw CheckpointError("Path not found: " + path.string());
    }

    CheckpointReport report;
    report.meta.name = model_name;
    report.meta.format = "gguf";
    std::error_code ec;
    report.meta.path = fs::absolute(path, ec);
    report.meta.shard_count = static_cast<int>(shards.size());
    report.meta.warnings = std::move(warnings);

    std::map<std::string, GgufVal> all_kv;
    std::set<std::string> seen_names;
    for (const auto& sf : shards) {
        auto [kv, tensors] = read_single_gguf(sf);
        for (auto& [k, v] : kv) {
            all_kv.insert_or_assign(k, std::move(v));
        }
        for (auto& t : tensors) {
            if (seen_names.insert(t.name).second) {
                report.tensors.push_back(std::move(t));
            }
        }
    }

    if (auto it = all_kv.find("general.architecture"); it != all_kv.end() && std::holds_alternative<std::string>(it->second)) {
        std::string arch = std::get<std::string>(it->second);
        report.meta.architecture = arch;
        report.meta.num_layers = gguf_val_as_int(all_kv, arch + ".block_count");
        report.meta.num_experts = gguf_val_as_int(all_kv, arch + ".expert_count");
        report.meta.num_experts_per_tok = gguf_val_as_int(all_kv, arch + ".expert_used_count");
    }
    if (auto it = all_kv.find("general.name"); it != all_kv.end() && std::holds_alternative<std::string>(it->second)) {
        report.meta.name = std::get<std::string>(it->second);
    }

    std::set<std::string> quant_types;
    for (const auto& t : report.tensors) {
        std::string dt_low = to_lower(t.dtype);
        if (dt_low != "f32" && dt_low != "f16" && dt_low != "bf16" && dt_low != "f64") {
            quant_types.insert(t.dtype);
        }
    }
    if (!quant_types.empty()) {
        report.meta.is_prequantized = true;
        std::string qm;
        int count = 0;
        for (const auto& qt : quant_types) {
            if (count >= 3) break;
            if (!qm.empty()) qm += ",";
            qm += qt;
            ++count;
        }
        report.meta.quant_method = qm;
    }

    return report;
}

CheckpointReport load_checkpoint(const fs::path& path) {
    if (!fs::exists(path)) {
        throw CheckpointError("Checkpoint path does not exist: " + path.string());
    }
    if (fs::is_regular_file(path)) {
        std::string ext = to_lower(path.extension().string());
        if (ext == ".safetensors") return load_safetensors_path(path);
        if (ext == ".gguf") return load_gguf_path(path);
        throw CheckpointError("Unsupported file extension: " + ext + " (expected .safetensors or .gguf)");
    }
    if (!glob_ext(path, ".safetensors").empty() || fs::is_regular_file(path / "model.safetensors.index.json")) {
        return load_safetensors_path(path);
    }
    if (!glob_ext(path, ".gguf").empty()) {
        return load_gguf_path(path);
    }
    throw CheckpointError("No .safetensors or .gguf files found in " + path.string());
}

}  // namespace llm_exp
