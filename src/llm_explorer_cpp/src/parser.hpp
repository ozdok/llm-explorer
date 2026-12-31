#pragma once

#include "models.hpp"

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace llm_exp {

constexpr uint32_t GGUF_MAGIC = 0x46554747u;  // "GGUF" LE

class CheckpointError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

bool is_quant_aux_tensor(const std::string& name);
CheckpointReport load_checkpoint(const std::filesystem::path& path);

}  // namespace llm_exp
