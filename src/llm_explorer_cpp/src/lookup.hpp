#pragma once

#include <string>

namespace llm_exp {

std::string build_sensitivity_search_url(const std::string& model_name, const std::string& component_label);
bool open_sensitivity_search(const std::string& model_name, const std::string& component_label, std::string* out_url = nullptr);

}  // namespace llm_exp
