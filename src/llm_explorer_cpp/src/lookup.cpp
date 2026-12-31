#include "lookup.hpp"

#include <windows.h>
#include <shellapi.h>

#include <algorithm>
#include <cctype>
#include <cstdio>

namespace llm_exp {

static std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

static std::string trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(start, end - start);
}

static std::string url_encode_plus(const std::string& s) {
    std::string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else if (c == ' ') {
            out.push_back('+');
        } else {
            char buf[4];
            std::snprintf(buf, sizeof(buf), "%%%02X", c);
            out += buf;
        }
    }
    return out;
}

std::string build_sensitivity_search_url(const std::string& model_name, const std::string& component_label) {
    std::string clean_model = replace_all(trim(model_name), "_", " ");
    std::string clean_comp = replace_all(component_label, "global: ", "");
    clean_comp = replace_all(clean_comp, "/", " ");
    clean_comp = replace_all(clean_comp, "_", " ");
    std::string query = "\"" + clean_model + "\" " + clean_comp + " quantization sensitivity";
    return "https://www.google.com/search?q=" + url_encode_plus(query);
}

static std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
    if (len <= 0) return {};
    std::wstring w(len, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), w.data(), len);
    return w;
}

bool open_sensitivity_search(const std::string& model_name, const std::string& component_label, std::string* out_url) {
    std::string url = build_sensitivity_search_url(model_name, component_label);
    if (out_url) *out_url = url;
    std::wstring wurl = utf8_to_wide(url);
    HINSTANCE res = ShellExecuteW(nullptr, L"open", wurl.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    return reinterpret_cast<INT_PTR>(res) > 32;
}

}  // namespace llm_exp
