#include "estimator.hpp"
#include "grouper.hpp"
#include "lookup.hpp"
#include "models.hpp"
#include "parser.hpp"

#include <windows.h>
#include <commctrl.h>
#include <commdlg.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <shobjidl.h>
#include <uxtheme.h>
#include <windowsx.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace llm_exp;

namespace {

constexpr int64_t THRESHOLD_STEP_BYTES = static_cast<int64_t>(0.10 * 1024.0 * 1024.0 * 1024.0);
constexpr int GS_AUTO = -1;

// Dark-mode palette
namespace theme {
    constexpr COLORREF BG          = RGB(24, 26, 32);    // #181A20
    constexpr COLORREF PANEL       = RGB(32, 35, 43);    // #20232B
    constexpr COLORREF HEADER      = RGB(39, 43, 53);    // #272B35
    constexpr COLORREF BORDER      = RGB(54, 60, 74);    // #363C4A
    constexpr COLORREF BTN         = RGB(45, 50, 62);    // #2D323E
    constexpr COLORREF BTN_HOVER   = RGB(58, 65, 82);    // #3A4152
    constexpr COLORREF BTN_PRESSED = RGB(36, 40, 50);    // #242832
    constexpr COLORREF BTN_ACCENT  = RGB(37, 99, 235);   // #2563EB
    constexpr COLORREF BTN_DIS     = RGB(30, 33, 40);    // #1E2128
    constexpr COLORREF TEXT        = RGB(230, 234, 242); // #E6EAF2
    constexpr COLORREF TEXT_MUTED  = RGB(155, 164, 181); // #9BA4B5
    constexpr COLORREF TEXT_DIS    = RGB(96, 104, 118);  // #606876
    constexpr COLORREF TRACK       = RGB(46, 51, 64);    // #2E3340
    constexpr COLORREF OK          = RGB(74, 222, 128);  // #4ADE80
    constexpr COLORREF WARN        = RGB(251, 191, 36);  // #FBBF24
    constexpr COLORREF ERR         = RGB(248, 113, 113); // #F87171
    constexpr COLORREF CYAN        = RGB(96, 186, 250);  // #60BAFA
}  // namespace theme

#ifndef DWMWA_USE_IMMERSIVE_DARK_MODE
#define DWMWA_USE_IMMERSIVE_DARK_MODE 20
#endif

void draw_dark_button(const DRAWITEMSTRUCT* dis, HFONT font, bool is_accent = false) {
    HDC hdc = dis->hDC;
    RECT rc = dis->rcItem;
    bool disabled = (dis->itemState & ODS_DISABLED) != 0;
    bool selected = (dis->itemState & ODS_SELECTED) != 0;
    bool focused  = (dis->itemState & ODS_FOCUS) != 0;

    COLORREF bg = disabled ? theme::BTN_DIS
                : selected ? theme::BTN_PRESSED
                : is_accent ? theme::BTN_ACCENT
                : theme::BTN;
    COLORREF border = focused   ? RGB(96, 165, 250)
                    : is_accent ? RGB(59, 130, 246)
                    : theme::BORDER;
    COLORREF fg = disabled ? theme::TEXT_DIS : theme::TEXT;

    HBRUSH br = CreateSolidBrush(bg);
    HPEN pen = CreatePen(PS_SOLID, 1, border);
    HGDIOBJ old_br = SelectObject(hdc, br);
    HGDIOBJ old_pen = SelectObject(hdc, pen);
    RoundRect(hdc, rc.left, rc.top, rc.right, rc.bottom, 4, 4);
    SelectObject(hdc, old_pen);
    SelectObject(hdc, old_br);
    DeleteObject(pen);
    DeleteObject(br);

    wchar_t text[128]{};
    GetWindowTextW(dis->hwndItem, text, static_cast<int>(std::size(text)));
    SetBkMode(hdc, TRANSPARENT);
    SetTextColor(hdc, fg);
    HGDIOBJ old_font = SelectObject(hdc, font);
    DrawTextW(hdc, text, -1, &rc, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    SelectObject(hdc, old_font);
}

// Control IDs
enum CtrlId : int {
    IDC_BTN_SELECT_MODEL = 1001,
    IDC_BTN_SELECT_MTP   = 1002,
    IDC_BTN_HARDWARE     = 1003,
    IDC_EDT_BATCH        = 1005,
    IDC_CMB_MTP          = 1006,
    IDC_LBL_BATCH        = 1007,
    IDC_META_TEXT        = 1010,
    IDC_LIST_VIEW        = 1011,
    IDC_SUMMARY_PANEL    = 1012,
    IDC_STATUS_BAR       = 1013,
    IDC_CELL_COMBO       = 1014,
    // Popup menu command IDs
    IDM_MODEL_FILE       = 2001,
    IDM_MODEL_FOLDER     = 2002,
    IDM_MTP_FILE         = 2003,
    IDM_MTP_FOLDER       = 2004,
    IDM_MTP_CLEAR        = 2005,
    IDC_BTN_PROFILE      = 1015,
    IDM_PROF_EXPORT      = 2006,
    IDM_PROF_LOAD        = 2007,
    IDM_PROF_CLEAR       = 2008,
    // Hardware dialog controls
    IDC_HW_CMB_GPU       = 3001,
    IDC_HW_CMB_GEN       = 3002,
    IDC_HW_CMB_LANES     = 3003,
    IDC_HW_LBL_SPEED     = 3004,
    IDC_HW_BTN_DONE      = 3005,
    IDC_HW_EDT_VRAM      = 3006,
    IDC_HW_EDT_RAM       = 3007,
    IDC_BTN_APP_INFO     = 1016,
};

struct GpuPresetSpec {
    const wchar_t* label;
    int vram_gb;  // 0 = Custom
};

constexpr GpuPresetSpec kGpuPresets[] = {
    {L"RTX 3070 (8 GB)",   8},
    {L"RTX 3080 (10 GB)", 10},
    {L"RTX 3090 (24 GB)", 24},
    {L"RTX 4070 (12 GB)", 12},
    {L"RTX 4080 (16 GB)", 16},
    {L"RTX 4090 (24 GB)", 24},
    {L"RTX 5070 (12 GB)", 12},
    {L"RTX 5080 (16 GB)", 16},
    {L"RTX 5090 (32 GB)", 32},
    {L"Custom",            0},
};
constexpr size_t kGpuCustomIdx = std::size(kGpuPresets) - 1;

struct PcieGenSpec {
    const wchar_t* label;
    double x16_effective_gbps;
    double x16_theoretical_gbps;
};

constexpr PcieGenSpec kPcieGens[] = {
    {L"PCIe Gen 3", 12.5,  15.75},
    {L"PCIe Gen 4", 25.0,  31.51},
    {L"PCIe Gen 5", 52.0,  63.02},
    {L"PCIe Gen 6", 104.0, 126.03},
};

constexpr int kPcieLanes[] = {1, 4, 8, 16};

double compute_effective_pcie_gbps(size_t gen_idx, size_t lanes_idx) {
    size_t gi = std::min(gen_idx, std::size(kPcieGens) - 1);
    size_t li = std::min(lanes_idx, std::size(kPcieLanes) - 1);
    return kPcieGens[gi].x16_effective_gbps * (static_cast<double>(kPcieLanes[li]) / 16.0);
}

// ListView column indices
enum ListCol : int {
    COL_COMP    = 0,
    COL_LAYERS  = 1,
    COL_PARAMS  = 2,
    COL_ORIG    = 3,
    COL_DTYPE   = 4,
    COL_ORIG_GS = 5,
    COL_QUANT   = 6,
    COL_GS      = 7,
    COL_SIZE    = 8,
    COL_SAVED   = 9,
    COL_PLACE   = 10,
    COL_INFO    = 11,
    COL_COUNT   = 12,
};

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
    if (len <= 0) return {};
    std::wstring w(len, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), w.data(), len);
    return w;
}

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int len = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (len <= 0) return {};
    std::string s(len, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), s.data(), len, nullptr, nullptr);
    return s;
}

struct DisplayRow {
    bool is_parent = false;
    bool is_flat = false;
    std::string parent_key;
    std::string parent_label;
    std::vector<size_t> child_indices;  // used when is_parent == true
    int group_idx = -1;                 // used when is_parent == false
};

struct AppState {
    HWND hwnd = nullptr;
    HWND list_view = nullptr;
    HWND cell_combo = nullptr;
    HWND btn_select_model = nullptr;
    HWND btn_select_mtp = nullptr;
    HWND btn_profile = nullptr;
    HWND btn_hardware = nullptr;
    HWND btn_app_info = nullptr;
    HWND lbl_batch = nullptr;
    HWND edt_batch = nullptr;
    HWND cmb_mtp = nullptr;
    HWND summary_panel = nullptr;
    HWND status_bar = nullptr;
    HWND meta_box = nullptr;

    HFONT font_ui = nullptr;
    HFONT font_bold = nullptr;
    HFONT font_mono = nullptr;
    HBRUSH br_bg = nullptr;
    HBRUSH br_panel = nullptr;

    std::optional<CheckpointReport> report;
    std::optional<CheckpointReport> mtp_report;
    std::optional<CategoryProfile> active_profile;
    std::vector<ComponentGroup> groups;
    std::vector<DisplayRow> display_rows;
    std::set<std::string> expanded_parents;

    size_t vram_idx = 8;       // RTX 5090 (32 GB)
    int custom_vram_gb = 32;   // used when vram_idx == kGpuCustomIdx
    int system_ram_gb = 64;    // System RAM capacity in GiB
    size_t pcie_gen_idx = 1;   // Gen 4
    size_t pcie_lanes_idx = 2; // x8
    int prefill_batch_size = 512;
    int64_t bf16_threshold_bytes = static_cast<int64_t>(0.50 * 1024.0 * 1024.0 * 1024.0);
    std::string grouping_mode = "component";
    bool mtp_enabled = false;
    int mtp_tokens_per_step = 2;

    bool suppress_events = false;
    int edit_row = -1;  // index into display_rows
    int edit_col = -1;
    std::wstring status_text = L"Click \"Select Model\x2026\" (or drag & drop a .safetensors / .gguf checkpoint onto this window).";
    std::optional<PlanEstimate> last_plan;
};

// Column geometry helper (logical pixels at 96 DPI scaled via dpi_scale).
int s(HWND hwnd, int px) {
    UINT dpi = GetDpiForWindow(hwnd);
    if (dpi == 0) dpi = 96;
    return MulDiv(px, static_cast<int>(dpi), 96);
}

struct ColLayout {
    int comp_x, comp_w;
    int params_x, params_w;
    int orig_x, orig_w;
    int dtype_x, dtype_w;
    int quant_x, quant_w;
    int gs_x, gs_w;
    int size_x, size_w;
    int saved_x, saved_w;
    int place_x, place_w;
    int info_x, info_w;
    int total_w;
};

ColLayout compute_cols(HWND hwnd, int avail_w) {
    int pad = s(hwnd, 8);
    int gap = s(hwnd, 8);
    ColLayout c{};
    c.params_w = s(hwnd, 68);
    c.orig_w   = s(hwnd, 84);
    c.dtype_w  = s(hwnd, 130);
    c.quant_w  = s(hwnd, 92);
    c.gs_w     = s(hwnd, 86);
    c.size_w   = s(hwnd, 84);
    c.saved_w  = s(hwnd, 84);
    c.place_w  = s(hwnd, 68);
    c.info_w   = s(hwnd, 42);

    int fixed = c.params_w + c.orig_w + c.dtype_w + c.quant_w + c.gs_w +
                c.size_w + c.saved_w + c.place_w + c.info_w + gap * 9 + pad * 2;
    c.comp_w = std::max(s(hwnd, 130), avail_w - fixed);

    int x = pad;
    c.comp_x = x; x += c.comp_w + gap;
    c.params_x = x; x += c.params_w + gap;
    c.orig_x = x; x += c.orig_w + gap;
    c.dtype_x = x; x += c.dtype_w + gap;
    c.quant_x = x; x += c.quant_w + gap;
    c.gs_x = x; x += c.gs_w + gap;
    c.size_x = x; x += c.size_w + gap;
    c.saved_x = x; x += c.saved_w + gap;
    c.place_x = x; x += c.place_w + gap;
    c.info_x = x; x += c.info_w + pad;
    c.total_w = x;
    return c;
}

std::vector<int> gs_values_list() {
    std::vector<int> vals = {GS_AUTO};
    for (int gs : GROUP_SIZE_OPTIONS) vals.push_back(gs);
    return vals;
}

int64_t current_vram_capacity_bytes(const AppState& st) {
    constexpr int64_t GiB = 1024LL * 1024LL * 1024LL;
    if (st.vram_idx >= kGpuCustomIdx) {
        return static_cast<int64_t>(std::max(1, st.custom_vram_gb)) * GiB;
    }
    return static_cast<int64_t>(kGpuPresets[st.vram_idx].vram_gb) * GiB;
}

int64_t current_ram_capacity_bytes(const AppState& st) {
    constexpr int64_t GiB = 1024LL * 1024LL * 1024LL;
    return static_cast<int64_t>(std::max(1, st.system_ram_gb)) * GiB;
}

PlanEstimate compute_current_plan(const AppState& st) {
    int64_t vram_cap = current_vram_capacity_bytes(st);
    double pcie_gbps = compute_effective_pcie_gbps(st.pcie_gen_idx, st.pcie_lanes_idx);
    return estimate_plan(
        st.report->meta,
        st.groups,
        vram_cap,
        pcie_gbps,
        st.prefill_batch_size,
        st.mtp_enabled,
        st.mtp_tokens_per_step);
}

bool has_mtp_group(const AppState& st) {
    for (const auto& g : st.groups) {
        if (g.is_mtp || g.key == "mtp_draft") return true;
        const std::string suf = ".mtp_draft";
        if (g.key.size() >= suf.size() &&
            g.key.compare(g.key.size() - suf.size(), suf.size(), suf) == 0) {
            return true;
        }
    }
    return false;
}

void hide_cell_editor(AppState& st) {
    if (st.cell_combo && IsWindowVisible(st.cell_combo)) {
        ShowWindow(st.cell_combo, SW_HIDE);
    }
    st.edit_row = -1;
    st.edit_col = -1;
}

void init_list_columns(AppState& st) {
    struct ColDef { const wchar_t* text; int width; };
    const ColDef cols[COL_COUNT] = {
        {L"Component",      156},
        {L"Layers",          88},
        {L"Parameters",      90},
        {L"Original Size",   90},
        {L"Original Type",   96},
        {L"Group",           62},
        {L"Target Type",     90},
        {L"Group",           68},
        {L"Estimated Size", 108},
        {L"Savings",         78},
        {L"Placement",       84},
        {L"Info",            48},
    };
    for (int i = 0; i < COL_COUNT; ++i) {
        LVCOLUMNW col{};
        col.mask = LVCF_TEXT | LVCF_WIDTH | LVCF_FMT | LVCF_SUBITEM;
        col.fmt = LVCFMT_LEFT;
        col.cx = s(st.hwnd, cols[i].width);
        col.pszText = const_cast<LPWSTR>(cols[i].text);
        col.iSubItem = i;
        ListView_InsertColumn(st.list_view, i, &col);
    }
}

void autosize_comp_column(AppState& st) {
    RECT rc{};
    GetClientRect(st.list_view, &rc);
    int avail = std::max(100L, rc.right - rc.left);
    int other_w = 0;
    for (int i = 1; i < COL_COUNT; ++i) {
        other_w += ListView_GetColumnWidth(st.list_view, i);
    }
    int want = std::max(s(st.hwnd, 180), avail - other_w);
    ListView_SetColumnWidth(st.list_view, COL_COMP, want);
}

std::wstring format_gs_cell(const ComponentGroup& g) {
    if (g.params <= 0 || g.target_scheme == "KEEP" || g.target_scheme == "BF16") {
        return L"\x2014";
    }
    if (!g.target_group_size.has_value()) return L"auto \x25BE";
    if (*g.target_group_size == 0) return L"tensor \x25BE";
    return L"gs" + std::to_wstring(*g.target_group_size) + L" \x25BE";
}

void build_display_rows(AppState& st) {
    st.display_rows.clear();
    std::vector<std::string> order;
    std::map<std::string, std::vector<size_t>> by_parent;
    std::map<std::string, std::string> plabels;
    std::map<std::string, bool> pflat;

    for (size_t i = 0; i < st.groups.size(); ++i) {
        const auto& g = st.groups[i];
        std::string pk = g.parent_key.empty() ? g.key : g.parent_key;
        std::string pl = g.parent_label.empty() ? g.label : g.parent_label;
        if (by_parent.find(pk) == by_parent.end()) {
            order.push_back(pk);
            plabels[pk] = pl;
            pflat[pk] = g.is_flat;
        }
        by_parent[pk].push_back(i);
    }

    for (const auto& pk : order) {
        if (pflat[pk]) {
            // Flat entries (e.g. Embeddings, Output, external MTP) sit directly on the list.
            for (size_t ci : by_parent[pk]) {
                DisplayRow fr;
                fr.is_parent = false;
                fr.is_flat = true;
                fr.parent_key = pk;
                fr.parent_label = plabels[pk];
                fr.group_idx = static_cast<int>(ci);
                st.display_rows.push_back(std::move(fr));
            }
            continue;
        }

        DisplayRow pr;
        pr.is_parent = true;
        pr.parent_key = pk;
        pr.parent_label = plabels[pk];
        pr.child_indices = by_parent[pk];
        st.display_rows.push_back(std::move(pr));

        if (st.expanded_parents.count(pk)) {
            for (size_t ci : by_parent[pk]) {
                DisplayRow cr;
                cr.is_parent = false;
                cr.is_flat = false;
                cr.parent_key = pk;
                cr.parent_label = plabels[pk];
                cr.group_idx = static_cast<int>(ci);
                st.display_rows.push_back(std::move(cr));
            }
        }
    }
}

std::string parent_layers_summary(const AppState& st, const std::vector<size_t>& children) {
    std::set<int> all;
    for (size_t idx : children) {
        const auto& s = st.groups[idx].layers_summary;
        if (s.empty() || s == "\xE2\x80\x94") continue;
        std::stringstream ss(s);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            size_t dash = tok.find('-');
            try {
                if (dash == std::string::npos) {
                    all.insert(std::stoi(tok));
                } else {
                    int a = std::stoi(tok.substr(0, dash));
                    int b = std::stoi(tok.substr(dash + 1));
                    for (int l = a; l <= b; ++l) all.insert(l);
                }
            } catch (...) {}
        }
    }
    if (all.empty()) return "\xE2\x80\x94";
    std::string out;
    auto it = all.begin();
    while (it != all.end()) {
        int start = *it;
        int end = start;
        ++it;
        while (it != all.end() && *it == end + 1) { end = *it; ++it; }
        if (!out.empty()) out += ", ";
        out += (start == end) ? std::to_string(start) : (std::to_string(start) + "-" + std::to_string(end));
    }
    return out;
}

void rebuild_rows(AppState& st) {
    hide_cell_editor(st);
    build_display_rows(st);
    SendMessageW(st.list_view, WM_SETREDRAW, FALSE, 0);
    ListView_DeleteAllItems(st.list_view);

    for (size_t i = 0; i < st.display_rows.size(); ++i) {
        LVITEMW item{};
        item.mask = LVIF_TEXT | LVIF_PARAM;
        item.iItem = static_cast<int>(i);
        item.iSubItem = COL_COMP;
        item.pszText = const_cast<LPWSTR>(L"");
        item.lParam = static_cast<LPARAM>(i);
        ListView_InsertItem(st.list_view, &item);
    }

    SendMessageW(st.list_view, WM_SETREDRAW, TRUE, 0);
    InvalidateRect(st.list_view, nullptr, TRUE);
}

void refresh_metrics(AppState& st) {
    bool mtp_avail = has_mtp_group(st);
    if (!mtp_avail && st.mtp_enabled) {
        st.mtp_enabled = false;
        SendMessageW(st.cmb_mtp, CB_SETCURSEL, 0, 0);
    }
    EnableWindow(st.cmb_mtp, mtp_avail);

    if (!st.report.has_value()) {
        st.last_plan.reset();
        SetWindowTextW(st.status_bar, st.status_text.c_str());
        InvalidateRect(st.meta_box, nullptr, TRUE);
        InvalidateRect(st.summary_panel, nullptr, TRUE);
        return;
    }

    PlanEstimate plan = compute_current_plan(st);
    st.last_plan = plan;

    for (size_t i = 0; i < st.display_rows.size(); ++i) {
        const auto& dr = st.display_rows[i];
        int row = static_cast<int>(i);

        if (dr.is_parent) {
            bool expanded = st.expanded_parents.count(dr.parent_key) > 0;
            std::wstring comp_w = (expanded ? L"\x25BE " : L"\x25B8 ") + utf8_to_wide(dr.parent_label);
            std::wstring layers_w = utf8_to_wide(parent_layers_summary(st, dr.child_indices));

            int64_t params = 0, orig_b = 0, est_b = 0, saved_b = 0;
            bool any_active = false;
            int vram_cnt = 0, ram_cnt = 0;
            std::set<std::string> dts;
            std::set<std::string> schemes;
            std::set<std::optional<int>> gss;
            for (size_t ci : dr.child_indices) {
                const auto& g = st.groups[ci];
                const auto& ge = plan.groups[ci];
                if (ge.active) any_active = true;
                params += g.params;
                orig_b += g.orig_bytes;
                est_b += ge.est_bytes;
                saved_b += ge.saved_bytes;
                if (g.placement == Placement::RAM) ++ram_cnt; else ++vram_cnt;
                if (!g.dtypes.empty()) dts.insert(g.dtypes[0]);
                if (g.params > 0) {
                    schemes.insert(g.target_scheme);
                    gss.insert(g.target_group_size);
                }
            }

            std::wstring params_w = utf8_to_wide(format_params(params));
            std::wstring orig_w = utf8_to_wide(format_bytes(static_cast<double>(orig_b)));
            std::wstring dtype_w;
            if (dts.empty()) dtype_w = L"\x2014";
            else if (dts.size() == 1) dtype_w = utf8_to_wide(*dts.begin());
            else dtype_w = L"MIXED (" + std::to_wstring(dts.size()) + L")";

            std::wstring quant_w = !any_active ? L"\x2014"
                                 : (schemes.size() == 1) ? (utf8_to_wide(*schemes.begin()) + L" \x25BE")
                                 : schemes.empty() ? L"KEEP \x25BE"
                                 : L"MIXED \x25BE";
            std::wstring gs_w = L"\x2014";
            if (any_active && schemes.size() == 1 && *schemes.begin() != "KEEP" && *schemes.begin() != "BF16") {
                if (gss.size() == 1) {
                    auto gv = *gss.begin();
                    gs_w = !gv.has_value() ? L"auto \x25BE" : (*gv == 0 ? L"tensor \x25BE" : (L"gs" + std::to_wstring(*gv) + L" \x25BE"));
                } else {
                    gs_w = L"mixed \x25BE";
                }
            }

            std::wstring size_w = utf8_to_wide(format_bytes(static_cast<double>(est_b)));
            std::wstring saved_w = (saved_b != 0) ? utf8_to_wide(format_bytes(static_cast<double>(saved_b))) : L"\x2014";
            std::wstring place_w = !any_active ? L"OFF"
                                 : (ram_cnt > 0 && vram_cnt == 0) ? L"RAM"
                                 : (vram_cnt > 0 && ram_cnt == 0) ? L"VRAM"
                                 : L"MIXED";
            std::wstring info_w = L"[?]";
            for (size_t ci : dr.child_indices) {
                if (!st.groups[ci].sensitivity.empty()) {
                    info_w = utf8_to_wide(st.groups[ci].sensitivity);
                    break;
                }
            }

            ListView_SetItemText(st.list_view, row, COL_COMP,    comp_w.data());
            ListView_SetItemText(st.list_view, row, COL_LAYERS,  layers_w.data());
            ListView_SetItemText(st.list_view, row, COL_PARAMS,  params_w.data());
            ListView_SetItemText(st.list_view, row, COL_ORIG,    orig_w.data());
            ListView_SetItemText(st.list_view, row, COL_DTYPE,   dtype_w.data());
            ListView_SetItemText(st.list_view, row, COL_ORIG_GS, const_cast<LPWSTR>(L"\x2014"));
            ListView_SetItemText(st.list_view, row, COL_QUANT,   quant_w.data());
            ListView_SetItemText(st.list_view, row, COL_GS,      gs_w.data());
            ListView_SetItemText(st.list_view, row, COL_SIZE,    size_w.data());
            ListView_SetItemText(st.list_view, row, COL_SAVED,   saved_w.data());
            ListView_SetItemText(st.list_view, row, COL_PLACE,   place_w.data());
            ListView_SetItemText(st.list_view, row, COL_INFO,    info_w.data());
        } else {
            const auto& g = st.groups[static_cast<size_t>(dr.group_idx)];
            const auto& ge = plan.groups[static_cast<size_t>(dr.group_idx)];
            std::wstring prefix = dr.is_flat ? L"" : L"    ";
            std::wstring comp_w   = prefix + utf8_to_wide(g.label) + (ge.active ? L"" : L" (off)");
            std::wstring layers_w = utf8_to_wide(g.layers_summary.empty() ? "\xE2\x80\x94" : g.layers_summary);
            std::wstring params_w = utf8_to_wide(format_params(g.params));
            std::wstring orig_w   = utf8_to_wide(format_bytes(static_cast<double>(g.orig_bytes)));
            std::wstring dtype_w  = g.dtypes.empty() ? L"\x2014" : utf8_to_wide(g.dtypes[0]);
            std::wstring orig_gs_w = g.orig_group_size.has_value()
                ? (L"gs" + std::to_wstring(*g.orig_group_size))
                : L"\x2014";
            std::wstring quant_w  = (!ge.active || g.params <= 0) ? L"\x2014" : (utf8_to_wide(g.target_scheme) + L" \x25BE");
            std::wstring gs_w     = !ge.active ? L"\x2014" : format_gs_cell(g);
            std::wstring size_w   = utf8_to_wide(format_bytes(static_cast<double>(ge.est_bytes)));
            std::wstring saved_w  = (ge.saved_bytes != 0) ? utf8_to_wide(format_bytes(static_cast<double>(ge.saved_bytes))) : L"\x2014";
            std::wstring place_w  = !ge.active ? L"OFF" : utf8_to_wide(placement_label(ge.placement));
            std::wstring info_w   = g.sensitivity.empty() ? L"[?]" : utf8_to_wide(g.sensitivity);

            ListView_SetItemText(st.list_view, row, COL_COMP,    comp_w.data());
            ListView_SetItemText(st.list_view, row, COL_LAYERS,  layers_w.data());
            ListView_SetItemText(st.list_view, row, COL_PARAMS,  params_w.data());
            ListView_SetItemText(st.list_view, row, COL_ORIG,    orig_w.data());
            ListView_SetItemText(st.list_view, row, COL_DTYPE,   dtype_w.data());
            ListView_SetItemText(st.list_view, row, COL_ORIG_GS, orig_gs_w.data());
            ListView_SetItemText(st.list_view, row, COL_QUANT,   quant_w.data());
            ListView_SetItemText(st.list_view, row, COL_GS,      gs_w.data());
            ListView_SetItemText(st.list_view, row, COL_SIZE,    size_w.data());
            ListView_SetItemText(st.list_view, row, COL_SAVED,   saved_w.data());
            ListView_SetItemText(st.list_view, row, COL_PLACE,   place_w.data());
            ListView_SetItemText(st.list_view, row, COL_INFO,    info_w.data());
        }
    }
    InvalidateRect(st.list_view, nullptr, FALSE);

    SetWindowTextW(st.status_bar, st.status_text.c_str());
    InvalidateRect(st.status_bar, nullptr, TRUE);

    std::wstring title = L"LLM Explorer - " + utf8_to_wide(st.report->meta.name) +
                         L" (" + utf8_to_wide(st.report->meta.format) + L")";
    SetWindowTextW(st.hwnd, title.c_str());

    InvalidateRect(st.meta_box, nullptr, TRUE);
    InvalidateRect(st.summary_panel, nullptr, TRUE);
}

void rebuild_groups(AppState& st) {
    st.groups.clear();
    if (st.report.has_value()) {
        const CategoryProfile* prof_ptr = st.active_profile.has_value() ? &(*st.active_profile) : nullptr;
        st.groups = group_checkpoint(*st.report, st.grouping_mode, st.bf16_threshold_bytes, prof_ptr);
    }
    if (st.mtp_report.has_value()) {
        // Aggregate the external MTP checkpoint into a single toggleable ext.mtp_draft row.
        ComponentGroup ext;
        ext.key = "ext.mtp_draft";
        ext.label = st.mtp_report->meta.name;
        ext.parent_key = "ext.mtp_draft";
        ext.parent_label = "MTP / Draft (" + st.mtp_report->meta.name + ")";
        ext.is_flat = true;
        ext.is_mtp = true;
        ext.layers_summary = "\xE2\x80\x94";
        ext.target_scheme = "KEEP";
        ext.target_group_size = std::nullopt;
        ext.placement = Placement::VRAM;

        std::map<std::string, int64_t> dtype_bytes;
        for (const auto& t : st.mtp_report->tensors) {
            if (t.tied_alias) continue;
            ext.orig_bytes += t.size_bytes;
            if (t.is_quant_aux) {
                ++ext.num_aux_tensors;
                ext.aux_bytes += t.size_bytes;
            } else {
                ext.params += t.params;
                ++ext.num_tensors;
                dtype_bytes[t.dtype] += t.size_bytes;
                if (ext.sample_names.size() < 3) {
                    ext.sample_names.push_back(t.name);
                }
            }
        }
        std::vector<std::pair<std::string, int64_t>> sorted_dt(dtype_bytes.begin(), dtype_bytes.end());
        std::sort(sorted_dt.begin(), sorted_dt.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
        for (size_t i = 0; i < sorted_dt.size() && i < 4; ++i) {
            ext.dtypes.push_back(sorted_dt[i].first);
        }
        if (ext.dtypes.empty()) {
            ext.orig_format = "\xE2\x80\x94";
        } else if (ext.dtypes.size() == 1) {
            ext.orig_format = ext.dtypes[0];
        } else if (ext.dtypes.size() == 2) {
            ext.orig_format = ext.dtypes[0] + "+" + ext.dtypes[1];
        } else {
            ext.orig_format = "mix(" + ext.dtypes[0] + ",+" + std::to_string(ext.dtypes.size() - 1) + ")";
        }
        st.groups.push_back(std::move(ext));
    }
}

void open_path(AppState& st, const fs::path& path) {
    try {
        CheckpointReport rep = load_checkpoint(path);
        st.report = std::move(rep);
        st.status_text = L"Loaded " + utf8_to_wide(path.filename().string());
        rebuild_groups(st);
        rebuild_rows(st);
        refresh_metrics(st);
    } catch (const std::exception& exc) {
        std::wstring msg = utf8_to_wide(exc.what());
        st.status_text = L"Error: " + msg;
        MessageBoxW(st.hwnd, msg.c_str(), L"LLM Explorer - Load Error", MB_ICONERROR | MB_OK);
        refresh_metrics(st);
    }
}

void open_mtp_path(AppState& st, const fs::path& path) {
    try {
        CheckpointReport rep = load_checkpoint(path);
        st.mtp_report = std::move(rep);
        // Auto-enable MTP if it was disabled so the loaded drafter shows up active immediately.
        if (!st.mtp_enabled) {
            st.mtp_enabled = true;
            st.mtp_tokens_per_step = 2;
            SendMessageW(st.cmb_mtp, CB_SETCURSEL, 1, 0);
        }
        st.status_text = L"Loaded MTP: " + utf8_to_wide(st.mtp_report->meta.name);
        rebuild_groups(st);
        rebuild_rows(st);
        refresh_metrics(st);
    } catch (const std::exception& exc) {
        std::wstring msg = utf8_to_wide(exc.what());
        st.status_text = L"MTP error: " + msg;
        MessageBoxW(st.hwnd, msg.c_str(), L"LLM Explorer - Load Error", MB_ICONERROR | MB_OK);
        refresh_metrics(st);
    }
}

void clear_mtp(AppState& st) {
    st.mtp_report.reset();
    st.status_text = L"Cleared external MTP";
    rebuild_groups(st);
    rebuild_rows(st);
    refresh_metrics(st);
}

void apply_threshold(AppState& st) {
    for (auto& g : st.groups) {
        size_t colon = g.key.find(':');
        std::string bkey = (colon == std::string::npos) ? g.key : g.key.substr(0, colon);
        if (bkey == "router" || bkey == "norms" ||
            (g.orig_bytes < st.bf16_threshold_bytes && bkey != "routed_experts")) {
            g.target_scheme = "BF16";
        }
    }
    refresh_metrics(st);
}

void toggle_mode(AppState& st) {
    st.grouping_mode = (st.grouping_mode == "component") ? "layer" : "component";
    if (st.report.has_value() || st.mtp_report.has_value()) {
        rebuild_groups(st);
        rebuild_rows(st);
    }
    refresh_metrics(st);
}

std::optional<fs::path> pick_checkpoint_file(HWND owner, const wchar_t* title) {
    wchar_t file_buf[MAX_PATH * 4]{};
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = owner;
    ofn.lpstrFilter = L"Checkpoints (*.safetensors;*.gguf)\0*.safetensors;*.gguf\0All Files (*.*)\0*.*\0";
    ofn.lpstrFile = file_buf;
    ofn.nMaxFile = static_cast<DWORD>(std::size(file_buf));
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_EXPLORER;
    ofn.lpstrTitle = title;
    if (GetOpenFileNameW(&ofn)) {
        return fs::path(file_buf);
    }
    return std::nullopt;
}

std::optional<fs::path> pick_checkpoint_folder(HWND owner, const wchar_t* title) {
    std::optional<fs::path> result;
    IFileDialog* pfd = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&pfd));
    if (SUCCEEDED(hr) && pfd) {
        DWORD opts = 0;
        pfd->GetOptions(&opts);
        pfd->SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
        pfd->SetTitle(title);
        if (SUCCEEDED(pfd->Show(owner))) {
            IShellItem* psi = nullptr;
            if (SUCCEEDED(pfd->GetResult(&psi)) && psi) {
                PWSTR pszPath = nullptr;
                if (SUCCEEDED(psi->GetDisplayName(SIGDN_FILESYSPATH, &pszPath)) && pszPath) {
                    result = fs::path(pszPath);
                    CoTaskMemFree(pszPath);
                }
                psi->Release();
            }
        }
        pfd->Release();
    }
    return result;
}

void show_model_menu(AppState& st) {
    HMENU menu = CreatePopupMenu();
    AppendMenuW(menu, MF_STRING, IDM_MODEL_FILE,   L"Model File (.safetensors / .gguf)\x2026");
    AppendMenuW(menu, MF_STRING, IDM_MODEL_FOLDER, L"Model Folder\x2026");
    RECT rc{};
    GetWindowRect(st.btn_select_model, &rc);
    TrackPopupMenu(menu, TPM_LEFTALIGN | TPM_TOPALIGN, rc.left, rc.bottom, 0, st.hwnd, nullptr);
    DestroyMenu(menu);
}

void show_mtp_menu(AppState& st) {
    HMENU menu = CreatePopupMenu();
    AppendMenuW(menu, MF_STRING, IDM_MTP_FILE,   L"MTP File (.safetensors / .gguf)\x2026");
    AppendMenuW(menu, MF_STRING, IDM_MTP_FOLDER, L"MTP Folder\x2026");
    if (st.mtp_report.has_value()) {
        AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(menu, MF_STRING, IDM_MTP_CLEAR, L"Clear External MTP");
    }
    RECT rc{};
    GetWindowRect(st.btn_select_mtp, &rc);
    TrackPopupMenu(menu, TPM_LEFTALIGN | TPM_TOPALIGN, rc.left, rc.bottom, 0, st.hwnd, nullptr);
    DestroyMenu(menu);
}

void export_profile_prompt(AppState& st) {
    if (!st.report.has_value()) {
        MessageBoxW(st.hwnd, L"Load a model checkpoint first before exporting a profile prompt.",
                    L"LLM Explorer", MB_ICONINFORMATION | MB_OK);
        return;
    }
    std::wstring default_name = utf8_to_wide(st.report->meta.name + "-profile-prompt.txt");
    wchar_t file_buf[MAX_PATH * 4]{};
    wcsncpy_s(file_buf, default_name.c_str(), _TRUNCATE);

    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = st.hwnd;
    ofn.lpstrFilter = L"Text Files (*.txt)\0*.txt\0Markdown Files (*.md)\0*.md\0All Files (*.*)\0*.*\0";
    ofn.lpstrFile = file_buf;
    ofn.nMaxFile = static_cast<DWORD>(std::size(file_buf));
    ofn.lpstrDefExt = L"txt";
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST;
    ofn.lpstrTitle = L"Export AI Profile Prompt";
    if (!GetSaveFileNameW(&ofn)) return;

    std::string text = build_profile_prompt_text(*st.report);
    std::ofstream ofs(fs::path(file_buf), std::ios::binary);
    if (!ofs) {
        MessageBoxW(st.hwnd, L"Failed to write prompt file.", L"LLM Explorer", MB_ICONERROR | MB_OK);
        return;
    }
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    ofs.close();
    st.status_text = L"Saved prompt: " + fs::path(file_buf).filename().wstring();
    refresh_metrics(st);
}

void load_profile_dialog(AppState& st) {
    wchar_t file_buf[MAX_PATH * 4]{};
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = st.hwnd;
    ofn.lpstrFilter = L"Profile JSON (*.json)\0*.json\0All Files (*.*)\0*.*\0";
    ofn.lpstrFile = file_buf;
    ofn.nMaxFile = static_cast<DWORD>(std::size(file_buf));
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_EXPLORER;
    ofn.lpstrTitle = L"Load Profile JSON";
    if (!GetOpenFileNameW(&ofn)) return;

    auto prof = load_category_profile(fs::path(file_buf));
    if (!prof.has_value()) {
        MessageBoxW(st.hwnd, L"Could not parse profile JSON (expected a \"rules\" array with \"key\" and \"match\").",
                    L"LLM Explorer - Profile Error", MB_ICONERROR | MB_OK);
        return;
    }
    st.active_profile = std::move(prof);
    st.status_text = L"Loaded profile: " + utf8_to_wide(st.active_profile->name);
    rebuild_groups(st);
    rebuild_rows(st);
    refresh_metrics(st);
}

void update_hw_speed_label(HWND dlg, const AppState& st) {
    HWND lbl = GetDlgItem(dlg, IDC_HW_LBL_SPEED);
    if (!lbl) return;
    double eff = compute_effective_pcie_gbps(st.pcie_gen_idx, st.pcie_lanes_idx);
    size_t gi = std::min(st.pcie_gen_idx, std::size(kPcieGens) - 1);
    size_t li = std::min(st.pcie_lanes_idx, std::size(kPcieLanes) - 1);
    double theo = kPcieGens[gi].x16_theoretical_gbps * (static_cast<double>(kPcieLanes[li]) / 16.0);
    wchar_t buf[128]{};
    swprintf_s(buf, L"Effective link: ~%.1f GB/s  (raw max %.1f GB/s)", eff, theo);
    SetWindowTextW(lbl, buf);
}

LRESULT CALLBACK HardwareDlgProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    auto* st = reinterpret_cast<AppState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    switch (msg) {
        case WM_NCCREATE: {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
            return DefWindowProcW(hwnd, msg, wp, lp);
        }
        case WM_CREATE: {
            if (!st) return -1;
            BOOL dark = TRUE;
            DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, &dark, sizeof(dark));

            HINSTANCE hi = GetModuleHandleW(nullptr);
            auto mk = [&](const wchar_t* cls, const wchar_t* txt, DWORD style, int x, int y, int w, int h, int id) -> HWND {
                HWND ctl = CreateWindowExW(
                    0, cls, txt, WS_CHILD | WS_VISIBLE | style,
                    s(hwnd, x), s(hwnd, y), s(hwnd, w), s(hwnd, h),
                    hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), hi, nullptr);
                SendMessageW(ctl, WM_SETFONT, reinterpret_cast<WPARAM>(st->font_ui), FALSE);
                return ctl;
            };

            mk(L"STATIC", L"GPU:", SS_LEFT, 20, 22, 108, 20, 0);
            HWND cmb_gpu = mk(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 136, 18, 232, 240, IDC_HW_CMB_GPU);
            SetWindowTheme(cmb_gpu, L"DarkMode_CFD", nullptr);
            for (const auto& gp : kGpuPresets) {
                SendMessageW(cmb_gpu, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(gp.label));
            }
            SendMessageW(cmb_gpu, CB_SETCURSEL, st->vram_idx, 0);

            mk(L"STATIC", L"VRAM (GB):", SS_LEFT, 20, 58, 108, 20, 0);
            int init_vram = (st->vram_idx >= kGpuCustomIdx) ? st->custom_vram_gb : kGpuPresets[st->vram_idx].vram_gb;
            HWND edt_vram = mk(L"EDIT", std::to_wstring(init_vram).c_str(),
                               ES_NUMBER | ES_RIGHT | WS_TABSTOP | WS_BORDER, 136, 54, 90, 24, IDC_HW_EDT_VRAM);
            EnableWindow(edt_vram, st->vram_idx >= kGpuCustomIdx);

            mk(L"STATIC", L"System RAM (GB):", SS_LEFT, 20, 94, 108, 20, 0);
            mk(L"EDIT", std::to_wstring(st->system_ram_gb).c_str(),
               ES_NUMBER | ES_RIGHT | WS_TABSTOP | WS_BORDER, 136, 90, 90, 24, IDC_HW_EDT_RAM);

            mk(L"STATIC", L"PCIe Gen:", SS_LEFT, 20, 134, 108, 20, 0);
            HWND cmb_gen = mk(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 136, 130, 232, 200, IDC_HW_CMB_GEN);
            SetWindowTheme(cmb_gen, L"DarkMode_CFD", nullptr);
            for (const auto& g : kPcieGens) {
                SendMessageW(cmb_gen, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(g.label));
            }
            SendMessageW(cmb_gen, CB_SETCURSEL, st->pcie_gen_idx, 0);

            mk(L"STATIC", L"PCIe Lanes:", SS_LEFT, 20, 172, 108, 20, 0);
            HWND cmb_lanes = mk(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 136, 168, 232, 200, IDC_HW_CMB_LANES);
            SetWindowTheme(cmb_lanes, L"DarkMode_CFD", nullptr);
            for (int lane : kPcieLanes) {
                std::wstring w = L"x" + std::to_wstring(lane);
                SendMessageW(cmb_lanes, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(w.c_str()));
            }
            SendMessageW(cmb_lanes, CB_SETCURSEL, st->pcie_lanes_idx, 0);

            mk(L"STATIC", L"", SS_LEFT, 20, 208, 348, 22, IDC_HW_LBL_SPEED);
            update_hw_speed_label(hwnd, *st);

            mk(L"BUTTON", L"Done", BS_OWNERDRAW | WS_TABSTOP, 278, 240, 90, 28, IDC_HW_BTN_DONE);
            return 0;
        }
        case WM_DRAWITEM: {
            if (st) {
                auto* dis = reinterpret_cast<DRAWITEMSTRUCT*>(lp);
                if (dis->CtlType == ODT_BUTTON) {
                    draw_dark_button(dis, st->font_ui, dis->CtlID == IDC_HW_BTN_DONE);
                    return TRUE;
                }
            }
            break;
        }
        case WM_CTLCOLORSTATIC: {
            if (st) {
                HDC hdc = reinterpret_cast<HDC>(wp);
                SetBkMode(hdc, TRANSPARENT);
                bool is_speed = (GetDlgCtrlID(reinterpret_cast<HWND>(lp)) == IDC_HW_LBL_SPEED);
                SetTextColor(hdc, is_speed ? theme::CYAN : theme::TEXT);
                return reinterpret_cast<LRESULT>(st->br_panel);
            }
            break;
        }
        case WM_CTLCOLORLISTBOX:
        case WM_CTLCOLOREDIT: {
            if (st) {
                HDC hdc = reinterpret_cast<HDC>(wp);
                SetBkColor(hdc, theme::PANEL);
                SetTextColor(hdc, theme::TEXT);
                return reinterpret_cast<LRESULT>(st->br_panel);
            }
            break;
        }
        case WM_ERASEBKGND: {
            if (st) {
                RECT rc{};
                GetClientRect(hwnd, &rc);
                FillRect(reinterpret_cast<HDC>(wp), &rc, st->br_panel);
                return 1;
            }
            break;
        }
        case WM_COMMAND: {
            if (!st) break;
            int id = LOWORD(wp);
            int code = HIWORD(wp);
            if (id == IDC_HW_CMB_GPU && code == CBN_SELCHANGE) {
                int sel = static_cast<int>(SendMessageW(reinterpret_cast<HWND>(lp), CB_GETCURSEL, 0, 0));
                if (sel >= 0 && static_cast<size_t>(sel) < std::size(kGpuPresets)) {
                    st->vram_idx = static_cast<size_t>(sel);
                    HWND edt = GetDlgItem(hwnd, IDC_HW_EDT_VRAM);
                    bool is_custom = (st->vram_idx >= kGpuCustomIdx);
                    if (edt) {
                        int display_gb = is_custom ? st->custom_vram_gb : kGpuPresets[st->vram_idx].vram_gb;
                        SetWindowTextW(edt, std::to_wstring(display_gb).c_str());
                        EnableWindow(edt, is_custom);
                    }
                    refresh_metrics(*st);
                }
            } else if (id == IDC_HW_EDT_VRAM && code == EN_CHANGE) {
                if (st->vram_idx >= kGpuCustomIdx) {
                    wchar_t buf[32]{};
                    GetWindowTextW(reinterpret_cast<HWND>(lp), buf, static_cast<int>(std::size(buf)));
                    int val = _wtoi(buf);
                    if (val >= 1) {
                        st->custom_vram_gb = val;
                        refresh_metrics(*st);
                    }
                }
            } else if (id == IDC_HW_EDT_RAM && code == EN_CHANGE) {
                wchar_t buf[32]{};
                GetWindowTextW(reinterpret_cast<HWND>(lp), buf, static_cast<int>(std::size(buf)));
                int val = _wtoi(buf);
                if (val >= 1) {
                    st->system_ram_gb = val;
                    refresh_metrics(*st);
                }
            } else if (id == IDC_HW_CMB_GEN && code == CBN_SELCHANGE) {
                int sel = static_cast<int>(SendMessageW(reinterpret_cast<HWND>(lp), CB_GETCURSEL, 0, 0));
                if (sel >= 0) {
                    st->pcie_gen_idx = static_cast<size_t>(sel);
                    update_hw_speed_label(hwnd, *st);
                    refresh_metrics(*st);
                }
            } else if (id == IDC_HW_CMB_LANES && code == CBN_SELCHANGE) {
                int sel = static_cast<int>(SendMessageW(reinterpret_cast<HWND>(lp), CB_GETCURSEL, 0, 0));
                if (sel >= 0) {
                    st->pcie_lanes_idx = static_cast<size_t>(sel);
                    update_hw_speed_label(hwnd, *st);
                    refresh_metrics(*st);
                }
            } else if (id == IDC_HW_BTN_DONE && code == BN_CLICKED) {
                DestroyWindow(hwnd);
            }
            return 0;
        }
        case WM_CLOSE:
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            if (st && st->hwnd) {
                EnableWindow(st->hwnd, TRUE);
                SetForegroundWindow(st->hwnd);
            }
            return 0;
        default:
            break;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

void open_hardware_dialog(AppState& st) {
    static bool registered = false;
    HINSTANCE hi = GetModuleHandleW(nullptr);
    if (!registered) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = HardwareDlgProc;
        wc.hInstance = hi;
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.lpszClassName = L"LlmExplorerHardwareDlg";
        RegisterClassExW(&wc);
        registered = true;
    }

    int dw = s(st.hwnd, 404);
    int dh = s(st.hwnd, 322);
    RECT pr{};
    GetWindowRect(st.hwnd, &pr);
    int px = pr.left + ((pr.right - pr.left) - dw) / 2;
    int py = pr.top + ((pr.bottom - pr.top) - dh) / 2;

    HWND dlg = CreateWindowExW(
        WS_EX_DLGMODALFRAME,
        L"LlmExplorerHardwareDlg",
        L"Hardware",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU,
        px, py, dw, dh,
        st.hwnd, nullptr, hi, &st);
    if (!dlg) return;

    EnableWindow(st.hwnd, FALSE);
    ShowWindow(dlg, SW_SHOW);
    UpdateWindow(dlg);

    MSG msg{};
    while (IsWindow(dlg) && GetMessageW(&msg, nullptr, 0, 0) > 0) {
        if (msg.message == WM_KEYDOWN && msg.wParam == VK_ESCAPE) {
            DestroyWindow(dlg);
            continue;
        }
        if (!IsDialogMessageW(dlg, &msg)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

LRESULT CALLBACK AppInfoDlgProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    auto* st = reinterpret_cast<AppState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    switch (msg) {
        case WM_NCCREATE: {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
            return DefWindowProcW(hwnd, msg, wp, lp);
        }
        case WM_CREATE: {
            if (!st) return -1;
            BOOL dark = TRUE;
            DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, &dark, sizeof(dark));

            HINSTANCE hi = GetModuleHandleW(nullptr);
            RECT rc{};
            GetClientRect(hwnd, &rc);
            int btn_w = s(hwnd, 90);
            int btn_h = s(hwnd, 28);
            HWND btn = CreateWindowExW(
                0, L"BUTTON", L"Close",
                WS_CHILD | WS_VISIBLE | BS_OWNERDRAW | WS_TABSTOP,
                rc.right - btn_w - s(hwnd, 20), rc.bottom - btn_h - s(hwnd, 16),
                btn_w, btn_h, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_HW_BTN_DONE)), hi, nullptr);
            SendMessageW(btn, WM_SETFONT, reinterpret_cast<WPARAM>(st->font_ui), FALSE);
            return 0;
        }
        case WM_PAINT: {
            if (!st) break;
            PAINTSTRUCT ps{};
            HDC hdc = BeginPaint(hwnd, &ps);
            RECT rc{};
            GetClientRect(hwnd, &rc);
            FillRect(hdc, &rc, st->br_panel);
            SetBkMode(hdc, TRANSPARENT);

            int pad_x = s(hwnd, 22);
            int max_w = rc.right - pad_x * 2;
            int y = s(hwnd, 18);

            SelectObject(hdc, st->font_bold);
            SetTextColor(hdc, RGB(255, 255, 255));
            std::wstring hdr = L"LLM Explorer \x2014 Estimation Assumptions";
            TextOutW(hdc, pad_x, y, hdr.c_str(), static_cast<int>(hdr.size()));
            y += s(hwnd, 26);

            HPEN pen = CreatePen(PS_SOLID, 1, theme::BORDER);
            HGDIOBJ old_pen = SelectObject(hdc, pen);
            MoveToEx(hdc, pad_x, y, nullptr);
            LineTo(hdc, rc.right - pad_x, y);
            SelectObject(hdc, old_pen);
            DeleteObject(pen);
            y += s(hwnd, 14);

            struct Bullet { const wchar_t* title; const wchar_t* body; };
            const Bullet items[] = {
                {
                    L"Zero-Load Inspection",
                    L"Only .safetensors and .gguf headers are read. Model weights are never allocated in VRAM or System RAM."
                },
                {
                    L"OS & Runtime Overhead Not Included",
                    L"VRAM and System RAM totals count model weights and metadata only. Memory used by Windows, browsers/drivers, CUDA contexts, compute buffers, scratchpads, and the KV cache are NOT subtracted from capacity."
                },
                {
                    L"MTP (100% Acceptance Assumed)",
                    L"Speculative decoding assumes 100% draft token acceptance. Offloaded MTP weights stream once per decode pass, while offloaded MoE experts expand by the unique-expert union 1 - (1 - K/E)^N. With <100% real acceptance, rejected draft tokens still trigger extra PCIe transfers."
                },
                {
                    L"PCIe Bandwidth Floors",
                    L"Estimates use effective unidirectional H2D payload throughput (~80% of raw link max) and assume no VRAM expert cache and no overlap with compute or kernel launch overhead."
                },
                {
                    L"Prefill Batch Curve",
                    L"Uses a uniform coupon-collector hit rate for B \x2264 256, and assumes 100% of routed experts are touched per batch for B > 256."
                },
            };

            for (const auto& it : items) {
                SelectObject(hdc, st->font_bold);
                SetTextColor(hdc, theme::CYAN);
                RECT tr{pad_x, y, pad_x + max_w, y + s(hwnd, 20)};
                DrawTextW(hdc, it.title, -1, &tr, DT_LEFT | DT_SINGLELINE);
                y += s(hwnd, 19);

                SelectObject(hdc, st->font_ui);
                SetTextColor(hdc, theme::TEXT);
                RECT br{pad_x, y, pad_x + max_w, rc.bottom};
                int h = DrawTextW(hdc, it.body, -1, &br, DT_LEFT | DT_WORDBREAK | DT_CALCRECT);
                br.right = pad_x + max_w;
                br.bottom = y + h;
                DrawTextW(hdc, it.body, -1, &br, DT_LEFT | DT_WORDBREAK);
                y += h + s(hwnd, 14);
            }

            EndPaint(hwnd, &ps);
            return 0;
        }
        case WM_ERASEBKGND:
            return 1;
        case WM_DRAWITEM: {
            if (st) {
                auto* dis = reinterpret_cast<DRAWITEMSTRUCT*>(lp);
                if (dis->CtlType == ODT_BUTTON) {
                    draw_dark_button(dis, st->font_ui, true);
                    return TRUE;
                }
            }
            break;
        }
        case WM_COMMAND:
            if (LOWORD(wp) == IDC_HW_BTN_DONE && HIWORD(wp) == BN_CLICKED) {
                DestroyWindow(hwnd);
                return 0;
            }
            break;
        case WM_CLOSE:
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            if (st && st->hwnd) {
                EnableWindow(st->hwnd, TRUE);
                SetForegroundWindow(st->hwnd);
            }
            return 0;
        default:
            break;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

void open_app_info_dialog(AppState& st) {
    static bool registered = false;
    HINSTANCE hi = GetModuleHandleW(nullptr);
    if (!registered) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = AppInfoDlgProc;
        wc.hInstance = hi;
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.lpszClassName = L"LlmExplorerAppInfoDlg";
        RegisterClassExW(&wc);
        registered = true;
    }

    int dw = s(st.hwnd, 620);
    int dh = s(st.hwnd, 472);
    RECT pr{};
    GetWindowRect(st.hwnd, &pr);
    int px = pr.left + ((pr.right - pr.left) - dw) / 2;
    int py = pr.top + ((pr.bottom - pr.top) - dh) / 2;

    HWND dlg = CreateWindowExW(
        WS_EX_DLGMODALFRAME,
        L"LlmExplorerAppInfoDlg",
        L"App Info",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU,
        px, py, dw, dh,
        st.hwnd, nullptr, hi, &st);
    if (!dlg) return;

    EnableWindow(st.hwnd, FALSE);
    ShowWindow(dlg, SW_SHOW);
    UpdateWindow(dlg);

    MSG msg{};
    while (IsWindow(dlg) && GetMessageW(&msg, nullptr, 0, 0) > 0) {
        if (msg.message == WM_KEYDOWN && msg.wParam == VK_ESCAPE) {
            DestroyWindow(dlg);
            continue;
        }
        if (!IsDialogMessageW(dlg, &msg)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

void show_profile_menu(AppState& st) {
    HMENU menu = CreatePopupMenu();
    AppendMenuW(menu, MF_STRING, IDM_PROF_LOAD, L"Load Profile\x2026");
    AppendMenuW(menu, st.report.has_value() ? MF_STRING : (MF_STRING | MF_GRAYED),
                IDM_PROF_EXPORT, L"Export AI Prompt (.txt)\x2026");
    if (st.active_profile.has_value()) {
        AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(menu, MF_STRING, IDM_PROF_CLEAR, L"Clear Profile (Use Auto)");
    }
    RECT rc{};
    GetWindowRect(st.btn_profile, &rc);
    TrackPopupMenu(menu, TPM_LEFTALIGN | TPM_TOPALIGN, rc.left, rc.bottom, 0, st.hwnd, nullptr);
    DestroyMenu(menu);
}

void layout_main(AppState& st) {
    RECT rc{};
    GetClientRect(st.hwnd, &rc);
    int W = rc.right - rc.left;
    int H = rc.bottom - rc.top;
    int pad = s(st.hwnd, 10);
    int gap = s(st.hwnd, 8);

    int meta_h = s(st.hwnd, 56);
    int ctrl_h = s(st.hwnd, 26);
    int drop_h = s(st.hwnd, 220);
    int sum_h  = s(st.hwnd, 134);
    int stat_h = s(st.hwnd, 22);

    int y = pad;
    MoveWindow(st.meta_box, pad, y, W - pad * 2, meta_h, TRUE);
    y += meta_h + gap;

    int x = pad;
    MoveWindow(st.btn_select_model, x, y, s(st.hwnd, 102), ctrl_h, TRUE); x += s(st.hwnd, 102) + gap;
    MoveWindow(st.btn_select_mtp,   x, y, s(st.hwnd, 90),  ctrl_h, TRUE); x += s(st.hwnd, 90)  + gap;
    MoveWindow(st.btn_profile,      x, y, s(st.hwnd, 76),  ctrl_h, TRUE); x += s(st.hwnd, 76)  + gap;
    MoveWindow(st.btn_hardware,     x, y, s(st.hwnd, 88),  ctrl_h, TRUE); x += s(st.hwnd, 88)  + gap * 2;
    MoveWindow(st.lbl_batch,        x, y + s(st.hwnd, 4), s(st.hwnd, 66), ctrl_h - s(st.hwnd, 4), TRUE); x += s(st.hwnd, 66) + s(st.hwnd, 4);
    MoveWindow(st.edt_batch,        x, y + s(st.hwnd, 1), s(st.hwnd, 62), ctrl_h - s(st.hwnd, 2), TRUE); x += s(st.hwnd, 62) + gap * 2;
    MoveWindow(st.cmb_mtp,          x, y, s(st.hwnd, 174), drop_h, TRUE); x += s(st.hwnd, 174) + gap * 2;
    MoveWindow(st.btn_app_info,     x, y, s(st.hwnd, 76),  ctrl_h, TRUE);
    y += ctrl_h + gap;

    int stat_y = H - stat_h;
    int sum_y  = stat_y - pad - sum_h;
    int list_h = std::max(s(st.hwnd, 80), sum_y - gap - y);
    hide_cell_editor(st);
    MoveWindow(st.list_view, pad, y, W - pad * 2, list_h, TRUE);
    autosize_comp_column(st);
    MoveWindow(st.summary_panel, pad, sum_y, W - pad * 2, sum_h, TRUE);
    MoveWindow(st.status_bar, 0, stat_y, W, stat_h, TRUE);

    InvalidateRect(st.summary_panel, nullptr, TRUE);
    InvalidateRect(st.meta_box, nullptr, TRUE);
}

void paint_meta_box(AppState& st, HWND hwnd, HDC hdc) {
    RECT rc{};
    GetClientRect(hwnd, &rc);
    FillRect(hdc, &rc, st.br_panel);
    HPEN pen = CreatePen(PS_SOLID, 1, theme::BORDER);
    HGDIOBJ old_pen = SelectObject(hdc, pen);
    HGDIOBJ old_br = SelectObject(hdc, GetStockObject(NULL_BRUSH));
    Rectangle(hdc, rc.left, rc.top, rc.right, rc.bottom);
    SelectObject(hdc, old_br);
    SelectObject(hdc, old_pen);
    DeleteObject(pen);

    SetBkMode(hdc, TRANSPARENT);
    int pad_x = s(st.hwnd, 12);
    int y1 = s(st.hwnd, 8);
    int y2 = s(st.hwnd, 30);

    if (!st.report.has_value()) {
        SelectObject(hdc, st.font_bold);
        SetTextColor(hdc, theme::TEXT);
        std::wstring l1 = L"LLM Explorer \x2014 Zero-Load Checkpoint Auditor & PCIe Streaming Simulator";
        TextOutW(hdc, pad_x, y1, l1.c_str(), static_cast<int>(l1.size()));
        SelectObject(hdc, st.font_ui);
        SetTextColor(hdc, theme::TEXT_MUTED);
        std::wstring l2 = L"Click \"Select Model\x2026\" (or drag & drop a .safetensors / .gguf checkpoint). Use \"Select MTP\x2026\" for separate drafters.";
        TextOutW(hdc, pad_x, y2, l2.c_str(), static_cast<int>(l2.size()));
        return;
    }

    const auto& meta = st.report->meta;
    std::string moe_text = meta.is_moe()
        ? ("MoE " + std::to_string(*meta.num_experts_per_tok) + "/" + std::to_string(*meta.num_experts))
        : "dense / non-MoE";
    std::string fmt_up = meta.format;
    std::transform(fmt_up.begin(), fmt_up.end(), fmt_up.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });

    std::string line1 = meta.name + "  \xC2\xB7  " + fmt_up + "  \xC2\xB7  arch: " + meta.architecture +
                        "  \xC2\xB7  " + moe_text + "  \xC2\xB7  " + std::to_string(meta.shard_count) +
                        " shard(s)  \xC2\xB7  " + format_bytes(static_cast<double>(st.report->total_bytes())) +
                        " on disk  \xC2\xB7  " + format_params(st.report->total_params()) + " params";
    if (meta.is_prequantized) {
        line1 += "  \xC2\xB7  pre-quant: " + meta.quant_method.value_or("yes");
    }
    if (meta.tie_word_embeddings) {
        line1 += "  \xC2\xB7  tied-emb";
    }

    std::string line2 = "profile: " + (st.active_profile.has_value() ? st.active_profile->name : "Auto") +
                        "  \xC2\xB7  " +
                        ((st.prefill_batch_size > PREFILL_FULL_EXPERT_THRESHOLD)
                            ? ("B > " + std::to_string(PREFILL_FULL_EXPERT_THRESHOLD) + ": 100% experts/batch assumed")
                            : ("B \xE2\x89\xA4 " + std::to_string(PREFILL_FULL_EXPERT_THRESHOLD) + ": uniform hit-rate curve"));
    if (st.mtp_enabled) {
        line2 += "  \xC2\xB7  MTP assumes 100% draft tokens accepted";
        if (st.mtp_report.has_value()) {
            line2 += " (ext: " + st.mtp_report->meta.name + ")";
        } else if (!has_mtp_group(st)) {
            line2 += " (no mtp/draft tensors detected)";
        }
    } else if (st.mtp_report.has_value()) {
        line2 += "  \xC2\xB7  ext MTP loaded (off): " + st.mtp_report->meta.name;
    }
    if (!meta.warnings.empty()) {
        line2 += "  \xC2\xB7  Warning: " + meta.warnings[0];
    }

    SelectObject(hdc, st.font_bold);
    SetTextColor(hdc, theme::TEXT);
    std::wstring w1 = utf8_to_wide(line1);
    RECT r1{pad_x, y1, rc.right - pad_x, y2};
    DrawTextW(hdc, w1.c_str(), static_cast<int>(w1.size()), &r1, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

    SelectObject(hdc, st.font_ui);
    SetTextColor(hdc, meta.warnings.empty() ? theme::TEXT_MUTED : theme::WARN);
    std::wstring w2 = utf8_to_wide(line2);
    RECT r2{pad_x, y2, rc.right - pad_x, rc.bottom - s(st.hwnd, 6)};
    DrawTextW(hdc, w2.c_str(), static_cast<int>(w2.size()), &r2, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
}

void paint_grid_header(AppState& st, HWND hwnd, HDC hdc) {
    RECT rc{};
    GetClientRect(hwnd, &rc);
    HBRUSH br = CreateSolidBrush(theme::HEADER);
    FillRect(hdc, &rc, br);
    DeleteObject(br);

    ColLayout c = compute_cols(st.hwnd, rc.right - rc.left);
    SetBkMode(hdc, TRANSPARENT);
    SetTextColor(hdc, theme::TEXT);
    SelectObject(hdc, st.font_bold);

    auto draw_col = [&](const wchar_t* text, int x, int w, UINT align) {
        RECT cr{x, rc.top, x + w, rc.bottom};
        DrawTextW(hdc, text, -1, &cr, align | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    };

    draw_col(L"Component",     c.comp_x,   c.comp_w,   DT_LEFT);
    draw_col(L"Params",        c.params_x, c.params_w, DT_RIGHT);
    draw_col(L"Orig",          c.orig_x,   c.orig_w,   DT_RIGHT);
    draw_col(L"Orig DType/GS", c.dtype_x,  c.dtype_w,  DT_LEFT);
    draw_col(L"Target",        c.quant_x,  c.quant_w,  DT_LEFT);
    draw_col(L"Group Sz",      c.gs_x,     c.gs_w,     DT_LEFT);
    draw_col(L"Size",          c.size_x,   c.size_w,   DT_RIGHT);
    draw_col(L"Saved",         c.saved_x,  c.saved_w,  DT_RIGHT);
    draw_col(L"Place",         c.place_x,  c.place_w,  DT_CENTER);
    draw_col(L"Info",          c.info_x,   c.info_w,   DT_CENTER);

    HPEN pen = CreatePen(PS_SOLID, 1, theme::BORDER);
    HGDIOBJ old_pen = SelectObject(hdc, pen);
    MoveToEx(hdc, rc.left, rc.top, nullptr);
    LineTo(hdc, rc.right, rc.top);
    MoveToEx(hdc, rc.left, rc.top, nullptr);
    LineTo(hdc, rc.left, rc.bottom);
    MoveToEx(hdc, rc.right - 1, rc.top, nullptr);
    LineTo(hdc, rc.right - 1, rc.bottom);
    MoveToEx(hdc, rc.left, rc.bottom - 1, nullptr);
    LineTo(hdc, rc.right, rc.bottom - 1);
    SelectObject(hdc, old_pen);
    DeleteObject(pen);
}

void paint_summary_panel(AppState& st, HWND hwnd, HDC hdc) {
    RECT rc{};
    GetClientRect(hwnd, &rc);
    FillRect(hdc, &rc, st.br_panel);
    HPEN pen = CreatePen(PS_SOLID, 1, theme::BORDER);
    HGDIOBJ old_pen = SelectObject(hdc, pen);
    HGDIOBJ old_br = SelectObject(hdc, GetStockObject(NULL_BRUSH));
    Rectangle(hdc, rc.left, rc.top, rc.right, rc.bottom);
    SelectObject(hdc, old_br);
    SelectObject(hdc, old_pen);
    DeleteObject(pen);

    SetBkMode(hdc, TRANSPARENT);
    int pad_x = s(st.hwnd, 12);

    if (!st.last_plan.has_value()) {
        SelectObject(hdc, st.font_ui);
        SetTextColor(hdc, theme::TEXT_MUTED);
        std::wstring msg = L"VRAM usage, KV headroom, and decode/prefill PCIe streaming estimates appear here once a checkpoint is loaded.";
        RECT mr{pad_x, rc.top, rc.right - pad_x, rc.bottom};
        DrawTextW(hdc, msg.c_str(), static_cast<int>(msg.size()), &mr, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        return;
    }

    const auto& plan = *st.last_plan;
    const auto& meta = st.report->meta;

    // Line 1: VRAM bar + KV headroom
    int y = s(st.hwnd, 12);
    SelectObject(hdc, st.font_bold);
    SetTextColor(hdc, theme::TEXT);
    std::wstring vram_lbl = L"VRAM Used: " + utf8_to_wide(format_bytes(static_cast<double>(plan.vram_used_bytes))) +
                            L" / " + utf8_to_wide(format_bytes(static_cast<double>(plan.vram_capacity_bytes)));
    SIZE sz{};
    GetTextExtentPoint32W(hdc, vram_lbl.c_str(), static_cast<int>(vram_lbl.size()), &sz);
    TextOutW(hdc, pad_x, y, vram_lbl.c_str(), static_cast<int>(vram_lbl.size()));

    int bar_x = pad_x + sz.cx + s(st.hwnd, 14);
    int bar_w = s(st.hwnd, 240);
    int bar_h = s(st.hwnd, 16);
    int bar_y = y + (sz.cy - bar_h) / 2;
    RECT bar_bg{bar_x, bar_y, bar_x + bar_w, bar_y + bar_h};
    HBRUSH br_track = CreateSolidBrush(theme::TRACK);
    FillRect(hdc, &bar_bg, br_track);
    DeleteObject(br_track);

    double ratio = (plan.vram_capacity_bytes > 0)
        ? std::max(0.0, static_cast<double>(plan.vram_used_bytes) / static_cast<double>(plan.vram_capacity_bytes))
        : 0.0;
    double fill_ratio = std::min(1.0, ratio);
    COLORREF fill_color = (plan.kv_headroom_bytes < 0) ? theme::ERR
                        : (ratio > 0.85)               ? theme::WARN
                        :                                theme::OK;
    RECT bar_fg{bar_x, bar_y, bar_x + static_cast<int>(std::llround(bar_w * fill_ratio)), bar_y + bar_h};
    HBRUSH br_fill = CreateSolidBrush(fill_color);
    FillRect(hdc, &bar_fg, br_fill);
    DeleteObject(br_fill);

    char pct_buf[32];
    std::snprintf(pct_buf, sizeof(pct_buf), "%.1f%%", ratio * 100.0);
    std::wstring pct_w = utf8_to_wide(pct_buf);
    int info_x = bar_x + bar_w + s(st.hwnd, 10);
    SelectObject(hdc, st.font_ui);
    SetTextColor(hdc, theme::TEXT_MUTED);
    TextOutW(hdc, info_x, y, pct_w.c_str(), static_cast<int>(pct_w.size()));

    SIZE psz{};
    GetTextExtentPoint32W(hdc, pct_w.c_str(), static_cast<int>(pct_w.size()), &psz);
    int kv_x = info_x + psz.cx + s(st.hwnd, 18);
    SelectObject(hdc, st.font_bold);
    SetTextColor(hdc, (plan.kv_headroom_bytes >= 0) ? theme::OK : theme::ERR);
    std::wstring kv_w = L"KV Headroom: " + utf8_to_wide(format_bytes(static_cast<double>(plan.kv_headroom_bytes)));
    TextOutW(hdc, kv_x, y, kv_w.c_str(), static_cast<int>(kv_w.size()));

    // Line 2: System RAM bar + headroom / offloaded list
    y += s(st.hwnd, 26);
    int64_t ram_cap = current_ram_capacity_bytes(st);
    int64_t ram_headroom = ram_cap - plan.ram_used_bytes;
    SelectObject(hdc, st.font_bold);
    SetTextColor(hdc, theme::TEXT);
    std::wstring ram_lbl = L"System RAM: " + utf8_to_wide(format_bytes(static_cast<double>(plan.ram_used_bytes))) +
                           L" / " + utf8_to_wide(format_bytes(static_cast<double>(ram_cap)));
    SIZE rsz{};
    GetTextExtentPoint32W(hdc, ram_lbl.c_str(), static_cast<int>(ram_lbl.size()), &rsz);
    TextOutW(hdc, pad_x, y, ram_lbl.c_str(), static_cast<int>(ram_lbl.size()));

    int rbar_x = std::max<int>(bar_x, pad_x + static_cast<int>(rsz.cx) + s(st.hwnd, 14));
    int rbar_y = y + (rsz.cy - bar_h) / 2;
    RECT rbar_bg{rbar_x, rbar_y, rbar_x + bar_w, rbar_y + bar_h};
    HBRUSH br_rtrack = CreateSolidBrush(theme::TRACK);
    FillRect(hdc, &rbar_bg, br_rtrack);
    DeleteObject(br_rtrack);

    double rratio = (ram_cap > 0)
        ? std::max(0.0, static_cast<double>(plan.ram_used_bytes) / static_cast<double>(ram_cap))
        : 0.0;
    double rfill_ratio = std::min(1.0, rratio);
    COLORREF rfill_color = (ram_headroom < 0) ? theme::ERR
                         : (rratio > 0.85)    ? theme::WARN
                         : (plan.ram_used_bytes > 0) ? theme::CYAN
                         :                      theme::OK;
    RECT rbar_fg{rbar_x, rbar_y, rbar_x + static_cast<int>(std::llround(bar_w * rfill_ratio)), rbar_y + bar_h};
    HBRUSH br_rfill = CreateSolidBrush(rfill_color);
    FillRect(hdc, &rbar_fg, br_rfill);
    DeleteObject(br_rfill);

    char rpct_buf[32];
    std::snprintf(rpct_buf, sizeof(rpct_buf), "%.1f%%", rratio * 100.0);
    std::wstring rpct_w = utf8_to_wide(rpct_buf);
    int rinfo_x = rbar_x + bar_w + s(st.hwnd, 10);
    SelectObject(hdc, st.font_ui);
    SetTextColor(hdc, theme::TEXT_MUTED);
    TextOutW(hdc, rinfo_x, y, rpct_w.c_str(), static_cast<int>(rpct_w.size()));

    SIZE rpsz{};
    GetTextExtentPoint32W(hdc, rpct_w.c_str(), static_cast<int>(rpct_w.size()), &rpsz);
    int rhr_x = rinfo_x + rpsz.cx + s(st.hwnd, 18);
    SelectObject(hdc, st.font_bold);
    SetTextColor(hdc, (ram_headroom >= 0) ? theme::CYAN : theme::ERR);
    std::string rhr_str = "Free: " + format_bytes(static_cast<double>(ram_headroom));
    if (plan.ram_used_bytes > 0 && !plan.offloaded_groups.empty()) {
        std::string off;
        for (size_t i = 0; i < plan.offloaded_groups.size() && i < 3; ++i) {
            if (!off.empty()) off += ", ";
            off += plan.offloaded_groups[i];
        }
        if (plan.offloaded_groups.size() > 3) off += ", \xE2\x80\xA6";
        rhr_str += "  (" + off + ")";
    }
    std::wstring rhr_w = utf8_to_wide(rhr_str);
    TextOutW(hdc, rhr_x, y, rhr_w.c_str(), static_cast<int>(rhr_w.size()));

    // Line 3: Decode stream
    y += s(st.hwnd, 28);
    SelectObject(hdc, st.font_mono);
    SetTextColor(hdc, theme::TEXT);
    std::string dec_line;
    if (plan.decode_stream.has_value()) {
        const auto& d = *plan.decode_stream;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.1f GB/s", d.pcie_gbps);
        if (d.mtp_tokens_per_step > 1) {
            std::string mtp_extra = d.mtp_ram_bytes > 0
                ? (" incl. " + format_bytes(static_cast<double>(d.mtp_ram_bytes)) + " MTP once/pass")
                : "";
            dec_line = "Decode (MTP " + std::to_string(d.mtp_tokens_per_step) + " tok/pass, 100% acc.):  " +
                       format_bytes(d.bytes_per_batch) + "/pass" + mtp_extra + " (" +
                       format_bytes(d.bytes_per_token) + "/tok)  ->  ~" +
                       format_duration(d.seconds_per_batch) + "/pass (~" +
                       format_duration(d.seconds_per_token) + "/tok @ " + buf + ")";
        } else {
            dec_line = "Decode  (B=1):  " + format_bytes(d.bytes_per_token) + "/tok  ->  ~" +
                       format_duration(d.seconds_per_token) + " PCIe floor (@ " + buf + ")";
        }
    } else if (meta.is_moe()) {
        dec_line = "PCIe Stream: click VRAM on routed_experts (or MTP) to simulate RAM offload";
        SetTextColor(hdc, theme::TEXT_MUTED);
    } else {
        dec_line = "PCIe Stream: not applicable (no routed MoE experts or offloaded MTP)";
        SetTextColor(hdc, theme::TEXT_MUTED);
    }
    std::wstring w_dec = utf8_to_wide(dec_line);
    TextOutW(hdc, pad_x, y, w_dec.c_str(), static_cast<int>(w_dec.size()));

    // Line 4: Prefill stream
    if (plan.prefill_stream.has_value()) {
        y += s(st.hwnd, 22);
        const auto& pf = *plan.prefill_stream;
        char hit_buf[64];
        if (pf.assumed_full_batch) {
            std::snprintf(hit_buf, sizeof(hit_buf), "100%% assumed");
        } else {
            std::snprintf(hit_buf, sizeof(hit_buf), "%.1f%% est. hit", pf.hit_fraction * 100.0);
        }
        std::string pf_line = "Prefill (B=" + std::to_string(pf.batch_size) + "):  " +
                              format_bytes(pf.bytes_per_batch) + "/batch (" +
                              format_bytes(pf.bytes_per_token) + "/tok, " + hit_buf + ")  ->  ~" +
                              format_duration(pf.seconds_per_batch) + "/batch (~" +
                              format_duration(pf.seconds_per_token) + "/tok)";
        SetTextColor(hdc, theme::TEXT);
        std::wstring w_pf = utf8_to_wide(pf_line);
        TextOutW(hdc, pad_x, y, w_pf.c_str(), static_cast<int>(w_pf.size()));
    }
}

void paint_status_bar(AppState& st, HWND hwnd, HDC hdc) {
    RECT rc{};
    GetClientRect(hwnd, &rc);
    HBRUSH br = CreateSolidBrush(theme::HEADER);
    FillRect(hdc, &rc, br);
    DeleteObject(br);

    HPEN pen = CreatePen(PS_SOLID, 1, theme::BORDER);
    HGDIOBJ old_pen = SelectObject(hdc, pen);
    MoveToEx(hdc, rc.left, rc.top, nullptr);
    LineTo(hdc, rc.right, rc.top);
    SelectObject(hdc, old_pen);
    DeleteObject(pen);

    wchar_t buf[512]{};
    GetWindowTextW(hwnd, buf, static_cast<int>(std::size(buf)));
    SetBkMode(hdc, TRANSPARENT);
    SetTextColor(hdc, theme::TEXT_MUTED);
    SelectObject(hdc, st.font_ui);
    RECT tr{rc.left + s(st.hwnd, 10), rc.top, rc.right - s(st.hwnd, 10), rc.bottom};
    DrawTextW(hdc, buf, -1, &tr, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
}

LRESULT CALLBACK OwnerDrawPanelProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp, UINT_PTR /*uid*/, DWORD_PTR dwRefData) {
    auto* st = reinterpret_cast<AppState*>(dwRefData);
    if (msg == WM_ERASEBKGND) return 1;
    if (msg == WM_PAINT && st) {
        PAINTSTRUCT ps{};
        HDC hdc = BeginPaint(hwnd, &ps);
        if (hwnd == st->meta_box) paint_meta_box(*st, hwnd, hdc);
        else if (hwnd == st->summary_panel) paint_summary_panel(*st, hwnd, hdc);
        else if (hwnd == st->status_bar) paint_status_bar(*st, hwnd, hdc);
        EndPaint(hwnd, &ps);
        return 0;
    }
    return DefSubclassProc(hwnd, msg, wp, lp);
}

void begin_cell_edit(AppState& st, int row, int col) {
    if (row < 0 || static_cast<size_t>(row) >= st.display_rows.size()) return;
    const auto& dr = st.display_rows[static_cast<size_t>(row)];

    std::string cur_scheme = "KEEP";
    std::optional<int> cur_gs;
    if (dr.is_parent) {
        std::set<std::string> schemes;
        bool any_active = false;
        for (size_t ci : dr.child_indices) {
            const auto& g = st.groups[ci];
            if (st.last_plan.has_value() && ci < st.last_plan->groups.size() && st.last_plan->groups[ci].active) {
                any_active = true;
            }
            if (g.params > 0) {
                schemes.insert(g.target_scheme);
                cur_gs = g.target_group_size;
            }
        }
        if (!any_active || schemes.empty()) return;
        if (schemes.size() == 1) cur_scheme = *schemes.begin();
        if (col == COL_GS && (schemes.size() != 1 || cur_scheme == "KEEP" || cur_scheme == "BF16")) return;
    } else {
        size_t gi = static_cast<size_t>(dr.group_idx);
        const auto& g = st.groups[gi];
        if (st.last_plan.has_value() && gi < st.last_plan->groups.size() &&
            !st.last_plan->groups[gi].active) {
            return;
        }
        if (g.params <= 0) return;
        cur_scheme = g.target_scheme;
        cur_gs = g.target_group_size;
        if (col == COL_GS && (g.target_scheme == "KEEP" || g.target_scheme == "BF16")) {
            return;
        }
    }

    RECT sub_rc{};
    if (!ListView_GetSubItemRect(st.list_view, row, col, LVIR_BOUNDS, &sub_rc)) return;
    MapWindowPoints(st.list_view, st.hwnd, reinterpret_cast<LPPOINT>(&sub_rc), 2);

    st.suppress_events = true;
    SendMessageW(st.cell_combo, CB_RESETCONTENT, 0, 0);
    int cur_sel = 0;

    if (col == COL_QUANT) {
        const auto& schemes = scheme_order();
        for (size_t i = 0; i < schemes.size(); ++i) {
            std::wstring ws = utf8_to_wide(schemes[i]);
            SendMessageW(st.cell_combo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(ws.c_str()));
            if (schemes[i] == cur_scheme) cur_sel = static_cast<int>(i);
        }
    } else if (col == COL_GS) {
        auto gs_vals = gs_values_list();
        int desired = cur_gs.value_or(GS_AUTO);
        for (size_t i = 0; i < gs_vals.size(); ++i) {
            std::wstring lbl = (gs_vals[i] == GS_AUTO) ? L"auto"
                             : (gs_vals[i] == 0)       ? L"tensor"
                             : (L"gs" + std::to_wstring(gs_vals[i]));
            SendMessageW(st.cell_combo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(lbl.c_str()));
            if (gs_vals[i] == desired) cur_sel = static_cast<int>(i);
        }
    } else {
        st.suppress_events = false;
        return;
    }

    SendMessageW(st.cell_combo, CB_SETCURSEL, cur_sel, 0);
    st.edit_row = row;
    st.edit_col = col;
    st.suppress_events = false;

    int w = std::max<int>(s(st.hwnd, 88), sub_rc.right - sub_rc.left);
    int h = s(st.hwnd, 220);
    MoveWindow(st.cell_combo, sub_rc.left, sub_rc.top - 1, w, h, TRUE);
    SetWindowPos(st.cell_combo, HWND_TOP, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW);
    SetFocus(st.cell_combo);
    SendMessageW(st.cell_combo, CB_SHOWDROPDOWN, TRUE, 0);
}

void commit_cell_edit(AppState& st) {
    if (st.edit_row < 0 || static_cast<size_t>(st.edit_row) >= st.display_rows.size()) {
        hide_cell_editor(st);
        return;
    }
    int sel = static_cast<int>(SendMessageW(st.cell_combo, CB_GETCURSEL, 0, 0));
    const auto& dr = st.display_rows[static_cast<size_t>(st.edit_row)];

    auto apply_to = [&](ComponentGroup& g) {
        if (st.edit_col == COL_QUANT) {
            const auto& schemes = scheme_order();
            if (sel >= 0 && static_cast<size_t>(sel) < schemes.size() && g.params > 0) {
                g.target_scheme = schemes[static_cast<size_t>(sel)];
            }
        } else if (st.edit_col == COL_GS) {
            auto gs_vals = gs_values_list();
            if (sel >= 0 && static_cast<size_t>(sel) < gs_vals.size() && g.params > 0) {
                int v = gs_vals[static_cast<size_t>(sel)];
                g.target_group_size = (v == GS_AUTO) ? std::nullopt : std::optional<int>(v);
            }
        }
    };

    if (dr.is_parent) {
        for (size_t ci : dr.child_indices) apply_to(st.groups[ci]);
    } else {
        apply_to(st.groups[static_cast<size_t>(dr.group_idx)]);
    }
    hide_cell_editor(st);
    refresh_metrics(st);
}

LRESULT CALLBACK HeaderSubclassProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp, UINT_PTR /*uid*/, DWORD_PTR dwRefData) {
    auto* st = reinterpret_cast<AppState*>(dwRefData);
    if (!st) return DefSubclassProc(hwnd, msg, wp, lp);
    if (msg == WM_ERASEBKGND) {
        return 1;
    }
    if (msg == WM_PAINT) {
        PAINTSTRUCT ps{};
        HDC hdc = BeginPaint(hwnd, &ps);
        RECT client{};
        GetClientRect(hwnd, &client);

        HBRUSH br = CreateSolidBrush(theme::HEADER);
        FillRect(hdc, &client, br);
        DeleteObject(br);

        HPEN pen = CreatePen(PS_SOLID, 1, theme::BORDER);
        HGDIOBJ old_pen = SelectObject(hdc, pen);
        MoveToEx(hdc, client.left, client.top, nullptr);
        LineTo(hdc, client.right, client.top);
        MoveToEx(hdc, client.left, client.bottom - 1, nullptr);
        LineTo(hdc, client.right, client.bottom - 1);

        int count = Header_GetItemCount(hwnd);
        SetBkMode(hdc, TRANSPARENT);
        SetTextColor(hdc, RGB(255, 255, 255));
        HGDIOBJ old_font = SelectObject(hdc, st->font_bold);

        for (int i = 0; i < count; ++i) {
            RECT irc{};
            if (!Header_GetItemRect(hwnd, i, &irc)) continue;

            wchar_t text[128]{};
            HDITEMW hdi{};
            hdi.mask = HDI_TEXT;
            hdi.pszText = text;
            hdi.cchTextMax = static_cast<int>(std::size(text));
            Header_GetItem(hwnd, i, &hdi);

            RECT tr = irc;
            tr.left += s(st->hwnd, 6);
            tr.right -= s(st->hwnd, 6);
            DrawTextW(hdc, text, -1, &tr, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

            if (i < count - 1) {
                MoveToEx(hdc, irc.right - 1, irc.top + 3, nullptr);
                LineTo(hdc, irc.right - 1, irc.bottom - 3);
            }
        }

        SelectObject(hdc, old_font);
        SelectObject(hdc, old_pen);
        DeleteObject(pen);
        EndPaint(hwnd, &ps);
        return 0;
    }
    return DefSubclassProc(hwnd, msg, wp, lp);
}

LRESULT handle_list_customdraw(AppState& st, LPNMLVCUSTOMDRAW cd) {
    switch (cd->nmcd.dwDrawStage) {
        case CDDS_PREPAINT:
            return CDRF_NOTIFYITEMDRAW | CDRF_NOTIFYPOSTPAINT;
        case CDDS_ITEMPREPAINT:
            return CDRF_NOTIFYSUBITEMDRAW | CDRF_NOTIFYPOSTPAINT;
        case CDDS_ITEMPREPAINT | CDDS_SUBITEM: {
            int row = static_cast<int>(cd->nmcd.dwItemSpec);
            int col = cd->iSubItem;
            bool active = true;
            bool is_parent = false;
            bool is_ram = false;
            int64_t saved = 0;
            bool gs_locked = false;

            if (row >= 0 && static_cast<size_t>(row) < st.display_rows.size()) {
                const auto& dr = st.display_rows[static_cast<size_t>(row)];
                is_parent = dr.is_parent;
                if (dr.is_parent) {
                    int ram_cnt = 0;
                    bool any_active = false;
                    std::set<std::string> schemes;
                    for (size_t ci : dr.child_indices) {
                        const auto& g = st.groups[ci];
                        if (g.placement == Placement::RAM) ++ram_cnt;
                        if (st.last_plan.has_value() && ci < st.last_plan->groups.size()) {
                            const auto& ge = st.last_plan->groups[ci];
                            if (ge.active) any_active = true;
                            saved += ge.saved_bytes;
                        }
                        if (g.params > 0) schemes.insert(g.target_scheme);
                    }
                    active = any_active;
                    is_ram = (ram_cnt > 0 && static_cast<size_t>(ram_cnt) == dr.child_indices.size());
                    gs_locked = (schemes.size() != 1 || *schemes.begin() == "KEEP" || *schemes.begin() == "BF16");
                } else {
                    size_t gi = static_cast<size_t>(dr.group_idx);
                    const auto& g = st.groups[gi];
                    is_ram = (g.placement == Placement::RAM);
                    gs_locked = (g.params <= 0 || g.target_scheme == "KEEP" || g.target_scheme == "BF16");
                    if (st.last_plan.has_value() && gi < st.last_plan->groups.size()) {
                        const auto& ge = st.last_plan->groups[gi];
                        active = ge.active;
                        saved = ge.saved_bytes;
                    }
                }
            }

            bool selected = (ListView_GetItemState(st.list_view, row, LVIS_SELECTED) & LVIS_SELECTED) != 0;
            COLORREF bg = selected   ? RGB(44, 56, 78)
                        : is_parent  ? RGB(40, 45, 56)
                        :              RGB(28, 31, 39);
            COLORREF fg = !active    ? theme::TEXT_DIS
                        : is_parent  ? RGB(255, 255, 255)
                        :              theme::TEXT;

            if (active) {
                if (col == COL_PLACE && is_ram) {
                    bg = selected ? RGB(42, 102, 210) : theme::BTN_ACCENT;
                    fg = theme::TEXT;
                } else if (col == COL_SAVED && saved > 0) {
                    fg = theme::OK;
                } else if (col == COL_SAVED && saved < 0) {
                    fg = theme::ERR;
                } else if (col == COL_INFO) {
                    std::string sens;
                    if (row >= 0 && static_cast<size_t>(row) < st.display_rows.size()) {
                        const auto& dr = st.display_rows[static_cast<size_t>(row)];
                        if (dr.is_parent) {
                            for (size_t ci : dr.child_indices) {
                                if (!st.groups[ci].sensitivity.empty()) { sens = st.groups[ci].sensitivity; break; }
                            }
                        } else {
                            sens = st.groups[static_cast<size_t>(dr.group_idx)].sensitivity;
                        }
                    }
                    if (sens == "LOW")       fg = theme::OK;
                    else if (sens == "MED")  fg = theme::WARN;
                    else if (sens == "HIGH") fg = RGB(251, 146, 60);
                    else if (sens == "CRIT") fg = theme::ERR;
                    else                     fg = theme::CYAN;
                } else if (col == COL_GS && gs_locked) {
                    fg = theme::TEXT_DIS;
                } else if (col == COL_LAYERS || col == COL_PARAMS || col == COL_ORIG || col == COL_ORIG_GS) {
                    fg = is_parent ? RGB(195, 204, 218) : theme::TEXT_MUTED;
                } else if (col == COL_QUANT) {
                    fg = theme::CYAN;
                }
            }

            if (is_parent && col == COL_COMP) {
                SelectObject(cd->nmcd.hdc, st.font_bold);
            } else {
                SelectObject(cd->nmcd.hdc, st.font_ui);
            }
            cd->clrTextBk = bg;
            cd->clrText = fg;
            return CDRF_NEWFONT | CDRF_NOTIFYPOSTPAINT;
        }
        case CDDS_ITEMPOSTPAINT | CDDS_SUBITEM: {
            // Draw only the horizontal row divider per subitem; vertical column dividers
            // are drawn once in CDDS_POSTPAINT so adjacent cells can never overwrite or shift them.
            RECT row_rc{};
            HWND hdr = ListView_GetHeader(st.list_view);
            RECT hdr_rc{};
            if (hdr &&
                ListView_GetSubItemRect(st.list_view, static_cast<int>(cd->nmcd.dwItemSpec), cd->iSubItem, LVIR_BOUNDS, &row_rc) &&
                Header_GetItemRect(hdr, cd->iSubItem, &hdr_rc)) {
                MapWindowPoints(hdr, st.list_view, reinterpret_cast<LPPOINT>(&hdr_rc), 2);
                HPEN pen = CreatePen(PS_SOLID, 1, RGB(46, 52, 66));
                HGDIOBJ old_pen = SelectObject(cd->nmcd.hdc, pen);
                MoveToEx(cd->nmcd.hdc, hdr_rc.left, row_rc.bottom - 1, nullptr);
                LineTo(cd->nmcd.hdc, hdr_rc.right, row_rc.bottom - 1);
                SelectObject(cd->nmcd.hdc, old_pen);
                DeleteObject(pen);
            }
            return CDRF_DODEFAULT;
        }
        case CDDS_POSTPAINT: {
            RECT rc{};
            GetClientRect(st.list_view, &rc);
            HWND hdr = ListView_GetHeader(st.list_view);
            int hdr_h = 0;
            if (hdr) {
                RECT hwin{};
                GetClientRect(hdr, &hwin);
                hdr_h = hwin.bottom - hwin.top;

                HPEN vpen = CreatePen(PS_SOLID, 1, RGB(46, 52, 66));
                HGDIOBJ old_vpen = SelectObject(cd->nmcd.hdc, vpen);
                int count = Header_GetItemCount(hdr);
                for (int i = 0; i < count - 1; ++i) {
                    RECT irc{};
                    if (!Header_GetItemRect(hdr, i, &irc)) continue;
                    int x = irc.right - 1 - GetScrollPos(st.list_view, SB_HORZ);
                    if (x > rc.left && x < rc.right - 1) {
                        MoveToEx(cd->nmcd.hdc, x, hdr_h, nullptr);
                        LineTo(cd->nmcd.hdc, x, rc.bottom - 1);
                    }
                }
                SelectObject(cd->nmcd.hdc, old_vpen);
                DeleteObject(vpen);
            }

            // Subtle dark outer border around the ListView control.
            HPEN pen = CreatePen(PS_SOLID, 1, theme::BORDER);
            HGDIOBJ old_pen = SelectObject(cd->nmcd.hdc, pen);
            HGDIOBJ old_br = SelectObject(cd->nmcd.hdc, GetStockObject(NULL_BRUSH));
            Rectangle(cd->nmcd.hdc, rc.left, rc.top, rc.right, rc.bottom);
            SelectObject(cd->nmcd.hdc, old_br);
            SelectObject(cd->nmcd.hdc, old_pen);
            DeleteObject(pen);
            return CDRF_DODEFAULT;
        }
        default:
            return CDRF_DODEFAULT;
    }
}

LRESULT handle_header_customdraw(AppState& st, LPNMCUSTOMDRAW cd) {
    switch (cd->dwDrawStage) {
        case CDDS_PREPAINT:
            return CDRF_NOTIFYITEMDRAW;
        case CDDS_ITEMPREPAINT: {
            HDC hdc = cd->hdc;
            RECT rc = cd->rc;
            HBRUSH br = CreateSolidBrush(theme::HEADER);
            FillRect(hdc, &rc, br);
            DeleteObject(br);

            HPEN pen = CreatePen(PS_SOLID, 1, theme::BORDER);
            HGDIOBJ old_pen = SelectObject(hdc, pen);
            MoveToEx(hdc, rc.left, rc.top, nullptr);
            LineTo(hdc, rc.right, rc.top);
            MoveToEx(hdc, rc.right - 1, rc.top + 3, nullptr);
            LineTo(hdc, rc.right - 1, rc.bottom - 3);
            MoveToEx(hdc, rc.left, rc.bottom - 1, nullptr);
            LineTo(hdc, rc.right, rc.bottom - 1);
            SelectObject(hdc, old_pen);
            DeleteObject(pen);

            wchar_t text[128]{};
            HDITEMW hdi{};
            hdi.mask = HDI_TEXT | HDI_FORMAT;
            hdi.pszText = text;
            hdi.cchTextMax = static_cast<int>(std::size(text));
            Header_GetItem(cd->hdr.hwndFrom, static_cast<int>(cd->dwItemSpec), &hdi);

            UINT align = DT_LEFT;
            if ((hdi.fmt & HDF_JUSTIFYMASK) == HDF_RIGHT) align = DT_RIGHT;
            else if ((hdi.fmt & HDF_JUSTIFYMASK) == HDF_CENTER) align = DT_CENTER;

            SetBkMode(hdc, TRANSPARENT);
            SetTextColor(hdc, theme::TEXT);
            SelectObject(hdc, st.font_bold);
            rc.left += s(st.hwnd, 6);
            rc.right -= s(st.hwnd, 6);
            DrawTextW(hdc, text, -1, &rc, align | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            return CDRF_SKIPDEFAULT;
        }
        default:
            return CDRF_DODEFAULT;
    }
}

void toggle_parent_expand(AppState& st, const std::string& pkey) {
    if (st.expanded_parents.count(pkey)) {
        st.expanded_parents.erase(pkey);
    } else {
        st.expanded_parents.insert(pkey);
    }
    rebuild_rows(st);
    refresh_metrics(st);
}

void handle_list_click(AppState& st, LPNMITEMACTIVATE nmia) {
    hide_cell_editor(st);
    int row = nmia->iItem;
    int col = nmia->iSubItem;
    if (row < 0 || static_cast<size_t>(row) >= st.display_rows.size()) return;
    const auto dr = st.display_rows[static_cast<size_t>(row)];

    if (col == COL_INFO) {
        std::string model_name = st.report.has_value() ? st.report->meta.name
                               : st.mtp_report.has_value() ? st.mtp_report->meta.name
                               : "";
        std::string query_lbl = dr.is_parent ? dr.parent_label : st.groups[static_cast<size_t>(dr.group_idx)].label;
        std::string sens;
        std::string desc;
        if (dr.is_parent) {
            for (size_t ci : dr.child_indices) {
                if (!st.groups[ci].sensitivity.empty() && sens.empty()) sens = st.groups[ci].sensitivity;
                if (!st.groups[ci].description.empty() && desc.empty()) desc = st.groups[ci].description;
            }
        } else {
            const auto& g = st.groups[static_cast<size_t>(dr.group_idx)];
            sens = g.sensitivity;
            desc = g.description;
        }
        if (!sens.empty() || !desc.empty()) {
            std::string body = query_lbl;
            if (!sens.empty()) body += "\nSensitivity: " + sens;
            if (!desc.empty()) body += "\n\n" + desc;
            body += "\n\nOpen a web search for more details?";
            std::wstring wbody = utf8_to_wide(body);
            std::wstring wtitle = L"LLM Explorer - " + utf8_to_wide(query_lbl);
            if (MessageBoxW(st.hwnd, wbody.c_str(), wtitle.c_str(), MB_ICONINFORMATION | MB_YESNO) != IDYES) {
                return;
            }
        }
        if (!model_name.empty()) {
            std::string url;
            bool opened = open_sensitivity_search(model_name, query_lbl, &url);
            st.status_text = opened
                ? (L"Opened search for " + utf8_to_wide(query_lbl))
                : (L"Could not open browser for: " + utf8_to_wide(url));
            refresh_metrics(st);
        }
        return;
    }

    if (col == COL_QUANT || col == COL_GS) {
        begin_cell_edit(st, row, col);
        return;
    }

    if (col == COL_PLACE) {
        if (dr.is_parent) {
            bool all_ram = true;
            for (size_t ci : dr.child_indices) {
                if (st.groups[ci].placement != Placement::RAM) { all_ram = false; break; }
            }
            Placement next = all_ram ? Placement::VRAM : Placement::RAM;
            for (size_t ci : dr.child_indices) st.groups[ci].placement = next;
        } else {
            size_t gi = static_cast<size_t>(dr.group_idx);
            if (st.last_plan.has_value() && gi < st.last_plan->groups.size() &&
                !st.last_plan->groups[gi].active) {
                return;
            }
            auto& g = st.groups[gi];
            g.placement = (g.placement == Placement::VRAM) ? Placement::RAM : Placement::VRAM;
        }
        refresh_metrics(st);
        return;
    }

    // Clicking any non-action column on a parent row expands/collapses its children.
    if (dr.is_parent) {
        toggle_parent_expand(st, dr.parent_key);
    }
}

void create_controls(AppState& st) {
    HINSTANCE hi = GetModuleHandleW(nullptr);
    UINT dpi = GetDpiForWindow(st.hwnd);
    if (dpi == 0) dpi = 96;
    auto mkfont = [&](int pt, int weight, const wchar_t* face) {
        return CreateFontW(-MulDiv(pt, static_cast<int>(dpi), 72), 0, 0, 0, weight,
                           FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                           CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, face);
    };
    st.font_ui   = mkfont(9,  FW_NORMAL, L"Segoe UI");
    st.font_bold = mkfont(9,  FW_SEMIBOLD, L"Segoe UI");
    st.font_mono = mkfont(9,  FW_NORMAL, L"Consolas");
    st.br_bg     = CreateSolidBrush(theme::BG);
    st.br_panel  = CreateSolidBrush(theme::PANEL);

    auto mk = [&](const wchar_t* cls, const wchar_t* txt, DWORD style, DWORD exstyle, int id) -> HWND {
        HWND h = CreateWindowExW(exstyle, cls, txt, WS_CHILD | WS_VISIBLE | style,
                                 0, 0, 10, 10, st.hwnd,
                                 reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), hi, nullptr);
        SendMessageW(h, WM_SETFONT, reinterpret_cast<WPARAM>(st.font_ui), FALSE);
        return h;
    };

    st.meta_box = mk(L"STATIC", L"", SS_OWNERDRAW, 0, IDC_META_TEXT);
    SetWindowSubclass(st.meta_box, OwnerDrawPanelProc, 1, reinterpret_cast<DWORD_PTR>(&st));

    st.btn_select_model = mk(L"BUTTON", L"Select Model\x2026", BS_OWNERDRAW | WS_TABSTOP, 0, IDC_BTN_SELECT_MODEL);
    st.btn_select_mtp   = mk(L"BUTTON", L"Select MTP\x2026",   BS_OWNERDRAW | WS_TABSTOP, 0, IDC_BTN_SELECT_MTP);
    st.btn_profile      = mk(L"BUTTON", L"Profile\x2026",      BS_OWNERDRAW | WS_TABSTOP, 0, IDC_BTN_PROFILE);
    st.btn_hardware     = mk(L"BUTTON", L"Hardware\x2026",     BS_OWNERDRAW | WS_TABSTOP, 0, IDC_BTN_HARDWARE);
    st.lbl_batch     = mk(L"STATIC",   L"Batch Size:", SS_LEFT, 0, IDC_LBL_BATCH);
    st.edt_batch     = mk(L"EDIT",     std::to_wstring(st.prefill_batch_size).c_str(),
                          ES_NUMBER | ES_RIGHT | WS_TABSTOP | WS_BORDER, 0, IDC_EDT_BATCH);
    st.cmb_mtp       = mk(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 0, IDC_CMB_MTP);
    st.btn_app_info  = mk(L"BUTTON",   L"App Info", BS_OWNERDRAW | WS_TABSTOP, 0, IDC_BTN_APP_INFO);

    SetWindowTheme(st.cmb_mtp,   L"DarkMode_CFD", nullptr);

    SendMessageW(st.cmb_mtp, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"MTP: Disabled"));
    for (int n : MTP_TOKENS_PER_STEP_OPTIONS) {
        std::wstring w = L"MTP: " + std::to_wstring(n) + L" tok/step (1+" + std::to_wstring(n - 1) + L")";
        SendMessageW(st.cmb_mtp, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(w.c_str()));
    }
    SendMessageW(st.cmb_mtp, CB_SETCURSEL, 0, 0);

    st.list_view = CreateWindowExW(
        0, WC_LISTVIEWW, L"",
        WS_CHILD | WS_VISIBLE | LVS_REPORT | LVS_SINGLESEL | LVS_SHOWSELALWAYS | WS_TABSTOP,
        0, 0, 10, 10,
        st.hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_LIST_VIEW)), hi, nullptr);
    SendMessageW(st.list_view, WM_SETFONT, reinterpret_cast<WPARAM>(st.font_ui), FALSE);
    ListView_SetExtendedListViewStyle(
        st.list_view,
        LVS_EX_FULLROWSELECT | LVS_EX_DOUBLEBUFFER);
    ListView_SetBkColor(st.list_view, theme::PANEL);
    ListView_SetTextBkColor(st.list_view, theme::PANEL);
    ListView_SetTextColor(st.list_view, theme::TEXT);
    SetWindowTheme(st.list_view, L"DarkMode_Explorer", nullptr);
    init_list_columns(st);
    if (HWND hdr = ListView_GetHeader(st.list_view)) {
        SetWindowSubclass(hdr, HeaderSubclassProc, 5, reinterpret_cast<DWORD_PTR>(&st));
    }

    // Single floating ComboBox used for inline editing Target / Group Sz cells.
    st.cell_combo = CreateWindowExW(
        0, L"COMBOBOX", L"",
        WS_CHILD | CBS_DROPDOWNLIST | WS_VSCROLL,
        0, 0, 10, 10,
        st.hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_CELL_COMBO)), hi, nullptr);
    SendMessageW(st.cell_combo, WM_SETFONT, reinterpret_cast<WPARAM>(st.font_ui), FALSE);
    SetWindowTheme(st.cell_combo, L"DarkMode_CFD", nullptr);

    st.summary_panel = mk(L"STATIC", L"", SS_OWNERDRAW, 0, IDC_SUMMARY_PANEL);
    SetWindowSubclass(st.summary_panel, OwnerDrawPanelProc, 3, reinterpret_cast<DWORD_PTR>(&st));

    st.status_bar = CreateWindowExW(
        0, STATUSCLASSNAMEW, st.status_text.c_str(),
        WS_CHILD | WS_VISIBLE,
        0, 0, 0, 0, st.hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_STATUS_BAR)), hi, nullptr);
    SendMessageW(st.status_bar, WM_SETFONT, reinterpret_cast<WPARAM>(st.font_ui), FALSE);
    SetWindowSubclass(st.status_bar, OwnerDrawPanelProc, 4, reinterpret_cast<DWORD_PTR>(&st));
}

LRESULT CALLBACK MainWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    auto* st = reinterpret_cast<AppState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    switch (msg) {
        case WM_NCCREATE: {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
            return DefWindowProcW(hwnd, msg, wp, lp);
        }
        case WM_CREATE: {
            if (!st) return -1;
            st->hwnd = hwnd;
            BOOL dark = TRUE;
            DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, &dark, sizeof(dark));
            DragAcceptFiles(hwnd, TRUE);
            create_controls(*st);
            layout_main(*st);
            refresh_metrics(*st);
            return 0;
        }
        case WM_DRAWITEM: {
            if (st) {
                auto* dis = reinterpret_cast<DRAWITEMSTRUCT*>(lp);
                if (dis->CtlType == ODT_BUTTON) {
                    draw_dark_button(dis, st->font_ui, false);
                    return TRUE;
                }
            }
            break;
        }
        case WM_CTLCOLORLISTBOX:
        case WM_CTLCOLOREDIT: {
            if (st) {
                HDC hdc = reinterpret_cast<HDC>(wp);
                SetBkColor(hdc, theme::PANEL);
                SetTextColor(hdc, theme::TEXT);
                return reinterpret_cast<LRESULT>(st->br_panel);
            }
            break;
        }
        case WM_SIZE: {
            if (st) layout_main(*st);
            return 0;
        }
        case WM_GETMINMAXINFO: {
            auto* mmi = reinterpret_cast<MINMAXINFO*>(lp);
            mmi->ptMinTrackSize.x = s(hwnd, 940);
            mmi->ptMinTrackSize.y = s(hwnd, 520);
            return 0;
        }
        case WM_CTLCOLORSTATIC: {
            if (st) {
                HDC hdc = reinterpret_cast<HDC>(wp);
                SetBkMode(hdc, TRANSPARENT);
                SetTextColor(hdc, theme::TEXT);
                return reinterpret_cast<LRESULT>(st->br_bg);
            }
            break;
        }
        case WM_ERASEBKGND: {
            if (st) {
                RECT rc{};
                GetClientRect(hwnd, &rc);
                FillRect(reinterpret_cast<HDC>(wp), &rc, st->br_bg);
                return 1;
            }
            break;
        }
        case WM_DROPFILES: {
            if (st) {
                HDROP hdrop = reinterpret_cast<HDROP>(wp);
                UINT needed = DragQueryFileW(hdrop, 0, nullptr, 0);
                if (needed > 0) {
                    std::wstring path_w(needed + 1, L'\0');
                    DragQueryFileW(hdrop, 0, path_w.data(), needed + 1);
                    path_w.resize(needed);
                    open_path(*st, fs::path(path_w));
                }
                DragFinish(hdrop);
            }
            return 0;
        }
        case WM_NOTIFY: {
            if (st) {
                auto* nmh = reinterpret_cast<LPNMHDR>(lp);
                if (nmh->idFrom == IDC_LIST_VIEW) {
                    if (nmh->code == NM_CUSTOMDRAW) {
                        return handle_list_customdraw(*st, reinterpret_cast<LPNMLVCUSTOMDRAW>(lp));
                    }
                    if (nmh->code == NM_CLICK) {
                        handle_list_click(*st, reinterpret_cast<LPNMITEMACTIVATE>(lp));
                        return 0;
                    }
                    if (nmh->code == NM_DBLCLK) {
                        auto* nmia = reinterpret_cast<LPNMITEMACTIVATE>(lp);
                        if (nmia->iItem >= 0 && static_cast<size_t>(nmia->iItem) < st->display_rows.size() &&
                            st->display_rows[static_cast<size_t>(nmia->iItem)].is_parent) {
                            toggle_parent_expand(*st, st->display_rows[static_cast<size_t>(nmia->iItem)].parent_key);
                        }
                        return 0;
                    }
                    if (nmh->code == LVN_BEGINSCROLL) {
                        hide_cell_editor(*st);
                        return 0;
                    }
                } else if (nmh->hwndFrom == ListView_GetHeader(st->list_view)) {
                    if (nmh->code == HDN_ENDTRACKW || nmh->code == HDN_ENDTRACKA || nmh->code == HDN_ITEMCHANGEDW) {
                        InvalidateRect(st->list_view, nullptr, TRUE);
                        return 0;
                    }
                }
            }
            break;
        }
        case WM_COMMAND: {
            if (!st || st->suppress_events) break;
            int id = LOWORD(wp);
            int code = HIWORD(wp);
            if (id == IDC_CELL_COMBO) {
                if (code == CBN_SELENDOK || code == CBN_SELCHANGE) {
                    // Only commit on explicit selection (SELENDOK) or while dropdown is closed;
                    // ignore bare CLOSEUP so mouse selection never gets wiped before committing.
                    if (code == CBN_SELENDOK || !SendMessageW(st->cell_combo, CB_GETDROPPEDSTATE, 0, 0)) {
                        commit_cell_edit(*st);
                    }
                } else if (code == CBN_SELENDCANCEL || code == CBN_KILLFOCUS) {
                    hide_cell_editor(*st);
                }
                return 0;
            }
            if (id == IDC_BTN_SELECT_MODEL && code == BN_CLICKED) {
                show_model_menu(*st);
            } else if (id == IDC_BTN_SELECT_MTP && code == BN_CLICKED) {
                show_mtp_menu(*st);
            } else if (id == IDM_MODEL_FILE) {
                if (auto p = pick_checkpoint_file(st->hwnd, L"Select Model File")) open_path(*st, *p);
            } else if (id == IDM_MODEL_FOLDER) {
                if (auto p = pick_checkpoint_folder(st->hwnd, L"Select Model Folder")) open_path(*st, *p);
            } else if (id == IDM_MTP_FILE) {
                if (auto p = pick_checkpoint_file(st->hwnd, L"Select MTP File")) open_mtp_path(*st, *p);
            } else if (id == IDM_MTP_FOLDER) {
                if (auto p = pick_checkpoint_folder(st->hwnd, L"Select MTP Folder")) open_mtp_path(*st, *p);
            } else if (id == IDM_MTP_CLEAR) {
                clear_mtp(*st);
            } else if (id == IDC_BTN_PROFILE && code == BN_CLICKED) {
                show_profile_menu(*st);
            } else if (id == IDM_PROF_EXPORT) {
                export_profile_prompt(*st);
            } else if (id == IDM_PROF_LOAD) {
                load_profile_dialog(*st);
            } else if (id == IDM_PROF_CLEAR) {
                st->active_profile.reset();
                st->status_text = L"Cleared profile (using Auto)";
                rebuild_groups(*st);
                rebuild_rows(*st);
                refresh_metrics(*st);
            } else if (id == IDC_BTN_HARDWARE && code == BN_CLICKED) {
                open_hardware_dialog(*st);
            } else if (id == IDC_BTN_APP_INFO && code == BN_CLICKED) {
                open_app_info_dialog(*st);
            } else if (id == IDC_EDT_BATCH && code == EN_CHANGE) {
                wchar_t buf[32]{};
                GetWindowTextW(st->edt_batch, buf, static_cast<int>(std::size(buf)));
                int val = _wtoi(buf);
                if (val >= 1) {
                    st->prefill_batch_size = val;
                    refresh_metrics(*st);
                }
            } else if (id == IDC_CMB_MTP && code == CBN_SELCHANGE) {
                int sel = static_cast<int>(SendMessageW(st->cmb_mtp, CB_GETCURSEL, 0, 0));
                if (sel <= 0) {
                    st->mtp_enabled = false;
                } else {
                    st->mtp_enabled = true;
                    size_t idx = static_cast<size_t>(sel - 1);
                    if (idx < MTP_TOKENS_PER_STEP_OPTIONS.size()) {
                        st->mtp_tokens_per_step = MTP_TOKENS_PER_STEP_OPTIONS[idx];
                    }
                }
                refresh_metrics(*st);
            }
            return 0;
        }
        case WM_DESTROY: {
            if (st) {
                if (st->font_ui)   DeleteObject(st->font_ui);
                if (st->font_bold) DeleteObject(st->font_bold);
                if (st->font_mono) DeleteObject(st->font_mono);
                if (st->br_bg)     DeleteObject(st->br_bg);
                if (st->br_panel)  DeleteObject(st->br_panel);
            }
            PostQuitMessage(0);
            return 0;
        }
        default:
            break;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

}  // namespace

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE, PWSTR, int nCmdShow) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);

    INITCOMMONCONTROLSEX icc{sizeof(icc), ICC_STANDARD_CLASSES | ICC_BAR_CLASSES | ICC_LISTVIEW_CLASSES};
    InitCommonControlsEx(&icc);

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = MainWndProc;
    wc.hInstance = hInstance;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
    wc.lpszClassName = L"LlmExplorerMainWindow";
    RegisterClassExW(&wc);

    AppState state;
    HWND hwnd = CreateWindowExW(
        0,
        wc.lpszClassName,
        L"LLM Explorer",
        WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT, CW_USEDEFAULT, 1180, 740,
        nullptr, nullptr, hInstance, &state);
    if (!hwnd) {
        CoUninitialize();
        return 1;
    }

    // If a checkpoint path was passed on the command line, load it immediately.
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (argv && argc >= 2) {
        open_path(state, fs::path(argv[1]));
    }
    if (argv) LocalFree(argv);

    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        if (!IsDialogMessageW(hwnd, &msg)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }

    CoUninitialize();
    return static_cast<int>(msg.wParam);
}
