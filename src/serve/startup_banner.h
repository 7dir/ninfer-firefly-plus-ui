#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

// Single source of truth for the build version shown in the startup banner.
inline constexpr const char* kBuildVersion = "0.4.2";

// Returns true only when ANSI colors should be used:
// is_tty == true AND NO_COLOR is unset (or empty) AND TERM != "dumb".
bool startup_banner_colors_enabled(bool is_tty, std::string_view no_color,
                                   std::string_view term);

struct BannerData {
    std::string build_version;                // e.g. "0.4.2"
    std::string environment_line;             // OS + CUDA runtime + driver
    std::string memory_line;                  // host RAM + per-device VRAM
    std::string model_line;                   // artifact path + model_id
    std::vector<std::string> parameter_lines; // TP, devices, max-context, kv-dtype, spec/MTP
};

// Renders the banner. When use_color==true, wraps headings/values in ANSI SGR
// (e.g. "\x1b[1m", "\x1b[36m", reset "\x1b[0m"); when false, plain text.
// Always ends with a newline. No third-party dependencies.
std::string render_startup_banner(const BannerData& data, bool use_color);

} // namespace ninfer::serve