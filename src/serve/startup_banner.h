#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

// Single source of truth for the build version displayed in the startup banner.
inline constexpr const char* kBuildVersion = "0.4.2-dev";

// Checks if ANSI terminal colors should be enabled based on the output environment.
// Returns true only when all conditions are met:
//   1. Output is attached to an interactive terminal (is_tty == true).
//   2. The NO_COLOR environment variable is unset or empty.
//   3. The TERM environment variable is not set to "dumb".
bool startup_banner_colors_enabled(bool is_tty, std::string_view no_color,
                                   std::string_view term);

// Data payload containing system, model, and runtime details to display at startup.
struct BannerData {
    std::string build_version;                // Build version string (e.g., "0.4.2")
    std::string environment_line;             // Host OS, CUDA runtime, and GPU driver versions
    std::string memory_line;                  // Available host RAM and per-device GPU VRAM
    std::string model_line;                   // Path to model weights and active model ID
    std::vector<std::string> parameter_lines; // Inference settings (TP, devices, max context, etc.)

    // 1) Свой произвольный текст (например, заметка или статус)
    std::string custom_note = "startup_banner";
    
    // 2) Строка-разделитель для верхней и нижней рамки (по умолчанию пустая или заданная)
    std::string border_line = "================================================"; 
};


// Formats the startup banner into a printable string.
// When `use_color` is true, highlights labels and values using ANSI SGR escape codes;
// otherwise outputs plain unformatted text.
// Always ends with a trailing newline and has zero third-party dependencies.
std::string render_startup_banner(const BannerData& data, bool use_color);

} // namespace ninfer::serve
