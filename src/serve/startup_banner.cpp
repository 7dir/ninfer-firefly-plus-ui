#include "serve/startup_banner.h"

#include <sstream>

namespace ninfer::serve {
namespace {

// ANSI SGR sequences used by the banner.
constexpr std::string_view kReset = "\x1b[0m";
constexpr std::string_view kBold  = "\x1b[1m";
constexpr std::string_view kCyan  = "\x1b[36m";
constexpr std::string_view kGreen = "\x1b[32m";

std::string paint(std::string_view sgr, std::string_view text, bool use_color) {
    if (!use_color) {
        return std::string(text);
    }
    std::string out;
    out.reserve(sgr.size() + text.size() + kReset.size());
    out.append(sgr);
    out.append(text);
    out.append(kReset);
    return out;
}

void append_field(std::ostringstream& out, std::string_view label, std::string_view value,
                  bool use_color) {
    out << "  " << paint(kBold, label, use_color) << " : "
        << paint(kCyan, value, use_color) << '\n';
}

} // namespace

bool startup_banner_colors_enabled(bool is_tty, std::string_view no_color,
                                   std::string_view term) {
    return is_tty && no_color.empty() && term != "dumb";
}

std::string render_startup_banner(const BannerData& data, bool use_color) {
    std::ostringstream out;
    out << paint(kBold, "ninfer-serve", use_color) << ' '
        << paint(kGreen, data.build_version, use_color) << '\n';
    append_field(out, "environment", data.environment_line, use_color);
    append_field(out, "memory", data.memory_line, use_color);
    append_field(out, "model", data.model_line, use_color);
    if (!data.parameter_lines.empty()) {
        out << paint(kBold, "  parameters", use_color) << " :\n";
        for (const std::string& line : data.parameter_lines) {
            out << "    " << paint(kCyan, line, use_color) << '\n';
        }
    }
    return out.str();
}

} // namespace ninfer::serve