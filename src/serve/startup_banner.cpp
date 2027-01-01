#include "serve/startup_banner.h"

#include <sstream>

namespace ninfer::serve {
namespace {

// ANSI Select Graphic Rendition (SGR) escape sequences for terminal styling.
constexpr std::string_view kReset = "\x1b[0m";
constexpr std::string_view kBold  = "\x1b[1m";
constexpr std::string_view kCyan  = "\x1b[36m";
constexpr std::string_view kGreen = "\x1b[32m";

// Wraps `text` in the specified ANSI SGR escape code if color output is enabled;
// otherwise returns the plain unformatted text.
std::string paint(std::string_view sgr, std::string_view text, bool use_color) {
    if (!use_color) {
        return std::string(text);
    }

    // Pre-allocate exact string capacity to avoid multiple reallocations.
    std::string out;
    out.reserve(sgr.size() + text.size() + kReset.size());
    out.append(sgr);
    out.append(text);
    out.append(kReset);
    return out;
}

// Appends a formatted key-value pair line (e.g., "  label : value\n") to the output stream.
void append_field(std::ostringstream& out, std::string_view label, std::string_view value,
                  bool use_color) {
    out << "  " << paint(kBold, label, use_color) << " : "
        << paint(kCyan, value, use_color) << '\n';
}

} // namespace

// Determines whether ANSI color codes should be emitted based on terminal capabilities
// and standard environment conventions (respecting NO_COLOR and dumb terminals).
bool startup_banner_colors_enabled(bool is_tty, std::string_view no_color,
                                   std::string_view term) {
    return is_tty && no_color.empty() && term != "dumb";
}

// Builds the complete startup banner string containing optional top/bottom borders,
// build info, hardware/environment summary, loaded model details, runtime parameters,
// and an optional custom note.
std::string render_startup_banner(const BannerData& data, bool use_color) {
    std::ostringstream out;

    // Top border separator (omitted if border_line is empty).
    if (!data.border_line.empty()) {
        out << paint(kBold, data.border_line, use_color) << '\n';
    }

    // Header: application name and build version.
    out << paint(kBold, "ninfer-serve", use_color) << ' '
        << paint(kGreen, data.build_version, use_color) << '\n';

    // Core runtime configuration summary.
    append_field(out, "environment", data.environment_line, use_color);
    append_field(out, "memory", data.memory_line, use_color);
    append_field(out, "model", data.model_line, use_color);

    // Optional list of detailed runtime parameters, indented under a section header.
    if (!data.parameter_lines.empty()) {
        out << paint(kBold, "  parameters", use_color) << " :\n";
        for (const std::string& line : data.parameter_lines) {
            out << "    " << paint(kCyan, line, use_color) << '\n';
        }
    }

    // Optional custom message or status note (omitted if custom_note is empty).
    if (!data.custom_note.empty()) {
        // Option A: Render as a standard key-value field matching the rest of the banner.
        append_field(out, "note", data.custom_note, use_color);

        // Option B: Render as a plain indented green line (uncomment to use instead).
        // out << "  " << paint(kGreen, data.custom_note, use_color) << '\n';
    }

    // Bottom border separator (omitted if border_line is empty).
    if (!data.border_line.empty()) {
        out << paint(kBold, data.border_line, use_color) << '\n';
    }

    return out.str();
}


} // namespace ninfer::serve
