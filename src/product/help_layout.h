#pragma once

// Shared columnar --help renderer for ninfer (cli) and ninfer-serve.
// Columns: [flag <type>] [description] [default] [range], word-wrapped to the
// terminal width. Monokai Pro palette, same for both front ends.

#include <fmt/color.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <sys/ioctl.h>
#include <unistd.h>

namespace ninfer::help {

struct Row {
    std::string_view name;
    std::string_view section;
    std::string_view type;   // "bool" or empty => no <type> placeholder
    std::string_view def;
    std::string_view range;
    std::string_view desc;
};

struct Section {
    std::string_view id;
    std::string_view title;
};

struct Styles {
    fmt::text_style section;
    fmt::text_style flag;
    fmt::text_style type;
    fmt::text_style desc;
    fmt::text_style dim;
    fmt::text_style accent;
};

inline Styles monokai() {
    return Styles{
        fmt::fg(fmt::rgb(0xffd866)) | fmt::emphasis::bold, // banner labels
        fmt::fg(fmt::rgb(0x78dce8)),                     // flag
        fmt::fg(fmt::rgb(0xfc9867)),                     // type / default
        fmt::fg(fmt::rgb(0x939293)),                     // description
        fmt::fg(fmt::rgb(0x939293)),                     // dim labels / range
        fmt::fg(fmt::color::red) | fmt::emphasis::bold,  // section titles
    };
}

inline std::string paint(bool use_color, fmt::text_style ts, std::string_view text) {
    if (!use_color || text.empty()) { return std::string(text); }
    return fmt::format(ts, "{}", text);
}

// COLUMNS, then tty size, then 120. Clamped by the caller.
inline std::size_t terminal_width() {
    if (const char* cols = std::getenv("COLUMNS")) {
        char* end = nullptr;
        const long v = std::strtol(cols, &end, 10);
        if (end != cols && *end == '\0' && v >= 40 && v <= 512) {
            return static_cast<std::size_t>(v);
        }
    }
    struct winsize ws {};
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col >= 40) {
        return ws.ws_col;
    }
    return 120;
}

// Greedy word wrap; a word longer than width is hard-split.
inline std::vector<std::string> wrap(std::string_view text, std::size_t width) {
    std::vector<std::string> lines;
    width = std::max<std::size_t>(width, 1);
    std::size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && text[i] == ' ') { ++i; }
        if (i == text.size()) { break; }
        if (text.size() - i <= width) {
            lines.emplace_back(text.substr(i));
            break;
        }
        const std::size_t sp = text.rfind(' ', i + width);
        if (sp == std::string_view::npos || sp < i) {
            lines.emplace_back(text.substr(i, width));
            i += width;
        } else {
            lines.emplace_back(text.substr(i, sp - i));
            i = sp + 1;
        }
    }
    if (lines.empty()) { lines.emplace_back(); }
    return lines;
}

// Wrap "a|b|c" ranges at '|' boundaries, keeping the separator visible.
inline std::vector<std::string> wrap_choices(std::string_view text, std::size_t width) {
    width = std::max<std::size_t>(width, 1);
    if (text.size() <= width) { return {std::string(text)}; }
    std::vector<std::string> lines;
    std::string cur;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t bar = text.find('|', start);
        std::string_view rest =
            bar == std::string_view::npos ? text.substr(start) : text.substr(start, bar - start + 1);
        if (!cur.empty() && cur.size() + rest.size() > width) {
            lines.push_back(std::move(cur));
            cur.clear();
        }
        while (rest.size() > width) { // one choice longer than the column
            if (!cur.empty()) { lines.push_back(std::move(cur)); cur.clear(); }
            lines.emplace_back(rest.substr(0, width));
            rest.remove_prefix(width);
        }
        cur += rest;
        if (bar == std::string_view::npos) { break; }
        start = bar + 1;
    }
    if (!cur.empty()) { lines.push_back(std::move(cur)); }
    if (lines.empty()) { lines.emplace_back(); }
    return lines;
}

inline std::string render_table(const std::vector<Row>& rows,
                                const std::vector<Section>& sections,
                                bool use_color) {
    const Styles st = monokai();
    auto paint_ = [&](fmt::text_style ts, std::string_view text) {
        return paint(use_color, ts, text);
    };

    constexpr std::size_t indent   = 2;
    constexpr std::size_t gap      = 2;
    constexpr std::size_t min_desc = 24;

    // Column widths from content, with caps; headers set the floors.
    std::size_t flag_w = 4;   // "flag"
    std::size_t def_w  = 7;   // "default"
    std::size_t range_w = 5;  // "range"
    for (const Row& r : rows) {
        std::size_t k = r.name.size();
        if (!r.type.empty() && r.type != "bool") { k += r.type.size() + 3; } // " <type>"
        flag_w  = std::max(flag_w, k);
        def_w   = std::max(def_w, r.def.size());
        range_w = std::max(range_w, r.range.size());
    }
    flag_w  = std::min(flag_w,  std::size_t(36));
    def_w   = std::min(def_w,   std::size_t(13));
    range_w = std::min(range_w, std::size_t(18));

    const std::size_t width = std::clamp(terminal_width(), std::size_t(80), std::size_t(140));
    const auto fixed = [&] { return indent + flag_w + 3 * gap + def_w + range_w; };
    // Narrow terminal: give description room by shrinking side columns first.
    if (width - fixed() < min_desc) { range_w = std::min(range_w, std::size_t(10)); }
    if (width - fixed() < min_desc) { def_w   = std::min(def_w,   std::size_t(8));  }
    if (width - fixed() < min_desc) {
        const std::size_t rest = indent + 3 * gap + def_w + range_w + min_desc;
        flag_w = width > rest ? std::max<std::size_t>(20, width - rest) : 20;
    }
    const std::size_t desc_w = width > fixed() + min_desc ? width - fixed() : min_desc;

    const auto pad = [](std::size_t n) { return std::string(n, ' '); };
    std::ostringstream out;
    out << pad(indent)
        << paint_(st.dim, "flag")        << pad(flag_w - 4 + gap)
        << paint_(st.dim, "description") << pad(desc_w - 11 + gap)
        << paint_(st.dim, "default")     << pad(def_w - 7 + gap)
        << paint_(st.dim, "range") << "\n\n";

    for (const Section& s : sections) {
        std::ostringstream body;
        bool any = false;
        for (const Row& r : rows) {
            if (r.section != s.id) { continue; }
            any = true;

            std::string key = paint_(st.flag, r.name);
            std::size_t key_w = r.name.size();
            if (!r.type.empty() && r.type != "bool") {
                key += " " + paint_(st.type, "<" + std::string(r.type) + ">");
                key_w += r.type.size() + 3;
            }

            const std::vector<std::string> desc_lines  = wrap(r.desc, desc_w);
            const std::vector<std::string> def_lines   = wrap(r.def, def_w);
            const std::vector<std::string> range_lines = wrap_choices(r.range, range_w);
            const std::size_t h = std::max({desc_lines.size(), def_lines.size(), range_lines.size()});

            // Key longer than the flag column: it gets its own line.
            const bool key_overflow = key_w > flag_w;
            if (key_overflow) { body << pad(indent) << key << "\n"; }

            const std::string empty;
            for (std::size_t ln = 0; ln < h; ++ln) {
                std::string line = pad(indent);
                if (!key_overflow && ln == 0) {
                    line += key + pad(flag_w - key_w + gap);
                } else {
                    line += pad(flag_w + gap);
                }
                const std::string& d = ln < desc_lines.size()  ? desc_lines[ln]  : empty;
                const std::string& v = ln < def_lines.size()   ? def_lines[ln]   : empty;
                const std::string& g = ln < range_lines.size() ? range_lines[ln] : empty;
                line += paint_(st.desc, d) + pad(desc_w - d.size() + gap);
                line += paint_(st.type, v) + pad(def_w - v.size() + gap);
                line += paint_(st.dim, g);
                while (!line.empty() && line.back() == ' ') { line.pop_back(); }
                body << line << "\n";
            }
        }
        if (any) {
            out << paint_(st.accent, s.title) << ":\n" << body.str() << "\n";
        }
    }
    return out.str();
}

} // namespace ninfer::help
