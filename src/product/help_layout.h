#pragma once

// file: help_layout.h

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
    std::string_view type;   // value type; "bool" = switch (dimmed), empty = blank cell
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
    fmt::text_style range;
    fmt::text_style accent;
};

inline Styles monokai() {
    return Styles{
        .section = fmt::fg(fmt::rgb(0xff6188)) | fmt::emphasis::bold, // General:, Network: (Малиново-розовый Monokai)
        .flag    = fmt::fg(fmt::rgb(0x78dce8)),                     // --host, --port (Голубой)
        .type    = fmt::fg(fmt::rgb(0xfc9867)),                     // <int>, 8080 (Оранжевый)
        .desc    = fmt::fg(fmt::rgb(0xc1c0c0)),                     // Описание (Светло-серый, легко читается)
        .dim     = fmt::fg(fmt::rgb(0x727072)),                     // Шапка таблицы: flag, description (Приглушённый серый)
        .range   = fmt::fg(fmt::rgb(0xab9df2)),                     //, native|yarn (Мягкий фиолетовый)
        .accent  = fmt::fg(fmt::rgb(0xffd866)) | fmt::emphasis::bold, // Usage:, Server:, Models: (Жёлтый)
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
    return 132;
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
    std::size_t flag_w  = 4;  // "Flag"
    std::size_t type_w  = 4;  // "Type"
    std::size_t def_w   = 7;  // "Default"
    std::size_t range_w = 5;  // "Range"
    for (const Row& r : rows) {
        flag_w  = std::max(flag_w, r.name.size());
        type_w  = std::max(type_w, r.type.size());
        def_w   = std::max(def_w, r.def.size());
        range_w = std::max(range_w, r.range.size());
    }
    flag_w  = std::min(flag_w,  std::size_t(36));
    type_w  = std::min(type_w,  std::size_t(10));
    def_w   = std::min(def_w,   std::size_t(13));
    range_w = std::min(range_w, std::size_t(18));

    const std::size_t width = std::clamp(terminal_width(), std::size_t(80), std::size_t(160));
    const auto fixed = [&] { return indent + flag_w + type_w + 4 * gap + def_w + range_w; };
    const auto spare = [&] { return width > fixed() ? width - fixed() : std::size_t(0); };
    // Narrow terminal: give description room by shrinking side columns first.
    if (spare() < min_desc) { range_w = std::min(range_w, std::size_t(10)); }
    if (spare() < min_desc) { def_w   = std::min(def_w,   std::size_t(8));  }
    if (spare() < min_desc) {
        const std::size_t rest = indent + type_w + 4 * gap + def_w + range_w + min_desc;
        flag_w = width > rest ? std::max<std::size_t>(20, width - rest) : 20;
    }
    const std::size_t desc_w = std::max(min_desc, spare());

    const auto pad = [](std::size_t n) { return std::string(n, ' '); };
    std::ostringstream out;
    out << pad(indent)
        << paint_(st.range, "Flag")        << pad(flag_w - 4 + gap)
        << paint_(st.range, "Type")        << pad(type_w - 4 + gap)
        << paint_(st.range, "Description") << pad(desc_w - 11 + gap)
        << paint_(st.range, "Default")     << pad(def_w - 7 + gap)
        << paint_(st.range, "Range") << "\n"
        << pad(indent)
        << paint_(st.range, "----")        << pad(flag_w - 4 + gap)
        << paint_(st.range, "----")        << pad(type_w - 4 + gap)
        << paint_(st.range, "-----------") << pad(desc_w - 11 + gap)
        << paint_(st.range, "-------")     << pad(def_w - 7 + gap)
        << paint_(st.range, "-----") << "\n\n";

    for (const Section& s : sections) {
        std::ostringstream body;
        bool any = false;
        for (const Row& r : rows) {
            if (r.section != s.id) { continue; }
            any = true;

            const std::string key = paint_(st.flag, r.name);
            const std::size_t key_w = r.name.size();

            const std::vector<std::string> type_lines  = wrap_choices(r.type, type_w);
            const std::vector<std::string> desc_lines  = wrap(r.desc, desc_w);
            const std::vector<std::string> def_lines   = wrap(r.def, def_w);
            const std::vector<std::string> range_lines = wrap_choices(r.range, range_w);
            const std::size_t h = std::max({type_lines.size(), desc_lines.size(),
                                            def_lines.size(), range_lines.size()});

            // Flag longer than the column: it gets its own line.
            const bool key_overflow = key_w > flag_w;
            if (key_overflow) { body << pad(indent) << key << "\n"; }

            // Switches are dimmed; value types stay orange like defaults.
            const fmt::text_style type_ts = r.type == "bool" ? st.dim : st.type;

            const std::string empty;
            for (std::size_t ln = 0; ln < h; ++ln) {
                std::string line = pad(indent);
                if (!key_overflow && ln == 0) {
                    line += key + pad(flag_w - key_w + gap);
                } else {
                    line += pad(flag_w + gap);
                }
                const std::string& t = ln < type_lines.size()  ? type_lines[ln]  : empty;
                const std::string& d = ln < desc_lines.size()  ? desc_lines[ln]  : empty;
                const std::string& v = ln < def_lines.size()   ? def_lines[ln]   : empty;
                const std::string& g = ln < range_lines.size() ? range_lines[ln] : empty;
                line += paint_(type_ts, t) + pad(type_w - t.size() + gap);
                line += paint_(st.desc, d) + pad(desc_w - d.size() + gap);
                line += paint_(st.type, v) + pad(def_w - v.size() + gap);
                line += paint_(st.range, g);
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
