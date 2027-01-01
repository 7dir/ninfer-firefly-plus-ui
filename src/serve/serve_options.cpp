#include "serve/serve_options.h"
#include "product/speculative_options.h"

#include <unistd.h>
#include <fmt/color.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {
namespace {

int parse_nonnegative_int(const char* text, const char* label) {
    char* end        = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value >= lo) || !(value <= hi)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<float>(value);
}

std::uint64_t parse_u64(const char* text, const char* label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

RopeMode parse_rope_mode(const char* text) {
    const std::string value(text);
    if (value == "native") { return RopeMode::Native; }
    if (value == "yarn") { return RopeMode::Yarn; }
    throw std::invalid_argument("invalid rope: " + value + " (expected native|yarn)");
}

// Mirrors apps/cli/options.cpp's parser, ERANGE check included: the two front ends must accept and
// reject exactly the same strings, or a command line that works against the CLI fails against the
// server for reasons that have nothing to do with the engine.
double parse_ratio(const char* text, const char* label) {
    errno              = 0;
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !(value >= 1.0) || !(value <= 64.0)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return value;
}

KvCacheStorage parse_kv_dtype(const char* text) {
    const std::string value(text);
    if (value == "bf16") { return KvCacheStorage::BFloat16; }
    if (value == "int8") { return KvCacheStorage::Int8Group64; }
    throw std::invalid_argument("invalid kv-dtype: " + value);
}

int parse_tp(const char* text) {
    const int value = parse_nonnegative_int(text, "tp");
    if (value != 1 && value != 2 && value != 4) {
        throw std::invalid_argument(std::string("invalid tp: ") + text + " (must be 1, 2 or 4)");
    }
    return value;
}

std::vector<int> parse_devices(const char* text) {
    std::vector<int> result;
    const std::string_view view(text);
    std::size_t start = 0;
    while (start <= view.size()) {
        const std::size_t comma = view.find(',', start);
        const std::string_view token =
            comma == std::string_view::npos ? view.substr(start) : view.substr(start, comma - start);
        if (token.empty()) { throw std::invalid_argument(std::string("invalid devices: ") + text); }
        result.push_back(parse_nonnegative_int(std::string(token).c_str(), "devices"));
        if (comma == std::string_view::npos) { break; }
        start = comma + 1;
    }
    if (result.size() != 1 && result.size() != 2 && result.size() != 4) {
        throw std::invalid_argument("--devices must list 1, 2 or 4 device ids");
    }
    return result;
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    const int value = parse_nonnegative_int(text, "kv-capacity");
    if (value == 0) { throw std::invalid_argument("--kv-capacity must be positive"); }
    return KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(value));
}

} // namespace

namespace {

// JSON string escaping for the --help-json export. Descriptions are ASCII, but escape the
// characters that would break a JSON string literal regardless.
std::string json_escape(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (const char c : text) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

// Color policy shared with the startup banner: a TTY, no NO_COLOR, and a non-dumb TERM.
bool serve_help_colors_enabled() {
    const bool is_tty = isatty(STDOUT_FILENO) != 0;
    const char* no_color = std::getenv("NO_COLOR");
    const char* term = std::getenv("TERM");
    const std::string_view no_color_view = no_color != nullptr ? no_color : std::string_view();
    const std::string_view term_view = term != nullptr ? term : std::string_view();
    return is_tty && no_color_view.empty() && term_view != "dumb";
}

// One registry entry helper.
HelpOptionEntry help_option(const char* name, const char* section, const char* type,
                            const char* default_value, const char* range,
                            const char* description) {
    return HelpOptionEntry{std::string(name), std::string(section), std::string(type),
                           std::string(default_value), std::string(range),
                           std::string(description)};
}

// Single source of truth for every ninfer-serve CLI flag accepted by parse_serve_options().
// Ordered by section so the renderer can emit a section header as the section id changes.
std::vector<HelpOptionEntry> build_help_registry() {
    std::vector<HelpOptionEntry> entries;
    entries.reserve(76);
    // general
    entries.push_back(help_option("--model-id", "general", "string", "", "",
        "Override the artifact identity.model_id reported by the server."));
    // network
    entries.push_back(help_option("--host", "network", "string", "127.0.0.1", "",
        "Bind address for the HTTP server."));
    entries.push_back(help_option("--port", "network", "int", "8080", "[1,65535]",
        "TCP port for the HTTP server."));
    entries.push_back(help_option("--api-key", "network", "string", "", "",
        "Bearer token clients must present; empty disables authentication."));
    entries.push_back(help_option("--cors", "network", "bool", "", "",
        "Send permissive CORS headers for browser UIs."));
    // model
    entries.push_back(help_option("--max-context", "model", "int", "8192", "",
        "Maximum context tokens per request; the ceiling depends on --rope."));
    entries.push_back(help_option("--rope", "model", "enum", "native", "native|yarn",
        "Rotary regime; yarn raises the --max-context ceiling."));
    entries.push_back(help_option("--yarn-factor", "model", "float", "4.0", "[1,64]",
        "YaRN frequency correction factor."));
    entries.push_back(help_option("--yarn-origin", "model", "int", "262144", "[1,1048576]",
        "YaRN origin position; must equal the artifact's registered native capacity."));
    entries.push_back(help_option("--kv-capacity", "model", "int", "", "auto|N",
        "KV cache capacity in tokens; derived from --max-context when omitted."));
    entries.push_back(help_option("--kv-dtype", "model", "enum", "bf16", "bf16|int8",
        "KV cache storage dtype."));
    // memory
    entries.push_back(help_option("--prefix-cache-tokens", "memory", "int", "384000", "",
        "Historical host KV budget in tokens; 0 disables history."));
    entries.push_back(help_option("--no-prefix-reuse", "memory", "bool", "", "",
        "Disable compatible-prefix caching (enabled by default)."));
    entries.push_back(help_option("--ram-kv-window", "memory", "enum", "", "auto|N",
        "Approximate RAM-KV retrieval window; auto bounds it by context and ratio."));
    entries.push_back(help_option("--ram-kv-ratio", "memory", "float", "1.7", "[1,64]",
        "Context tokens per GPU token for RAM-KV."));
    entries.push_back(help_option("--ram-kv-budget-bytes", "memory", "bytes", "32000000000", "",
        "RAM-KV archive budget in bytes (not process RSS)."));
    entries.push_back(help_option("--max-request-mib", "memory", "int", "384", "",
        "Maximum request body size in MiB; enforced before JSON parsing."));
    entries.push_back(help_option("--media-cache-mib", "memory", "int", "1024", "",
        "Retained media reuse cache in MiB; 0 disables."));
    entries.push_back(help_option("--media-live-mib", "memory", "int", "2048", "",
        "Bound on all live BF16 patch payloads in MiB."));
    entries.push_back(help_option("--media-preprocess-threads", "memory", "int", "0", "[0,64]",
        "Media preprocessing worker threads; 0 = auto (at most 16)."));
    entries.push_back(help_option("--response-store-max-records", "memory", "int", "1024", "",
        "Maximum Responses state records retained."));
    entries.push_back(help_option("--response-store-max-mib", "memory", "int", "256", "",
        "Maximum Responses state size in MiB."));
    // devices
    entries.push_back(help_option("--device", "devices", "int", "0", "",
        "Primary device id."));
    entries.push_back(help_option("--tp", "devices", "int", "1", "1|2|4",
        "Tensor-parallel degree."));
    entries.push_back(help_option("--pp", "devices", "int", "1", "1|2",
        "Pipeline-parallel degree."));
    entries.push_back(help_option("--devices", "devices", "string", "", "",
        "Comma-separated device ids, one per tp*pp rank."));
    entries.push_back(help_option("--storage-device", "devices", "int", "-1", "",
        "Second GPU for VMM-backed routed experts (35B storage mode)."));
    entries.push_back(help_option("--pipeline-chunks", "devices", "int", "8", "[1,8]",
        "Prefill wave chunks for pipeline execution."));
    entries.push_back(help_option("--no-cuda-graph", "devices", "bool", "", "",
        "Run decode eagerly instead of capturing CUDA graphs."));
    // concurrency
    entries.push_back(help_option("--max-concurrency", "concurrency", "int", "1", "[1,8]",
        "Maximum active requests."));
    entries.push_back(help_option("--max-pending-requests", "concurrency", "int", "16", "",
        "Maximum queued pending requests."));
    entries.push_back(help_option("--pending-timeout-ms", "concurrency", "int", "30000", "",
        "Timeout for pending requests in milliseconds."));
    entries.push_back(help_option("--prefill-chunk", "concurrency", "int", "1024", "",
        "Prefill chunk size in tokens (multiple of 128)."));
    entries.push_back(help_option("--prefill-decode-rounds", "concurrency", "int", "1", "[1,64]",
        "Experimental decode rounds between prefill steps."));
    // speculative
    entries.push_back(help_option("--spec", "speculative", "enum", "none", "mtp|dflash",
        "Speculative decoding backend."));
    entries.push_back(help_option("--draft-tokens", "speculative", "int", "0", "",
        "Number of draft tokens (mtp: 1-5, dflash: 1-15)."));
    entries.push_back(help_option("--mtp-adaptive", "speculative", "bool", "", "",
        "Adapt each MTP request's draft length within --draft-tokens."));
    entries.push_back(help_option("--draft-selection", "speculative", "enum", "fixed",
        "fixed|acceptance|throughput|phase|phase-probe",
        "Draft selection policy."));
    entries.push_back(help_option("--draft-selection-interval", "speculative", "int", "512", "",
        "Positive committed-token decision interval."));
    entries.push_back(help_option("--lm-head-draft", "speculative", "bool", "", "",
        "Use the optimized proposal head."));
    // vision
    entries.push_back(help_option("--vision", "vision", "bool", "", "",
        "Enable media (image/video) input."));
    entries.push_back(help_option("--vision-device", "vision", "enum", "gpu", "gpu|gpu-tp4|cpu",
        "Vision encoder device."));
    entries.push_back(help_option("--vision-api-base-url", "vision", "string", "", "",
        "External OpenAI-compatible image captioner base URL."));
    entries.push_back(help_option("--vision-api-model", "vision", "string", "", "",
        "External captioner model id."));
    entries.push_back(help_option("--vision-api-key", "vision", "string", "", "",
        "External captioner API key."));
    entries.push_back(help_option("--vision-max-tokens", "vision", "int", "32768", "[1,65536]",
        "Merged visual tokens per prompt."));
    entries.push_back(help_option("--qwen4-vision-max-item-tokens", "vision", "int", "32768",
        "[1,32768]", "One image/video tower workspace bound."));
    // thinking
    entries.push_back(help_option("--no-thinking", "thinking", "bool", "", "",
        "Disable thinking mode (enabled by default)."));
    entries.push_back(help_option("--thinking-budget", "thinking", "int", "", "",
        "Thinking token budget (positive)."));
    entries.push_back(help_option("--preserve-thinking", "thinking", "bool", "", "",
        "Retain closed-turn assistant reasoning in later prompts."));
    // sampling
    entries.push_back(help_option("--temperature", "sampling", "float", "", "[0,2]",
        "Override the model sampling temperature."));
    entries.push_back(help_option("--top-p", "sampling", "float", "", "[0,1]",
        "Override the model top-p."));
    entries.push_back(help_option("--top-k", "sampling", "int", "", "",
        "Override the model top-k."));
    entries.push_back(help_option("--min-p", "sampling", "float", "", "[0,1]",
        "Override the model min-p."));
    entries.push_back(help_option("--presence-penalty", "sampling", "float", "", "[-2,2]",
        "Override the model presence penalty."));
    entries.push_back(help_option("--frequency-penalty", "sampling", "float", "", "[-2,2]",
        "Override the model frequency penalty."));
    entries.push_back(help_option("--seed", "sampling", "int", "", "",
        "Override the sampling seed; omitted seeds are randomized per request."));
    entries.push_back(help_option("--greedy", "sampling", "bool", "", "",
        "Force temperature 0 (exact argmax)."));
    entries.push_back(help_option("--default-max-tokens", "sampling", "int", "65536", "",
        "Protocol default when the client omits max_tokens."));
    entries.push_back(help_option("--max-output-tokens", "sampling", "int", "0", "",
        "Reject requests above N output tokens; 0 disables this ceiling."));
    // experimental
    entries.push_back(help_option("--volta-long-attention", "experimental", "bool", "", "",
        "Experimental complete-history SM70 TP2/TP4 INT8 attention; output may differ."));
    entries.push_back(help_option("--volta-fast-decode", "experimental", "bool", "", "",
        "Experimental fast-decode profile; output may differ."));
    entries.push_back(help_option("--qwen4-short-dense-attention", "experimental", "bool", "", "",
        "Experimental short dense attention on Qwen4; outputs may differ."));
    entries.push_back(help_option("--qwen4-mtp4-draft-dense-attention", "experimental", "bool", "", "",
        "Experimental Qwen4 TP2/TP4 MTP3/4 head-local draft attention; outputs may differ."));
    entries.push_back(help_option("--qwen4-mtp4-target-dense-attention", "experimental", "bool", "", "",
        "Experimental Qwen4 TP4 MTP4 head-local target attention; outputs may differ."));
    entries.push_back(help_option("--qwen4-df2-row-prefill", "experimental", "bool", "", "",
        "Experimental TP4 DF2 or long MTP3/4 row-sharded prefill; outputs can change."));
    entries.push_back(help_option("--qwen4-df2-long-context", "experimental", "bool", "", "",
        "Experimental TP4/C1 fixed DF2 W16 decode; outputs can change."));
    entries.push_back(help_option("--qwen4-hcx-w16", "experimental", "bool", "", "",
        "Experimental W16 hyper-connections for Qwen4 TP2/TP4 MTP3/4."));
    entries.push_back(help_option("--qwen4-mtp4-long-context", "experimental", "bool", "", "",
        "Experimental Qwen4 TP2/TP4 long-context MTP3/4; outputs may differ."));
    entries.push_back(help_option("--qwen4-mtp4-early-verify", "experimental", "bool", "", "",
        "Experimental early verification and proposal reranking for Qwen4; outputs may differ."));
    entries.push_back(help_option("--esp-vectors", "experimental", "file", "", "",
        "Experimental QUASAR v3 TP2/TP4 Text residual projection vectors file."));
    entries.push_back(help_option("--esp-strength", "experimental", "float", "", "(0,1]",
        "ESP residual projection strength; requires --esp-vectors."));
    // logging
    entries.push_back(help_option("--request-log-jsonl", "logging", "file", "", "",
        "Append full-precision server/request records to this JSONL file."));
    entries.push_back(help_option("--log-stats-interval-ms", "logging", "int", "5000", "",
        "Periodic throughput log interval in milliseconds; 0 disables."));
    // meta
    entries.push_back(help_option("--help", "meta", "bool", "", "",
        "Print this help text and exit."));
    entries.push_back(help_option("--help-json", "meta", "bool", "", "",
        "Print machine-readable JSON help and exit."));
    return entries;
}

} // namespace

std::vector<HelpOptionEntry> serve_help_option_entries() {
    return build_help_registry();
}

std::string render_serve_help_text(const char* argv0, bool use_color) {
    const std::vector<HelpOptionEntry> entries = serve_help_option_entries();
    static const std::vector<std::pair<std::string, std::string>> kSections = {
        {"general", "General"},       {"network", "Network"},      {"model", "Model"},
        {"memory", "Memory"},         {"devices", "Devices"},      {"concurrency", "Concurrency"},
        {"speculative", "Speculative"}, {"vision", "Vision"},      {"thinking", "Thinking"},
        {"sampling", "Sampling"},     {"experimental", "Experimental"}, {"logging", "Logging"},
        {"meta", "Meta"},
    };

    // Gutter width for the POSIX "key -> value" layout.
    std::size_t key_width = 0;
    for (const HelpOptionEntry& e : entries) {
        std::size_t w = e.name.size();
        if (e.type != "bool") {
            w += e.type.size() + 2;  // " <type>"
        }
        key_width = std::max(key_width, w);
    }
    key_width += 2;

    // Dracula palette
    // const fmt::text_style kSection  = fmt::fg(fmt::rgb(0xbd93f9)) | fmt::emphasis::bold; // Purple
    // const fmt::text_style kFlag     = fmt::fg(fmt::rgb(0x8be9fd)); // Cyan
    // const fmt::text_style kType     = fmt::fg(fmt::rgb(0xffb86c)); // Orange
    // const fmt::text_style kDesc     = fmt::fg(fmt::rgb(0xf8f8f2)); // Foreground
    // const fmt::text_style kDim      = fmt::fg(fmt::rgb(0x6272a4)); // Comment (dim)
    // const fmt::text_style kAccent   = fmt::fg(fmt::rgb(0xff79c6)) | fmt::emphasis::bold; // Pink

    // Monokai Pro palette
    const fmt::text_style kSection  = fmt::fg(fmt::rgb(0xffd866)) | fmt::emphasis::bold; // Yellow
    const fmt::text_style kFlag     = fmt::fg(fmt::rgb(0x78dce8)); // Cyan
    const fmt::text_style kType     = fmt::fg(fmt::rgb(0xfc9867)); // Orange
    const fmt::text_style kDesc     = fmt::fg(fmt::rgb(0xfcfcfa)); // Foreground
    const fmt::text_style kDim      = fmt::fg(fmt::rgb(0x939293)); // Dimmed
    const fmt::text_style kAccent   = fmt::fg(fmt::color::red) | fmt::emphasis::bold; // Pink

    // Theme mapping
    const fmt::text_style bold      = kSection;
    const fmt::text_style cyan      = kFlag;
    const fmt::text_style dim       = kDim;
    const fmt::text_style bold_cyan = kAccent;
    const fmt::text_style type_style = kType;

    auto paint = [&](fmt::text_style ts, std::string_view text) -> std::string {
        if (!use_color) { return std::string(text); }
        return fmt::format(ts, "{}", text);
    };

    std::ostringstream out;
    const char* prog = (argv0 != nullptr && *argv0 != '\0')
        ? argv0
        : "ninfer-serve";

    out << paint(bold, "Usage : ") << prog << " <model.ninfer> [options]\n";
    out << paint(bold, "Server: ") << "Ninfer Firefly OpenAI-compatible Server 2 or 4 Tesla V100 (Volta) GPUs over NVLink.\n";
    out << paint(bold, "Models: ") << "qwen3.8-27b, qwen4-35\n\n";

    for (const auto& section : kSections) {
        const std::string& id = section.first;
        const std::string& title = section.second;
        bool any = false;
        std::ostringstream body;
        for (const HelpOptionEntry& e : entries) {
            if (e.section != id) {
                continue;
            }
            any = true;

            // Visible (ANSI-free) key length — padding is computed from it.
            std::string visible_key = e.name;
            if (e.type != "bool") {
                visible_key += " <" + e.type + ">";
            }
            const std::string padding(key_width - visible_key.size(), ' ');

            // Colored key: name in cyan, type in orange.
            std::string colored_key = paint(cyan, e.name);
            if (e.type != "bool") {
                colored_key += ' ';
                colored_key += paint(type_style, "<" + e.type + ">");
            }

            // Build the description segment-by-segment to avoid nested styles.
            body << "  " << colored_key << padding << paint(dim, e.description);
            if (!e.default_value.empty()) {
                body << paint(type_style, " (default: " + e.default_value + ")");
            }
            if (!e.range.empty()) {
                body << paint(dim, " [" + e.range + "]");
            }
            body << "\n";
        }
        if (!any) {
            continue;
        }
        out << paint(bold_cyan, title) << ":\n";
        out << body.str() << "\n";
    }
    return out.str();
}

std::string serve_help_json() {
    const std::vector<HelpOptionEntry> entries = serve_help_option_entries();
    std::ostringstream out;
    out << "[\n";
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const HelpOptionEntry& e = entries[i];
        out << "  {\n";
        out << "    \"name\": \"" << json_escape(e.name) << "\",\n";
        out << "    \"section\": \"" << json_escape(e.section) << "\",\n";
        out << "    \"type\": \"" << json_escape(e.type) << "\",\n";
        out << "    \"default\": \"" << json_escape(e.default_value) << "\",\n";
        out << "    \"range\": \"" << json_escape(e.range) << "\",\n";
        out << "    \"description\": \"" << json_escape(e.description) << "\"\n";
        out << "  }" << (i + 1 < entries.size() ? "," : "") << "\n";
    }
    out << "]";
    return out.str();
}

std::string serve_usage_text(const char* argv0) {
    return render_serve_help_text(argv0, serve_help_colors_enabled());
}

ServeOptions parse_serve_options(int argc, char** argv) {
    ServeOptions options;
    options.startup_argv.reserve(static_cast<std::size_t>(argc));
    bool redact_next = false;
    for (int i = 0; i < argc; ++i) {
        if (redact_next) {
            options.startup_argv.emplace_back("<redacted>");
            redact_next = false;
            continue;
        }
        options.startup_argv.emplace_back(argv[i] == nullptr ? "" : argv[i]);
        redact_next = options.startup_argv.back() == "--api-key" ||
                      options.startup_argv.back() == "--vision-api-key";
    }
    bool default_max_tokens_explicit = false;
    bool kv_capacity_explicit        = false;
    bool ram_kv_auto                 = false;
    bool pending_timeout_explicit    = false;
    bool device_explicit             = false;
    bool devices_explicit            = false;
    if (argc >= 2) {
        const std::string first = argv[1];
        if (first == "--help" || first == "-h") {
            options.help_requested = true;
            return options;
        }
        if (first == "--help-json") {
            options.help_json_requested = true;
            return options;
        }
    }
    if (argc < 2) { throw std::invalid_argument("artifact path is required"); }
    options.artifact_path = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string arg    = argv[i];
        const auto require_value = [&](const char* flag) -> const char* {
            if (++i >= argc) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return argv[i];
        };
        if (arg == "--host") {
            options.host = require_value("--host");
        } else if (arg == "--port") {
            options.port = parse_nonnegative_int(require_value("--port"), "port");
        } else if (arg == "--api-key") {
            options.api_key = require_value("--api-key");
        } else if (arg == "--model-id") {
            options.model_id_override = require_value("--model-id");
            if (options.model_id_override->empty()) {
                throw std::invalid_argument("--model-id must not be empty");
            }
        } else if (arg == "--max-context") {
            options.max_context = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-context"), "max-context"));
        } else if (arg == "--rope") {
            options.rope_mode = parse_rope_mode(require_value("--rope"));
        } else if (arg == "--yarn-factor") {
            options.yarn_factor = parse_ratio(require_value("--yarn-factor"), "yarn-factor");
        } else if (arg == "--yarn-origin") {
            options.yarn_origin = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--yarn-origin"), "yarn-origin"));
        } else if (arg == "--kv-capacity") {
            options.kv_capacity  = parse_kv_capacity(require_value("--kv-capacity"));
            kv_capacity_explicit = true;
        } else if (arg == "--prefix-cache-tokens") {
            options.prefix_cache_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefix-cache-tokens"), "prefix-cache-tokens"));
        } else if (arg == "--volta-fast-decode") {
            options.volta_fast_decode = true;
        } else if (arg == "--qwen4-short-dense-attention") {
            options.qwen4_short_dense_attention = true;
        } else if (arg == "--qwen4-mtp4-draft-dense-attention") {
            options.qwen4_mtp4_draft_dense_attention = true;
        } else if (arg == "--qwen4-mtp4-target-dense-attention") {
            options.qwen4_mtp4_target_dense_attention = true;
        } else if (arg == "--qwen4-df2-row-prefill") {
            options.qwen4_df2_row_prefill = true;
        } else if (arg == "--qwen4-df2-long-context") {
            options.qwen4_df2_long_context = true;
        } else if (arg == "--qwen4-hcx-w16") {
            options.qwen4_hcx_w16 = true;
        } else if (arg == "--qwen4-mtp4-long-context") {
            options.qwen4_mtp4_long_context = true;
        } else if (arg == "--qwen4-mtp4-early-verify") {
            options.qwen4_mtp4_early_verify = true;
        } else if (arg == "--volta-long-attention") {
            options.volta_long_attention = true;
        } else if (arg == "--esp-vectors") {
            options.esp_vectors_path = require_value("--esp-vectors");
            if (options.esp_vectors_path.empty()) {
                throw std::invalid_argument("--esp-vectors requires a non-empty file path");
            }
        } else if (arg == "--esp-strength") {
            const float strength = parse_float_in(require_value("--esp-strength"), "esp-strength", 0, 1);
            if (strength == 0) { throw std::invalid_argument("--esp-strength must be in (0,1]"); }
            options.esp_strength = strength;
        } else if (arg == "--ram-kv-window") {
            const char* value = require_value("--ram-kv-window");
            ram_kv_auto = std::string_view(value) == "auto";
            options.ram_kv.gpu_tokens = ram_kv_auto ? 0U :
                static_cast<std::uint32_t>(parse_nonnegative_int(value, "ram-kv-window"));
            if (!ram_kv_auto && options.ram_kv.gpu_tokens == 0) {
                throw std::invalid_argument("RAM KV window must be positive or auto");
            }
        } else if (arg == "--ram-kv-ratio") {
            options.ram_kv.context_per_gpu_token = parse_ratio(require_value("--ram-kv-ratio"), "ram-kv-ratio");
        } else if (arg == "--ram-kv-budget-bytes") {
            options.ram_kv.budget_bytes = parse_u64(require_value("--ram-kv-budget-bytes"), "ram-kv-budget-bytes");
        } else if (arg == "--max-concurrency") {
            options.max_concurrency = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-concurrency"), "max-concurrency"));
        } else if (arg == "--max-pending-requests") {
            options.max_pending_requests = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--max-pending-requests"), "max-pending-requests"));
        } else if (arg == "--pending-timeout-ms") {
            options.pending_timeout_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--pending-timeout-ms"), "pending-timeout-ms"));
            pending_timeout_explicit = true;
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefill-chunk"), "prefill-chunk"));
        } else if (arg == "--prefill-decode-rounds") {
            options.prefill_decode_rounds = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--prefill-decode-rounds"), "prefill-decode-rounds"));
        } else if (arg == "--prefill-decode-share") {
            options.prefill_decode_share = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--prefill-decode-share"), "prefill-decode-share"));
        } else if (arg == "--log-stats-interval-ms") {
            options.log_stats_interval_ms = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--log-stats-interval-ms"), "log-stats-interval-ms"));
        } else if (arg == "--max-request-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--max-request-mib"), "max-request-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--max-request-mib is out of range");
            }
            options.max_request_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-cache-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-cache-mib"), "media-cache-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-cache-mib is out of range");
            }
            options.media_cache_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-live-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-live-mib"), "media-live-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-live-mib is out of range");
            }
            options.media_live_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-preprocess-threads") {
            const int threads = parse_nonnegative_int(require_value("--media-preprocess-threads"),
                                                      "media-preprocess-threads");
            if (threads > 64) {
                throw std::invalid_argument("--media-preprocess-threads must be in [0,64]");
            }
            options.media_preprocess_threads = static_cast<std::uint32_t>(threads);
        } else if (arg == "--request-log-jsonl") {
            options.request_log_jsonl = require_value("--request-log-jsonl");
            if (options.request_log_jsonl.empty()) {
                throw std::invalid_argument("--request-log-jsonl must not be empty");
            }
        } else if (arg == "--response-store-max-records") {
            const int records = parse_nonnegative_int(require_value("--response-store-max-records"),
                                                      "response-store-max-records");
            if (records == 0) {
                throw std::invalid_argument("--response-store-max-records must be positive");
            }
            options.response_store_max_records = static_cast<std::size_t>(records);
        } else if (arg == "--response-store-max-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--response-store-max-mib"), "response-store-max-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--response-store-max-mib is out of range");
            }
            options.response_store_max_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--device") {
            options.device  = parse_nonnegative_int(require_value("--device"), "device");
            device_explicit = true;
        } else if (arg == "--tp") {
            options.tp = parse_tp(require_value("--tp"));
        } else if (arg == "--pp") {
            options.pp = parse_nonnegative_int(require_value("--pp"), "pp");
            if (options.pp != 1 && options.pp != 2) { throw std::invalid_argument("--pp must be 1 or 2"); }
        } else if (arg == "--pipeline-chunks") {
            options.pipeline_chunks = parse_nonnegative_int(require_value("--pipeline-chunks"), "pipeline-chunks");
            if (options.pipeline_chunks < 1 || options.pipeline_chunks > 8) {
                throw std::invalid_argument("--pipeline-chunks must be between 1 and 8");
            }
        } else if (arg == "--devices") {
            options.devices  = parse_devices(require_value("--devices"));
            devices_explicit = true;
        } else if (arg == "--storage-device") {
            options.storage_device = parse_nonnegative_int(require_value("--storage-device"),
                                                            "storage-device");
        } else if (arg == "--kv-dtype") {
            options.kv_cache = parse_kv_dtype(require_value("--kv-dtype"));
        } else if (arg == "--spec") {
            options.speculative.backend =
                product::parse_speculative_backend(require_value("--spec"));
        } else if (arg == "--draft-tokens") {
            options.speculative.draft_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--draft-tokens"), "draft-tokens"));
        } else if (arg == "--mtp-adaptive") {
            options.speculative.adaptive_mtp = true;
        } else if (arg == "--draft-selection") {
            options.speculative.selection_policy=product::parse_draft_selection_policy(require_value("--draft-selection"));
        } else if (arg == "--draft-selection-interval") {
            options.speculative.selection_interval=static_cast<std::uint32_t>(parse_nonnegative_int(require_value("--draft-selection-interval"),"draft-selection-interval"));
        } else if (arg == "--max-output-tokens") {
            options.max_output_tokens =
                parse_nonnegative_int(require_value("--max-output-tokens"), "max-output-tokens");
        } else if (arg == "--default-max-tokens") {
            options.default_max_tokens =
                parse_nonnegative_int(require_value("--default-max-tokens"), "default-max-tokens");
            default_max_tokens_explicit = true;
        } else if (arg == "--vision") {
            options.enable_vision = true;
        } else if (arg == "--vision-api-base-url") {
            options.vision_api_base_url = require_value("--vision-api-base-url");
            if (options.vision_api_base_url.empty()) {
                throw std::invalid_argument("--vision-api-base-url must not be empty");
            }
        } else if (arg == "--vision-api-model") {
            options.vision_api_model = require_value("--vision-api-model");
            if (options.vision_api_model.empty()) {
                throw std::invalid_argument("--vision-api-model must not be empty");
            }
        } else if (arg == "--vision-api-key") {
            options.vision_api_key = require_value("--vision-api-key");
        } else if (arg == "--vision-device") {
            const std::string selected = require_value("--vision-device");
            if (selected == "gpu") { options.vision_device = VisionDevice::Gpu; }
            else if (selected == "gpu-tp4") { options.vision_device = VisionDevice::GpuTP4; }
            else if (selected == "cpu") { options.vision_device = VisionDevice::Cpu; }
            else { throw std::invalid_argument("--vision-device must be gpu, gpu-tp4 or cpu"); }
        } else if (arg == "--qwen4-vision-max-item-tokens") {
            options.qwen4_vision_max_item_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--qwen4-vision-max-item-tokens"), "qwen4-vision-max-item-tokens"));
        } else if (arg == "--vision-max-tokens") {
            options.vision_max_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--vision-max-tokens"), "vision-max-tokens"));
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
        } else if (arg == "--no-prefix-reuse") {
            options.allow_prefix_reuse = false;
        } else if (arg == "--lm-head-draft") {
            options.speculative.proposal_head = ProposalHead::Optimized;
        } else if (arg == "--no-thinking") {
            options.enable_thinking = false;
        } else if (arg == "--thinking-budget") {
            const int tokens = parse_nonnegative_int(require_value("--thinking-budget"), "thinking-budget");
            if (tokens == 0) { throw std::invalid_argument("--thinking-budget must be positive"); }
            options.thinking_budget = static_cast<std::uint32_t>(tokens);
        } else if (arg == "--preserve-thinking") {
            options.preserve_thinking = true;
        } else if (arg == "--cors") {
            options.enable_cors = true;
        } else if (arg == "--temperature") {
            options.sampling_overrides.temperature =
                parse_float_in(require_value("--temperature"), "temperature", 0.0f, 2.0f);
        } else if (arg == "--top-p") {
            options.sampling_overrides.top_p =
                parse_float_in(require_value("--top-p"), "top-p", 0.0f, 1.0f);
        } else if (arg == "--top-k") {
            options.sampling_overrides.top_k =
                parse_nonnegative_int(require_value("--top-k"), "top-k");
        } else if (arg == "--min-p") {
            options.sampling_overrides.min_p =
                parse_float_in(require_value("--min-p"), "min-p", 0.0f, 1.0f);
        } else if (arg == "--presence-penalty") {
            options.sampling_overrides.presence_penalty = parse_float_in(
                require_value("--presence-penalty"), "presence-penalty", -2.0f, 2.0f);
        } else if (arg == "--frequency-penalty") {
            options.sampling_overrides.frequency_penalty = parse_float_in(
                require_value("--frequency-penalty"), "frequency-penalty", -2.0f, 2.0f);
        } else if (arg == "--seed") {
            options.sampling_overrides.seed = parse_u64(require_value("--seed"), "seed");
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else if (arg == "--help-json") {
            options.help_json_requested = true;
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (ram_kv_auto) {
        const auto minimum = RamKvOptions::minimum_window(options.prefill_chunk,
            options.pp == 2 ? options.pipeline_chunks : 1U);
        options.ram_kv.gpu_tokens = options.ram_kv.resident_window(options.max_context, minimum);
    }
    if (options.qwen4_hcx_w16 && options.tp == 2 &&
        ((ram_kv_auto && !kv_capacity_explicit) ||
         (!options.ram_kv.gpu_tokens && kv_capacity_explicit && options.kv_capacity.mode == KvCapacityMode::Automatic))) {
        options.kv_capacity = KvCapacityPolicy::automatic(160ULL << 20);
    } else if (!kv_capacity_explicit) {
        const auto ram_capacity = static_cast<std::uint64_t>(options.ram_kv.gpu_tokens) *
            options.max_concurrency;
        if (ram_capacity > std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument("RAM KV aggregate GPU capacity is too large");
        }
        options.kv_capacity = KvCapacityPolicy::explicit_capacity(
            options.ram_kv.gpu_tokens != 0 ? static_cast<std::uint32_t>(ram_capacity) : options.max_context);
    }
    if (!pending_timeout_explicit && options.ram_kv.gpu_tokens != 0 && options.max_concurrency > 1) {
        options.pending_timeout_ms = 600000;
    }
    if (devices_explicit) {
        if (options.devices.size() != static_cast<std::size_t>(options.tp * options.pp)) {
            throw std::invalid_argument("--devices must list exactly --tp * --pp device ids");
        }
        if (device_explicit && options.devices.front() != options.device) {
            throw std::invalid_argument("--device and --devices disagree on the primary device");
        }
        options.device = options.devices.front();
    } else if (options.tp * options.pp == 1) {
        options.devices = {options.device};
    }
    if (options.port <= 0 || options.port > 65535) {
        throw std::invalid_argument("--port must be in [1,65535]");
    }
    if (options.max_context == 0) { throw std::invalid_argument("--max-context must be positive"); }
    if (options.ram_kv.gpu_tokens == 0 && options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("--max-concurrency must be in [1,8]");
    }
    if (options.max_pending_requests == 0) {
        throw std::invalid_argument("--max-pending-requests must be positive");
    }
    if (options.pending_timeout_ms == 0) {
        throw std::invalid_argument("--pending-timeout-ms must be positive");
    }
    if (options.max_request_bytes == 0) {
        throw std::invalid_argument("--max-request-mib must be positive");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % 128 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a positive multiple of 128");
    }
    if (options.prefill_decode_rounds == 0 || options.prefill_decode_rounds > 64) {
        throw std::invalid_argument("--prefill-decode-rounds must be between 1 and 64");
    }
    if (options.prefill_decode_share > 95) {
        throw std::invalid_argument("--prefill-decode-share must be at most 95");
    }
    product::validate_speculative_cli_options(options.speculative);
    if (options.esp_strength && options.esp_vectors_path.empty()) {
        throw std::invalid_argument("--esp-strength requires --esp-vectors");
    }
    if (!options.esp_vectors_path.empty() && !options.vision_api_base_url.empty()) {
        throw std::invalid_argument("ESP requires text-only serving");
    }
    if (options.vision_api_base_url.empty() != options.vision_api_model.empty() ||
        (!options.vision_api_key.empty() && options.vision_api_base_url.empty())) {
        throw std::invalid_argument("external Vision requires --vision-api-base-url and --vision-api-model");
    }
    if (!options.vision_api_base_url.empty() && options.enable_vision) {
        throw std::invalid_argument("external Vision and --vision select different encoders");
    }
    if (!options.enable_vision && options.vision_device != VisionDevice::Gpu) {
        throw std::invalid_argument("--vision-device cpu requires --vision");
    }
    if (options.qwen4_vision_max_item_tokens == 0 || options.qwen4_vision_max_item_tokens > kMaximumVisionTokenBudget) {
        throw std::invalid_argument("--qwen4-vision-max-item-tokens must be in [1,32768]");
    }
    if (options.vision_max_tokens == 0 || options.vision_max_tokens > kMaximumQwen4VisionTokenBudget) {
        throw std::invalid_argument("--vision-max-tokens must be in [1,65536]; the selected target may impose a lower limit");
    }
    if (default_max_tokens_explicit) {
        if (options.default_max_tokens <= 0) {
            throw std::invalid_argument("--default-max-tokens must be positive");
        }
    }
    if (options.max_output_tokens > 0 &&
        options.default_max_tokens > options.max_output_tokens) {
        if (default_max_tokens_explicit) {
            throw std::invalid_argument("--default-max-tokens exceeds --max-output-tokens");
        }
        options.default_max_tokens = options.max_output_tokens;
    }
    return options;
}

std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_id) {
    if (options.model_id_override.has_value()) { return *options.model_id_override; }
    if (artifact_model_id.empty()) {
        throw std::logic_error("loaded artifact model_id must not be empty");
    }
    return std::string(artifact_model_id);
}

} // namespace ninfer::serve
