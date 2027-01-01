#include "options.h"
#include "product/speculative_options.h"
#include "product/help_layout.h"
#include <fmt/color.h>

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unistd.h>

namespace ninfer::cli {
namespace {

std::uint64_t parse_u64(const char* text, std::string_view label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument("invalid " + std::string(label) + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

std::uint32_t parse_u32(const char* text, std::string_view label, bool allow_zero = false) {
    const std::uint64_t value = parse_u64(text, label);
    if ((!allow_zero && value == 0) || value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<std::uint32_t>(value);
}

int parse_device(const char* text) {
    const std::uint64_t value = parse_u64(text, "device");
    if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid device: ") + text);
    }
    return static_cast<int>(value);
}

int parse_tp(const char* text) {
    const std::uint64_t value = parse_u64(text, "tp");
    if (value != 1 && value != 2 && value != 4) {
        throw std::invalid_argument(std::string("invalid tp: ") + text + " (must be 1, 2 or 4)");
    }
    return static_cast<int>(value);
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
        result.push_back(parse_device(std::string(token).c_str()));
        if (comma == std::string_view::npos) { break; }
        start = comma + 1;
    }
    if (result.size() != 1 && result.size() != 2 && result.size() != 4) {
        throw std::invalid_argument("--devices must list 1, 2 or 4 device ids");
    }
    return result;
}

float parse_float(const char* text, std::string_view label, float minimum, float maximum) {
    errno              = 0;
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !std::isfinite(value) ||
        value < static_cast<double>(minimum) || value > static_cast<double>(maximum)) {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<float>(value);
}

RopeMode parse_rope_mode(std::string_view text) {
    if (text == "native") { return RopeMode::Native; }
    if (text == "yarn") { return RopeMode::Yarn; }
    throw std::invalid_argument("invalid rope: " + std::string(text) + " (expected native|yarn)");
}

double parse_ratio(const char* text, std::string_view label) {
    errno              = 0;
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !std::isfinite(value) || value < 1.0 ||
        value > 64.0) {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return value;
}

KvCacheStorage parse_kv_cache(std::string_view text) {
    if (text == "bf16") { return KvCacheStorage::BFloat16; }
    if (text == "int8") { return KvCacheStorage::Int8Group64; }
    throw std::invalid_argument("invalid kv-dtype: " + std::string(text));
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    return KvCapacityPolicy::explicit_capacity(parse_u32(text, "kv-capacity"));
}

ReasoningEffort parse_reasoning_effort(std::string_view text) {
    if (text == "low") { return ReasoningEffort::Low; }
    if (text == "medium") { return ReasoningEffort::Medium; }
    if (text == "high") { return ReasoningEffort::High; }
    if (text == "xhigh") { return ReasoningEffort::XHigh; }
    throw std::invalid_argument("invalid reasoning-effort: " + std::string(text));
}

// --- Help registry (mirrors serve/serve_options.cpp) -------------------
// Single source of truth for the CLI --help text and the --help-json export.

struct HelpEntry {
    const char* name;
    const char* section;
    const char* type;
    const char* def;
    const char* range;
    const char* desc;
};

const std::vector<HelpEntry>& cli_help_entries() {
    static const std::vector<HelpEntry> entries = {
        // input
        {"--prompt", "input", "string", "", "", "Prompt text (exclusive with --messages)."},
        {"--messages", "input", "file", "", "", "Messages JSON file (exclusive with --prompt)."},
        {"--max-new", "input", "int", "128", "", "Maximum new tokens to generate."},
        {"--raw-output", "input", "bool", "", "[true|false]", "Stream raw answer content only."},
        {"--print-token-ids", "input", "bool", "", "[true|false]", "Print token ids alongside content."},
        {"--ignore-eos", "input", "bool", "", "[true|false]", "Drop the checkpoint end-of-turn tokens from the stop policy."},
        // model / context
        {"--max-context", "model", "int", "2048", ">= 1", "Maximum context window in tokens."},
        {"--rope", "model", "enum", "native", "native|yarn", "Rotary regime."},
        {"--yarn-factor", "model", "float", "4.0", "1.0..64.0", "YaRN frequency correction factor."},
        {"--yarn-origin", "model", "int", "262144", "1..1048576", "YaRN origin capacity (artifact native capacity)."},
        // memory / kv
        {"--kv-capacity", "memory", "int|auto", "2048", "auto|N", "KV cache capacity in tokens, or auto."},
        {"--kv-dtype", "memory", "enum", "bf16", "bf16|int8", "KV cache storage dtype."},
        {"--prefill-chunk", "memory", "int", "1024", ">= 128", "Prefill chunk size in tokens."},
        {"--prefix-cache-tokens", "memory", "int", "384000", ">= 0", "Historical host KV budget; 0 disables history."},
        {"--ram-kv-window", "memory", "enum", "0", "auto|N",
         "Approximate RAM-KV retrieval window; auto bounds it by context and ratio; 0 disables."},
        {"--ram-kv-ratio", "memory", "float", "1.7", "1.0..64.0",
         "Context tokens per GPU token for RAM-KV."},
        {"--ram-kv-budget-bytes", "memory", "bytes", "32000000000", ">= 0",
         "RAM-KV archive budget in bytes (not process RSS)."},
        // devices
        {"--device", "devices", "int", "0", ">= 0", "Primary GPU device id."},
        {"--tp", "devices", "int", "1", "1|2|4", "Tensor-parallel degree."},
        {"--pp", "devices", "int", "1", "1|2", "Pipeline-parallel degree."},
        {"--pipeline-chunks", "devices", "int", "8", "1..8", "Prefill wave chunks."},
        {"--devices", "devices", "string", "", "", "Comma-separated device ids, one per tp*pp rank."},
        {"--storage-device", "devices", "int", "-1", ">= -1",
         "Second GPU for VMM-backed routed experts; -1 disables."},
        {"--no-cuda-graph", "devices", "bool", "", "[true|false]",
         "Run decode eagerly instead of capturing CUDA graphs."},
        // speculative
        {"--spec", "speculative", "enum", "none", "mtp|dflash", "Speculative decoding backend."},
        {"--draft-tokens", "speculative", "int", "0", ">= 0", "Number of draft tokens."},
        {"--mtp-adaptive", "speculative", "bool", "", "[true|false]", "Adapt MTP draft length within --draft-tokens."},
        {"--draft-selection", "speculative", "enum", "fixed", "fixed|acceptance|throughput|phase|phase-probe", "Draft selection policy."},
        {"--draft-selection-interval", "speculative", "int", "512", ">= 1", "Committed-token decision interval."},
        {"--lm-head-draft", "speculative", "bool", "", "[true|false]", "Use the optimized proposal head."},
        // vision
        {"--vision", "vision", "bool", "", "[true|false]", "Enable image/video input."},
        {"--vision-device", "vision", "enum", "gpu", "gpu|gpu-tp4|cpu", "Vision encoder device."},
        {"--vision-max-tokens", "vision", "int", "32768", "1..65536", "Merged visual tokens per prompt."},
        {"--qwen4-vision-max-item-tokens", "vision", "int", "32768", "1..32768", "One image/video tower workspace."},
        // reasoning
        {"--no-thinking", "reasoning", "bool", "", "[true|false]", "Disable reasoning."},
        {"--thinking-budget", "reasoning", "int", "", ">= 1", "Reasoning token budget."},
        {"--reasoning-effort", "reasoning", "enum", "", "low|medium|high|xhigh", "Reasoning effort."},
        {"--reasoning-stop", "reasoning", "string", "", "", "Stop string that ends reasoning."},
        // sampling
        {"--temperature", "sampling", "float", "", "0.0..2.0", "Sampling temperature."},
        {"--top-p", "sampling", "float", "", "0.0..1.0", "Nucleus sampling top-p."},
        {"--top-k", "sampling", "int", "", ">= 0", "Top-k sampling."},
        {"--min-p", "sampling", "float", "", "0.0..1.0", "Minimum-p sampling."},
        {"--presence-penalty", "sampling", "float", "", "-2.0..2.0", "Presence penalty."},
        {"--frequency-penalty", "sampling", "float", "", "-2.0..2.0", "Frequency penalty."},
        {"--seed", "sampling", "int", "", ">= 0", "Sampling seed."},
        {"--greedy", "sampling", "bool", "", "[true|false]", "Force temperature 0 (exact argmax)."},
        {"--stop", "sampling", "string", "", "", "Stop string (repeatable)."},
        {"--stop-token-id", "sampling", "int", "", ">= 0", "Stop token id (repeatable)."},
        // experimental
        {"--volta-long-attention", "experimental", "bool", "", "[true|false]", "Experimental complete-history INT8 attention."},
        {"--volta-fast-decode", "experimental", "bool", "", "[true|false]", "Experimental fast decode profile."},
        {"--qwen4-short-dense-attention", "experimental", "bool", "", "[true|false]", "Experimental short dense attention."},
        {"--qwen4-mtp4-draft-dense-attention", "experimental", "bool", "", "[true|false]", "Experimental MTP4 draft dense attention."},
        {"--qwen4-mtp4-target-dense-attention", "experimental", "bool", "", "[true|false]", "Experimental MTP4 target dense attention."},
        {"--qwen4-mtp4-early-verify", "experimental", "bool", "", "[true|false]", "Experimental early verification."},
        {"--qwen4-df2-row-prefill", "experimental", "bool", "", "[true|false]", "Experimental DF2 row-sharded prefill."},
        {"--qwen4-df2-long-context", "experimental", "bool", "", "[true|false]", "Experimental TP4/C1 fixed DF2 long context."},
        {"--qwen4-hcx-w16", "experimental", "bool", "", "[true|false]", "Experimental W16 hyper-connections."},
        {"--qwen4-mtp4-long-context", "experimental", "bool", "", "[true|false]", "Experimental Qwen4 long-context MTP4."},
        {"--help", "meta", "bool", "", "[true|false]", "Print this help and exit."},
        {"--help-json", "meta", "bool", "", "[true|false]", "Print all options as JSON and exit."},
    };
    return entries;
}

// ANSI colors for the CLI help, disabled on non-TTY / NO_COLOR / TERM=dumb.
bool cli_help_colors_enabled() {
    const bool is_tty = isatty(STDOUT_FILENO) != 0;
    const char* no_color = std::getenv("NO_COLOR");
    const char* term = std::getenv("TERM");
    return is_tty && (no_color == nullptr || no_color[0] == '\0') &&
           (term == nullptr || std::string_view(term) != "dumb");
}

// JSON string escaping for the --help-json export (descriptions are ASCII).
std::string json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 2);
    out.push_back('"');
    for (const char c : text) {
        switch (c) {
            case '"': out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    out.append("\\u00");
                    constexpr char hex[] = "0123456789abcdef";
                    out.push_back(hex[(static_cast<unsigned char>(c) >> 4) & 0xF]);
                    out.push_back(hex[static_cast<unsigned char>(c) & 0xF]);
                } else {
                    out.push_back(c);
                }
        }
    }
    out.push_back('"');
    return out;
}

} // namespace

std::string usage_text(const char* argv0) {
    return render_help_text(argv0, cli_help_colors_enabled());
}

std::string render_help_text(const char* argv0, bool use_color) {
    static const std::vector<std::pair<std::string_view, std::string_view>> kSections = {
        {"input", "Input"},
        {"model", "Model and context"},
        {"memory", "Memory and KV"},
        {"devices", "Devices and parallelism"},
        {"speculative", "Speculative / MTP"},
        {"vision", "Vision"},
        {"reasoning", "Reasoning"},
        {"sampling", "Sampling"},
        {"experimental", "Experimental profiles"},
        {"meta", "Meta"},
    };

    const auto& entries = cli_help_entries();
    std::vector<help::Row> rows;
    rows.reserve(entries.size());
    for (const HelpEntry& e : entries) {
        rows.push_back(help::Row{e.name, e.section, e.type, e.def, e.range, e.desc});
    }
    std::vector<help::Section> sections;
    sections.reserve(kSections.size());
    for (const auto& [id, title] : kSections) { sections.push_back(help::Section{id, title}); }

    const help::Styles st = help::monokai();
    std::string out;
    out += std::string(160, '=') + "\n";
    out += help::paint(use_color, st.section, " Usage    : ") + std::string(argv0 != nullptr ? argv0 : "ninfer") + " <model.ninfer> (--prompt <text>|--messages <messages.json>) [options]\n";
    out += help::paint(use_color, st.section, " Server   : ") + "OpenAI-compatible LLM inference cli. Firefly (Ninfer).\n";
    out += help::paint(use_color, st.section, " Hardware : ") + "NVIDIA Tesla V100 (Volta sm70) GPUs, x2 x4 Config. NVLink. PCIe.\n";
    out += help::paint(use_color, st.section, " Models   : ") + "qwen3.8-27b, qwen4-35\n";
    out += help::paint(use_color, st.section, " Version  : ") + "0.4.2-7dir\n";
    out += help::paint(use_color, st.section, " Homepage : ") + "https://github.com/tuxKOH/firefly\n";
    out += std::string(160, '=') + "\n" + "\n";
    out += help::render_table(rows, sections, use_color);
    return out;
}

std::string help_json() {
    std::string out = "[\n";
    const auto& entries = cli_help_entries();
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        out += "  {";
        out += "\"name\": " + json_escape(e.name) + ", ";
        out += "\"section\": " + json_escape(e.section) + ", ";
        out += "\"type\": " + json_escape(e.type) + ", ";
        out += "\"default\": " + json_escape(e.def) + ", ";
        out += "\"range\": " + json_escape(e.range) + ", ";
        out += "\"description\": " + json_escape(e.desc) + "}";
        out += (i + 1 < entries.size()) ? ",\n" : "\n";
    }
    out += "]\n";
    return out;
}

Options parse_options(int argc, char** argv) {
    Options options;
    if (argc >= 2) {
        const std::string_view first = argv[1];
        if (first == "--help" || first == "-h") {
            options.help_requested = true;
            return options;
        }
        if (first == "--help-json") {
            options.help_json_requested = true;
            return options;
        }
    }
    if (argc < 2) { throw std::invalid_argument(".ninfer model path is required"); }
    options.artifact_path     = argv[1];
    bool kv_capacity_explicit = false;
    bool ram_kv_auto          = false;
    bool device_explicit      = false;
    bool devices_explicit     = false;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto value = [&](std::string_view flag) -> const char* {
            if (++i >= argc) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return argv[i];
        };

        if (arg == "--prompt") {
            options.prompt = value(arg);
        } else if (arg == "--messages") {
            options.messages_path = value(arg);
        } else if (arg == "--max-new") {
            options.max_new = parse_u32(value(arg), "max-new");
        } else if (arg == "--max-context") {
            options.max_context = parse_u32(value(arg), "max-context");
        } else if (arg == "--rope") {
            options.rope_mode = parse_rope_mode(value(arg));
        } else if (arg == "--yarn-factor") {
            options.yarn_factor = parse_ratio(value(arg), "yarn-factor");
        } else if (arg == "--yarn-origin") {
            options.yarn_origin = parse_u32(value(arg), "yarn-origin");
        } else if (arg == "--kv-capacity") {
            options.kv_capacity  = parse_kv_capacity(value(arg));
            kv_capacity_explicit = true;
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
        } else if (arg == "--prefix-cache-tokens") {
            options.prefix_cache_tokens = parse_u32(value(arg), "prefix-cache-tokens", true);
        } else if (arg == "--volta-long-attention") {
            options.volta_long_attention = true;
        } else if (arg == "--ram-kv-window") {
            const char* window = value(arg);
            ram_kv_auto = std::string_view(window) == "auto";
            options.ram_kv.gpu_tokens = ram_kv_auto ? 0U : parse_u32(window, "ram-kv-window");
        } else if (arg == "--ram-kv-ratio") {
            options.ram_kv.context_per_gpu_token = parse_ratio(value(arg), "ram-kv-ratio");
        } else if (arg == "--ram-kv-budget-bytes") {
            options.ram_kv.budget_bytes = parse_u64(value(arg), "ram-kv-budget-bytes");
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = parse_u32(value(arg), "prefill-chunk");
        } else if (arg == "--device") {
            options.device = parse_device(value(arg));
            device_explicit = true;
        } else if (arg == "--tp") {
            options.tp = parse_tp(value(arg));
        } else if (arg == "--pp") {
            options.pp = parse_device(value(arg));
            if (options.pp != 1 && options.pp != 2) { throw std::invalid_argument("--pp must be 1 or 2"); }
        } else if (arg == "--pipeline-chunks") {
            options.pipeline_chunks = parse_u32(value(arg), "pipeline-chunks");
            if (options.pipeline_chunks < 1 || options.pipeline_chunks > 8) {
                throw std::invalid_argument("--pipeline-chunks must be between 1 and 8");
            }
        } else if (arg == "--devices") {
            options.devices  = parse_devices(value(arg));
            devices_explicit = true;
        } else if (arg == "--storage-device") {
            const char* v = value(arg);
            options.storage_device = std::string_view(v) == "-1" ? -1 : parse_device(v);
        } else if (arg == "--kv-dtype") {
            options.kv_cache = parse_kv_cache(value(arg));
        } else if (arg == "--spec") {
            options.speculative.backend = product::parse_speculative_backend(value(arg));
        } else if (arg == "--draft-tokens") {
            options.speculative.draft_tokens = parse_u32(value(arg), "draft-tokens");
        } else if (arg == "--mtp-adaptive") {
            options.speculative.adaptive_mtp = true;
        } else if (arg == "--draft-selection") {
            options.speculative.selection_policy=product::parse_draft_selection_policy(value(arg));
        } else if (arg == "--draft-selection-interval") {
            options.speculative.selection_interval=parse_u32(value(arg),"draft-selection-interval");
        } else if (arg == "--lm-head-draft") {
            options.speculative.proposal_head = ProposalHead::Optimized;
        } else if (arg == "--raw-output") {
            options.raw_output = true;
        } else if (arg == "--print-token-ids") {
            options.print_token_ids = true;
        } else if (arg == "--no-thinking") {
            options.enable_thinking = false;
        } else if (arg == "--thinking-budget") {
            options.thinking_budget = parse_u32(value(arg), "thinking-budget");
        } else if (arg == "--ignore-eos") {
            options.ignore_eos = true;
        } else if (arg == "--reasoning-effort") {
            options.reasoning_effort = parse_reasoning_effort(value(arg));
        } else if (arg == "--vision") {
            options.enable_vision = true;
        } else if (arg == "--vision-device") {
            const std::string selected = value(arg);
            if (selected == "gpu") { options.vision_device = VisionDevice::Gpu; }
            else if (selected == "gpu-tp4") { options.vision_device = VisionDevice::GpuTP4; }
            else if (selected == "cpu") { options.vision_device = VisionDevice::Cpu; }
            else { throw std::invalid_argument("--vision-device must be gpu, gpu-tp4 or cpu"); }
        } else if (arg == "--qwen4-vision-max-item-tokens") {
            options.qwen4_vision_max_item_tokens = parse_u32(value(arg), "qwen4-vision-max-item-tokens");
        } else if (arg == "--vision-max-tokens") {
            options.vision_max_tokens = parse_u32(value(arg), "vision-max-tokens");
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
        } else if (arg == "--stop-token-id") {
            const std::uint32_t token = parse_u32(value(arg), "stop-token-id", true);
            if (token > static_cast<std::uint32_t>(std::numeric_limits<TokenId>::max())) {
                throw std::invalid_argument("--stop-token-id exceeds the token domain");
            }
            options.stop_token_ids.push_back(static_cast<TokenId>(token));
        } else if (arg == "--stop" || arg == "--reasoning-stop") {
            std::string text = value(arg);
            if (text.empty()) {
                throw std::invalid_argument(std::string(arg) + " must not be empty");
            }
            options.stop_strings.push_back(StopString{
                .text    = std::move(text),
                .channel = arg == "--stop" ? OutputChannel::Content : OutputChannel::Reasoning,
            });
        } else if (arg == "--temperature") {
            options.sampling.temperature = parse_float(value(arg), "temperature", 0.0F, 2.0F);
        } else if (arg == "--top-p") {
            options.sampling.top_p = parse_float(value(arg), "top-p", 0.0F, 1.0F);
        } else if (arg == "--top-k") {
            const std::uint32_t top_k = parse_u32(value(arg), "top-k", true);
            if (top_k > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
                throw std::invalid_argument("--top-k exceeds INT32_MAX");
            }
            options.sampling.top_k = static_cast<std::int32_t>(top_k);
        } else if (arg == "--min-p") {
            options.sampling.min_p = parse_float(value(arg), "min-p", 0.0F, 1.0F);
        } else if (arg == "--presence-penalty") {
            options.sampling.presence_penalty =
                parse_float(value(arg), "presence-penalty", -2.0F, 2.0F);
        } else if (arg == "--frequency-penalty") {
            options.sampling.frequency_penalty =
                parse_float(value(arg), "frequency-penalty", -2.0F, 2.0F);
        } else if (arg == "--seed") {
            options.sampling.seed = parse_u64(value(arg), "seed");
        } else if (arg == "--help" || arg == "-h") {
            options.help_requested = true;
            return options;
        } else if (arg == "--help-json") {
            options.help_json_requested = true;
            return options;
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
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
        options.kv_capacity = KvCapacityPolicy::explicit_capacity(
            options.ram_kv.gpu_tokens != 0 ? options.ram_kv.gpu_tokens : options.max_context);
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

    const bool has_prompt   = !options.prompt.empty();
    const bool has_messages = !options.messages_path.empty();
    if (has_prompt == has_messages) {
        throw std::invalid_argument("pass exactly one of --prompt or --messages");
    }
    if (options.prefill_chunk % 128 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a multiple of 128");
    }
    if (options.ram_kv.gpu_tokens == 0 && options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    product::validate_speculative_cli_options(options.speculative);
    if (!options.enable_vision && options.vision_device != VisionDevice::Gpu) {
        throw std::invalid_argument("--vision-device cpu requires --vision");
    }
    if (options.qwen4_vision_max_item_tokens == 0 || options.qwen4_vision_max_item_tokens > kMaximumVisionTokenBudget) {
        throw std::invalid_argument("--qwen4-vision-max-item-tokens must be in [1,32768]");
    }
    if (options.vision_max_tokens == 0 || options.vision_max_tokens > kMaximumQwen4VisionTokenBudget) {
        throw std::invalid_argument("--vision-max-tokens must be in [1,65536]; the selected target may impose a lower limit");
    }
    if (!options.enable_thinking && options.reasoning_effort) {
        throw std::invalid_argument("--reasoning-effort cannot be combined with --no-thinking");
    }
    if (options.thinking_budget && (*options.thinking_budget == 0 ||
                                    !options.enable_thinking || options.raw_output)) {
        throw std::invalid_argument("--thinking-budget requires a positive count, thinking and parsed output");
    }
    if (options.greedy) { options.sampling.temperature = 0.0F; }
    return options;
}

} // namespace ninfer::cli
