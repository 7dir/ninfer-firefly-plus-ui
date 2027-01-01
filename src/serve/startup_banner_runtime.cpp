#include "serve/startup_banner_runtime.h"

#include "serve/startup_banner.h"
#include "serve/startup_banner_probe.h"

#include <iostream>
#include <string>
#include <unistd.h>

namespace ninfer::serve {

namespace {

std::string format_devices(const std::vector<int>& devices) {
    if (devices.empty()) { return "auto"; }
    std::string out;
    for (std::size_t index = 0; index < devices.size(); ++index) {
        if (index != 0) { out += ','; }
        out += std::to_string(devices[index]);
    }
    return out;
}

} // namespace

void print_startup_banner(const ServeOptions& options,
                          const ninfer::MemorySummary& memory,
                          std::string_view public_model_id) {
    BannerData banner;
    banner.build_version    = kBuildVersion;
    banner.environment_line = probe::environment_line();
    // banner.memory_line      = probe::memory_line();
    banner.model_line       = std::string(options.artifact_path) + " (" +
                              std::string(public_model_id) + ')';

    // Format speculative decoding configuration if enabled.
    std::string spec = "spec=" + probe::speculative_backend_name(options.speculative.backend);
    if (options.speculative.backend != ninfer::SpeculativeBackend::None) {
        spec += "/drafts=" + std::to_string(options.speculative.draft_tokens);
    }

    banner.parameter_lines = {
        "tp=" + std::to_string(options.tp),
        "devices=" + format_devices(options.devices),
        "max-context=" + std::to_string(memory.max_context),
        "kv-dtype=" + probe::kv_cache_storage_name(memory.kv_cache),
        spec
    };

    // Enable ANSI colors only when writing directly to an interactive terminal.
    const bool banner_color = startup_banner_colors_enabled(
        isatty(STDOUT_FILENO) != 0,
        probe::env_view("NO_COLOR"),
        probe::env_view("TERM"));

    // Flush immediately so the banner appears before heavy weight loading begins.
    std::cout << render_startup_banner(banner, banner_color) << std::flush;
}

} // namespace ninfer::serve
